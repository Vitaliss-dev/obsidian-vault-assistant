import json
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import httpx
from postgres_fixture import test_database

from idea_bot.config import EmbeddingSettings
from idea_bot.embedding_runtime import open_embedding_model
from idea_bot.repositories.obsidian import ObsidianRepository, VaultReadIssue
from idea_bot.repositories.postgres import PostgresDatabase
from idea_bot.services.note_search import EvidenceQuote, EvidenceReview, NoteSearch, SearchRequest
from idea_bot.repositories.vector_index import PostgresVectorIndex
from idea_bot.search_vault import obsidian_uri
from idea_bot.services import obsidian_scan
from idea_bot.services.semantic_search import (
    EMBEDDING_DIMENSIONS,
    EmbeddingIdentity,
    IndexingError,
    IndexStats,
    SemanticSearch,
)


class FixtureEmbeddings:
    """Возвращает предсказуемые векторы для интеграционных тестов PostgreSQL."""

    version = "тестовая версия"

    def fingerprint(self) -> EmbeddingIdentity:
        """Возвращает версию модели тестового индекса."""
        return EmbeddingIdentity("ollama", "qwen3-embedding:0.6b", version=self.version)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Различает тексты про плавание и несвязанные заметки."""
        return [
            ([1.0, 0.1] if "плав" in text.casefold() or "бассейн" in text.casefold() else [0.0, 1.0])
            + [0.0] * (EMBEDDING_DIMENSIONS - 2)
            for text in texts
        ]

    def embed_query(self, query: str) -> list[float]:
        """Преобразует запрос тем же способом, что и фрагменты."""
        vector, = self.embed([query])
        return vector


class SemanticSearchTest(TestCase):
    def test_lexical_candidates_recover_a_declined_name_outside_vector_results(self) -> None:
        """Находит «Света» по запросу «Светой», когда векторное ранжирование пропускает заметку."""
        note = self.root / "Дневник.md"
        note.write_text("Света позвонила после бассейна.", encoding="utf-8")
        for number in range(8):
            (self.root / f"Планы {number}.md").write_text("Разобрать список покупок", encoding="utf-8")
        self.service.build(self.sources)
        query = "Когда я последний раз общался со Светой?"
        original = self.service.search(query, limit=4)
        combined = self.service.search(query, limit=4, lexical=True)
        self.assertNotIn(note.name, {hit.chunk.path for hit in original})
        self.assertIn(note.name, {hit.chunk.path for hit in combined})

    def test_hnsw_returns_requested_limits_above_forty(self) -> None:
        """Проверяет лимиты 41–50 на реальном HNSW-индексе."""
        (self.root / "Плавание.md").write_text("План плавания", encoding="utf-8")
        self.service.build(self.sources)
        with self.database.connect() as connection:
            connection.execute(
                """INSERT INTO obsidian_chunks
                   SELECT c.path, c.headings, c.content, c.start_line, c.end_line,
                          n, n + 1,
                          (ARRAY[1::real, (0.2 + n / 4500.0)::real] || array_fill(0::real, ARRAY[1022]))::vector
                   FROM obsidian_chunks c
                   CROSS JOIN generate_series(1, 4499) AS n"""
            )
            connection.execute("ANALYZE obsidian_chunks")
        connect = self.database.connect

        @contextmanager
        def indexed_connection():
            """Выбирает индексный план для воспроизведения ограничения HNSW."""
            with connect() as connection:
                connection.execute("SET enable_seqscan = off")
                connection.execute("SET hnsw.ef_search = 40")
                connection.execute("SET hnsw.iterative_scan = off")
                yield connection

        with indexed_connection() as connection:
            plan = connection.execute(
                """EXPLAIN SELECT n.title, c.path, c.headings, c.content,
                          c.start_line, c.end_line, c.start_offset, c.end_offset,
                          c.embedding <=> (array_fill(1::real, ARRAY[1024]))::vector AS distance
                   FROM obsidian_chunks c JOIN obsidian_notes n USING (path)
                   ORDER BY distance LIMIT 50"""
            )
            self.assertIn("obsidian_chunks_cosine", "\n".join(row[0] for row in plan))
        with patch.object(self.database, "connect", new=indexed_connection):
            observed = [len(self.service.search("Плавать", limit=limit)) for limit in range(41, 51)]
        self.assertEqual(observed, list(range(41, 51)))

    def test_legacy_index_binds_matching_host_and_docker_root(self) -> None:
        """Привязывает прежний снимок и использует путь хоста в контейнере."""
        note = self.root / "Плавание.md"
        note.write_text("План плавания", encoding="utf-8")
        self.service.build(self.sources)
        with self.database.connect() as connection:
            connection.execute("ALTER TABLE obsidian_index_state DROP COLUMN vault")
        docker_root = Path(self.enterContext(TemporaryDirectory()))
        with self.assertRaisesRegex(IndexingError, "хранилищ"):
            self.service.refresh(ObsidianRepository(docker_root))
        (docker_root / note.name).write_bytes(note.read_bytes())
        mounted = ObsidianRepository(docker_root, host_path=self.root.resolve())
        self.assertEqual(self.service.refresh(mounted).updated, 0)
        self.assertEqual(self.service.refresh(self.sources).removed, 0)
        with self.database.connect() as connection:
            vault, = connection.execute("SELECT vault FROM obsidian_index_state").fetchone()
        self.assertEqual(vault, str(self.root.resolve()))

    def test_refresh_detects_move_during_walk(self) -> None:
        """Отбрасывает проход, если файл сменил путь прямо после чтения."""
        note = self.root / "Плавание.md"
        note.write_text("План плавания", encoding="utf-8")
        self.service.build(self.sources)
        archive = self.root / "Архив"
        archive.mkdir()
        original_walk = self.sources.iter_markdown

        def move_while_reading():
            """Переносит уже прочитанную заметку в ещё не пройденную папку."""
            for source in original_walk():
                yield source
                if source.path == note.name:
                    note.rename(archive / note.name)

        with patch.object(self.sources, "iter_markdown", side_effect=move_while_reading):
            with self.assertRaisesRegex(IndexingError, "изменил"):
                self.service.refresh(self.sources)
        self.assertEqual([hit.chunk.path for hit in self.service.search("Плавать")], [note.name])
        self.service.refresh(self.sources)
        self.assertEqual([hit.chunk.path for hit in self.service.search("Плавать")], ["Архив/Плавание.md"])

    def test_refresh_preserves_nul_note_and_updates_other_note(self) -> None:
        """Изолирует нулевой байт и сохраняет рабочий результат прохода."""
        damaged = self.root / "Ошибка.md"
        good = self.root / "Дневник.md"
        for path in (damaged, good):
            path.write_text("План плавания", encoding="utf-8")
        self.service.build(self.sources)
        old_hash = sha256(damaged.read_bytes()).hexdigest()
        damaged.write_bytes(b"bad\0text")
        good.write_text("Плавать вечером", encoding="utf-8")
        stats = self.service.refresh(self.sources)
        self.assertEqual(stats.updated, 1)
        self.assertIn(damaged.name, stats.issues[0])
        with self.database.connect() as connection:
            hashes = dict(connection.execute("SELECT path, content_sha256 FROM obsidian_notes"))
        self.assertEqual(hashes[damaged.name], old_hash)
        self.assertEqual(hashes[good.name], sha256(good.read_bytes()).hexdigest())

    def test_answers_verify_current_text_and_relocate_shifted_quote(self) -> None:
        """Проверяет текст и координаты до фоновой публикации нового снимка."""
        note = self.root / "Дневник.md"
        quote = "Реализовал очередь задач."
        note.write_text(quote + "\n")
        self.service.build(self.sources)
        review = EvidenceReview(matches=(EvidenceQuote(
            source=1, quote=quote, finding="implemented", stance="confirmed",
        ),))
        question = SearchRequest(query="Реализовал ли я очередь задач?", history=True)
        search = NoteSearch(self.service, self.sources, lambda _request: review)
        note.write_text("Запись за день.\n\n" + quote + "\n")
        shifted, = search.run(question).excerpts
        self.assertEqual((shifted.start_line, shifted.end_line), (3, 3))
        note.write_text("Планирую реализовать очередь задач.\n")
        removed = search.run(question)
        self.assertEqual(removed.kind, "empty")
        self.assertIn("после индексации", removed.detail)

    def test_refresh_isolates_a_decoded_nul_in_yaml_properties(self) -> None:
        """Нулевой символ из YAML не отменяет обновление соседней заметки."""
        damaged = self.root / "Ошибка YAML.md"
        good = self.root / "Дневник.md"
        for path in (damaged, good):
            path.write_text("Исходный текст.\n")
        self.service.build(self.sources)
        old_hash = sha256(damaged.read_bytes()).hexdigest()
        damaged.write_text('---\nключ: ["значение\\0с продолжением"]\n---\nИзменённый текст.\n')
        good.write_text("Новая рабочая запись.\n")

        stats = self.service.refresh(self.sources)
        self.assertEqual(stats.updated, 1)
        self.assertIn(damaged.name, stats.issues[0])
        self.assertIn("нулевой", stats.issues[0])
        with self.database.connect() as connection:
            hashes = dict(connection.execute("SELECT path, content_sha256 FROM obsidian_notes"))
        self.assertEqual(hashes[damaged.name], old_hash)
        self.assertEqual(hashes[good.name], sha256(good.read_bytes()).hexdigest())

    def test_answers_drop_unchanged_quote_after_section_topic_changes(self) -> None:
        """Классификация по старому заголовку теряет силу после смены темы."""
        note = self.root / "Дневник.md"
        quote = "Я реализовал этот сценарий."
        original = f"# Журнал\n\n## Очередь фоновых задач\n\n{quote}\n"
        note.write_text(original)
        self.service.build(self.sources)
        review = EvidenceReview(matches=(EvidenceQuote(
            source=1, quote=quote, finding="implemented", stance="confirmed",
        ),))
        search = NoteSearch(self.service, self.sources, lambda _request: review)
        question = SearchRequest(query="Реализовал ли я очередь фоновых задач?", history=True)
        note.write_text("\n" + original)
        shifted, = search.run(question).excerpts
        self.assertEqual((shifted.start_line, shifted.end_line), (6, 6))
        note.write_text(original.replace("Очередь фоновых задач", "Вход по SSO"))
        changed = search.run(question)
        self.assertEqual(changed.excerpts, ())
        self.assertIn("после индексации", changed.detail)

    def test_refresh_and_search_refuse_another_root(self) -> None:
        """Проверяет сверку и поиск по индексу при смене корня хранилища."""
        (self.root / "Плавание.md").write_text("План плавания", encoding="utf-8")
        self.service.build(self.sources)
        old_hits = self.service.search("Плавать")
        other = ObsidianRepository(Path(self.enterContext(TemporaryDirectory())))
        with self.assertRaisesRegex(IndexingError, "хранилищ"):
            self.service.refresh(other)
        with self.assertRaisesRegex(IndexingError, "хранилищ"):
            self.service.search("Плавать", vault=other.vault_identity)
        self.assertEqual(self.service.search("Плавать", vault=self.sources.vault_identity), old_hits)

    def setUp(self) -> None:
        """Подготавливает рабочий PostgreSQL и временное хранилище заметок."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.database = PostgresDatabase(self.enterContext(test_database(include_public=True)))
        self.model = FixtureEmbeddings()
        self.service = SemanticSearch(PostgresVectorIndex(self.database), self.model)
        self.sources = ObsidianRepository(self.root)

    def test_search_and_refresh_accept_legacy_ollama_identity(self) -> None:
        """Использует прежнюю строку с именем и дайджестом без пересборки."""
        note = self.root / "Плавание.md"
        note.write_text("План плавания", encoding="utf-8")
        self.service.build(self.sources)
        with self.database.connect() as connection:
            connection.execute(
                "UPDATE obsidian_index_state SET model = %s", (f"qwen3-embedding:0.6b@{self.model.version}",),
            )
        self.assertEqual(self.service.search("Плавать")[0].chunk.path, note.name)
        note.write_text("Плавать вечером", encoding="utf-8")
        stats = self.service.refresh(self.sources)
        self.assertEqual((stats.updated, stats.issues), (1, ()))
        self.assertEqual(self.service.search("Плавать")[0].chunk.text, "Плавать вечером")

    def test_external_provider_requires_rebuild_before_sending_text(self) -> None:
        """Сверяет настройки до HTTP и использует внешний API после пересборки."""
        note = self.root / "Плавание.md"
        note.write_text("План плавания", encoding="utf-8")
        self.service.build(self.sources)
        note.write_text("Плавать вечером", encoding="utf-8")
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            """Проверяет запросы и возвращает векторы в обратном порядке."""
            self.assertEqual(str(request.url), "https://example.test/custom/v1/embeddings")
            self.assertEqual(request.headers["Authorization"], "Bearer synthetic-key")
            data = json.loads(request.content)
            self.assertEqual(data["dimensions"], EMBEDDING_DIMENSIONS)
            self.assertEqual(data["encoding_format"], "float")
            self.assertEqual(data["model"], "text-embedding-3-large")
            requests.append(data["input"])
            vectors = self.model.embed(data["input"])
            return httpx.Response(200, json={
                "model": data["model"],
                "data": [{"index": n, "embedding": vectors[n]} for n in reversed(range(len(vectors)))],
            })

        settings = EmbeddingSettings(
            provider="openai", model="text-embedding-3-large",
            api_base_url="https://example.test/custom/v1", api_key="synthetic-key",
        )
        client = partial(httpx.Client, transport=httpx.MockTransport(respond))
        with (
            patch("idea_bot.services.openai_embedding.httpx.Client", new=client),
            open_embedding_model(settings, "http://127.0.0.1:11434") as model,
        ):
            service = SemanticSearch(PostgresVectorIndex(self.database), model)
            with self.assertRaisesRegex(IndexingError, "build"):
                service.search("Плавать")
            with self.assertRaisesRegex(IndexingError, "build"):
                service.refresh(self.sources)
            self.assertEqual(requests, [])

            (self.root / "Сад.md").write_text("Посадить яблоню", encoding="utf-8")
            self.assertEqual(service.build(self.sources), IndexStats(2, 2))
            self.assertEqual(service.search("Плавать")[0].chunk.path, note.name)
            self.assertEqual(requests[-1], ["Плавать"])
            note.write_text("Плавать по средам", encoding="utf-8")
            self.assertEqual(service.refresh(self.sources).updated, 1)

            with self.database.connect() as connection:
                identity, = connection.execute("SELECT model::jsonb FROM obsidian_index_state").fetchone()
                self.assertEqual(identity, {
                    "provider": "openai", "model": settings.model, "version": None,
                    "dimensions": EMBEDDING_DIMENSIONS, "endpoint": settings.api_base_url,
                })
                connection.execute(
                    """UPDATE obsidian_index_state
                       SET model = jsonb_set(model::jsonb, '{dimensions}', '768')::text"""
                )
            previous_requests = list(requests)
            with self.assertRaisesRegex(IndexingError, "build"):
                service.search("Плавать")
            self.assertEqual(requests, previous_requests)

    def test_build_and_search_return_ranked_sources_and_note_metadata(self) -> None:
        """Проверяет ранжирование, координаты, учёт модели и запись свойств."""
        archive = self.root / "Архив"
        archive.mkdir()
        text = "---\ntags: [планы]\n---\n# Бассейн\n\nХодить плавать по субботам. [[Расписание клуба]]\n"
        (archive / "Бассейн.md").write_text(text, encoding="utf-8")
        (self.root / "Сад.md").write_text("Посадить яблоню.", encoding="utf-8")

        self.assertEqual(self.service.build(self.sources), IndexStats(2, 2))
        for query in ("Тренировки по плаванию", "Когда сходить в бассейн?"):
            hits = self.service.search(query, limit=2)
            self.assertEqual([hit.chunk.path for hit in hits], ["Архив/Бассейн.md", "Сад.md"])
            self.assertAlmostEqual(hits[0].distance, 0.0)
            self.assertGreater(hits[1].distance, hits[0].distance)
            chunk = hits[0].chunk
            self.assertEqual(chunk.text, text[chunk.start_offset : chunk.end_offset])
            self.assertEqual((chunk.start_line, chunk.end_line), (4, 6))
        with self.database.connect() as connection:
            tags, links = connection.execute(
                "SELECT tags, links FROM obsidian_notes WHERE path = %s", ("Архив/Бассейн.md",)
            ).fetchone()
            self.assertEqual(tags, ["планы"])
            self.assertEqual(links[0]["target"], "Расписание клуба")
            self.assertIsNotNone(connection.execute(
                "SELECT to_regclass('obsidian_chunks_cosine')"
            ).fetchone()[0])

        self.model.version = "другая версия"
        with self.assertRaisesRegex(IndexingError, "другой версией"):
            self.service.search("Бассейн?")

    def test_read_failure_after_a_batch_preserves_published_index(self) -> None:
        """Не публикует часть нового индекса, если очередная заметка недоступна."""
        first = self.root / "00.md"
        first.write_text("План плавания", encoding="utf-8")
        self.service.build(self.sources)
        old_hits = self.service.search("Плавать")
        first.write_text("Новый черновик", encoding="utf-8")
        for n in range(24):
            (self.root / f"Новая {n}.md").write_text("Ещё заметка", encoding="utf-8")
        unreadable = self.root / "Я.md"
        unreadable.write_bytes(b"\xff")

        with self.assertRaisesRegex(IndexingError, "Не удалось прочитать"):
            self.service.build(self.sources)
        self.assertEqual(self.service.search("Плавать"), old_hits)

        unreadable.unlink()
        self.assertEqual(self.service.build(self.sources), IndexStats(25, 25))
        self.assertNotEqual(self.service.search("Плавать"), old_hits)

    def test_build_upgrades_legacy_snapshot_and_hashes_notes_without_chunks(self) -> None:
        """Пересобирает снимок BOT-12 и сохраняет хеши всех исходных байтов."""
        note = self.root / "Бассейн.md"
        note.write_bytes("# План\r\nПлавать утром.\r\n".encode("utf-8-sig"))
        self.assertEqual(self.service.build(self.sources), IndexStats(1, 1))
        with self.database.connect() as connection:
            connection.execute("ALTER TABLE obsidian_notes DROP COLUMN content_sha256")
        old_hits = self.service.search("Бассейн")

        unreadable = self.root / "Битая.md"
        unreadable.write_bytes(b"\xff")
        with self.assertRaisesRegex(IndexingError, "Не удалось прочитать"):
            self.service.build(self.sources)
        self.assertEqual(self.service.search("Бассейн"), old_hits)
        unreadable.unlink()

        new_text = "# План\r\nПлавать ночью.\r\n"
        files = {
            note.name: new_text.encode("utf-8-sig"),
            "Пустая.md": b"",
            "Свойства.md": b"---\ntags: [plans]\n---\n",
        }
        for name, content in files.items():
            (self.root / name).write_bytes(content)
        self.assertEqual(self.service.build(self.sources), IndexStats(3, 1))
        with self.database.connect() as connection:
            hashes = dict(connection.execute("SELECT path, content_sha256 FROM obsidian_notes"))
            protected, = connection.execute(
                """SELECT attnotnull FROM pg_attribute
                   WHERE attrelid = 'obsidian_notes'::regclass AND attname = 'content_sha256'"""
            ).fetchone()
        self.assertEqual(hashes, {name: sha256(content).hexdigest() for name, content in files.items()})
        self.assertTrue(protected)
        hit, = self.service.search("Бассейн")
        self.assertEqual(hit.chunk.text, new_text)
        self.assertEqual((hit.chunk.start_line, hit.chunk.end_line), (1, 2))

    def test_refresh_reconciles_changes_moved_notes_and_deletions_after_restart(self) -> None:
        """Пересобирает дописанный дневник и ищет перенесённый файл по новому пути."""
        diary = self.root / "Дневник.md"
        moved = self.root / "Плавание.md"
        removed = self.root / "Удалить.md"
        keep = self.root / "Без изменений.md"
        diary.write_text("# Декабрь\n\nНачать вести дневник.\n", encoding="utf-8")
        for file in (moved, removed, keep):
            file.write_text("План плавания", encoding="utf-8")
        self.assertEqual(self.service.build(self.sources), IndexStats(4, 4))

        with diary.open("a", encoding="utf-8") as file:
            file.write("\n## Спорт\n\nПлавать вечером.\n")
        archive = self.root / "Архив"
        archive.mkdir()
        moved.rename(archive / moved.name)
        removed.unlink()
        (self.root / "Новая.md").write_text("Новое расписание", encoding="utf-8")
        (self.root / "Пустая.md").touch()

        service = SemanticSearch(PostgresVectorIndex(self.database), self.model)
        with patch.object(obsidian_scan, "_scan_note", wraps=obsidian_scan._scan_note) as parse:
            stats = service.refresh(ObsidianRepository(self.root))
        self.assertEqual((stats.scanned, stats.updated, stats.removed, stats.issues), (5, 4, 2, ()))
        self.assertEqual(parse.call_count, 4)
        self.assertGreater(stats.embedding_seconds, 0)
        with self.database.connect() as connection:
            hashes = dict(connection.execute("SELECT path, content_sha256 FROM obsidian_notes"))
        self.assertEqual(hashes, {
            path.relative_to(self.root).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in self.root.rglob("*.md")
        })

        hits = service.search("Плавать вечером", limit=20)
        segment, = [hit.chunk for hit in hits if "Плавать вечером" in hit.chunk.text]
        self.assertEqual((segment.path, segment.start_line, segment.end_line), (diary.name, 5, 7))
        self.assertIn("Архив/Плавание.md", {hit.chunk.path for hit in hits})
        self.assertNotIn(moved.name, {hit.chunk.path for hit in hits})

        with (
            patch.object(self.model, "fingerprint", side_effect=AssertionError),
            patch.object(self.model, "embed", side_effect=AssertionError),
            patch.object(obsidian_scan, "_scan_note", side_effect=AssertionError),
        ):
            stats = service.refresh(self.sources)
        self.assertEqual((stats.updated, stats.removed, stats.embedding_seconds), (0, 0, 0.0))
        with PostgresVectorIndex(self.database).open_refresh():
            with self.assertRaisesRegex(IndexingError, "обновляется другим процессом"):
                service.refresh(self.sources)
        diary.write_bytes(b"")
        with patch.object(self.model, "embed", side_effect=AssertionError):
            stats = service.refresh(self.sources)
        self.assertEqual((stats.updated, stats.embedding_seconds), (1, 0.0))
        with self.database.connect() as connection:
            row = connection.execute(
                """SELECT content_sha256 FROM obsidian_notes n WHERE path = %s
                   AND NOT EXISTS (SELECT 1 FROM obsidian_chunks c WHERE c.path = n.path)""",
                (diary.name,),
            ).fetchone()
        self.assertEqual(row, (sha256(b"").hexdigest(),))

    def test_refresh_removes_deleted_path_while_new_file_has_invalid_encoding(self) -> None:
        """Удаляет пропавшую заметку сразу, даже если новый файл остаётся нечитаемым."""
        deleted = self.root / "Удалённая.md"
        deleted.write_text("План плавания", encoding="utf-8")
        self.service.build(self.sources)
        self.assertEqual([hit.chunk.path for hit in self.service.search("Плавать")], [deleted.name])
        deleted.unlink()
        broken = self.root / "Некорректная.md"
        broken.write_bytes(b"\xff")

        for expected_removals in (1, 0):
            with self.subTest(expected_removals=expected_removals):
                stats = self.service.refresh(self.sources)
                self.assertEqual((stats.updated, stats.removed), (0, expected_removals))
                self.assertEqual(len(stats.issues), 1)
                self.assertIn(broken.name, stats.issues[0])
                self.assertEqual(self.service.search("Плавать"), [])

    def test_refresh_retries_failed_reads_and_embeddings(self) -> None:
        """При сбое эмбеддингов откладывает только перенос с совпавшим хешем."""
        unreadable = self.root / "Чтение.md"
        moved = self.root / "Перенос.md"
        deleted = self.root / "Удалить.md"
        directory = self.root / "Папка"
        directory.mkdir()
        hidden = directory / "Внутри.md"
        for note in (unreadable, hidden):
            note.write_text("План плавания", encoding="utf-8")
        moved.write_text("Плавать дольше", encoding="utf-8")
        deleted.write_text("Планы на выходные", encoding="utf-8")
        self.service.build(self.sources)
        previous = {
            note.relative_to(self.root).as_posix(): sha256(note.read_bytes()).hexdigest()
            for note in (unreadable, moved, hidden)
        }
        unreadable.write_bytes(b"\xff")
        deleted.unlink()
        new_path = self.root / "Перемещено.md"
        moved.rename(new_path)
        (self.root / "Новая.md").write_text("Другой план", encoding="utf-8")

        original_embed = self.model.embed

        def sometimes_fail(texts: list[str]) -> list[list[float]]:
            """Имитирует сбой модели для новой версии перенесённой заметки."""
            if any("Плавать дольше" in text for text in texts):
                raise IndexingError("Имитация сбоя модели.")
            return original_embed(texts)

        sources = list(self.sources.iter_markdown())
        with (
            patch.object(self.model, "embed", side_effect=sometimes_fail),
            patch.object(self.sources, "iter_markdown", return_value=iter(
                [source for source in sources if source.path != "Папка/Внутри.md"]
                + [VaultReadIssue("Папка", "directory")]
            )),
        ):
            stats = self.service.refresh(self.sources)
        self.assertEqual((stats.updated, stats.removed, len(stats.issues)), (1, 1, 3))
        with self.database.connect() as connection:
            hashes = dict(connection.execute("SELECT path, content_sha256 FROM obsidian_notes"))
        for path, digest in previous.items():
            self.assertEqual(hashes[path], digest)
        self.assertNotIn(deleted.name, hashes)
        self.assertNotIn(new_path.name, hashes)

        unreadable.write_text("Плавать по средам", encoding="utf-8")
        stats = self.service.refresh(self.sources)
        self.assertEqual((stats.updated, stats.removed, stats.issues), (2, 1, ()))
        hits = {hit.chunk.path for hit in self.service.search("Плавать")}
        self.assertIn(new_path.name, hits)
        self.assertNotIn(moved.name, hits)

        new_path.unlink()
        sources = list(self.sources.iter_markdown())
        with patch.object(self.sources, "iter_markdown", return_value=iter(
            [source for source in sources if source.path != "Папка/Внутри.md"]
            + [VaultReadIssue("Папка", "directory")]
        )):
            stats = self.service.refresh(self.sources)
        self.assertEqual((stats.updated, stats.removed, len(stats.issues)), (0, 1, 1))
        with self.database.connect() as connection:
            paths = set(row[0] for row in connection.execute("SELECT path FROM obsidian_notes"))
        self.assertIn("Папка/Внутри.md", paths)
        self.assertNotIn(new_path.name, paths)


class ObsidianUriTest(TestCase):
    def test_uri_encodes_cyrillic_spaces_and_reserved_characters(self) -> None:
        """Проверяет ссылку на заметку в папке с пробелами и кириллицей."""
        path = "/Users/example/Мои заметки/Планы/Идея + тест.md"
        url = urlsplit(obsidian_uri(Path("/Users/example/Мои заметки"), "Планы/Идея + тест.md"))
        self.assertEqual((url.scheme, url.netloc), ("obsidian", "open"))
        self.assertEqual(parse_qs(url.query), {"path": [path]})
        relative = urlsplit(obsidian_uri(Path("~/Мои заметки"), "Планы/Идея + тест.md"))
        self.assertEqual(parse_qs(relative.query), {
            "vault": ["Мои заметки"],
            "file": ["Планы/Идея + тест.md"],
        })
