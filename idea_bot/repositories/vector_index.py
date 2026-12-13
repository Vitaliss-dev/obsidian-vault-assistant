from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from itertools import zip_longest
from json import dumps, loads
from pathlib import PurePosixPath
from posixpath import normpath
from urllib.parse import unquote, urlsplit

from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from idea_bot.repositories.postgres import PostgresDatabase
from idea_bot.services.obsidian_scan import NoteChunk
from idea_bot.services.semantic_search import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL_MISMATCH,
    EmbeddingIdentity,
    IndexBatch,
    IndexRefresh,
    IndexSnapshot,
    IndexingError,
    IndexStats,
    SearchHit,
)


_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS obsidian_notes (
    path text PRIMARY KEY,
    title text NOT NULL,
    properties jsonb NOT NULL,
    tags text[] NOT NULL,
    aliases text[] NOT NULL,
    links jsonb NOT NULL,
    content_sha256 text NOT NULL
);
CREATE TABLE IF NOT EXISTS obsidian_chunks (
    path text NOT NULL REFERENCES obsidian_notes(path),
    headings text[] NOT NULL,
    content text NOT NULL,
    start_line integer NOT NULL,
    end_line integer NOT NULL,
    start_offset integer NOT NULL,
    end_offset integer NOT NULL,
    embedding vector({EMBEDDING_DIMENSIONS}) NOT NULL,
    PRIMARY KEY (path, start_offset)
);
CREATE TABLE IF NOT EXISTS obsidian_index_state (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    model text NOT NULL,
    vault text
);
CREATE INDEX IF NOT EXISTS obsidian_chunks_cosine
    ON obsidian_chunks USING hnsw (embedding vector_cosine_ops);
"""


_CREATE_STAGING = """
CREATE TEMP TABLE staged_obsidian_notes (LIKE obsidian_notes);
ALTER TABLE staged_obsidian_notes ADD COLUMN IF NOT EXISTS content_sha256 text;
CREATE TEMP TABLE staged_obsidian_chunks (LIKE obsidian_chunks);
"""

_UPSERT_STAGED_NOTES = """
INSERT INTO obsidian_notes (path, title, properties, tags, aliases, links, content_sha256)
SELECT path, title, properties, tags, aliases, links, content_sha256 FROM staged_obsidian_notes
ON CONFLICT (path) DO UPDATE SET
    title = excluded.title,
    properties = excluded.properties,
    tags = excluded.tags,
    aliases = excluded.aliases,
    links = excluded.links,
    content_sha256 = excluded.content_sha256
"""

_RELATED_SEARCH = """
WITH nearest_per_note AS (
    SELECT DISTINCT ON (c.path)
           n.title, c.path, c.headings, c.content, c.start_line, c.end_line,
           c.start_offset, c.end_offset, c.embedding <=> %s AS distance
    FROM obsidian_chunks c JOIN obsidian_notes n USING (path)
    WHERE c.path = ANY(%s)
    ORDER BY c.path, distance, c.start_offset
)
SELECT * FROM nearest_per_note ORDER BY distance, path LIMIT %s
"""

_KEYWORD_SEARCH = """
WITH term_query AS (
    SELECT to_tsquery('simple', string_agg(quote_literal(term), ' | ')) AS query
    FROM unnest(tsvector_to_array(to_tsvector('russian', %s))) AS terms(term)
)
SELECT n.title, c.path, c.headings, c.content, c.start_line, c.end_line,
       c.start_offset, c.end_offset, c.embedding <=> %s AS distance
FROM obsidian_chunks c JOIN obsidian_notes n USING (path)
CROSS JOIN term_query q
CROSS JOIN LATERAL (VALUES (
    setweight(to_tsvector('russian', n.title || ' ' || c.path || ' ' || array_to_string(c.headings, ' ')), 'A')
    || setweight(to_tsvector('russian', c.content), 'B')
)) AS document(tokens)
WHERE document.tokens @@ q.query AND c.path IS DISTINCT FROM %s::text
ORDER BY ts_rank_cd(document.tokens, q.query) DESC, distance, c.path, c.start_offset
LIMIT %s
"""

_LINK_SOURCES = 3
_LINK_CANDIDATES = 24


def _lock_index(connection: Connection) -> None:
    """Исключает одновременную сверку и полную пересборку индекса."""
    acquired, = connection.execute("SELECT pg_try_advisory_lock(928701, 2)").fetchone()
    if not acquired:
        raise IndexingError("Индекс уже обновляется другим процессом.")


def _hash_column(connection: Connection) -> tuple[bool] | None:
    """Возвращает ограничение хеша, если столбец существует в текущем снимке."""
    return connection.execute(
        """SELECT attnotnull FROM pg_attribute
           WHERE attrelid = 'obsidian_notes'::regclass
             AND attname = 'content_sha256' AND NOT attisdropped"""
    ).fetchone()


def _read_index_identity(connection: Connection) -> tuple[EmbeddingIdentity, str | None]:
    """Возвращает версию модели и путь хранилища опубликованного индекса."""
    table, = connection.execute("SELECT to_regclass('obsidian_index_state')").fetchone()
    if table is not None:
        state = connection.execute(
            "SELECT model, to_jsonb(s)->>'vault' FROM obsidian_index_state AS s"
        ).fetchone()
        if state is not None:
            stored, vault = state
            if stored.startswith("{"):
                try:
                    return EmbeddingIdentity(**loads(stored)), vault
                except (TypeError, ValueError):
                    raise IndexingError(EMBEDDING_MODEL_MISMATCH) from None
            # В снимках до BOT-14A хранилась строка «имя@дайджест» локальной модели.
            model, separator, version = stored.rpartition("@")
            if separator and model and version:
                return EmbeddingIdentity("ollama", model, version=version), vault
            raise IndexingError(EMBEDDING_MODEL_MISMATCH)
    raise IndexingError("Индекс Obsidian ещё не построен.")


def _check_compatibility(connection: Connection, model: EmbeddingIdentity, vault: str | None) -> None:
    """Сверяет хранилище и конфигурацию модели с опубликованным снимком."""
    indexed_model, indexed_vault = _read_index_identity(connection)
    if vault is not None and indexed_vault is not None and indexed_vault != vault:
        raise IndexingError("Индекс привязан к другому хранилищу Obsidian. Проверь путь хранилища.")
    if indexed_model != model:
        raise IndexingError(EMBEDDING_MODEL_MISMATCH)


def _resolve_link(
    source: str, link: dict, paths: set[str], by_name: dict[str, list[str]]
) -> str | None:
    """Разрешает локальную ссылку и пропускает внешние и неоднозначные цели."""
    if link.get("embedded"):
        return None
    target = link["target"]
    wiki = link["syntax"] == "wikilink"
    if wiki:
        target = target.split("#", 1)[0].strip()
        if "://" in target or target.startswith("//"):
            return None
    else:
        try:
            address = urlsplit(target)
        except ValueError:
            return None
        if address.scheme or address.netloc:
            return None
        target = unquote(address.path)
    if not target:
        return None
    if not target.casefold().endswith(".md"):
        target += ".md"

    relative = normpath(str(PurePosixPath(source).parent / target))
    rooted = normpath(target.lstrip("/"))
    if target.startswith("/"):
        return rooted if rooted in paths else None
    if relative in paths:
        return relative
    if wiki:
        if rooted in paths:
            return rooted
        matches = by_name.get(target, [])
        if len(matches) == 1:
            return matches[0]
    return None


def _related_rows(
    cursor, rows: list[dict], embedding: list[float], limit: int, exclude_path: str | None
) -> list[dict]:
    """Выбирает ближайшие фрагменты из заметок, на которые ведут прямые связи."""
    direct = list(dict.fromkeys(row["path"] for row in rows))
    anchors = direct[:_LINK_SOURCES]
    cursor.execute("SELECT path, links FROM obsidian_notes WHERE path = ANY(%s)", (anchors,))
    outgoing = {row["path"]: row["links"] for row in cursor.fetchall()}
    if not any(outgoing.values()):
        return []
    paths = {row["path"] for row in cursor.execute("SELECT path FROM obsidian_notes")}
    by_name = defaultdict(list)
    for path in paths:
        by_name[PurePosixPath(path).name].append(path)
    linked_from: dict[str, str] = {}
    seen = set(direct)
    for source in anchors:
        for link in outgoing.get(source, ()):
            path = _resolve_link(source, link, paths, by_name)
            if path is not None and path != exclude_path and path not in seen:
                linked_from[path] = source
                seen.add(path)
            if len(linked_from) >= _LINK_CANDIDATES:
                break
        if len(linked_from) >= _LINK_CANDIDATES:
            break
    if not linked_from:
        return []
    cursor.execute(_RELATED_SEARCH, (Vector(embedding), list(linked_from), limit))
    return [dict(row, related_from=linked_from[row["path"]]) for row in cursor.fetchall()]


def _merge_candidates(semantic: list[dict], lexical: list[dict], limit: int) -> list[dict]:
    """Чередует два ранжированных списка, пропуская одинаковые фрагменты."""
    candidates = []
    seen = set()
    for pair in zip_longest(semantic, lexical):
        for row in pair:
            if row is None:
                continue
            key = row["path"], row["start_offset"]
            if key not in seen:
                seen.add(key)
                candidates.append(row)
                if len(candidates) == limit:
                    return candidates
    return candidates


def _stage_batch(connection: Connection, batch: IndexBatch) -> None:
    """Записывает одну группу заметок и фрагментов во временные таблицы."""
    with connection.cursor() as cursor:
        with cursor.copy(
            """COPY staged_obsidian_notes (path, title, properties, tags, aliases, links, content_sha256)
               FROM STDIN"""
        ) as copy:
            for note in batch.notes:
                copy.write_row((
                    note.path, note.title, Jsonb(note.properties), list(note.tags), list(note.aliases),
                    Jsonb([asdict(link) for link in note.links]), note.content_sha256,
                ))
        with cursor.copy("COPY staged_obsidian_chunks FROM STDIN") as copy:
            for indexed in batch.chunks:
                chunk = indexed.chunk
                copy.write_row((
                    chunk.path, list(chunk.headings), chunk.text, chunk.start_line, chunk.end_line,
                    chunk.start_offset, chunk.end_offset, Vector(indexed.embedding),
                ))


class _PostgresRefresh:
    """Подготавливает и публикует изменения индекса в одном подключении."""

    def __init__(self, connection: Connection, snapshot: IndexSnapshot) -> None:
        """Принимает подключение с блокировкой и исходный снимок."""
        self._connection = connection
        self.snapshot = snapshot
        self._has_updates = False

    def stage(self, batch: IndexBatch) -> None:
        """Сохраняет подготовленные заметки до публикации."""
        if not self._has_updates:
            register_vector(self._connection)
            self._connection.execute(_CREATE_STAGING)
            self._has_updates = True
        _stage_batch(self._connection, batch)

    def publish(self, removed: set[str], *, vault: str) -> None:
        """Заменяет фрагменты и хеши, удаляя пропавшие пути одной транзакцией."""
        with self._connection.transaction():
            if removed:
                paths = sorted(removed)
                self._connection.execute("DELETE FROM obsidian_chunks WHERE path = ANY(%s)", (paths,))
                self._connection.execute("DELETE FROM obsidian_notes WHERE path = ANY(%s)", (paths,))
            if self._has_updates:
                self._connection.execute(
                    """DELETE FROM obsidian_chunks c USING staged_obsidian_notes n WHERE c.path = n.path"""
                )
                self._connection.execute(_UPSERT_STAGED_NOTES)
                self._connection.execute("INSERT INTO obsidian_chunks SELECT * FROM staged_obsidian_chunks")
            if self.snapshot.vault is None:
                self._connection.execute("ALTER TABLE obsidian_index_state ADD COLUMN IF NOT EXISTS vault text")
                self._connection.execute("UPDATE obsidian_index_state SET vault = %s", (vault,))


class PostgresVectorIndex:
    """Хранит снимок Obsidian и выполняет поиск по косинусному расстоянию."""

    def __init__(self, database: PostgresDatabase) -> None:
        """Принимает подключение к PostgreSQL проекта."""
        self._database = database

    def replace(self, model: EmbeddingIdentity, batches: Iterable[IndexBatch], *, vault: str) -> IndexStats:
        """Готовит временный снимок и целиком публикует его одной транзакцией."""
        with self._database.connect() as connection:
            _lock_index(connection)
            with connection.transaction():
                connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
                connection.execute(_SCHEMA)
            register_vector(connection)
            connection.execute(_CREATE_STAGING)
            note_count = chunk_count = 0
            for batch in batches:
                _stage_batch(connection, batch)
                note_count += len(batch.notes)
                chunk_count += len(batch.chunks)

            with connection.transaction():
                connection.execute(
                    """ALTER TABLE obsidian_notes ADD COLUMN IF NOT EXISTS content_sha256 text;
                       DELETE FROM obsidian_chunks;
                       DELETE FROM obsidian_notes;
                       INSERT INTO obsidian_notes (path, title, properties, tags, aliases, links, content_sha256)
                       SELECT path, title, properties, tags, aliases, links, content_sha256
                       FROM staged_obsidian_notes;
                       ALTER TABLE obsidian_notes ALTER COLUMN content_sha256 SET NOT NULL;
                       INSERT INTO obsidian_chunks SELECT * FROM staged_obsidian_chunks"""
                )
                connection.execute(
                    "ALTER TABLE obsidian_index_state ADD COLUMN IF NOT EXISTS vault text"
                )
                connection.execute(
                    """INSERT INTO obsidian_index_state (model, vault) VALUES (%s, %s)
                       ON CONFLICT (singleton) DO UPDATE SET model = excluded.model, vault = excluded.vault""",
                    (dumps(asdict(model)), vault),
                )
            return IndexStats(note_count, chunk_count)

    @contextmanager
    def open_refresh(self) -> Iterator[IndexRefresh]:
        """Читает хеши и удерживает блокировку индекса до завершения прохода."""
        with self._database.connect() as connection:
            _lock_index(connection)
            model, vault = _read_index_identity(connection)
            column = _hash_column(connection)
            if column is None or not column[0]:
                raise IndexingError("В индексе ещё нет обязательных SHA-256. Перестрой индекс командой build.")
            hashes = dict(connection.execute("SELECT path, content_sha256 FROM obsidian_notes"))
            yield _PostgresRefresh(connection, IndexSnapshot(model, hashes, vault))

    def check_compatibility(self, model: EmbeddingIdentity, *, vault: str | None) -> None:
        """Проверяет снимок до обращения к провайдеру за эмбеддингом."""
        with self._database.connect() as connection:
            _check_compatibility(connection, model, vault)

    def nearest(
        self, model: EmbeddingIdentity, embedding: list[float], limit: int, *,
        vault: str | None = None, related_limit: int = 0, keywords: str | None = None,
        exclude_path: str | None = None,
    ) -> list[SearchHit]:
        """Возвращает ближайшие фрагменты из одного опубликованного снимка."""
        with self._database.connect() as connection, connection.transaction():
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            _check_compatibility(connection, model, vault)
            register_vector(connection)
            connection.execute(
                """SELECT set_config(
                       'hnsw.ef_search',
                       greatest(coalesce(nullif(current_setting('hnsw.ef_search', true), '')::int, 40), %s)::text,
                       true
                   )""",
                (limit,),
            )
            connection.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            with connection.cursor(row_factory=dict_row) as cursor:
                rows = cursor.execute(
                    """SELECT n.title, c.path, c.headings, c.content,
                              c.start_line, c.end_line, c.start_offset, c.end_offset,
                              c.embedding <=> %s AS distance
                       FROM obsidian_chunks c JOIN obsidian_notes n USING (path)
                       WHERE c.path IS DISTINCT FROM %s::text
                       ORDER BY distance LIMIT %s""",
                    (Vector(embedding), exclude_path, limit),
                ).fetchall()
                if keywords:
                    lexical_rows = cursor.execute(
                        _KEYWORD_SEARCH, (keywords, Vector(embedding), exclude_path, limit),
                    ).fetchall()
                    rows = _merge_candidates(rows, lexical_rows, limit)
                if rows and related_limit:
                    rows.extend(_related_rows(cursor, rows, embedding, related_limit, exclude_path))

            hashes = {}
            if rows and _hash_column(connection) is not None:
                paths = list({row["path"] for row in rows})
                hashes = dict(connection.execute(
                    "SELECT path, content_sha256 FROM obsidian_notes WHERE path = ANY(%s)", (paths,),
                ))
        return [
            SearchHit(
                row["title"],
                NoteChunk(
                    row["path"], tuple(row["headings"]), row["content"],
                    row["start_line"], row["end_line"], row["start_offset"], row["end_offset"],
                ),
                row["distance"],
                row.get("related_from"),
                hashes.get(row["path"]) or "",
            )
            for row in rows
        ]
