import asyncio
import json
from contextlib import AsyncExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import call, patch
from urllib.parse import parse_qs, urlsplit

from httpx import ConnectTimeout, ReadTimeout
from langgraph.checkpoint.postgres import PostgresSaver
from postgres_fixture import test_database
from psycopg import OperationalError
from telegram import CallbackQuery, ForceReply, Message, Update
from telegram.constants import ParseMode
from telegram.error import TimedOut
from telegram.request import HTTPXRequest

from idea_bot.__main__ import build_application, main
from idea_bot.config import Settings
from idea_bot.handlers.polling import poll_bot
from idea_bot.repositories.message_journal import MessageJournal
from idea_bot.repositories.obsidian import ObsidianRepository
from idea_bot.repositories.postgres import PostgresDatabase
from idea_bot.repositories.vector_index import PostgresVectorIndex
from idea_bot.services.idea_workflow import IdeaWorkflow
from idea_bot.services.idea_workflow import IntentDecision, IntentModelError, IntentRequest, RevisionResult
from idea_bot.services.index_refresh import IndexRefreshWorker
from idea_bot.services.note_search import (
    EvidenceQuote, EvidenceReview, NoteSearch, NoteSearchResult, SearchExcerpt, SearchFinding,
)
from idea_bot.services.ollama_intent import OllamaIdeaModel
from idea_bot.services.ollama_embedding import OllamaEmbeddingModel
from idea_bot.services.save_idea import TitleModelError, TitleRequest, TitleResult
from idea_bot.services.semantic_search import EMBEDDING_DIMENSIONS, EmbeddingIdentity, IndexingError, SemanticSearch
from idea_bot.services.transcribe_voice import TranscriptionError, WhisperTranscriber


def _message(number: int, chat_type: str, user_id: int, text: str) -> dict:
    """Формирует сообщение с полями, которые использует диспетчер."""
    return {
        "message_id": number,
        "date": 1700000000,
        "chat": {"type": chat_type, "id": user_id if chat_type == "private" else -100},
        "from": {"id": user_id, "is_bot": False, "first_name": "Пользователь"},
        "text": text,
    }


def _voice_message(number: int, chat_type: str, user_id: int) -> dict:
    """Формирует сообщение с голосовым для проверки маршрута записи."""
    message = _message(number, chat_type, user_id, "")
    del message["text"]
    message["voice"] = {"file_id": "voice-id", "file_unique_id": "unique-voice-id", "duration": 5}
    return message


def _bot_message(number: int) -> dict:
    """Формирует сообщение бота для кнопки или ответа владельца."""
    message = _message(number, "private", 42, "Сообщение бота")
    message["from"] = {"id": 123, "is_bot": True, "first_name": "Бот"}
    return message


class TelegramSaveIdeaTest(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        """Запускает тестовый диспетчер с временной папкой и имитацией Telegram API."""
        root = Path(self.enterContext(TemporaryDirectory()))
        self.folder = root / "Заметки"
        self.folder.mkdir()
        # pgvector может быть установлен в public, таблицы приложения создаются в схеме теста.
        database_url = self.enterContext(test_database(include_public=True))
        self.settings = Settings("123:test-token", 42, root, self.folder, database_url)
        self._running = AsyncExitStack()
        self.addAsyncCleanup(self._running.aclose)
        self.last_notice = 1000
        self.classify = self.enterContext(
            patch.object(OllamaIdeaModel, "classify", return_value=IntentDecision(intent="other"))
        )
        self.review_evidence = self.enterContext(
            patch.object(OllamaIdeaModel, "review_evidence", return_value=EvidenceReview(matches=()))
        )
        self.compare = self.enterContext(
            patch.object(IdeaWorkflow, "compare", return_value=NoteSearchResult(kind="empty"))
        )
        self.revise = self.enterContext(
            patch.object(
                OllamaIdeaModel, "revise", return_value=RevisionResult(edited_text="Предложенная формулировка.")
            )
        )
        self.propose_title = self.enterContext(
            patch.object(
                OllamaIdeaModel, "propose_title", return_value=TitleResult(title="…")
            )
        )
        bot_identity = json.dumps(
            {"ok": True, "result": {"id": 123, "is_bot": True, "first_name": "Бот", "username": "idea_test_bot"}}
        ).encode()

        async def get_bot_identity(url, **_kwargs):
            """Возвращает тестовые данные бота в ответ на запрос `getMe`."""
            self.assertTrue(url.endswith("/getMe"))
            return 200, bot_identity

        self.enterContext(patch.object(HTTPXRequest, "do_request", side_effect=get_bot_identity))
        await self._restart()

    async def _restart(self) -> None:
        """Пересоздаёт приложение с новым пулом и прежней схемой PostgreSQL."""
        await self._running.aclose()
        self.application = self._running.enter_context(build_application(self.settings))
        await self._running.enter_async_context(self.application)

    async def _new_notice(self, *_args, **_kwargs) -> SimpleNamespace:
        """Имитирует идентификатор отправленного сообщения для привязки ответов."""
        self.last_notice += 1
        return SimpleNamespace(message_id=self.last_notice)

    async def _process(self, number: int, kind: str, payload: dict) -> None:
        """Передаёт тестовое обновление штатному диспетчеру Telegram."""
        update = Update.de_json(
            {"update_id": number, kind: payload}, self.application.bot
        )
        await self.application.process_update(update)

    async def _voice_request(self, url: str, **_kwargs) -> tuple[int, bytes]:
        """Имитирует выдачу ссылки и скачивание файла через Telegram API."""
        if url.endswith("/getFile"):
            file = {
                "file_id": "voice-id",
                "file_unique_id": "unique-voice-id",
                "file_path": "voice/test.ogg",
            }
            return 200, json.dumps({"ok": True, "result": file}).encode()
        self.assertTrue(url.endswith("/voice/test.ogg"))
        return 200, b"test voice"

    async def _click(self, number: int, notice_id: int, data: str, *, sender: int = 42) -> None:
        """Передаёт диспетчеру нажатие кнопки в личном чате."""
        notice = _bot_message(notice_id)
        callback = {
            "id": str(number),
            "chat_instance": "test-chat",
            "from": {"id": sender, "is_bot": False, "first_name": "Пользователь"},
            "message": notice,
            "data": data,
        }
        await self._process(number, "callback_query", callback)

    async def test_search_in_owner_chat_finds_linked_evidence_and_resumes(self) -> None:
        """Находит источники через диспетчер и читает журнал, отсутствующий в прямой выдаче."""
        root = self.settings.vault_path
        files = {
            "Проекты/Черновик & Опыты.md": (
                "# План\n\nСИГНАЛ-ЧЕРНОВИКА.\n\n[[Журнал/Проверка#Опыт]]\n"
                "[Продолжение](../Журнал/Выводы%20проекта.md#Итог)\n"
                "[[Одинаковая]]\n[Внешняя](https://example.test/Одинаковая.md)\n"
            ),
            "Журнал/Проверка.md": "# Вводное\n\nОбщий контекст.\n\n## Опыт\nПроверили <метку> & расписание.",
            "Журнал/Выводы проекта.md": "# Итог\n\nОбсудили результаты.",
            "Одна папка/Одинаковая.md": "Неоднозначная цель.",
            "Другая папка/Одинаковая.md": "Другая неоднозначная цель.",
            "Пропала.md": "СИГНАЛ-ЧЕРНОВИКА без файла.",
        }
        files.update({f"Фон {n}.md": "БЛИЗКАЯ, НО ДРУГАЯ ЗАМЕТКА." for n in range(9)})
        for path, text in files.items():
            note = root / path
            note.parent.mkdir(exist_ok=True)
            note.write_text(text, encoding="utf-8")

        def embed(texts: list[str]) -> list[list[float]]:
            """Делает журнал менее близким, чтобы он находился именно по ссылке."""
            result = []
            for text in texts:
                vector = [0.0, 1.0]
                if "СИГНАЛ-ЧЕРНОВИКА" in text or "вечернее плавание" in text:
                    vector = [1.0, 0.0]
                elif "БЛИЗКАЯ" in text:
                    vector = [0.9, 0.3]
                elif "Проверили" in text or "Обсудили результаты" in text:
                    vector = [0.2, 0.9]
                result.append(vector + [0.0] * (EMBEDDING_DIMENSIONS - 2))
            return result

        database = PostgresDatabase(self.settings.database_url)
        quotes = {
            "Проекты/Черновик & Опыты.md": "СИГНАЛ-ЧЕРНОВИКА.",
            "Журнал/Проверка.md": "## Опыт\nПроверили <метку> & расписание.",
            "Журнал/Выводы проекта.md": "Обсудили результаты.",
        }

        def review(request):
            """Подтверждает релевантные цитаты из прямого и связанных источников."""
            return EvidenceReview(matches=tuple(
                EvidenceQuote(source=item.source, quote=quotes[item.path])
                for item in request.candidates if item.path in quotes and quotes[item.path] in item.text
            ))

        self.review_evidence.side_effect = review
        with (
            patch.object(OllamaEmbeddingModel, "fingerprint", return_value=EmbeddingIdentity(
                "ollama", "qwen3-embedding:0.6b", version="синтетическая версия",
            )),
            patch.object(OllamaEmbeddingModel, "embed", side_effect=embed) as embed_mock,
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
        ):
            model = OllamaEmbeddingModel("http://127.0.0.1:11434", "qwen3-embedding:0.6b")
            try:
                await asyncio.to_thread(
                    SemanticSearch(PostgresVectorIndex(database), model).build, ObsidianRepository(root),
                )
            finally:
                model.close()
            (root / "Пропала.md").unlink()
            embed_mock.reset_mock()
            command = "/search@idea_test_bot вечернее плавание"
            for number, update_type, chat, user in (
                (11, "message", "private", 99),
                (12, "message", "group", 42),
                (13, "edited_message", "private", 42),
                (14, "message", "private", 42),
                (14, "message", "private", 42),
            ):
                payload = _message(number, chat, user, command)
                payload["entities"] = [{"type": "bot_command", "offset": 0, "length": len(command.split()[0])}]
                await self._process(number, update_type, payload)

            self.assertEqual(embed_mock.call_count, 1)
            self.assertEqual(reply.await_count, 2)
            result = reply.call_args.args[0]
            self.assertIn("<code>Проекты/Черновик &amp; Опыты.md</code>", result)
            self.assertIn("Связанная заметка", result)
            self.assertIn("<code>Журнал/Проверка.md</code>, строки 5–6", result)
            self.assertIn("Проверили &lt;метку&gt; &amp; расписание.", result)
            self.assertIn("<code>Журнал/Выводы проекта.md</code>", result)
            self.assertNotIn("Пропала.md", result)
            self.assertNotIn("<code>Одна папка/Одинаковая.md</code>", result)
            self.assertNotIn("<code>Другая папка/Одинаковая.md</code>", result)
            self.assertNotIn("БЛИЗКАЯ, НО ДРУГАЯ ЗАМЕТКА", result)
        self.assertFalse(list(self.folder.iterdir()))
        self.classify.assert_not_called()

    async def test_search_explains_missing_topic_unbuilt_and_empty_index(self) -> None:
        """Показывает три состояния поиска без вызова модели генерации ответа."""
        with (
            patch.object(OllamaEmbeddingModel, "fingerprint", return_value=EmbeddingIdentity(
                "ollama", "qwen3-embedding:0.6b", version="синтетическая версия",
            )),
            patch.object(OllamaEmbeddingModel, "embed_query", return_value=[1.0] * EMBEDDING_DIMENSIONS),
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
        ):
            await self._process(20, "message", _message(20, "private", 42, "Я уже делал что-то подобное?"))
            self.assertIn("Что поискать", reply.call_args.args[0])

            command = "Найди в Obsidian: тренировки"
            await self._process(21, "message", _message(21, "private", 42, command))
            self.assertIn("Индекс Obsidian ещё не построен", reply.call_args.args[0])

            model = OllamaEmbeddingModel("http://127.0.0.1:11434", "qwen3-embedding:0.6b")
            store = PostgresVectorIndex(PostgresDatabase(self.settings.database_url))
            try:
                await asyncio.to_thread(
                    SemanticSearch(store, model).build, ObsidianRepository(self.settings.vault_path),
                )
            finally:
                model.close()
            await self._process(22, "message", _message(22, "private", 42, command))
            self.assertIn("Не нашёл в заметках подтверждения", reply.call_args.args[0])

    async def test_search_retries_telegram_connect_timeout_without_running_search_again(self) -> None:
        """Повторяет готовый ответ после тайм-аута подключения до отправки."""
        result = NoteSearchResult(kind="found", excerpts=(SearchExcerpt(
            title="Дневник", path="Дневник/Запись.md", start_line=2, end_line=3, text="Болела голова после прогулки.",
        ),))
        attempts = 0

        async def send(*args, **kwargs):
            """Первый запрос не успевает установить TLS-соединение."""
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise TimedOut() from ConnectTimeout("TLS handshake timeout")
            return await self._new_notice(*args, **kwargs)

        with (
            patch.object(NoteSearch, "run", return_value=result) as search,
            patch.object(Message, "reply_text", side_effect=send) as reply,
        ):
            question = "Какие проблемы со здоровьем у меня были за последнее время?"
            await self._process(24, "message", _message(24, "private", 42, question))
        search.assert_called_once()
        self.assertEqual(reply.await_count, 2)
        self.assertEqual(reply.await_args_list[0], reply.await_args_list[1])
        self.assertIn("<code>Дневник/Запись.md</code>", reply.await_args.args[0])
        self.assertGreater(reply.await_args.kwargs["connect_timeout"], 5)

    async def test_search_does_not_duplicate_a_reply_after_telegram_read_timeout(self) -> None:
        """Сохраняет контрольную точку и не повторяет возможно доставленный ответ."""
        async def send(*_args, **_kwargs):
            """Имитирует отсутствие подтверждения после отправки запроса."""
            raise TimedOut() from ReadTimeout("No response after send")

        with (
            patch.object(NoteSearch, "run", return_value=NoteSearchResult(kind="empty")) as search,
            patch.object(Message, "reply_text", side_effect=send) as reply,
            self.assertLogs("idea_bot.handlers.save_idea", level="WARNING") as logs,
        ):
            await self._process(25, "message", _message(25, "private", 42, "Найди в заметках: тренировки"))
        search.assert_called_once()
        reply.assert_awaited_once()
        self.assertIn("ReadTimeout", "\n".join(logs.output))

    async def test_search_renders_conflicting_findings_with_both_sources_after_restart(self) -> None:
        """Показывает вывод и обе цитаты после восстановления результата из PostgreSQL."""
        result = NoteSearchResult(
            kind="found",
            findings=(SearchFinding(kind="implemented", status="conflicting", sources=(1, 2)),),
            excerpts=(
                SearchExcerpt(title="Отчёт", path="Отчёт.md", start_line=2, end_line=2, text="Реализовал экспорт."),
                SearchExcerpt(title="Проверка", path="Проверка.md", start_line=8, end_line=8, text="Экспорт ещё не реализовал."),
            ),
        )
        question = "Найди в заметках: реализовал ли я экспорт?"
        with (
            patch.object(NoteSearch, "run", return_value=result) as search,
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
        ):
            payload = _message(27, "private", 42, question)
            await self._process(27, "message", payload)
            await self._restart()
            await self._process(27, "message", payload)
        search.assert_called_once()
        answer = reply.await_args.args[0]
        self.assertIn("Реализация — источники расходятся [1] [2]", answer)
        self.assertIn("[1] <b>Отчёт</b>\n<code>Отчёт.md</code>, строки 2–2", answer)
        self.assertIn("[2] <b>Проверка</b>\n<code>Проверка.md</code>, строки 8–8", answer)

    async def test_only_owner_command_in_private_chat_saves_note_and_confirms(self) -> None:
        """Проверяет фильтр, исходный текст и ответ при повторной доставке."""
        idea = "Идея & запись?\n\n**Заметка на русском.**\n"
        command = f"Запиши идею: {idea}"
        messages = (
            ("message", "private", 99, command),
            ("message", "group", 42, command),
            ("edited_message", "private", 42, command),
            ("message", "private", 42, "Идея без команды"),
            ("message", "private", 42, "Запиши идею:  \n "),
        )
        original = _message(6, "private", 42, command)

        with (
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
            self.assertLogs("idea_bot.handlers.save_idea", level="INFO") as logs,
        ):
            for number, (kind, chat_type, user_id, text) in enumerate(messages, 1):
                await self._process(number, kind, _message(number, chat_type, user_id, text))
            await self._process(6, "message", original)
            await self._process(7, "message", original)

        notes = list(self.folder.iterdir())
        self.assertEqual([path.name for path in notes], ["Идея & запись.md"])
        self.assertEqual(notes[0].read_bytes().decode("utf-8"), idea)
        self.classify.assert_called_once_with(IntentRequest(text="Идея без команды"))
        self.assertEqual(reply.await_count, 3)
        self.assertEqual(reply.await_args_list[0].args, ("Что именно записать в заметку?",))
        for answer in reply.await_args_list[1:]:
            self.assertEqual(answer.args, ("Сохранено: <code>Идея &amp; запись.md</code>",))
            self.assertEqual(answer.kwargs["parse_mode"], ParseMode.HTML)
            self.assertEqual(answer.kwargs["reply_markup"].inline_keyboard[0][0].callback_data, "undo:6")
        self.assertEqual(
            [record.getMessage() for record in logs.records],
            ["Сообщение 6 обработано. Заметка сохранена."] * 2,
        )

    async def test_write_failure_offers_retry_for_the_original_message(self) -> None:
        """Возобновляет прерванный узел записи после перезапуска и повторной попытки."""
        idea = "Проверка повторной записи"
        original = _message(10, "private", 42, f"Заведи отдельную заметку: {idea}")
        self.classify.return_value = IntentDecision(intent="save", idea_text=idea)
        with (
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
            patch.object(CallbackQuery, "answer") as answer_callback,
        ):
            with (
                patch("idea_bot.repositories.message_journal.os.fsync", side_effect=OSError),
                self.assertLogs("idea_bot.handlers.save_idea", level="WARNING"),
            ):
                await self._process(10, "message", original)
            self.assertFalse(list(self.folder.iterdir()))
            self.assertEqual(reply.await_count, 1)
            error_reply = reply.await_args
            self.assertIn("Не удалось завершить сохранение", error_reply.args[0])
            self.assertTrue(error_reply.kwargs["do_quote"])
            button = error_reply.kwargs["reply_markup"].inline_keyboard[0][0]
            self.assertEqual(button.text, "Повторить запись")

            notice = {
                **_message(11, "private", 42, error_reply.args[0]),
                "from": {"id": 123, "is_bot": True, "first_name": "Бот"},
                "reply_to_message": original,
            }
            callback = {
                "id": "12",
                "chat_instance": "test-chat",
                "from": {"id": 99, "is_bot": False, "first_name": "Другой пользователь"},
                "message": notice,
                "data": button.callback_data,
            }
            await self._process(12, "callback_query", callback)
            self.assertFalse(list(self.folder.iterdir()))
            await self._restart()
            self.classify.return_value = IntentDecision(intent="other")
            callback["from"] = original["from"]
            notice["reply_to_message"] = {**original, "text": "Запиши идею: Изменённая версия"}
            for number in (13, 14):
                answer_callback.side_effect = TimedOut if number == 13 else None
                callback["id"] = str(number)
                await self._process(number, "callback_query", callback)
                self.assertEqual(len(list(self.folder.glob("*.md"))), 1)

        self.assertEqual(answer_callback.await_count, 3)
        self.classify.assert_called_once_with(IntentRequest(text=original["text"]))
        self.assertEqual(reply.await_count, 3)
        note = self.folder / "Проверка повторной записи.md"
        self.assertEqual(list(self.folder.iterdir()), [note])
        self.assertEqual(note.read_text(encoding="utf-8"), "Проверка повторной записи")

    async def test_early_failure_refuses_retry_without_original_checkpoint(self) -> None:
        """Отказывает до записи, если Telegram показывает изменённую команду."""
        original = _message(70, "private", 42, "Запиши идею: Исходный текст")
        with (
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
            patch.object(CallbackQuery, "answer"),
        ):
            with patch.object(IdeaWorkflow, "resume", side_effect=OSError):
                await self._process(70, "message", original)
            button = reply.await_args.kwargs["reply_markup"].inline_keyboard[0][0]
            await self._restart()
            notice = {**_bot_message(71), "reply_to_message": {**original, "text": "Запиши идею: Изменённая версия"}}
            await self._process(72, "callback_query", {
                "id": "72", "chat_instance": "test", "from": original["from"],
                "message": notice, "data": button.callback_data,
            })
        self.assertIn("Исходн", reply.await_args.args[0])
        self.assertFalse(list(self.folder.iterdir()))

    async def test_voice_command_with_comma_saves_once_and_cleans_audio(self) -> None:
        """Проверяет скачивание, фильтр владельца, запись из расшифровки и удаление файла."""
        audio_paths = []
        idea = "Проверить запись голосом. Второе предложение должно остаться в заметке."

        def transcribe(path: Path) -> str:
            """Проверяет скачанный файл и возвращает команду в форме Whisper."""
            self.assertEqual(path.read_bytes(), b"test voice")
            audio_paths.append(path)
            return f"Запиши идею, {idea}"

        original = _voice_message(22, "private", 42)
        with (
            patch.object(HTTPXRequest, "do_request", side_effect=self._voice_request) as request,
            patch.object(WhisperTranscriber, "transcribe", side_effect=transcribe),
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
        ):
            await self._process(20, "message", _voice_message(20, "private", 99))
            await self._process(21, "message", _voice_message(21, "group", 42))
            request.assert_not_called()

            await self._process(22, "message", original)
            await self._process(23, "message", original)

        self.assertEqual(len(audio_paths), 1)
        self.assertTrue(all(not path.parent.exists() for path in audio_paths))
        note = self.folder / "Проверить запись голосом.md"
        self.assertEqual(list(self.folder.iterdir()), [note])
        self.assertEqual(note.read_text(encoding="utf-8"), idea)
        self.assertEqual(
            [answer.args[0] for answer in reply.await_args_list],
            [f"Сохранено: <code>{note.name}</code>"] * 2,
        )

    async def test_voice_empty_transcript_or_failure_cleans_audio(self) -> None:
        """Проверяет подсказки и удаление аудио без создания заметки."""
        audio_paths = []
        self.classify.return_value = IntentDecision(intent="idea")
        self.revise.side_effect = IntentModelError("Редактура недоступна.")
        outcomes = iter((" \n", "У меня появилась идея.", TranscriptionError("Ошибка модели.")))

        def transcribe(path: Path) -> str:
            """Имитирует тишину, свободное высказывание и ошибку движка."""
            self.assertTrue(path.is_file())
            audio_paths.append(path)
            outcome = next(outcomes)
            if isinstance(outcome, TranscriptionError):
                raise outcome
            return outcome

        with (
            patch.object(HTTPXRequest, "do_request", side_effect=self._voice_request),
            patch.object(WhisperTranscriber, "transcribe", side_effect=transcribe),
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
            self.assertLogs("idea_bot.handlers.save_idea", level="WARNING"),
        ):
            for number in (24, 25, 26):
                await self._process(number, "message", _voice_message(number, "private", 42))

        self.assertEqual(len(audio_paths), 3)
        self.assertTrue(all(not path.parent.exists() for path in audio_paths))
        self.assertFalse(list(self.folder.iterdir()))
        self.assertEqual(reply.await_count, 3)
        messages = [answer.args[0] for answer in reply.await_args_list]
        self.assertIn("не удалось разобрать речь", messages[0])
        self.assertIn("пришли идею текстом", messages[0])
        self.assertIn("Черновик", messages[1])
        self.assertIn("У меня появилась идея.", messages[1])
        markup = reply.await_args_list[1].kwargs["reply_markup"]
        self.assertEqual(
            [button.text for row in markup.inline_keyboard for button in row],
            ["Создать новую", "Отмена"],
        )
        self.assertIn("Не удалось расшифровать голосовое", messages[2])
        self.assertIn("пришли идею текстом", messages[2])

    async def test_semantic_voice_request_saves_with_the_short_title(self) -> None:
        """Передаёт расшифровку в модель и сохраняет идею с голосовым заголовком."""
        idea = "Записаться в бассейн. Уточнить расписание."
        transcript = f"Заведи отдельную заметку: {idea}"
        self.classify.return_value = IntentDecision(intent="save", idea_text=idea)
        self.propose_title.return_value = TitleResult(title="Запись в бассейн.")
        with (
            patch.object(HTTPXRequest, "do_request", side_effect=self._voice_request),
            patch.object(WhisperTranscriber, "transcribe", return_value=transcript),
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
        ):
            await self._process(27, "message", _voice_message(27, "private", 42))

        self.classify.assert_called_once_with(IntentRequest(text=transcript))
        self.propose_title.assert_called_once_with(TitleRequest(text=idea))
        note = self.folder / "Запись в бассейн.md"
        self.assertEqual(list(self.folder.iterdir()), [note])
        self.assertEqual(note.read_text(encoding="utf-8"), idea)
        self.assertEqual(reply.await_count, 1)
        self.assertEqual(reply.await_args.args, (f"Сохранено: <code>{note.name}</code>",))
        self.assertEqual(reply.await_args.kwargs["parse_mode"], ParseMode.HTML)
        self.assertEqual(reply.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data, "undo:27")

    async def test_voice_draft_saves_selected_revision_once(self) -> None:
        """Проверяет выбор редакции, доступ владельца и заголовок голосовой заметки."""
        self.classify.return_value = IntentDecision(intent="idea")
        original = "Я хочу заниматься плаванием. Начну в среду."
        revision = "Начать регулярно плавать. Первое занятие в среду."
        self.revise.return_value = RevisionResult(edited_text=revision)
        self.propose_title.return_value = TitleResult(title="Регулярное плавание")
        with (
            patch.object(HTTPXRequest, "do_request", side_effect=self._voice_request),
            patch.object(WhisperTranscriber, "transcribe", return_value=original) as transcribe,
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
            patch.object(CallbackQuery, "answer") as answer,
            patch.object(CallbackQuery, "edit_message_reply_markup") as edit_markup,
        ):
            await self._process(30, "message", _voice_message(30, "private", 42))
            self.assertFalse(list(self.folder.iterdir()))
            self.assertIn(original, reply.await_args.args[0])
            self.assertIn(revision, reply.await_args.args[0])
            markup = reply.await_args.kwargs["reply_markup"]
            buttons = {button.text: button.callback_data for row in markup.inline_keyboard for button in row}
            self.assertEqual(list(buttons), ["Создать новую · редакция", "Создать новую · мои слова", "Отмена"])

            await self._click(32, 31, buttons["Создать новую · редакция"], sender=99)
            self.assertFalse(list(self.folder.iterdir()))
            answer.side_effect = TimedOut
            await self._click(33, 31, buttons["Создать новую · редакция"])
            answer.side_effect = None
            await self._click(34, 31, buttons["Создать новую · мои слова"])

        note = self.folder / "Регулярное плавание.md"
        self.assertEqual(list(self.folder.iterdir()), [note])
        self.assertEqual(note.read_text(encoding="utf-8"), revision)
        self.assertEqual(reply.await_args.args, (f"Сохранено: <code>{note.name}</code>",))
        self.assertEqual(reply.await_count, 2)
        self.assertEqual(answer.await_count, 3)
        answer.assert_awaited_with("Черновик уже закрыт или недоступен.", show_alert=True)
        edit_markup.assert_awaited_once_with(reply_markup=None)
        transcribe.assert_called_once()
        self.revise.assert_called_once()
        self.propose_title.assert_called_once_with(TitleRequest(text=revision))

    async def test_cancel_and_retry_apply_to_the_requested_draft(self) -> None:
        """Отменяет один черновик и сохраняет оригинал другого после сбоя записи."""
        self.classify.return_value = IntentDecision(intent="idea")
        original = "Проверить расписание\n\nПозвонить в клуб.\n"
        with (
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
            patch.object(CallbackQuery, "answer") as answer,
            patch.object(CallbackQuery, "edit_message_reply_markup") as edit_markup,
        ):
            await self._process(40, "message", _message(40, "private", 42, original))
            first_buttons = reply.await_args.kwargs["reply_markup"].inline_keyboard
            second = _message(41, "private", 42, "Придумать другое занятие.")
            await self._process(41, "message", second)
            second_buttons = reply.await_args.kwargs["reply_markup"].inline_keyboard

            await self._click(44, 43, second_buttons[2][0].callback_data)
            self.assertEqual(reply.await_args.args, ("Запись отменена.",))
            await self._click(45, 43, second_buttons[1][0].callback_data)
            self.assertFalse(list(self.folder.iterdir()))
            await self._process(46, "message", second)
            self.assertEqual(reply.await_count, 3)

            with (
                patch("idea_bot.repositories.message_journal.os.fsync", side_effect=OSError),
                self.assertLogs("idea_bot.handlers.save_idea", level="WARNING"),
            ):
                await self._click(47, 42, first_buttons[1][0].callback_data)
            self.assertFalse(list(self.folder.iterdir()))
            self.assertEqual(edit_markup.await_count, 1)
            answer.assert_awaited_with(
                "Не удалось сохранить. Попробуй нажать кнопку ещё раз.", show_alert=True
            )
            await self._click(48, 42, first_buttons[1][0].callback_data)

        note = self.folder / "Проверить расписание.md"
        self.assertEqual(list(self.folder.iterdir()), [note])
        self.assertEqual(note.read_text(encoding="utf-8"), original)
        self.assertEqual(edit_markup.await_count, 2)

    async def test_reply_and_draft_buttons_survive_restart(self) -> None:
        """Связывает ответ с выбранным вопросом и восстанавливает кнопки после остановки."""
        self.classify.return_value = IntentDecision(intent="clarify", question="Когда это сделать?")
        self.revise.side_effect = IntentModelError("Редактура недоступна.")
        swimming = _message(50, "private", 42, "Попробовать плавание.")
        guitar = _message(51, "private", 42, "Заниматься гитарой.")
        with (
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
            patch.object(CallbackQuery, "answer") as answer,
            patch.object(CallbackQuery, "edit_message_reply_markup"),
        ):
            await self._process(50, "message", swimming)
            swimming_question = self.last_notice
            self.assertIsInstance(reply.await_args.kwargs["reply_markup"], ForceReply)
            await self._process(51, "message", guitar)

            await self._restart()
            followup = _message(52, "private", 42, "В субботу утром.")
            followup["reply_to_message"] = _bot_message(swimming_question)
            await self._process(52, "message", followup)
            self.assertIn("Попробовать плавание.", reply.await_args.args[0])
            self.assertNotIn("гитарой", reply.await_args.args[0])
            draft_message = self.last_notice
            button = reply.await_args.kwargs["reply_markup"].inline_keyboard[0][0]
            self.assertEqual(button.text, "Создать новую")

            await self._restart()
            await self._click(53, draft_message, button.callback_data)
            self.assertIn("Сохранено", reply.await_args.args[0])
            await self._restart()
            await self._click(54, draft_message, button.callback_data)
            answer.assert_awaited_with("Черновик уже закрыт или недоступен.", show_alert=True)
            previous_reply_count = reply.await_count
            await self._process(55, "message", followup)
            self.assertEqual(reply.await_count, previous_reply_count)
            closed_reply = _message(56, "private", 42, "Обновление закрытого черновика")
            closed_reply["reply_to_message"] = _bot_message(draft_message)
            await self._process(56, "message", closed_reply)
            self.assertIn("недоступен", reply.await_args.args[0])

        self.classify.assert_has_calls([
            call(IntentRequest(text="Попробовать плавание.")),
            call(IntentRequest(text="Заниматься гитарой.")),
        ])
        self.assertEqual(self.classify.call_count, 2)
        self.revise.assert_called_once()
        notes = list(self.folder.iterdir())
        self.assertEqual(len(notes), 1)
        self.assertEqual(
            notes[0].read_text(encoding="utf-8"),
            "Попробовать плавание.\n\nКогда это сделать? В субботу утром.",
        )

    async def test_cancel_recovers_an_already_published_draft(self) -> None:
        """После сбоя между публикацией и фиксацией подтверждает существующий файл."""
        self.classify.return_value = IntentDecision(intent="unclear")
        idea = "Восстановить заметку после сбоя."
        publish = Path.hardlink_to

        def fail_after_publish(path: Path, target: Path) -> None:
            """Публикует файл и имитирует сбой до обновления журнала."""
            publish(path, target)
            raise OSError("Имитация сбоя записи")

        with (
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
            patch.object(CallbackQuery, "answer") as answer,
            patch.object(CallbackQuery, "edit_message_reply_markup"),
        ):
            await self._process(60, "message", _message(60, "private", 42, idea))
            draft_message = self.last_notice
            save, cancel = (row[0].callback_data for row in reply.await_args.kwargs["reply_markup"].inline_keyboard)
            with (
                patch.object(Path, "hardlink_to", new=fail_after_publish),
                self.assertLogs("idea_bot.handlers.save_idea", level="WARNING"),
            ):
                await self._click(61, draft_message, save)
            self.assertEqual(len(list(self.folder.glob("*.md"))), 1)

            await self._restart()
            await self._click(62, draft_message, cancel)
            self.assertIn("Сохранено", reply.await_args.args[0])
            await self._click(63, draft_message, save)
            answer.assert_awaited_with("Черновик уже закрыт или недоступен.", show_alert=True)

        notes = list(self.folder.iterdir())
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0].read_text(encoding="utf-8"), idea)

    async def test_bot17_appends_only_after_confirmation_and_only_once(self) -> None:
        """Выбирает заметку из всего хранилища и подтверждает дополнение после перезапуска."""
        target = self.settings.vault_path / "Цели & итоги по годам.md"
        target.write_text("Реализовал ежедневный экспорт.\n", encoding="utf-8")
        self.classify.return_value = IntentDecision(intent="idea")
        self.revise.return_value = RevisionResult(edited_text="Предложенная <формулировка>.")
        self.compare.return_value = NoteSearchResult(kind="found", excerpts=(SearchExcerpt(
            title="Проект", path=target.name, start_line=1, end_line=1, text="Реализовал ежедневный экспорт.",
            overlap="Автоматический экспорт", difference="Добавить еженедельные отчёты",
            finding="implemented", stance="confirmed",
        ),))
        with patch.object(Message, "reply_text", side_effect=self._new_notice) as reply, patch.object(CallbackQuery, "answer"):
            await self._process(80, "message", _message(80, "private", 42, "Добавить еженедельные отчёты к экспорту."))
            self.assertEqual(list(self.folder.iterdir()), [])
            comparison = reply.await_args_list[0]
            self.assertIn("Реализация подтверждена", comparison.args[0])
            self.assertIn("Добавить еженедельные отчёты", comparison.args[0])
            link = comparison.kwargs["reply_markup"].inline_keyboard[0][0].copy_text.text
            self.assertTrue(link.startswith("obsidian://open?vault="))
            self.assertEqual(parse_qs(urlsplit(link).query)["file"], [target.name])
            targets = reply.await_args.kwargs["reply_markup"].inline_keyboard[2][0].callback_data
            await self._click(81, self.last_notice, targets)
            choice = reply.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
            await self._click(82, self.last_notice, choice)
            notice = self.last_notice
            confirm = reply.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
            self.assertEqual(reply.await_args.kwargs["parse_mode"], ParseMode.HTML)
            self.assertIn("<code>Цели &amp; итоги по годам.md</code>", reply.await_args.args[0])
            self.assertIn("Предложенная &lt;формулировка&gt;.", reply.await_args.args[0])
            self.assertEqual(target.read_text(encoding="utf-8"), "Реализовал ежедневный экспорт.\n")
            target.write_text("Реализовал ежедневный экспорт.\nСделал правку.\n", encoding="utf-8")
            await self._click(83, notice, confirm)
            self.assertIn("изменилась", reply.await_args.args[0])
            await self._click(84, notice, choice)
            confirm = reply.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
            notice = self.last_notice
            await self._restart()
            await self._click(85, notice, confirm)
            self.assertIn("Дополнено", reply.await_args.args[0])
            await self._click(86, notice, confirm)
        self.assertEqual(
            target.read_text(encoding="utf-8"),
            "Реализовал ежедневный экспорт.\nСделал правку.\n\nПредложенная <формулировка>.\n",
        )
        self.assertEqual(list(self.folder.iterdir()), [])

    async def test_bot17_acknowledges_creation_before_search_and_trashes_the_bound_file(self) -> None:
        """Проверяет порядок ответа, привязку отмены, подтверждение правок и повтор команды."""
        original = _message(90, "private", 42, "Запиши идею: Первая заметка")

        with patch.object(Message, "reply_text", side_effect=self._new_notice) as reply, patch.object(CallbackQuery, "answer"):
            def unavailable(text, *, exclude_path=None):
                """Проверяет, что запись уже опубликована и подтверждена до поиска."""
                self.assertTrue((self.settings.vault_path / exclude_path).is_file())
                self.assertIn("Сохранено", reply.await_args.args[0])
                self.assertIn(text, exclude_path)
                return NoteSearchResult(kind="unavailable")

            self.compare.side_effect = unavailable
            await self._process(90, "message", original)
            button = reply.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
            first_notice = self.last_notice
            await self._process(91, "message", _message(91, "private", 42, "Запиши идею: Поздняя заметка"))
            path = self.folder / "Первая заметка.md"
            path.write_text("Правка после создания.", encoding="utf-8")
            await self._click(92, first_notice, button, sender=99)
            self.assertTrue(path.is_file())
            await self._click(93, first_notice, button)
            confirm = reply.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
            self.assertEqual(reply.await_args.kwargs["parse_mode"], ParseMode.HTML)
            self.assertIn("<code>Первая заметка.md</code>", reply.await_args.args[0])
            self.assertTrue(path.is_file())
            await self._click(94, self.last_notice, confirm)
            self.assertFalse(path.exists())
            late = self.folder / "Поздняя заметка.md"
            self.assertTrue(late.is_file())
            await self._process(95, "message", original)
            self.assertEqual(reply.await_args.args, ("Создание этой заметки уже отменено.",))
            self.assertFalse(path.exists())
            undo = _message(96, "private", 42, "Отмени последнее создание")
            await self._process(96, "message", undo)
            self.assertFalse(late.exists())
            await self._process(97, "message", _message(97, "private", 42, "Запиши идею: Ещё одна заметка"))
            await self._process(98, "message", undo)
            self.assertTrue((self.folder / "Ещё одна заметка.md").is_file())
        self.assertEqual(self.compare.call_count, 3)
        trash = self.settings.vault_path / ".trash"
        moved, = trash.rglob("Первая заметка.md")
        self.assertEqual(moved.read_text(encoding="utf-8"), "Правка после создания.")
        self.assertFalse(ObsidianRepository(self.settings.vault_path).has_markdown(
            moved.relative_to(self.settings.vault_path).as_posix()
        ))

    async def test_bot17_retries_unavailable_comparison_without_creating_file(self) -> None:
        """После сбоя повторяет поиск и разрешает создать файл только по кнопке."""
        self.classify.return_value = IntentDecision(intent="idea")
        self.compare.side_effect = [NoteSearchResult(kind="unavailable"), NoteSearchResult(kind="empty")]
        with (
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
            patch.object(CallbackQuery, "answer"),
            patch.object(CallbackQuery, "edit_message_reply_markup"),
        ):
            await self._process(110, "message", _message(110, "private", 42, "Добавить короткую разминку."))
            self.assertIn("недоступен", reply.await_args.args[0])
            retry = reply.await_args.kwargs["reply_markup"].inline_keyboard[2][0].callback_data
            await self._click(111, self.last_notice, retry)
            self.assertEqual(reply.await_args.args, ("Похожих заметок не найдено.",))
            self.assertEqual(list(self.folder.iterdir()), [])
            create = reply.await_args.kwargs["reply_markup"].inline_keyboard[1][0].callback_data
            await self._click(112, self.last_notice, create)
            note, = self.folder.iterdir()
            self.assertEqual(note.read_text(encoding="utf-8"), "Добавить короткую разминку.")

    async def test_bot18_recovers_cancelled_creation_when_original_update_returns_first(self) -> None:
        """После сбоя сразу после переноса повтор исходной команды видит отмену."""
        message = _message(120, "private", 42, "Запиши идею: Проверка корзины")
        with patch.object(Message, "reply_text", side_effect=self._new_notice) as reply, patch.object(CallbackQuery, "answer"):
            await self._process(120, "message", message)
            notice = self.last_notice
            undo = reply.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
            with patch.object(MessageJournal, "_mark_cancelled", side_effect=OSError("Сбой после переноса.")):
                await self._click(121, notice, undo)
                self.assertIn("Не удалось отменить", reply.await_args.args[0])
            self.assertEqual(list(self.folder.iterdir()), [])
            await self._restart()
            await self._process(122, "message", message)
            self.assertEqual(reply.await_args.args, ("Создание этой заметки уже отменено.",))
            await self._click(123, notice, undo)
            self.assertEqual(reply.await_args.args, ("Создание этой заметки уже отменено.",))
        self.assertEqual(list(self.folder.iterdir()), [])
        self.assertEqual(len(list((self.settings.vault_path / ".trash").rglob("Проверка корзины.md"))), 1)

    async def test_bot18_closed_draft_accepts_independent_save_command(self) -> None:
        """Точная команда с новым текстом работает и как ответ на закрытый черновик."""
        self.classify.return_value = IntentDecision(intent="idea")
        with (
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
            patch.object(CallbackQuery, "answer"),
            patch.object(CallbackQuery, "edit_message_reply_markup"),
        ):
            await self._process(125, "message", _message(125, "private", 42, "Идея для отмены"))
            notice = self.last_notice
            cancel = reply.await_args.kwargs["reply_markup"].inline_keyboard[-1][0].callback_data
            await self._click(126, notice, cancel)
            new_command = _message(127, "private", 42, "Запиши идею: Отдельная запись")
            new_command["reply_to_message"] = _bot_message(notice)
            await self._process(127, "message", new_command)
            self.assertIn("Сохранено", reply.await_args.args[0])
        note, = self.folder.iterdir()
        self.assertEqual(note.read_text(encoding="utf-8"), "Отдельная запись")

    async def test_semantic_save_is_independent_of_open_or_closed_drafts(self) -> None:
        """Одна явная просьба ведёт к записи в трёх контекстах."""
        await self._check_save_command_context("Заведи отдельную заметку: Плавать каждую среду")

    async def test_vault_save_is_independent_of_open_or_closed_drafts(self) -> None:
        """Прямая просьба зафиксировать идею в Obsidian сохраняется и в ответе."""
        await self._check_save_command_context("Зафиксируй в Obsidian: Плавать каждую среду")

    async def _check_save_command_context(self, phrase: str) -> None:
        """Проверяет одну команду до и после закрытия исходного черновика."""
        self.classify.return_value = IntentDecision(intent="idea")
        with (
            patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
            patch.object(CallbackQuery, "answer"),
            patch.object(CallbackQuery, "edit_message_reply_markup"),
        ):
            await self._process(130, "message", _message(130, "private", 42, "Свободная идея о расписании"))
            notice = self.last_notice
            cancel = reply.await_args.kwargs["reply_markup"].inline_keyboard[-1][0].callback_data
            self.classify.return_value = IntentDecision(intent="save", idea_text="Плавать каждую среду")
            for number, parent in ((131, None), (132, notice), (134, notice)):
                request = _message(number, "private", 42, phrase)
                if parent is not None:
                    request["reply_to_message"] = _bot_message(parent)
                if number == 134:
                    await self._click(133, notice, cancel)
                await self._process(number, "message", request)
                with self.subTest(message=number):
                    self.assertIn("Сохранено", reply.await_args.args[0])
        self.assertEqual(len(list(self.folder.iterdir())), 3)
        self.assertEqual({path.read_text() for path in self.folder.iterdir()}, {"Плавать каждую среду"})

    async def test_search_reports_pending_index_after_save(self) -> None:
        """Запрос между подтверждением записи и публикацией снимка сообщает о сверке."""
        await self._check_pending_index(fail_first=False)

    async def test_search_reports_pending_index_after_embedding_failure(self) -> None:
        """После пропуска новой заметки удерживает предупреждение до следующей публикации."""
        await self._check_pending_index(fail_first=True)

    async def _check_pending_index(self, *, fail_first: bool) -> None:
        """Удерживает успешный проход и проверяет поиск до и после публикации."""
        sources = ObsidianRepository(self.settings.vault_path)
        store = PostgresVectorIndex(PostgresDatabase(self.settings.database_url))
        quote = "Проверил напоминания о рассылке."
        vector = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)
        first = Event()
        publish = Event()
        done = Event()
        refresh = SemanticSearch.refresh
        failed = False

        def delayed(service, sources, *, should_stop=None):
            if fail_first and not failed:
                stats = refresh(service, sources, should_stop=should_stop)
                self.assertIn("Имитация ошибки эмбеддингов", " ".join(stats.issues))
                return stats
            first.set()
            publish.wait(timeout=5)
            try:
                return refresh(service, sources, should_stop=should_stop)
            finally:
                done.set()

        def embed(texts):
            nonlocal failed
            if fail_first and not failed and any(quote in text for text in texts):
                failed = True
                raise IndexingError("Имитация ошибки эмбеддингов")
            return [vector] * len(texts)

        def review(request):
            matches = tuple(
                EvidenceQuote(source=item.source, quote=quote)
                for item in request.candidates if quote in item.text
            )
            return EvidenceReview(matches=matches)

        self.review_evidence.side_effect = review
        try:
            with (
                patch.object(OllamaEmbeddingModel, "fingerprint", return_value=EmbeddingIdentity("ollama", "fixture")),
                patch.object(OllamaEmbeddingModel, "embed", side_effect=embed),
                patch.object(OllamaEmbeddingModel, "embed_query", return_value=vector),
                patch.object(SemanticSearch, "refresh", new=delayed),
                patch.object(Message, "reply_text", side_effect=self._new_notice) as reply,
            ):
                if fail_first:
                    with patch("idea_bot.__main__.IndexRefreshWorker",
                               side_effect=lambda run: IndexRefreshWorker(run, interval_seconds=0.02)):
                        await self._restart()
                model = OllamaEmbeddingModel("http://127.0.0.1:11434", "fixture")
                try:
                    await asyncio.to_thread(SemanticSearch(store, model).build, sources)
                finally:
                    model.close()
                await self._process(135, "message", _message(135, "private", 42, f"Запиши идею: {quote}"))
                self.assertIn("Сохранено", reply.await_args.args[0])
                await self.application.post_init(self.application)
                self.assertTrue(await asyncio.to_thread(first.wait, 2))
                question = "Найди в заметках: напоминания о рассылке"
                await self._process(136, "message", _message(136, "private", 42, question))
                self.assertIn("индекс ещё обновляется", reply.await_args.args[0].lower())
                publish.set()
                self.assertTrue(await asyncio.to_thread(done.wait, 3))
                await self._process(137, "message", _message(137, "private", 42, question))
                self.assertIn(quote, reply.await_args.args[0])
                self.assertNotIn("индекс ещё обновляется", reply.await_args.args[0].lower())
        finally:
            publish.set()


class TelegramPollingTest(TestCase):
    def test_retries_update_after_database_and_error_reply_fail(self) -> None:
        """При сбое до контрольной точки и тайм-ауте ответа повторяет ту же команду."""
        root = Path(self.enterContext(TemporaryDirectory()))
        notes = root / "Заметки"
        notes.mkdir()
        settings = Settings("123:test-token", 42, root, notes, self.enterContext(test_database()))
        application = self.enterContext(build_application(settings))
        update = {"update_id": 41, "message": _message(21, "private", 42, "Запиши идею: Проверка тайм-аута")}
        stop = asyncio.Event()
        original_read = PostgresSaver.get_tuple
        read_failed = False
        sent = []

        def read_checkpoint(saver, config):
            nonlocal read_failed
            if not read_failed:
                read_failed = True
                raise OperationalError("Временная недоступность PostgreSQL.")
            return original_read(saver, config)

        async def telegram_request(_request, *, url, request_data=None, **_kwargs):
            method = url.rsplit("/", 1)[-1]
            parameters = request_data.parameters if request_data else {}
            if method == "getMe":
                result = {"id": 123, "is_bot": True, "first_name": "Бот"}
            elif method == "deleteWebhook":
                result = True
            elif method == "getUpdates":
                if parameters.get("offset", 0) > update["update_id"]:
                    stop.set()
                    result = []
                else:
                    result = [update]
            elif method == "sendMessage":
                text = parameters["text"]
                sent.append(text)
                if len(sent) == 1:
                    self.assertIn("Повторить запись", text)
                    raise TimedOut
                result = _message(101, "private", 42, text)
            else:
                self.fail(f"Неожиданный запрос к Telegram: {method}")
            return 200, json.dumps({"ok": True, "result": result}).encode()

        with (
            patch.object(PostgresSaver, "get_tuple", new=read_checkpoint),
            patch.object(HTTPXRequest, "do_request", new=telegram_request),
            patch.object(IdeaWorkflow, "compare", return_value=NoteSearchResult(kind="empty")),
            patch.object(SemanticSearch, "refresh", return_value=None),
            patch.object(OllamaIdeaModel, "propose_title", return_value=TitleResult(title="…")),
        ):
            async def poll() -> None:
                await asyncio.wait_for(poll_bot(application, stop), timeout=5)

            asyncio.run(poll())

        self.assertEqual(len(sent), 2)
        self.assertIn("Сохранено", sent[-1])
        self.assertEqual([path.name for path in notes.iterdir()], ["Проверка тайм-аута.md"])

    def test_startup_processes_pending_messages(self) -> None:
        """Имитирует две команды, которые ждут в очереди Telegram до запуска бота."""
        root = Path(self.enterContext(TemporaryDirectory()))
        notes = root / "Заметки"
        notes.mkdir()
        settings = Settings("123:test-token", 42, root, notes, self.enterContext(test_database()))
        application = self.enterContext(build_application(settings))
        ideas = ("Идея из очереди", "Ещё одна идея из очереди")
        pending = [
            {
                "update_id": number,
                "message": _message(number, "private", settings.owner_id, f"Запиши идею: {idea}"),
            }
            for number, idea in enumerate(ideas, start=10)
        ]
        replies = []
        refresh_started = Event()
        allow_refresh_finish = Event()
        refresh_finished = Event()
        stop = asyncio.Event()

        def refresh_in_background(*_args, **_kwargs) -> None:
            """Удерживает проход, пока бот обрабатывает ожидающие сообщения."""
            refresh_started.set()
            allow_refresh_finish.wait(timeout=3)
            refresh_finished.set()

        async def telegram_request(_request, *, url, request_data=None, **_kwargs):
            method = url.rsplit("/", 1)[-1]
            parameters = request_data.parameters if request_data else {}
            match method:
                case "getMe":
                    result = {"id": 123, "is_bot": True, "first_name": "Бот"}
                case "deleteWebhook":
                    if parameters.get("drop_pending_updates"):
                        pending.clear()
                    result = True
                case "getUpdates":
                    offset = parameters.get("offset", 0)
                    result = [update for update in pending if update["update_id"] >= offset]
                    if not result and parameters.get("timeout", 0):
                        await asyncio.sleep(0.01)
                case "sendMessage":
                    self.assertTrue(await asyncio.to_thread(refresh_started.wait, 1))
                    self.assertFalse(refresh_finished.is_set())
                    replies.append(parameters["text"])
                    result = _message(100 + len(replies), "private", settings.owner_id, parameters["text"])
                    if len(replies) == len(ideas):
                        allow_refresh_finish.set()
                        stop.set()
                case _:
                    self.fail(f"Неожиданный запрос к Telegram: {method}")
            return 200, json.dumps({"ok": True, "result": result}).encode()

        async def run_with_timeout(app):
            """Ограничивает время имитации опроса."""
            await asyncio.wait_for(poll_bot(app, stop), timeout=3)

        try:
            with (
                patch("idea_bot.__main__.load_settings", return_value=settings),
                patch("idea_bot.__main__.build_application", return_value=nullcontext(application)),
                patch("idea_bot.__main__.run_polling", side_effect=lambda app: asyncio.run(run_with_timeout(app))),
                patch.object(HTTPXRequest, "do_request", new=telegram_request),
                patch.object(SemanticSearch, "refresh", side_effect=refresh_in_background),
                patch.object(
                    OllamaIdeaModel, "propose_title", side_effect=TitleModelError("Модель недоступна.")
                ),
                self.assertLogs("idea_bot", level="INFO"),
            ):
                main()
        finally:
            allow_refresh_finish.set()

        self.assertEqual(replies, [f"Сохранено: <code>{idea}.md</code>" for idea in ideas])
        self.assertEqual(
            {path.name: path.read_text(encoding="utf-8") for path in notes.iterdir()},
            {f"{idea}.md": idea for idea in ideas},
        )
