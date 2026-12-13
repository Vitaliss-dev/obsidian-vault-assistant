import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from telegram.error import InvalidToken
from telegram.ext import Application

from idea_bot.config import Settings, load_host_vault_path, load_settings
from idea_bot.embedding_runtime import open_embedding_model
from idea_bot.handlers.polling import run_polling
from idea_bot.handlers.save_idea import save_idea_handlers
from idea_bot.repositories.drafts import PostgresDraftStore
from idea_bot.repositories.markdown import MarkdownRepository
from idea_bot.repositories.message_journal import MessageJournal
from idea_bot.repositories.obsidian import ObsidianRepository
from idea_bot.repositories.postgres import PostgresDatabase
from idea_bot.repositories.vector_index import PostgresVectorIndex
from idea_bot.services.drafts import DraftService
from idea_bot.services.idea_workflow import IdeaWorkflow
from idea_bot.services.index_refresh import IndexRefreshWorker
from idea_bot.services.note_search import NoteSearch, NoteSearchResult, SearchRequest
from idea_bot.services.ollama_intent import OllamaIdeaModel
from idea_bot.services.semantic_search import IndexingError, RefreshStats, SemanticSearch
from idea_bot.services.transcribe_voice import WhisperTranscriber


_LOGGER = logging.getLogger("idea_bot")


@contextmanager
def build_application(settings: Settings) -> Iterator[Application]:
    """Собирает приложение и освобождает соединения с БД при остановке."""
    database = PostgresDatabase(settings.database_url)
    index = PostgresVectorIndex(database)
    sources = ObsidianRepository(settings.vault_path, host_path=load_host_vault_path())
    model = OllamaIdeaModel(settings.ollama_base_url, settings.ollama_model)

    def refresh_index(should_stop: Callable[[], bool]) -> RefreshStats | None:
        """Сверяет хранилище из фонового потока."""
        with open_embedding_model(settings.embeddings, settings.ollama_base_url) as embeddings:
            return SemanticSearch(index, embeddings).refresh(sources, should_stop=should_stop)

    def find_notes(request: SearchRequest) -> NoteSearchResult:
        """Ищет источники с тем же провайдером и хранилищем, что использует сверка."""
        pending = worker.pending(exclude_path=request.exclude_path)
        try:
            with open_embedding_model(settings.embeddings, settings.ollama_base_url, timeout=8.0) as embeddings:
                result = NoteSearch(SemanticSearch(index, embeddings), sources, model.review_evidence).run(request)
        except IndexingError as error:
            result = NoteSearchResult(kind="unavailable", detail=str(error))
        if pending and result.kind != "needs_query":
            notice = "Индекс ещё обновляется. Повтори поиск после сверки."
            kind = "unavailable" if result.kind == "empty" else result.kind
            return result.model_copy(update={"kind": kind, "detail": f"{notice} {result.detail}".rstrip()})
        return result

    worker = IndexRefreshWorker(refresh_index)

    async def on_start(_application: Application) -> None:
        """Показывает готовность Telegram и запускает первый проход сверки."""
        _LOGGER.info("Подключение к Telegram установлено. Бот готов получать сообщения.")
        worker.start()

    with database.open_checkpointer() as checkpointer:
        application = (
            Application.builder().token(settings.bot_token).post_init(on_start).build()
        )
        journal = MessageJournal(database, settings.ideas_directory, vault=settings.vault_path)
        repository = MarkdownRepository(settings.ideas_directory, journal)
        transcriber = WhisperTranscriber(settings.whisper_model_directory)
        workflow = IdeaWorkflow(repository, model, checkpointer=checkpointer, search=find_notes)
        drafts = DraftService(
            repository, PostgresDraftStore(database), title_generator=model, vault=sources,
            compare=workflow.compare,
        )
        application.add_handlers(save_idea_handlers(
            settings.owner_id, workflow, transcriber, drafts, journal=journal, vault=settings.vault_path,
            vault_name=Path(Path(sources.vault_identity).name), refresh=worker.request_refresh,
        ))
        try:
            yield application
        finally:
            worker.stop()
            model.close()


def main() -> None:
    """Проверяет настройки и запускает получение сообщений из Telegram."""
    try:
        settings = load_settings()
    except ValueError as error:
        raise SystemExit(str(error)) from None

    def hide_invalid_token(record: logging.LogRecord) -> bool:
        """Скрывает запись об отклонении токена, чтобы не раскрыть его значение."""
        return not record.exc_info or not isinstance(record.exc_info[1], InvalidToken)

    log_handler = logging.StreamHandler()
    log_handler.addFilter(hide_invalid_token)
    logging.basicConfig(
        level=logging.WARNING,
        handlers=[log_handler],
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Записываем события приложения на уровне INFO без HTTP-запросов сторонних библиотек.
    _LOGGER.setLevel(logging.INFO)
    _LOGGER.info("Бот запускается.")

    try:
        with build_application(settings) as application:
            run_polling(application)
    except InvalidToken:
        raise SystemExit("Telegram отклонил токен бота. Проверьте TELEGRAM_BOT_TOKEN.") from None
    except OSError:
        raise SystemExit("Не удалось запустить бота с PostgreSQL. Проверьте DATABASE_URL и доступность базы.") from None

    _LOGGER.info("Бот остановлен.")


if __name__ == "__main__":
    main()
