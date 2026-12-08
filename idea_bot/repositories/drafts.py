from collections.abc import Iterator
from contextlib import contextmanager

from idea_bot.repositories.postgres import PostgresDatabase
from idea_bot.services.drafts import Draft, DraftSelection, ReplyTarget


class PostgresDraftStore:
    """Хранит версии идеи, закрытие черновика и привязки ответов в PostgreSQL."""

    def __init__(self, database: PostgresDatabase) -> None:
        """Принимает подключение к хранилищу черновиков."""
        self._database = database

    def prepare(self, draft_id: str, draft: Draft) -> Draft | None:
        """Один раз сохраняет показанные владельцу версии."""
        with self._database.connect() as connection, connection.transaction():
            connection.execute(
                """INSERT INTO idea_drafts (id, source_id, original, revision, from_voice)
                   VALUES (%s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING""",
                (draft_id, draft.source_id, draft.original, draft.revision, draft.from_voice),
            )
            row = connection.execute(
                """SELECT original, source_id, from_voice, revision FROM idea_drafts
                   WHERE id = %s AND NOT closed""",
                (draft_id,),
            ).fetchone()
            return Draft(*row) if row is not None else None

    @contextmanager
    def select(self, draft_id: str, scope: str) -> Iterator[DraftSelection | None]:
        """Блокирует открытый черновик до завершения выбора или ошибки записи."""
        with self._database.connect() as connection, connection.transaction():
            row = connection.execute(
                """SELECT original, source_id, from_voice, revision FROM idea_drafts
                   WHERE id = %s AND NOT closed AND starts_with(source_id, %s) FOR UPDATE""",
                (draft_id, f"{scope}:"),
            ).fetchone()
            selection = DraftSelection(Draft(*row)) if row is not None else None
            yield selection
            if selection is not None and selection.closed:
                connection.execute("UPDATE idea_drafts SET closed = true WHERE id = %s", (draft_id,))

    def bind_reply(self, scope: str, message_id: int, source_id: str) -> None:
        """Сохраняет привязку сообщения бота в пределах конкретного чата."""
        with self._database.connect() as connection:
            connection.execute(
                """INSERT INTO idea_prompts (scope, message_id, source_id) VALUES (%s, %s, %s)
                   ON CONFLICT (scope, message_id) DO NOTHING""",
                (scope, message_id, source_id),
            )

    def find_reply(self, scope: str, message_id: int) -> ReplyTarget | None:
        """Находит источник ответа и состояние связанного черновика."""
        with self._database.connect() as connection:
            row = connection.execute(
                """SELECT p.source_id, coalesce(d.closed, false)
                   FROM idea_prompts p LEFT JOIN idea_drafts d USING (source_id)
                   WHERE p.scope = %s AND p.message_id = %s""",
                (scope, message_id),
            ).fetchone()
            return ReplyTarget(*row) if row is not None else None
