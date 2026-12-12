from collections.abc import Iterator
from contextlib import contextmanager

from psycopg.types.json import Jsonb

from idea_bot.repositories.obsidian import NoteAddition
from idea_bot.repositories.postgres import PostgresDatabase
from idea_bot.services.drafts import Draft, DraftSelection, ReplyTarget
from idea_bot.services.note_search import NoteSearchResult


def _draft(row: tuple) -> Draft:
    """Восстанавливает черновик и результат поиска из PostgreSQL."""
    original, source_id, from_voice, revision, similar = row
    return Draft(original, source_id, from_voice, revision,
                 NoteSearchResult.model_validate(similar) if similar is not None else None)


class PostgresDraftStore:
    """Хранит версии идеи, закрытие черновика и привязки ответов в PostgreSQL."""

    def __init__(self, database: PostgresDatabase) -> None:
        """Принимает подключение к хранилищу черновиков."""
        self._database = database

    def prepare(self, draft_id: str, draft: Draft) -> Draft | None:
        """Один раз сохраняет показанные владельцу версии."""
        with self._database.connect() as connection, connection.transaction():
            connection.execute(
                """INSERT INTO idea_drafts (id, source_id, original, revision, from_voice, comparison)
                   VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING""",
                (draft_id, draft.source_id, draft.original, draft.revision, draft.from_voice,
                 Jsonb(draft.similar.model_dump(mode="json")) if draft.similar is not None else None),
            )
            row = connection.execute(
                """SELECT original, source_id, from_voice, revision, comparison FROM idea_drafts
                   WHERE id = %s AND NOT closed""",
                (draft_id,),
            ).fetchone()
            return _draft(row) if row is not None else None

    @contextmanager
    def select(self, draft_id: str, scope: str) -> Iterator[DraftSelection | None]:
        """Блокирует открытый черновик до завершения выбора или ошибки записи."""
        with self._database.connect() as connection, connection.transaction():
            connection.execute("SELECT pg_advisory_xact_lock(928701, 3)")
            row = connection.execute(
                """SELECT original, source_id, from_voice, revision, comparison, addition FROM idea_drafts
                   WHERE id = %s AND NOT closed AND starts_with(source_id, %s) FOR UPDATE""",
                (draft_id, f"{scope}:"),
            ).fetchone()
            selection = None
            if row is not None:
                selection = DraftSelection(
                    _draft(row[:5]), addition=NoteAddition.model_validate(row[5]) if row[5] is not None else None,
                )
            yield selection
            if selection is not None:
                similar = selection.draft.similar
                addition = selection.addition
                connection.execute(
                    "UPDATE idea_drafts SET closed = %s, comparison = %s, addition = %s WHERE id = %s",
                    (selection.closed, Jsonb(similar.model_dump(mode="json")) if similar is not None else None,
                     Jsonb(addition.model_dump(mode="json")) if addition is not None else None, draft_id),
                )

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
