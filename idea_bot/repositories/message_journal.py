import os
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from psycopg import Connection

from idea_bot.repositories.postgres import PostgresDatabase


@dataclass(frozen=True, slots=True)
class UndoCreation:
    """Возвращает состояние отмены и версию файла для подтверждения."""

    kind: Literal["trashed", "cancelled", "confirm", "unavailable"]
    path: Path | None = None
    token: str | None = None


class MessageJournal:
    """Связывает входящее сообщение с одной Markdown-заметкой на диске."""

    def __init__(self, database: PostgresDatabase, directory: Path) -> None:
        """Принимает PostgreSQL и папку заметок текущего процесса."""
        self._database = database
        self._directory = directory

    def save_once(self, source_id: str, paths: Iterator[Path], content: bytes) -> Path:
        """Возвращает путь предыдущей записи или сохраняет заметку один раз."""
        with self._database.connect() as connection:
            return self._save(connection, source_id, paths, content)

    def find_published(self, source_id: str) -> Path | None:
        """Находит опубликованную заметку, в том числе после остановки до фиксации."""
        with self._database.connect() as connection, connection.transaction():
            connection.execute("SELECT pg_advisory_xact_lock(928701, 1)")
            record = self._find(connection, source_id)
            if record is None:
                return None
            path = self._directory / record[0]
            pending = self._pending_path(path, source_id)
            if not record[1]:
                if not self._is_same_file(path, pending):
                    return None
                self._mark_saved(connection, source_id, pending)

        with suppress(OSError):
            pending.unlink(missing_ok=True)
        return path

    def _save(
        self, connection: Connection, source_id: str, paths: Iterator[Path], content: bytes
    ) -> Path:
        """Сначала закрепляет имя в журнале, затем публикует полностью записанный файл."""
        while True:
            with connection.transaction():
                # Резервирование имени и публикация файла сериализуются между процессами.
                connection.execute("SELECT pg_advisory_xact_lock(928701, 1)")
                record = self._find(connection, source_id)
                if record is not None:
                    path = self._directory / record[0]
                    pending = self._pending_path(path, source_id)
                    if record[1]:
                        break

                    if not os.path.lexists(path):
                        self._write_pending(pending, content)
                        try:
                            path.hardlink_to(pending)
                        except FileExistsError:
                            continue

                    # После остановки между публикацией и фиксацией обе записи указывают на один файл.
                    if self._is_same_file(path, pending):
                        self._mark_saved(connection, source_id, pending)
                        break

                for candidate in paths:
                    if os.path.lexists(candidate):
                        continue
                    reserved = connection.execute(
                        "SELECT 1 FROM idea_messages WHERE filename = %s AND NOT saved",
                        (candidate.name,),
                    ).fetchone()
                    if reserved is None:
                        connection.execute(
                            """INSERT INTO idea_messages (source_id, filename) VALUES (%s, %s)
                               ON CONFLICT (source_id) DO UPDATE SET filename = excluded.filename""",
                            (source_id, candidate.name),
                        )
                        break

        with suppress(OSError):
            pending.unlink(missing_ok=True)
        return path

    @staticmethod
    def _find(connection: Connection, source_id: str) -> tuple[str, bool] | None:
        """Читает имя файла и признак завершённой записи."""
        return connection.execute(
            "SELECT filename, saved FROM idea_messages WHERE source_id = %s", (source_id,)
        ).fetchone()

    @staticmethod
    def _mark_saved(connection: Connection, source_id: str, pending: Path) -> None:
        """Подтверждает публикацию файла в журнале."""
        connection.execute(
            """UPDATE idea_messages SET saved = true, original_sha256 = %s, published_at = clock_timestamp()
               WHERE source_id = %s""",
            (sha256(pending.read_bytes()).hexdigest(), source_id),
        )

    def creation_cancelled(self, source_id: str, *, vault: Path | None = None) -> bool:
        """Находит статус отмены, в том числе при повторной доставке команды."""
        with self._database.connect() as connection, connection.transaction():
            connection.execute("SELECT pg_advisory_xact_lock(928701, 1)")
            row = connection.execute(
                "SELECT filename, cancelled FROM idea_messages WHERE source_id = %s AND saved", (source_id,),
            ).fetchone()
            if row is None:
                return False
            filename, cancelled = row
            if cancelled or vault is None or Path(filename).name != filename:
                return cancelled
            trash = self._trash_path(vault.resolve(strict=True), source_id, filename)
            if trash.resolve() != trash or not trash.is_file():
                return False
            self._mark_cancelled(connection, source_id)
            return True

    def bind_latest_creation(self, scope: str, request_id: str) -> str | None:
        """Закрепляет последнюю запись за просьбой, чтобы повтор не затронул другую заметку."""
        with self._database.connect() as connection, connection.transaction():
            connection.execute("SELECT pg_advisory_xact_lock(928701, 1)")
            connection.execute(
                """INSERT INTO idea_undo_requests (request_id, source_id) VALUES (%s, (
                       SELECT source_id FROM idea_messages
                       WHERE saved AND NOT cancelled AND starts_with(source_id, %s)
                       ORDER BY published_at DESC NULLS LAST, length(source_id) DESC, source_id DESC LIMIT 1
                   )) ON CONFLICT (request_id) DO NOTHING""",
                (request_id, f"{scope}:"),
            )
            row = connection.execute(
                "SELECT source_id FROM idea_undo_requests WHERE request_id = %s", (request_id,),
            ).fetchone()
            return row[0] if row is not None else None

    def undo_creation(self, source_id: str, vault: Path, token: str | None = None) -> UndoCreation:
        """Перемещает конкретную созданную ботом заметку в корзину после проверки версии."""
        vault = vault.resolve(strict=True)
        with self._database.connect() as connection, connection.transaction():
            connection.execute("SELECT pg_advisory_xact_lock(928701, 3)")
            connection.execute("SELECT pg_advisory_xact_lock(928701, 1)")
            row = connection.execute(
                """SELECT filename, original_sha256, cancelled FROM idea_messages WHERE source_id = %s AND saved""",
                (source_id,),
            ).fetchone()
            if row is None:
                return UndoCreation("unavailable")
            filename, original, cancelled = row
            directory = self._directory.resolve()
            if Path(filename).name != filename or not directory.is_relative_to(vault):
                return UndoCreation("unavailable")
            path = directory / filename
            trash = self._trash_path(vault, source_id, filename)
            if cancelled:
                return UndoCreation("cancelled", path)
            if trash.resolve() != trash:
                return UndoCreation("unavailable")
            if trash.is_file():
                # Перенос мог завершиться до фиксации статуса в базе.
                self._mark_cancelled(connection, source_id)
                return UndoCreation("trashed", path)
            if not path.is_file() or path.resolve() != path:
                return UndoCreation("unavailable")
            digest = sha256(path.read_bytes()).hexdigest()
            if (token is None and digest != original) or (token is not None and digest[:12] != token):
                return UndoCreation("confirm", path, digest[:12])
            trash.parent.mkdir(parents=True, exist_ok=True)
            if trash.resolve() != trash or os.path.lexists(trash):
                return UndoCreation("unavailable")
            current = sha256(path.read_bytes()).hexdigest()
            if current != digest:
                return UndoCreation("confirm", path, current[:12])
            path.rename(trash)
            self._mark_cancelled(connection, source_id)
            return UndoCreation("trashed", path)

    @staticmethod
    def _mark_cancelled(connection: Connection, source_id: str) -> None:
        """Фиксирует отмену и сохраняет защиту от повторного создания."""
        connection.execute("UPDATE idea_messages SET cancelled = true WHERE source_id = %s", (source_id,))

    @staticmethod
    def _trash_path(vault: Path, source_id: str, filename: str) -> Path:
        """Находит постоянное место записи в корзине выбранного хранилища."""
        return vault / ".trash" / "idea-bot" / sha256(source_id.encode()).hexdigest() / filename

    @staticmethod
    def _pending_path(path: Path, source_id: str) -> Path:
        """Строит имя временного файла для исходного сообщения."""
        return path.with_name(f".idea-bot-{sha256(source_id.encode()).hexdigest()}.tmp")

    @staticmethod
    def _write_pending(path: Path, content: bytes) -> None:
        """Готовит файл до публикации и удаляет его при ошибке записи."""
        path.unlink(missing_ok=True)
        try:
            with path.open("xb") as file:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())
        except BaseException:
            with suppress(OSError):
                path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _is_same_file(path: Path, pending: Path) -> bool:
        """Проверяет, что заметка опубликована из временного файла этого сообщения."""
        try:
            return path.samefile(pending)
        except FileNotFoundError:
            return False
