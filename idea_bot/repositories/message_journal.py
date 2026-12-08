import os
from collections.abc import Iterator
from contextlib import suppress
from hashlib import sha256
from pathlib import Path

from psycopg import Connection

from idea_bot.repositories.postgres import PostgresDatabase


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
                self._mark_saved(connection, source_id)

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
                        self._mark_saved(connection, source_id)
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
    def _mark_saved(connection: Connection, source_id: str) -> None:
        """Подтверждает публикацию файла в журнале."""
        connection.execute("UPDATE idea_messages SET saved = true WHERE source_id = %s", (source_id,))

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
