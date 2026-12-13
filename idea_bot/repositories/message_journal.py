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

    def __init__(self, database: PostgresDatabase, directory: Path, *, vault: Path | None = None) -> None:
        """Принимает PostgreSQL и папку заметок текущего процесса."""
        self._database = database
        self._directory = directory
        self._vault = (vault or directory.parent).resolve()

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

    def _mark_saved(self, connection: Connection, source_id: str, pending: Path) -> None:
        """Подтверждает публикацию и закрепляет идентичность созданного файла."""
        identity = self._identity_path(source_id)
        if identity.resolve() == identity:
            try:
                identity.parent.mkdir(mode=0o700, exist_ok=True)
                os.link(pending, identity, follow_symlinks=False)
            except OSError:
                # Сохранённая заметка доступна даже на томе без связи с корнем хранилища.
                # Без проверяемой идентичности отмена будет недоступна.
                pass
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
            if not cancelled:
                if vault is None or Path(filename).name != filename:
                    return False
                trash = self._trash_path(vault.resolve(strict=True), source_id, filename)
                if not self._recognize_trash(trash, source_id):
                    return False
                self._mark_cancelled(connection, source_id)
        self._release_identity(source_id)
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
        result = self._undo(source_id, vault, token)
        if result.kind in ("trashed", "cancelled"):
            self._release_identity(source_id)
        return result

    def _undo(self, source_id: str, vault: Path, token: str | None) -> UndoCreation:
        """Переносит проверенный файл и фиксирует отмену в PostgreSQL."""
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
            if self._recognize_trash(trash, source_id):
                # Перенос мог завершиться до фиксации статуса в базе.
                self._mark_cancelled(connection, source_id)
                return UndoCreation("trashed", path)
            if trash.is_file() and self._matches_identity(trash, source_id):
                return self._restore_for_confirmation(trash, path)
            if not self._matches_identity(path, source_id):
                return UndoCreation("unavailable")
            digest = sha256(path.read_bytes()).hexdigest()
            if (token is None and digest != original) or (token is not None and digest[:12] != token):
                return UndoCreation("confirm", path, digest[:12])
            trash.parent.mkdir(parents=True, exist_ok=True)
            if trash.resolve() != trash or os.path.lexists(trash):
                return UndoCreation("unavailable")
            current = sha256(path.read_bytes()).hexdigest()
            if not self._matches_identity(path, source_id):
                return UndoCreation("unavailable")
            if current != digest:
                return UndoCreation("confirm", path, current[:12])
            # Сохраняем согласованную версию до переноса для восстановления после остановки.
            self._write_pending(self._approval_path(trash), current.encode("ascii"))
            path.rename(trash)
            if not self._matches_identity(trash, source_id):
                self._restore_from_trash(trash, path)
                return UndoCreation("unavailable")
            if sha256(trash.read_bytes()).hexdigest() != current:
                return self._restore_for_confirmation(trash, path)
            self._mark_cancelled(connection, source_id)
            return UndoCreation("trashed", path)

    def _restore_for_confirmation(self, trash: Path, path: Path) -> UndoCreation:
        """Возвращает изменённый файл и предлагает подтвердить актуальную версию."""
        if not self._restore_from_trash(trash, path):
            return UndoCreation("unavailable")
        return UndoCreation("confirm", path, sha256(path.read_bytes()).hexdigest()[:12])

    @staticmethod
    def _restore_from_trash(trash: Path, path: Path) -> bool:
        """Возвращает файл из корзины без перезаписи того, что появилось по пути."""
        try:
            os.link(trash, path, follow_symlinks=False)
        except FileExistsError:
            if path.is_symlink() or not MessageJournal._is_same_file(path, trash):
                return False
        trash.unlink()
        return True

    @staticmethod
    def _approval_path(trash: Path) -> Path:
        """Возвращает служебный файл с согласованным хешем переноса."""
        return trash.with_name(".approved-sha256")

    @staticmethod
    def _mark_cancelled(connection: Connection, source_id: str) -> None:
        """Фиксирует отмену и сохраняет защиту от повторного создания."""
        connection.execute("UPDATE idea_messages SET cancelled = true WHERE source_id = %s", (source_id,))

    @staticmethod
    def _trash_path(vault: Path, source_id: str, filename: str) -> Path:
        """Находит постоянное место записи в корзине выбранного хранилища."""
        return vault / ".trash" / "idea-bot" / sha256(source_id.encode()).hexdigest() / filename

    def _identity_path(self, source_id: str) -> Path:
        """Возвращает скрытую жёсткую ссылку, сохраняющую идентичность файла."""
        return self._vault / ".idea-bot" / sha256(source_id.encode()).hexdigest()

    def _release_identity(self, source_id: str) -> None:
        """Удаляет скрытую ссылку после фиксации отмены, сохраняя файл в корзине."""
        identity = self._identity_path(source_id)
        with suppress(OSError):
            if identity.resolve() == identity:
                identity.unlink(missing_ok=True)

    def _matches_identity(self, path: Path, source_id: str) -> bool:
        """Проверяет, что по этому пути по-прежнему находится созданный файл."""
        identity = self._identity_path(source_id)
        return (
            path.resolve() == path and identity.resolve() == identity
            and path.is_file() and self._is_same_file(path, identity)
        )

    def _recognize_trash(self, trash: Path, source_id: str) -> bool:
        """Восстанавливает завершённый перенос и поддерживает старые записи корзины."""
        if trash.resolve() != trash or not trash.is_file():
            return False
        approval = self._approval_path(trash)
        if os.path.lexists(approval):
            return (
                approval.resolve() == approval and self._matches_identity(trash, source_id)
                and approval.read_bytes() == sha256(trash.read_bytes()).hexdigest().encode("ascii")
            )
        return (
            self._matches_identity(trash, source_id) or not os.path.lexists(self._identity_path(source_id))
        )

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
