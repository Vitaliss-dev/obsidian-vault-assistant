import os
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from os.path import normpath
from pathlib import Path, PurePosixPath
from stat import S_ISREG
from typing import Literal
from urllib.parse import quote, urlencode
from uuid import uuid4

from pydantic import BaseModel


_EXCLUDED_DIRECTORIES = {".git", ".obsidian", ".trash", ".idea-bot"}


def obsidian_uri(vault: Path, relative_path: str) -> str:
    """Формирует ссылку Obsidian по пути или имени открытого хранилища."""
    if vault.is_absolute():
        target = {"path": (vault / relative_path).as_posix()}
    else:
        target = {"vault": vault.name, "file": relative_path}
    return "obsidian://open?" + urlencode(target, quote_via=quote)


@dataclass(frozen=True, slots=True)
class MarkdownSource:
    """Содержит относительный путь, текст и хеш исходных байтов заметки."""

    path: str
    text: str
    content_sha256: str


@dataclass(frozen=True, slots=True)
class VaultReadIssue:
    """Описывает файл или папку, которые не удалось прочитать."""

    path: str
    reason: Literal["read", "encoding", "directory", "nul"]


class NoteAddition(BaseModel):
    """Фиксирует целевой файл, показанный текст и ожидаемые версии файла."""

    token: str
    path: str
    text: str
    before: str
    after: str


class ObsidianRepository:
    """Читает Markdown во всех рабочих папках выбранного хранилища."""

    def __init__(self, vault_path: Path, *, host_path: Path | None = None) -> None:
        """Проверяет доступность корневой папки хранилища."""
        try:
            root = vault_path.expanduser().resolve(strict=True)
        except (OSError, RuntimeError):
            raise ValueError("Укажите существующую папку хранилища Obsidian.") from None
        if not root.is_dir():
            raise ValueError("Укажите существующую папку хранилища Obsidian.")
        self._root = root
        self.vault_identity = normpath(host_path) if host_path is not None else str(root)

    def has_markdown(self, path: str) -> bool:
        """Проверяет, что ссылка из индекса указывает на существующую заметку внутри хранилища."""
        relative = PurePosixPath(path)
        if (
            relative.is_absolute() or ".." in relative.parts or relative.suffix.casefold() != ".md"
            or any(part.casefold() in _EXCLUDED_DIRECTORIES for part in relative.parts[:-1])
        ):
            return False
        candidate = self._root / relative
        try:
            return candidate.resolve(strict=True) == candidate and candidate.is_file()
        except (OSError, RuntimeError):
            return False

    def prepare_addition(self, path: str, text: str) -> NoteAddition | None:
        """Готовит дополнение к текущей версии заметки."""
        if not self.has_markdown(path):
            return None
        content = (self._root / path).read_bytes()
        try:
            content.decode("utf-8-sig")
        except UnicodeDecodeError:
            return None
        if b"\0" in content:
            return None
        return NoteAddition(
            token=uuid4().hex[:12], path=path, text=text,
            before=sha256(content).hexdigest(),
            after=sha256(content + self._addition_bytes(content, text)).hexdigest(),
        )

    def addition_applied(self, addition: NoteAddition) -> bool:
        """Узнаёт уже опубликованное дополнение после прерванной записи."""
        return self.has_markdown(addition.path) and sha256(
            (self._root / addition.path).read_bytes()
        ).hexdigest() == addition.after

    def apply_addition(self, addition: NoteAddition) -> bool:
        """Добавляет подтверждённый текст в конец открытого файла без его замены."""
        if not self.has_markdown(addition.path):
            return False
        target = self._root / addition.path
        try:
            descriptor = os.open(target, os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return False
        with os.fdopen(descriptor, "rb") as note:
            opened = os.fstat(descriptor)
            if not S_ISREG(opened.st_mode):
                return False
            content = note.read()
            current = sha256(content).hexdigest()
            if not self._same_version(target, opened):
                return False
            if current != addition.before:
                return current == addition.after
            suffix = self._addition_bytes(content, addition.text)
            # O_APPEND сохраняет правку до записи. Позиция дескриптора отмечает конец именно нашей операции.
            written = os.write(descriptor, suffix)
            end = os.lseek(descriptor, 0, os.SEEK_CUR)
            try:
                if written != len(suffix):
                    raise OSError("Не удалось полностью дописать фрагмент заметки.")
                os.fsync(descriptor)
                try:
                    same_file = os.path.samestat(opened, target.stat(follow_symlinks=False))
                except FileNotFoundError:
                    same_file = False
            except OSError:
                self._rollback_append(descriptor, end, suffix[:written])
                raise
            if not same_file:
                self._rollback_append(descriptor, end, suffix)
            return same_file

    @staticmethod
    def _rollback_append(descriptor: int, end: int, written: bytes) -> None:
        """Убирает только известный хвост, оставляя байты редактора нетронутыми."""
        if not written:
            return
        start = end - len(written)
        version = os.fstat(descriptor)
        if (
            version.st_size != end
            or os.pread(descriptor, len(written), start) != written
            or not ObsidianRepository._version_matches(version, os.fstat(descriptor))
        ):
            raise OSError("Не удалось безопасно откатить дополнение после параллельной правки.")
        os.ftruncate(descriptor, start)
        os.fsync(descriptor)

    @staticmethod
    def _same_version(path: Path, opened: os.stat_result) -> bool:
        """Сверяет файл и метаданные версии перед добавлением текста."""
        try:
            current = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            return False
        return ObsidianRepository._version_matches(opened, current)

    @staticmethod
    def _version_matches(opened: os.stat_result, current: os.stat_result) -> bool:
        """Сравнивает идентичность, размер и признаки изменения файла."""
        return os.path.samestat(opened, current) and (
            opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns
        ) == (current.st_size, current.st_mtime_ns, current.st_ctime_ns)

    @staticmethod
    def _addition_bytes(content: bytes, text: str) -> bytes:
        """Отделяет дополнение пустой строкой и сохраняет формат переводов строк."""
        newline = b"\r\n" if b"\r\n" in content else b"\n"
        separator = b"" if not content or content.endswith(newline * 2) else (
            newline if content.endswith(newline) else newline * 2
        )
        return separator + newline.join(line.encode("utf-8") for line in text.strip().splitlines()) + newline

    def iter_paths(self) -> Iterator[str | VaultReadIssue]:
        """Перечисляет относительные пути Markdown и ошибки обхода."""
        directory_issues = []

        def remember_error(error: OSError) -> None:
            """Запоминает ошибку обхода папки."""
            path = Path(error.filename) if error.filename is not None else self._root
            directory_issues.append(VaultReadIssue(path.relative_to(self._root).as_posix(), "directory"))

        for directory, subdirectories, files in self._root.walk(on_error=remember_error):
            subdirectories[:] = sorted(
                name for name in subdirectories if name.casefold() not in _EXCLUDED_DIRECTORIES
            )
            for name in sorted(files):
                path = directory / name
                if path.suffix.casefold() != ".md":
                    continue
                relative = path.relative_to(self._root).as_posix()
                try:
                    if S_ISREG(path.stat(follow_symlinks=False).st_mode):
                        yield relative
                except OSError:
                    yield VaultReadIssue(relative, "read")
        yield from directory_issues

    def iter_markdown(self) -> Iterator[MarkdownSource | VaultReadIssue]:
        """Возвращает текст и хеш из одного чтения файла или сообщает об ошибке."""
        for path in self.iter_paths():
            if isinstance(path, VaultReadIssue):
                yield path
                continue
            yield self._read_markdown(path)

    def read_markdown(self, path: str) -> MarkdownSource | VaultReadIssue:
        """Читает актуальный источник по безопасному относительному пути."""
        if not self.has_markdown(path):
            return VaultReadIssue(path, "read")
        return self._read_markdown(path)

    def _read_markdown(self, path: str) -> MarkdownSource | VaultReadIssue:
        """Получает текст и хеш из одного чтения уже проверенного пути."""
        try:
            content = (self._root / path).read_bytes()
            if b"\0" in content:
                return VaultReadIssue(path, "nul")
            return MarkdownSource(path, content.decode("utf-8-sig"), sha256(content).hexdigest())
        except UnicodeDecodeError:
            return VaultReadIssue(path, "encoding")
        except OSError:
            return VaultReadIssue(path, "read")
