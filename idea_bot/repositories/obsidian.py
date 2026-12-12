import os
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from os.path import normpath
from pathlib import Path, PurePosixPath
from stat import S_IMODE, S_ISREG
from tempfile import NamedTemporaryFile
from typing import Literal
from urllib.parse import quote, urlencode
from uuid import uuid4

from pydantic import BaseModel


_EXCLUDED_DIRECTORIES = {".git", ".obsidian", ".trash"}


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
        """Атомарно дописывает показанный текст, пока исходная версия совпадает."""
        if not self.has_markdown(addition.path):
            return False
        target = self._root / addition.path
        content = target.read_bytes()
        current = sha256(content).hexdigest()
        if current == addition.after:
            return True
        if current != addition.before:
            return False
        mode = S_IMODE(target.stat().st_mode)
        with NamedTemporaryFile(dir=target.parent, prefix=".idea-bot-", delete=False) as pending:
            temporary = Path(pending.name)
            try:
                pending.write(content + self._addition_bytes(content, addition.text))
                os.fchmod(pending.fileno(), mode)
                pending.flush()
                os.fsync(pending.fileno())
                if not self.has_markdown(addition.path) or sha256(target.read_bytes()).hexdigest() != current:
                    return False
                temporary.replace(target)
                return True
            finally:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)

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
            try:
                content = (self._root / path).read_bytes()
                if b"\0" in content:
                    yield VaultReadIssue(path, "nul")
                else:
                    yield MarkdownSource(path, content.decode("utf-8-sig"), sha256(content).hexdigest())
            except UnicodeDecodeError:
                yield VaultReadIssue(path, "encoding")
            except OSError:
                yield VaultReadIssue(path, "read")
