from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from os.path import normpath
from pathlib import Path, PurePosixPath
from stat import S_ISREG
from typing import Literal


_EXCLUDED_DIRECTORIES = {".git", ".obsidian", ".trash"}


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
        if relative.is_absolute() or ".." in relative.parts or relative.suffix.casefold() != ".md":
            return False
        candidate = self._root / relative
        try:
            return candidate.resolve(strict=True) == candidate and candidate.is_file()
        except (OSError, RuntimeError):
            return False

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
