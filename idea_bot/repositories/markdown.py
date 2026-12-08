import re
from collections.abc import Iterator
from itertools import count
from pathlib import Path

from idea_bot.repositories.message_journal import MessageJournal


class MarkdownRepository:
    """Хранит идеи в отдельных Markdown-файлах в заданной папке."""

    def __init__(self, directory: Path, journal: MessageJournal | None = None) -> None:
        """Принимает папку заметок и журнал для записей из входящих сообщений."""
        self.directory = directory
        self.journal = journal

    def save(self, title: str, text: str, *, source_id: str | None = None) -> Path:
        """Записывает текст в UTF-8 и возвращает путь к созданному Markdown-файлу.

        При заданном идентификаторе повторная доставка возвращает прежний путь.
        """
        paths = self._candidate_paths(title)
        content = text.encode("utf-8")
        if source_id is not None:
            if self.journal is None:
                raise OSError("Журнал записи сообщений не настроен.")
            return self.journal.save_once(source_id, paths, content)

        for path in paths:
            try:
                note = path.open("xb")
            except FileExistsError:
                continue

            try:
                with note as file:
                    file.write(content)
            except BaseException:
                path.unlink(missing_ok=True)
                raise

            return path

    def find_published(self, source_id: str) -> Path | None:
        """Возвращает путь к заметке, уже опубликованной для этого сообщения."""
        if self.journal is None:
            return None
        return self.journal.find_published(source_id)

    def _candidate_paths(self, title: str) -> Iterator[Path]:
        """Предлагает имя из заголовка и имена с суффиксами на случай совпадений."""
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", title)
        # Оставляем запас под суффикс и расширение в пределах лимита имени файла.
        stem = stem.encode("utf-8")[:200].decode("utf-8", errors="ignore")
        stem = stem.strip(" .") or "Идея"

        for number in count(1):
            suffix = "" if number == 1 else f"-{number}"
            yield self.directory / f"{stem}{suffix}.md"
