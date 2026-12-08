from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from postgres_fixture import test_database

from idea_bot.repositories.markdown import MarkdownRepository
from idea_bot.repositories.message_journal import MessageJournal
from idea_bot.repositories.postgres import PostgresDatabase
from idea_bot.services.save_idea import save_idea


class MessageJournalTest(TestCase):
    def setUp(self) -> None:
        """Создаёт временное хранилище Markdown и задаёт путь к журналу."""
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.notes = root / "Заметки"
        self.notes.mkdir()
        self.database = PostgresDatabase(self.enterContext(test_database()))
        with self.database.open_checkpointer():
            pass

    def _save(self, source_id: str, text: str = "Идея с телефона") -> Path:
        """Открывает новый экземпляр репозитория для каждой попытки."""
        repository = MarkdownRepository(self.notes, MessageJournal(self.database, self.notes))
        return save_idea(text, repository, source_id=source_id)

    def test_concurrent_delivery_keeps_one_note_per_message(self) -> None:
        """Проверяет гонку повторов и отдельную заметку для нового сообщения."""
        with ThreadPoolExecutor(max_workers=4) as workers:
            paths = list(workers.map(self._save, ["123:42:10"] * 4))

        original = self.notes / "Идея с телефона.md"
        self.assertEqual(paths, [original] * 4)
        other = self._save("123:42:11")
        self.assertEqual(other, self.notes / "Идея с телефона-2.md")
        self.assertEqual(set(self.notes.iterdir()), {original, other})

    def test_recovers_note_published_before_interruption(self) -> None:
        """Восстанавливает запись после остановки между появлением файла и фиксацией."""
        publish = Path.hardlink_to

        def stop_after_publish(path: Path, target: Path) -> None:
            """Публикует заметку и имитирует внезапную остановку приложения."""
            publish(path, target)
            raise SystemExit("Имитация остановки приложения")

        with patch.object(Path, "hardlink_to", new=stop_after_publish):
            with self.assertRaises(SystemExit):
                self._save("123:42:10")

        note = self.notes / "Идея с телефона.md"
        self.assertEqual(note.read_text(encoding="utf-8"), "Идея с телефона")
        self.assertEqual(self._save("123:42:10", "Повтор после перезапуска"), note)
        self.assertEqual(note.read_text(encoding="utf-8"), "Идея с телефона")
        self.assertEqual(list(self.notes.iterdir()), [note])
