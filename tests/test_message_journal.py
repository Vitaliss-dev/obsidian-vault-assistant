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

    def test_undo_rejects_replacement_with_identical_content(self) -> None:
        """Совпадение имени и хеша при подмене файла не даёт права на перенос."""
        source_id = "123:42:12"
        note = self._save(source_id)
        moved = self.notes / "Другое имя.md"
        note.rename(moved)
        note.write_bytes(moved.read_bytes())
        journal = MessageJournal(self.database, self.notes)

        self.assertEqual(journal.undo_creation(source_id, self.notes.parent).kind, "unavailable")
        self.assertEqual(note.read_bytes(), moved.read_bytes())
        self.assertFalse((self.notes.parent / ".trash").exists())

    def test_undo_requires_confirmation_for_edit_immediately_before_rename(self) -> None:
        """Правка в том же файле непосредственно перед переносом требует согласия."""
        source_id = "123:42:15"
        note = self._save(source_id)
        rename = Path.rename
        edited = "Поздняя правка редактора."

        def editor_before_rename(path, target):
            path.write_text(edited)
            return rename(path, target)

        journal = MessageJournal(self.database, self.notes)
        with patch.object(Path, "rename", new=editor_before_rename):
            prompt = journal.undo_creation(source_id, self.notes.parent)
        self.assertEqual(prompt.kind, "confirm")
        self.assertEqual(note.read_text(), edited)
        self.assertFalse(journal.creation_cancelled(source_id, vault=self.notes.parent))
        self.assertEqual(journal.undo_creation(source_id, self.notes.parent, token=prompt.token).kind, "trashed")
        trashed, = (self.notes.parent / ".trash").rglob("*.md")
        self.assertEqual(trashed.read_text(), edited)

    def test_undo_recovers_unapproved_trash_after_interruption(self) -> None:
        """После сбоя между переносом и проверкой возвращает неподтверждённую версию."""
        source_id = "123:42:16"
        note = self._save(source_id)
        rename = Path.rename
        edited = "Поздняя правка перед сбоем."

        def editor_then_stop(path, target):
            path.write_text(edited)
            rename(path, target)
            raise OSError("Имитация остановки после переноса.")

        journal = MessageJournal(self.database, self.notes)
        with patch.object(Path, "rename", new=editor_then_stop):
            with self.assertRaises(OSError):
                journal.undo_creation(source_id, self.notes.parent)
        self.assertFalse(note.exists())
        self.assertFalse(journal.creation_cancelled(source_id, vault=self.notes.parent))
        recovered = journal.undo_creation(source_id, self.notes.parent)
        self.assertEqual(recovered.kind, "confirm")
        self.assertEqual(note.read_text(), edited)

    def test_undo_rejects_a_legacy_note_without_identity(self) -> None:
        """Старый журнал с одним хешем не разрешает перенос файла."""
        source_id = "123:42:13"
        note = self._save(source_id)
        identity, = (self.notes.parent / ".idea-bot").iterdir()
        identity.unlink()
        journal = MessageJournal(self.database, self.notes)

        self.assertEqual(journal.undo_creation(source_id, self.notes.parent).kind, "unavailable")
        self.assertTrue(note.is_file())

    def test_undo_restores_replacement_that_appears_at_rename(self) -> None:
        """Проверяет идентичность перемещённого файла и возвращает файл-замену."""
        source_id = "123:42:14"
        note = self._save(source_id)
        moved = self.notes / "Другое имя.md"
        rename = Path.rename

        def editor_before_rename(path, target):
            rename(path, moved)
            path.write_bytes(moved.read_bytes())
            return rename(path, target)

        journal = MessageJournal(self.database, self.notes)
        with patch.object(Path, "rename", new=editor_before_rename):
            self.assertEqual(journal.undo_creation(source_id, self.notes.parent).kind, "unavailable")
        self.assertFalse(note.samefile(moved))
        self.assertEqual(note.read_bytes(), moved.read_bytes())
        self.assertFalse(list((self.notes.parent / ".trash").rglob("*.md")))
