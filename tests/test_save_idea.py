from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from postgres_fixture import test_database

from idea_bot.repositories.drafts import PostgresDraftStore
from idea_bot.repositories.markdown import MarkdownRepository
from idea_bot.repositories.message_journal import MessageJournal
from idea_bot.repositories.postgres import PostgresDatabase
from idea_bot.services.drafts import Draft, DraftService
from idea_bot.services.save_idea import TitleGenerator, TitleRequest, TitleResult, save_idea


class SaveIdeaTest(TestCase):
    def test_saves_russian_ideas_with_the_same_title_without_overwriting(self) -> None:
        """Проверяет очистку имени и сохранение обеих заметок при совпадении имён."""
        first_text = "Создать вечный двигатель?\n\nПервая идея.\n"
        second_text = "Создать вечный двигатель？！ …\n\nВторая идея.\n"

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            repository = MarkdownRepository(folder)

            first_path = save_idea(first_text, repository)
            second_path = save_idea(second_text, repository)

            self.assertEqual(first_path, folder / "Создать вечный двигатель.md")
            self.assertEqual(second_path, folder / "Создать вечный двигатель-2.md")
            self.assertEqual(first_path.read_bytes().decode("utf-8"), first_text)
            self.assertEqual(second_path.read_bytes().decode("utf-8"), second_text)

    def test_voice_title_uses_first_sentence_or_first_line(self) -> None:
        """Проверяет первую фразу, первую строку и сохранение исходного текста."""
        samples = (
            ("Проплыть 1.5 км. Затем отдохнуть.", "Проплыть 1.5 км.md"),
            ("Когда пойти плавать? Можно в субботу.", "Когда пойти плавать.md"),
            ("\nРасписание тренировок\nВторой абзац.", "Расписание тренировок.md"),
        )
        with TemporaryDirectory() as directory:
            repository = MarkdownRepository(Path(directory))
            for text, filename in samples:
                with self.subTest(filename=filename):
                    path = save_idea(text, repository, first_sentence_title=True)
                    self.assertEqual(path.name, filename)
                    self.assertEqual(path.read_text(encoding="utf-8"), text)

            original = "Заголовок. Пояснение к нему\n\nТекст заметки"
            path = save_idea(original, repository)
            self.assertEqual(path.name, "Заголовок. Пояснение к нему.md")

    def test_automatic_titles_are_bounded(self) -> None:
        """Ограничивает длинное предложение и слишком длинный ответ модели."""
        phrase = "План регулярных занятий плаванием и постепенного улучшения техники"
        generator = Mock(spec=TitleGenerator)
        generator.propose_title.return_value = TitleResult.model_validate(
            {"title": phrase, "main_intention": "Начать тренироваться"}
        )
        text = f"{phrase}. Следующее предложение."
        with TemporaryDirectory() as directory:
            repository = MarkdownRepository(Path(directory))
            generated = save_idea(text, repository, title_generator=generator)
            fallback = save_idea(text, repository, first_sentence_title=True)

        self.assertEqual(generated.stem, phrase.rsplit(" ", 1)[0])
        self.assertEqual(fallback.stem, f"{generated.stem}-2")
        generator.propose_title.assert_called_once_with(TitleRequest(text=text))

    def test_owner_title_is_preserved_when_saving_a_revision(self) -> None:
        """Берёт название из исходника и сохраняет выбранную редакцию целиком."""
        generator = Mock(spec=TitleGenerator)
        original = "\nНазвание: План на весну?\n\nПопробовать плавание."
        revision = "Весной начать ходить в бассейн."
        database = PostgresDatabase(self.enterContext(test_database()))
        with database.open_checkpointer():
            pass
        with TemporaryDirectory() as directory:
            root = Path(directory)
            repository = MarkdownRepository(root, MessageJournal(database, root))
            original_path = save_idea(original, repository, title_generator=generator)
            drafts = DraftService(repository, PostgresDraftStore(database), title_generator=generator)
            draft_id, _ = drafts.prepare(Draft(original, "123:42:1", False, revision))
            result = drafts.choose(draft_id, "123:42", "revision")

            self.assertEqual(original_path.name, "План на весну.md")
            self.assertEqual(original_path.read_text(encoding="utf-8"), original)
            self.assertEqual(result.path.name, "План на весну-2.md")
            self.assertEqual(result.path.read_text(encoding="utf-8"), revision)
        generator.propose_title.assert_not_called()
