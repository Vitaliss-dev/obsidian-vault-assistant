import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from idea_bot.repositories.obsidian import ObsidianRepository, VaultReadIssue
from idea_bot.services.obsidian_scan import NoteLink, ScannedNote, scan_vault


class ObsidianScanTest(TestCase):
    def test_short_append_preserves_utf8_and_retries_once(self) -> None:
        """Прерывает запись внутри символа и повторяет тот же черновик."""
        target = self._note("Заметка.md", "Исходный текст.\n")
        repository = ObsidianRepository(self.root)
        addition = repository.prepare_addition(target.name, "Дополнение.")
        initial = target.read_bytes()
        append = os.write

        with patch("idea_bot.repositories.obsidian.os.write", side_effect=lambda fd, data: append(fd, data[:2])):
            with self.assertRaises(OSError):
                repository.apply_addition(addition)
        self.assertEqual(target.read_bytes(), initial)
        self.assertTrue(repository.apply_addition(addition))
        self.assertTrue(repository.apply_addition(addition))
        self.assertEqual(target.read_text(), "Исходный текст.\n\nДополнение.\n")

    def test_short_append_preserves_an_external_edit(self) -> None:
        """Сохраняет правку того же файла, сделанную перед короткой записью."""
        target = self._note("Заметка.md", "Исходный текст.\n")
        repository = ObsidianRepository(self.root)
        addition = repository.prepare_addition(target.name, "Дополнение.")
        append = os.write

        def editor_before_short_write(fd, data):
            target.write_text("Новая строка редактора.\n")
            return append(fd, data[:2])

        with patch("idea_bot.repositories.obsidian.os.write", side_effect=editor_before_short_write):
            with self.assertRaises(OSError):
                repository.apply_addition(addition)
        self.assertEqual(target.read_text(), "Новая строка редактора.\n")
        self.assertFalse(repository.apply_addition(addition))
        updated = repository.prepare_addition(target.name, "Дополнение.")
        self.assertTrue(repository.apply_addition(updated))
        self.assertEqual(target.read_text(), "Новая строка редактора.\n\nДополнение.\n")

    def test_append_rolls_back_after_editor_renames_note(self) -> None:
        """Откатывает фрагмент после переименования в окне перед записью."""
        target = self._note("Заметка.md", "Исходный текст.\n")
        moved = self.root / "Перемещённая.md"
        repository = ObsidianRepository(self.root)
        addition = repository.prepare_addition(target.name, "Дополнение.")
        append = os.write

        def editor_before_append(fd, data):
            target.rename(moved)
            moved.write_text("Редактор также изменил текст.\n")
            return append(fd, data)

        with patch("idea_bot.repositories.obsidian.os.write", side_effect=editor_before_append):
            self.assertFalse(repository.apply_addition(addition))
        self.assertFalse(target.exists())
        self.assertEqual(moved.read_text(), "Редактор также изменил текст.\n")

    def test_append_preserves_an_edit_at_publication(self) -> None:
        """Имитирует запись редактора сразу после последней проверки файла."""
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        target = root / "Заметка.md"
        target.write_text("Исходный текст.\n")
        repository = ObsidianRepository(root)
        addition = repository.prepare_addition(target.name, "Подтверждённое дополнение.")
        append = os.write

        def editor_before_append(descriptor, content):
            target.write_text("Правка из редактора.\n")
            return append(descriptor, content)

        with patch("idea_bot.repositories.obsidian.os.write", side_effect=editor_before_append) as write:
            self.assertTrue(repository.apply_addition(addition))
        write.assert_called_once()
        self.assertEqual(target.read_text(), "Правка из редактора.\n\nПодтверждённое дополнение.\n")

    def test_append_reports_conflict_when_editor_replaces_the_path_at_publication(self) -> None:
        """При атомарной замене редактором сохраняется новая версия по видимому пути."""
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        target = root / "Заметка.md"
        target.write_text("Исходный текст.\n")
        repository = ObsidianRepository(root)
        addition = repository.prepare_addition(target.name, "Подтверждённое дополнение.")
        editor_version = root / "Правка.tmp"
        editor_version.write_text("Новая версия редактора.\n")
        append = os.write

        def editor_before_append(descriptor, content):
            editor_version.replace(target)
            return append(descriptor, content)

        with patch("idea_bot.repositories.obsidian.os.write", side_effect=editor_before_append) as write:
            self.assertFalse(repository.apply_addition(addition))
        write.assert_called_once()
        self.assertEqual(target.read_text(), "Новая версия редактора.\n")

    def test_multiline_comments_do_not_affect_visible_metadata(self) -> None:
        """Исключает заголовки и ссылки комментария, сохраняя исходные строки."""
        text = "%%\r\n# Скрытое\r\n[[Скрытая ссылка]]\r\n%%\r\n# Видимое\r\n[[Источник]]\r\n"
        self._note("Заметка.md", text)
        note, = scan_vault(ObsidianRepository(self.root))
        self.assertEqual(note.title, "Видимое")
        self.assertEqual([link.target for link in note.links], ["Источник"])
        chunk, = note.chunks
        self.assertEqual(chunk.headings, ("Видимое",))
        self.assertEqual((chunk.start_line, chunk.end_line), (5, 6))
        self.assertEqual(chunk.text, text[chunk.start_offset:chunk.end_offset])

    def setUp(self) -> None:
        """Создаёт временное хранилище для проверки сканирования."""
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def _note(self, path: str, text: str, *, encoding: str = "utf-8") -> Path:
        """Записывает пример Markdown в указанную папку хранилища."""
        note = self.root / path
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_bytes(text.encode(encoding))
        return note

    def test_scans_working_folders_and_reports_an_unreadable_note(self) -> None:
        """Проверяет границы обхода и продолжение после ошибки кодировки."""
        expected = {"Главная.md", "Дневник/Декабрь.MD", "Проекты/Идея.md", "Архив/Старая.md"}
        for path in expected | {".obsidian/Служебное.md", ".trash/Удалено.md", ".git/Данные.md", "Презентация.pdf"}:
            self._note(path, "Текст заметки")
        (self.root / "Битая.md").write_bytes(b"\xff")
        outside = Path(self.enterContext(TemporaryDirectory()))
        note = outside / "Внешняя.md"
        note.write_text("Вне хранилища", encoding="utf-8")
        (self.root / "Внешняя папка").symlink_to(outside, target_is_directory=True)
        (self.root / "Внешняя ссылка.md").symlink_to(note)

        results = list(scan_vault(ObsidianRepository(self.root)))

        self.assertEqual({note.path for note in results if isinstance(note, ScannedNote)}, expected)
        self.assertEqual(
            [issue for issue in results if isinstance(issue, VaultReadIssue)],
            [VaultReadIssue("Битая.md", "encoding")],
        )

    def test_extracts_properties_links_tags_and_original_coordinates(self) -> None:
        """Проверяет CRLF, свойства Obsidian, ссылки и вложенный раздел."""
        text = (
            "---\n"
            "title: Летний план\n"
            'aliases: ["План на лето"]\n'
            'tags: [Работа, "планы/лето"]\n'
            'related: "[[Проекты/Маршрут|Ярлык]]"\n'
            "date: 2026-12-01\n"
            "---\n"
            "# Первый **раздел**\n"
            "\n"
            "Связь [[План#Подготовка|сюда]], ![[Фото.png]] и [условия][ref].\n\n"
            "[ref]: <Дела/Список дел.md#итог>\n"
            "\n"
            "Вложенный раздел\n"
            "----------------\n"
            "#ПЛАНЫ/ЛЕТО #важно #🧪 #123 \\#экранировано `[[Код]] #код`.\n"
            "%% [[Комментарий]] #скрыто %%\n"
            "\n"
            "~~~md\n"
            "# Заголовок в коде\n"
            "[[Код]] #код\n"
            "~~~\n"
        ).replace("\n", "\r\n")
        file = self._note("Проекты/Идея.md", text, encoding="utf-8-sig")

        original_bytes = file.read_bytes()
        with patch.object(Path, "read_bytes", return_value=original_bytes) as read:
            result, = scan_vault(ObsidianRepository(self.root))
        read.assert_called_once_with()
        self.assertEqual(result.content_sha256, sha256(original_bytes).hexdigest())

        self.assertEqual(result.title, "Летний план")
        self.assertEqual(result.path, "Проекты/Идея.md")
        self.assertEqual(result.properties["date"], "2026-12-01")
        self.assertEqual(result.aliases, ("План на лето",))
        self.assertEqual(result.tags, ("Работа", "планы/лето", "важно", "🧪"))
        self.assertEqual(
            result.links[:3],
            (
                NoteLink("Проекты/Маршрут", "wikilink"),
                NoteLink("План#Подготовка", "wikilink"),
                NoteLink("Фото.png", "wikilink", embedded=True),
            ),
        )
        self.assertEqual(len(result.links), 4)
        self.assertEqual(result.links[3].syntax, "markdown")
        self.assertIn("%20", result.links[3].target)
        self.assertEqual(
            [(chunk.headings, chunk.start_line, chunk.end_line) for chunk in result.chunks],
            [(("Первый раздел",), 8, 13), (("Первый раздел", "Вложенный раздел"), 14, 22)],
        )
        for chunk in result.chunks:
            self.assertEqual(chunk.text, text[chunk.start_offset : chunk.end_offset])
        self.assertEqual(file.read_bytes(), text.encode("utf-8-sig"))

    def test_chunks_stay_in_section_and_keep_long_lines(self) -> None:
        """Проверяет длинное слово, границы разделов и повторяемость координат."""
        text = "# Общий раздел\n\n" + "слово " * 25 + "\n\n## Подраздел\n" + "я" * 250
        self._note("Заметка.md", text)
        repository = ObsidianRepository(self.root)

        result, = scan_vault(repository, max_chunk_chars=64)

        self.assertEqual(result, next(scan_vault(repository, max_chunk_chars=64)))
        self.assertEqual(result.title, "Общий раздел")
        self.assertEqual("".join(chunk.text for chunk in result.chunks), text)
        self.assertTrue(all(0 < len(chunk.text) <= 64 for chunk in result.chunks))
        self.assertEqual(result.chunks[0].headings, ("Общий раздел",))
        self.assertEqual(result.chunks[-1].headings, ("Общий раздел", "Подраздел"))
        self.assertEqual((result.chunks[-1].start_line, result.chunks[-1].end_line), (6, 6))
        self.assertTrue(all(chunk.path == result.path for chunk in result.chunks))

    def test_preserves_content_when_frontmatter_cannot_be_parsed(self) -> None:
        """Сохраняет текст при повреждённых свойствах и при циклической YAML-ссылке."""
        for markup in ("tags: [планы", "links: &links [*links]"):
            with self.subTest(markup=markup):
                text = f"---\n{markup}\n---\n\n# Идея\nДетали."
                self._note("Свойства.md", text)
                result, = scan_vault(ObsidianRepository(self.root))

                self.assertTrue(result.invalid_frontmatter)
                self.assertEqual(result.properties, {})
                self.assertEqual("".join(chunk.text for chunk in result.chunks), text)
