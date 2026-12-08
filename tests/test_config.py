import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from idea_bot.config import load_settings


class LoadSettingsTest(TestCase):
    def setUp(self) -> None:
        """Готовит временное хранилище и подставляет тестовые переменные окружения."""
        temporary = self.enterContext(TemporaryDirectory())
        self.root = Path(temporary).resolve()
        self.vault = self.root / "Хранилище заметок"
        self.ideas = self.vault / "Входящие" / "Идеи"
        self.ideas.mkdir(parents=True)
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "TELEGRAM_BOT_TOKEN": "test-token",
                    "TELEGRAM_OWNER_ID": "123456789",
                    "OBSIDIAN_VAULT_PATH": str(self.vault),
                    "OBSIDIAN_IDEAS_SUBDIR": "Входящие/Идеи",
                    "DATABASE_URL": "postgresql://test:db-pass@127.0.0.1/test",
                },
                clear=True,
            )
        )

    def test_loads_settings_for_existing_subdirectory(self) -> None:
        """Проверяет загрузку настроек и сокрытие токена в строковом представлении."""
        settings = load_settings()

        self.assertEqual(settings.bot_token, "test-token")
        self.assertNotIn("test-token", repr(settings))
        self.assertNotIn("db-pass", repr(settings))
        self.assertEqual(settings.owner_id, 123456789)
        self.assertEqual(settings.vault_path, self.vault)
        self.assertEqual(settings.ideas_directory, self.ideas)

    def test_requires_postgres_url(self) -> None:
        """Проверяет обязательность адреса PostgreSQL и безопасную ошибку формата."""
        for value in ("", "sqlite:///notes", "postgresql://:/%ZZ"):
            with self.subTest(value=value), patch.dict(os.environ, {"DATABASE_URL": value}):
                with self.assertRaisesRegex(ValueError, "DATABASE_URL"):
                    load_settings()

    def test_rejects_missing_token_and_invalid_owner_ids(self) -> None:
        """Проверяет ошибки для пустого токена и недопустимых Telegram ID."""
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": " "}):
            with self.assertRaisesRegex(ValueError, "TELEGRAM_BOT_TOKEN"):
                load_settings()

        for owner_id in ("", "abc", "0", "-123"):
            with self.subTest(owner_id=owner_id):
                with patch.dict(os.environ, {"TELEGRAM_OWNER_ID": owner_id}):
                    with self.assertRaisesRegex(ValueError, "TELEGRAM_OWNER_ID"):
                        load_settings()

    def test_rejects_invalid_destination_paths(self) -> None:
        """Проверяет, что приложение принимает только существующую подпапку хранилища."""
        outside = self.root / "Outside"
        outside.mkdir()
        (self.vault / "Linked").symlink_to(outside, target_is_directory=True)
        (self.vault / "File.md").touch()

        for subdir in (".", "../Outside", str(self.ideas), "Linked", "Missing", "File.md"):
            with self.subTest(subdir=subdir):
                with patch.dict(os.environ, {"OBSIDIAN_IDEAS_SUBDIR": subdir}):
                    with self.assertRaisesRegex(ValueError, "OBSIDIAN_IDEAS_SUBDIR"):
                        load_settings()

    def test_rejects_destination_without_write_access(self) -> None:
        """Проверяет ошибку для папки без доступа на запись."""
        with patch("idea_bot.config.os.access", return_value=False):
            with self.assertRaisesRegex(ValueError, "OBSIDIAN_IDEAS_SUBDIR.*доступна для записи"):
                load_settings()
