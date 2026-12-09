import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from httpx import InvalidURL, URL
from psycopg import Error
from psycopg.conninfo import conninfo_to_dict


_DEFAULT_WHISPER_MODEL_DIR = Path(".state/asr/models/small")
_DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
_DEFAULT_OLLAMA_MODEL = "qwen3:4b-instruct"
_DEFAULT_OLLAMA_EMBEDDING_MODEL = "qwen3-embedding:0.6b"
_DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
_DEFAULT_OPENAI_EMBEDDING_BASE_URL = "https://api.openai.com/v1"


@dataclass(frozen=True, slots=True)
class EmbeddingSettings:
    """Настройки выбранного провайдера эмбеддингов."""

    provider: Literal["ollama", "openai"] = "ollama"
    model: str = _DEFAULT_OLLAMA_EMBEDDING_MODEL
    api_base_url: str = _DEFAULT_OPENAI_EMBEDDING_BASE_URL
    api_key: str = field(default="", repr=False)


@dataclass(frozen=True, slots=True)
class Settings:
    """Настройки Telegram, локальных моделей и папки заметок."""

    bot_token: str = field(repr=False)
    owner_id: int
    vault_path: Path
    ideas_directory: Path
    database_url: str = field(repr=False)
    whisper_model_directory: Path = _DEFAULT_WHISPER_MODEL_DIR
    ollama_base_url: str = _DEFAULT_OLLAMA_BASE_URL
    ollama_model: str = _DEFAULT_OLLAMA_MODEL
    embeddings: EmbeddingSettings = field(default_factory=EmbeddingSettings)


def load_settings() -> Settings:
    """Читает настройки из окружения и проверяет папку для заметок.

    Папка должна существовать, быть доступна для записи и находиться внутри
    хранилища после разрешения символических ссылок.
    """
    bot_token = _required_env("TELEGRAM_BOT_TOKEN")
    owner_id_text = _required_env("TELEGRAM_OWNER_ID")
    owner_id = int(owner_id_text) if owner_id_text.isdecimal() else 0
    if owner_id <= 0:
        raise ValueError("В TELEGRAM_OWNER_ID укажите положительное целое число.")

    vault_path = _existing_directory(
        Path(_required_env("OBSIDIAN_VAULT_PATH")), "OBSIDIAN_VAULT_PATH"
    )
    ideas_subdir = Path(_required_env("OBSIDIAN_IDEAS_SUBDIR"))
    if ideas_subdir.anchor:
        raise ValueError("В OBSIDIAN_IDEAS_SUBDIR укажите путь относительно хранилища Obsidian.")

    ideas_directory = _existing_directory(
        vault_path / ideas_subdir, "OBSIDIAN_IDEAS_SUBDIR"
    )
    if ideas_directory == vault_path or not ideas_directory.is_relative_to(vault_path):
        raise ValueError("В OBSIDIAN_IDEAS_SUBDIR укажите подпапку внутри хранилища Obsidian.")
    if not os.access(ideas_directory, os.W_OK | os.X_OK):
        raise ValueError("Папка OBSIDIAN_IDEAS_SUBDIR должна быть доступна для записи.")

    model_directory = os.environ.get("WHISPER_MODEL_DIR", "").strip()
    whisper_model_directory = Path(model_directory) if model_directory else _DEFAULT_WHISPER_MODEL_DIR
    return Settings(
        bot_token,
        owner_id,
        vault_path,
        ideas_directory,
        load_database_url(),
        whisper_model_directory,
        ollama_base_url=load_ollama_base_url(),
        ollama_model=os.environ.get("OLLAMA_MODEL", "").strip() or _DEFAULT_OLLAMA_MODEL,
        embeddings=load_embedding_settings(),
    )


def load_database_url() -> str:
    """Читает и проверяет адрес PostgreSQL из окружения."""
    database_url = _required_env("DATABASE_URL")
    try:
        if not database_url.startswith(("postgresql://", "postgres://")):
            raise ValueError
        conninfo_to_dict(database_url)
    except (Error, ValueError):
        raise ValueError("В DATABASE_URL укажите корректный адрес PostgreSQL.") from None
    return database_url


def load_ollama_base_url() -> str:
    """Возвращает настроенный адрес Ollama или локальный адрес по умолчанию."""
    return os.environ.get("OLLAMA_BASE_URL", "").strip() or _DEFAULT_OLLAMA_BASE_URL


def load_embedding_settings() -> EmbeddingSettings:
    """Выбирает локальную модель или читает настройки явно разрешённого OpenAI API."""
    provider = os.environ.get("EMBEDDING_PROVIDER", "").strip().lower() or "ollama"
    if provider == "ollama":
        model = os.environ.get("OLLAMA_EMBEDDING_MODEL", "").strip()
        return EmbeddingSettings(model=model or _DEFAULT_OLLAMA_EMBEDDING_MODEL)
    if provider != "openai":
        raise ValueError("В EMBEDDING_PROVIDER укажите ollama или openai.")

    api_key = _required_env("OPENAI_API_KEY")
    if any(not "!" <= char <= "~" for char in api_key):
        raise ValueError("Проверьте значение OPENAI_API_KEY.")
    base_url = os.environ.get("OPENAI_EMBEDDING_BASE_URL", "").strip() or _DEFAULT_OPENAI_EMBEDDING_BASE_URL
    try:
        address = URL(base_url)
        if address.scheme != "https" or not address.host or address.userinfo or address.query or address.fragment:
            raise InvalidURL("Некорректный адрес OpenAI API.")
    except InvalidURL:
        raise ValueError("В OPENAI_EMBEDDING_BASE_URL укажите HTTPS-адрес API без учётных данных.") from None
    model = os.environ.get("OPENAI_EMBEDDING_MODEL", "").strip() or _DEFAULT_OPENAI_EMBEDDING_MODEL
    return EmbeddingSettings(provider="openai", model=model, api_base_url=str(address).rstrip("/"), api_key=api_key)


def load_host_vault_path() -> Path | None:
    """Возвращает путь хранилища на хосте, переданный в контейнер."""
    path = os.environ.get("OBSIDIAN_HOST_VAULT_PATH", "").strip()
    return Path(path) if path else None


def _required_env(name: str) -> str:
    """Возвращает непустое значение обязательной переменной окружения."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Задайте переменную окружения {name}.")
    return value


def _existing_directory(path: Path, name: str) -> Path:
    """Возвращает абсолютный путь к папке, разрешая символические ссылки и `~`."""
    try:
        directory = path.expanduser().resolve(strict=True)
        if directory.is_dir():
            return directory
    except (OSError, RuntimeError):
        pass
    raise ValueError(f"В {name} укажите путь к существующей доступной папке.")


if __name__ == "__main__":
    try:
        settings = load_settings()
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print(f"Папка для заметок: {settings.ideas_directory}")
