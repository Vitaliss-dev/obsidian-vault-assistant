from math import isfinite
from urllib.parse import urlsplit

from httpx import RequestError
from ollama import Client, ResponseError

from idea_bot.services.semantic_search import EMBEDDING_DIMENSIONS, IndexingError


EMBEDDING_MODEL = "qwen3-embedding:0.6b"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


class OllamaEmbeddingModel:
    """Вычисляет эмбеддинги Qwen3 через локальный Ollama."""

    def __init__(self, base_url: str) -> None:
        """Подключается к Ollama на компьютере владельца."""
        try:
            address = urlsplit(base_url)
            if address.scheme not in ("http", "https") or address.hostname not in _LOCAL_HOSTS:
                raise ValueError
            self._client = Client(
                host=base_url, timeout=120.0, follow_redirects=False, trust_env=False,
            )
        except ValueError:
            raise IndexingError("Для эмбеддингов укажи адрес локального Ollama.") from None

    def fingerprint(self) -> str:
        """Определяет версию установленной модели по её дайджесту."""
        try:
            models = self._client.list().models
        except (OSError, RequestError, ResponseError, ValueError):
            raise IndexingError("Не удалось получить список моделей локального Ollama.") from None
        for model in models:
            if model.model == EMBEDDING_MODEL and model.digest:
                return f"{EMBEDDING_MODEL}@{model.digest}"
        raise IndexingError(f"В локальном Ollama нужна модель {EMBEDDING_MODEL}.")

    def close(self) -> None:
        """Закрывает соединения клиента после завершения фонового прохода."""
        self._client.close()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Вычисляет векторы и проверяет размерность и значения."""
        try:
            response = self._client.embed(
                model=EMBEDDING_MODEL, input=texts, truncate=False, keep_alive="10m",
            )
        except (OSError, RequestError, ResponseError, ValueError):
            raise IndexingError("Локальный Ollama не смог вычислить эмбеддинги.") from None

        vectors = response.embeddings
        if len(vectors) != len(texts) or any(
            len(vector) != EMBEDDING_DIMENSIONS
            or not any(vector)
            or not all(isfinite(value) for value in vector)
            for vector in vectors
        ):
            raise IndexingError("Локальный Ollama вернул некорректные эмбеддинги.")
        return vectors
