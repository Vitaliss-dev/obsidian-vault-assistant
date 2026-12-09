from shlex import quote
from urllib.parse import urlsplit

from httpx import RequestError
from ollama import Client, ResponseError

from idea_bot.services.semantic_search import EmbeddingIdentity, IndexingError, validate_embeddings


_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}
_QUERY_INSTRUCTION = "Given a question, retrieve Obsidian note passages that answer the question"


def is_local_ollama(base_url: str) -> bool:
    """Проверяет, что адрес Ollama указывает на компьютер владельца."""
    try:
        address = urlsplit(base_url)
        return address.scheme in ("http", "https") and address.hostname in _LOCAL_HOSTS
    except ValueError:
        return False


class OllamaEmbeddingModel:
    """Вычисляет эмбеддинги настроенной модели через локальный Ollama."""

    def __init__(self, base_url: str, model: str, *, timeout: float = 120.0) -> None:
        """Подключается к Ollama на компьютере владельца."""
        try:
            if not is_local_ollama(base_url):
                raise ValueError
            self._client = Client(
                host=base_url, timeout=timeout, follow_redirects=False, trust_env=False,
            )
        except ValueError:
            raise IndexingError("Для эмбеддингов укажи адрес локального Ollama.") from None
        self._model = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"

    def fingerprint(self) -> EmbeddingIdentity:
        """Определяет версию установленной модели по её дайджесту."""
        try:
            models = self._client.list().models
        except (OSError, RequestError, ResponseError, ValueError):
            raise IndexingError("Не удалось получить список моделей локального Ollama.") from None
        for model in models:
            if model.model == self._model and model.digest:
                return EmbeddingIdentity("ollama", self._model, version=model.digest)
        raise IndexingError(
            f"В локальном Ollama нет модели «{self._model}». Установи её командой ollama pull {quote(self._model)}."
        )

    def close(self) -> None:
        """Закрывает соединения клиента после завершения фонового прохода."""
        self._client.close()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Вычисляет векторы и проверяет размерность и значения."""
        try:
            response = self._client.embed(
                model=self._model, input=texts, truncate=False, keep_alive="10m",
            )
        except (OSError, RequestError, ResponseError, ValueError):
            raise IndexingError("Локальный Ollama не смог вычислить эмбеддинги.") from None

        vectors = response.embeddings
        validate_embeddings(vectors, len(texts), "Ollama")
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Добавляет инструкцию для Qwen3 и вычисляет вектор запроса."""
        if self._model.startswith("qwen3-embedding:"):
            query = f"Instruct: {_QUERY_INSTRUCTION}\nQuery: {query}"
        vector, = self.embed([query])
        return vector
