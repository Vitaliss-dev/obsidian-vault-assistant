import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from idea_bot.services.semantic_search import (
    EMBEDDING_DIMENSIONS,
    EmbeddingIdentity,
    IndexingError,
    validate_embeddings,
)


class _Embedding(BaseModel):
    """Содержит вектор и его позицию в исходном запросе."""

    model_config = ConfigDict(strict=True)
    index: int
    embedding: list[float]


class _EmbeddingResponse(BaseModel):
    """Содержит имя модели и полученные от API векторы."""

    model_config = ConfigDict(strict=True)
    model: str
    data: list[_Embedding]


class OpenAIEmbeddingModel:
    """Вычисляет эмбеддинги через OpenAI API по явно заданной конфигурации."""

    def __init__(self, base_url: str, model: str, api_key: str, *, timeout: float = 120.0) -> None:
        """Создаёт клиент для проверенного адреса и ключа из настроек."""
        self._identity = EmbeddingIdentity("openai", model, endpoint=base_url)
        self._client = httpx.Client(
            base_url=base_url, headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout, follow_redirects=False, trust_env=False,
        )

    def fingerprint(self) -> EmbeddingIdentity:
        """Возвращает идентификатор API и модели, включая версию в имени, если она указана."""
        return self._identity

    def close(self) -> None:
        """Закрывает соединения API после операции с индексом."""
        self._client.close()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Запрашивает векторы и восстанавливает порядок по индексам ответа."""
        model = self._identity.model
        try:
            response = self._client.post("embeddings", json={
                "model": model, "input": texts, "dimensions": EMBEDDING_DIMENSIONS, "encoding_format": "float",
            })
            response.raise_for_status()
            payload = _EmbeddingResponse.model_validate_json(response.content)
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status in (401, 403):
                raise IndexingError("OpenAI API отклонил запрос. Проверь OPENAI_API_KEY и доступ к модели.") from None
            if status == 404:
                raise IndexingError(
                    f"OpenAI API не нашёл модель «{model}» или указанный адрес. "
                    "Проверь OPENAI_EMBEDDING_MODEL и OPENAI_EMBEDDING_BASE_URL."
                ) from None
            raise IndexingError(f"OpenAI API не смог вычислить эмбеддинги (HTTP {status}).") from None
        except httpx.RequestError:
            raise IndexingError("Не удалось подключиться к OpenAI API для расчёта эмбеддингов.") from None
        except ValidationError:
            raise IndexingError("OpenAI API вернул ответ в неожиданном формате.") from None

        if payload.model != model:
            raise IndexingError(f"OpenAI API вернул другую модель. Проверь OPENAI_EMBEDDING_MODEL («{model}»).")
        ordered = sorted(payload.data, key=lambda item: item.index)
        if [item.index for item in ordered] != list(range(len(texts))):
            raise IndexingError("OpenAI API вернул неверные позиции эмбеддингов.")
        vectors = [item.embedding for item in ordered]
        validate_embeddings(vectors, len(texts), "OpenAI API")
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Вычисляет эмбеддинг поискового запроса."""
        vector, = self.embed([query])
        return vector
