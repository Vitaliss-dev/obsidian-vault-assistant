from collections.abc import Iterator
from contextlib import contextmanager

from idea_bot.config import EmbeddingSettings
from idea_bot.services.ollama_embedding import OllamaEmbeddingModel
from idea_bot.services.openai_embedding import OpenAIEmbeddingModel
from idea_bot.services.semantic_search import EmbeddingModel


@contextmanager
def open_embedding_model(
    settings: EmbeddingSettings, ollama_base_url: str, *, timeout: float = 120.0
) -> Iterator[EmbeddingModel]:
    """Открывает клиент выбранного провайдера на время операции с индексом."""
    if settings.provider == "openai":
        model = OpenAIEmbeddingModel(settings.api_base_url, settings.model, settings.api_key, timeout=timeout)
    else:
        model = OllamaEmbeddingModel(ollama_base_url, settings.model, timeout=timeout)
    try:
        yield model
    finally:
        model.close()
