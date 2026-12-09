from functools import partial
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import httpx

from idea_bot.services.ollama_embedding import OllamaEmbeddingModel
from idea_bot.services.openai_embedding import OpenAIEmbeddingModel
from idea_bot.services.semantic_search import EMBEDDING_DIMENSIONS, EmbeddingIdentity, IndexingError


class OllamaEmbeddingTest(TestCase):
    def test_selects_configured_tag_and_reports_missing_model(self) -> None:
        """Находит дайджест указанной модели и показывает команду установки."""
        with patch("idea_bot.services.ollama_embedding.Client") as create_client:
            client = create_client.return_value
            client.list.return_value.models = [SimpleNamespace(model="other:latest", digest="digest")]
            model = OllamaEmbeddingModel("http://127.0.0.1:11434", "other")
            self.assertEqual(model.fingerprint(), EmbeddingIdentity("ollama", "other:latest", "digest"))
            client.embed.return_value.embeddings = [[1.0] * EMBEDDING_DIMENSIONS]
            self.assertEqual(len(model.embed_query("Тест")), EMBEDDING_DIMENSIONS)
            self.assertEqual(client.embed.call_args.kwargs["model"], "other:latest")
            self.assertEqual(client.embed.call_args.kwargs["input"], ["Тест"])
            client.list.return_value.models = []
            with self.assertRaisesRegex(IndexingError, "ollama pull other:latest"):
                model.fingerprint()

    def test_keeps_qwen_query_format_and_rejects_wrong_dimensions(self) -> None:
        """Сохраняет формат запроса старого индекса и сообщает о несовместимом векторе."""
        with patch("idea_bot.services.ollama_embedding.Client") as create_client:
            client = create_client.return_value
            model = OllamaEmbeddingModel("http://127.0.0.1:11434", "qwen3-embedding:0.6b")
            client.embed.return_value.embeddings = [[1.0] * 768]
            with self.assertRaisesRegex(IndexingError, "768.*1024"):
                model.embed_query("Тест")
            query, = client.embed.call_args.kwargs["input"]
            self.assertTrue(query.startswith("Instruct: "))
            self.assertTrue(query.endswith("\nQuery: Тест"))


class OpenAIEmbeddingTest(TestCase):
    def test_rejects_key_model_and_invalid_response_without_leaking_details(self) -> None:
        """Показывает понятные ошибки без тела ответа и ключа."""
        for status, payload, expected in (
            (401, {"error": "secret from server"}, "OPENAI_API_KEY"),
            (404, {"error": "secret from server"}, "OPENAI_EMBEDDING_MODEL"),
            (200, {"model": "unexpected", "data": []}, "другую модель"),
            (200, {"model": "text-embedding-3-small", "data": [{"index": 1, "embedding": [1.0]}]}, "позиции"),
            (200, {"model": "text-embedding-3-small", "data": [{"index": 0, "embedding": [1.0]}]}, "1024"),
        ):
            with self.subTest(status=status, expected=expected):
                transport = httpx.MockTransport(lambda _request: httpx.Response(status, json=payload))
                client = partial(httpx.Client, transport=transport)
                with patch("idea_bot.services.openai_embedding.httpx.Client", new=client):
                    model = OpenAIEmbeddingModel("https://example.test/v1", "text-embedding-3-small", "synthetic-key")
                    try:
                        with self.assertRaisesRegex(IndexingError, expected) as error:
                            model.embed_query("Локальная заметка")
                        self.assertNotIn("secret from server", str(error.exception))
                        self.assertNotIn("synthetic-key", str(error.exception))
                    finally:
                        model.close()
