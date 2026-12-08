from threading import Event
from unittest import TestCase

from idea_bot.services.index_refresh import IndexRefreshWorker
from idea_bot.services.semantic_search import IndexingError


class IndexRefreshWorkerTest(TestCase):
    def test_runs_immediately_and_repeats_after_failure(self) -> None:
        """Проверяет первый проход, обработку ошибки и повтор по интервалу."""
        calls = []
        repeated = Event()

        def refresh(should_stop):
            """Имитирует сбой первого прохода и отмечает следующий запуск."""
            calls.append(should_stop())
            if len(calls) == 1:
                raise IndexingError("Имитация ошибки индекса.")
            repeated.set()
            return None

        worker = IndexRefreshWorker(refresh, interval_seconds=0.01)
        with self.assertLogs("idea_bot.services.index_refresh", level="WARNING"):
            worker.start()
            try:
                self.assertTrue(repeated.wait(timeout=2))
            finally:
                worker.stop()
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(calls[:2], [False, False])
