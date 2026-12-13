import logging
from collections.abc import Callable
from threading import Event, Lock, Thread
from time import monotonic

from idea_bot.services.semantic_search import IndexingError, RefreshStats


_LOGGER = logging.getLogger(__name__)
_INTERVAL_SECONDS = 3600.0


def describe_refresh(stats: RefreshStats) -> str:
    """Форматирует счётчики и раздельные замеры сверки индекса."""
    return (
        f"Сверка индекса завершена. Прочитано {stats.scanned}, обновлено {stats.updated}, "
        f"удалено {stats.removed}, ошибок {len(stats.issues)}. "
        f"Обход занял {stats.scan_seconds:.3f} с, эмбеддинги — {stats.embedding_seconds:.3f} с."
    )


class IndexRefreshWorker:
    """Запускает один фоновый проход сразу и повторяет его каждый час."""

    def __init__(
        self,
        refresh: Callable[[Callable[[], bool]], RefreshStats | None],
        *,
        interval_seconds: float = _INTERVAL_SECONDS,
    ) -> None:
        """Принимает операцию сверки и интервал от начала прохода до следующего."""
        self._refresh = refresh
        self._interval = interval_seconds
        self._stop = Event()
        self._wake = Event()
        self._state_lock = Lock()
        self._generation = 0
        self._pending: dict[str | None, int] = {}
        self._thread = Thread(target=self._run, name="obsidian-index-refresh", daemon=True)

    def start(self) -> None:
        """Начинает сверку в отдельном потоке."""
        self._thread.start()

    def stop(self) -> None:
        """Останавливает ожидание и просит текущий проход завершиться."""
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def request_refresh(self, path: str | None = None) -> None:
        """Просит выполнить сверку сразу после изменения заметки."""
        with self._state_lock:
            self._generation += 1
            self._pending[path] = self._generation
            self._wake.set()

    def pending(self, *, exclude_path: str | None = None) -> bool:
        """Показывает, остались ли изменения после последнего опубликованного прохода."""
        with self._state_lock:
            return any(exclude_path is None or path != exclude_path for path in self._pending)

    def _run(self) -> None:
        """Выполняет проходы последовательно и повторяет сверку после ошибки."""
        while not self._stop.is_set():
            with self._state_lock:
                if self._stop.is_set():
                    return
                requested = self._pending.copy()
                self._wake.clear()
            started = monotonic()
            try:
                stats = self._refresh(self._stop.is_set)
                if stats is not None:
                    with self._state_lock:
                        for path, generation in requested.items():
                            if self._pending.get(path) == generation and _covered(path, stats):
                                del self._pending[path]
                    _LOGGER.info("%s", describe_refresh(stats))
                    for issue in stats.issues:
                        _LOGGER.warning("%s", issue)
            except (IndexingError, OSError, ValueError) as error:
                _LOGGER.warning("Сверка индекса прервана. %s", error)
            except Exception as error:
                _LOGGER.error("Сверка индекса прервана (%s).", type(error).__name__)
            self._wake.wait(max(0.0, self._interval - (monotonic() - started)))


def _covered(path: str | None, stats: RefreshStats) -> bool:
    """Проверяет, что проход охватил файл или весь запрошенный набор."""
    if path is None:
        return not stats.issues
    return not any(
        skipped == "." or path == skipped or path.startswith(f"{skipped}/")
        for skipped in stats.incomplete_paths
    )
