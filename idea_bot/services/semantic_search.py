from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from itertools import batched
from math import isfinite
from time import perf_counter
from typing import Protocol

from idea_bot.repositories.obsidian import MarkdownSource, VaultReadIssue
from idea_bot.services.obsidian_scan import MarkdownSources, NoteChunk, Property, ScannedNote, parse_markdown, scan_vault


EMBEDDING_DIMENSIONS = 1024
_BATCH_SIZE = 24
_CONTEXT_CHARS = 512
EMBEDDING_MODEL_MISMATCH = (
    "Индекс построен другой версией модели или с другими настройками эмбеддингов. "
    "Пересобери индекс командой build."
)


class IndexingError(Exception):
    """Сообщает о проблеме с построением индекса или поиском."""


@dataclass(frozen=True, slots=True)
class EmbeddingIdentity:
    """Описывает конфигурацию, с которой совместимы сохранённые векторы."""

    provider: str
    model: str
    version: str | None = None
    dimensions: int = EMBEDDING_DIMENSIONS
    endpoint: str | None = None


class EmbeddingModel(Protocol):
    """Задаёт преобразование текста в векторы для индекса и запроса."""

    def fingerprint(self) -> EmbeddingIdentity:
        """Возвращает идентификатор провайдера, модели и доступной версии."""
        ...

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Вычисляет векторы фрагментов в порядке входных текстов."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Вычисляет вектор поискового запроса."""
        ...


def validate_embeddings(vectors: list[list[float]], count: int, provider: str) -> None:
    """Проверяет число, размерность и значения векторов перед передачей в индекс."""
    if len(vectors) != count:
        raise IndexingError(f"{provider} вернул неверное число эмбеддингов.")
    for vector in vectors:
        if len(vector) != EMBEDDING_DIMENSIONS:
            raise IndexingError(
                f"{provider} вернул вектор размерности {len(vector)}. Нужна модель с {EMBEDDING_DIMENSIONS} измерениями."
            )
        if not any(vector) or not all(isfinite(value) for value in vector):
            raise IndexingError(f"{provider} вернул некорректный эмбеддинг.")


@dataclass(frozen=True, slots=True)
class IndexedChunk:
    """Связывает исходный фрагмент с его эмбеддингом."""

    chunk: NoteChunk
    embedding: list[float]


@dataclass(frozen=True, slots=True)
class IndexBatch:
    """Передаёт хранилищу группу заметок и вычисленные фрагменты."""

    notes: tuple[ScannedNote, ...]
    chunks: tuple[IndexedChunk, ...]


@dataclass(frozen=True, slots=True)
class IndexStats:
    """Содержит число опубликованных заметок и фрагментов."""

    notes: int
    chunks: int


@dataclass(frozen=True, slots=True)
class SearchHit:
    """Возвращает похожий фрагмент, название заметки и косинусное расстояние."""

    title: str
    chunk: NoteChunk
    distance: float
    related_from: str | None = None
    content_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class IndexSnapshot:
    """Содержит версию модели и хеши успешно опубликованных заметок."""

    model: EmbeddingIdentity
    hashes: dict[str, str]
    vault: str | None


@dataclass(frozen=True, slots=True)
class RefreshStats:
    """Содержит результат сверки и отдельные замеры чтения и эмбеддингов."""

    scanned: int
    updated: int
    removed: int
    issues: tuple[str, ...]
    scan_seconds: float
    embedding_seconds: float
    incomplete_paths: frozenset[str] = frozenset()


class IndexRefresh(Protocol):
    """Готовит изменения относительно одного снимка под блокировкой индекса."""

    snapshot: IndexSnapshot

    def stage(self, batch: IndexBatch) -> None:
        """Записывает подготовленные версии заметок во временное хранилище."""
        ...

    def publish(self, removed: set[str], *, vault: str) -> None:
        """Целиком публикует обновления и удаляет пропавшие пути."""
        ...


class VectorStore(Protocol):
    """Хранит один снимок хранилища и ищет похожие фрагменты."""

    def replace(self, model: EmbeddingIdentity, batches: Iterable[IndexBatch], *, vault: str) -> IndexStats:
        """Публикует индекс после обработки всех групп."""
        ...

    def check_compatibility(self, model: EmbeddingIdentity, *, vault: str | None) -> None:
        """Проверяет совместимость снимка и модели перед отправкой поискового запроса."""
        ...

    def nearest(
        self, model: EmbeddingIdentity, embedding: list[float], limit: int, *,
        vault: str | None = None, related_limit: int = 0, keywords: str | None = None,
        exclude_path: str | None = None,
    ) -> list[SearchHit]:
        """Возвращает ближайшие фрагменты для указанной версии модели и хранилища."""
        ...

    def open_refresh(self) -> AbstractContextManager[IndexRefresh]:
        """Открывает сверку с последним успешным снимком."""
        ...


@dataclass(slots=True)
class _VaultChanges:
    """Хранит прочитанные изменения и обнаруженные ошибки одного обхода."""

    scanned: int
    changed: list[MarkdownSource]
    removed: set[str]
    issues: list[VaultReadIssue]
    seen: set[str]


class SemanticSearch:
    """Строит локальный индекс из Markdown и выполняет поиск по смыслу."""

    def __init__(self, store: VectorStore, model: EmbeddingModel) -> None:
        """Принимает векторное хранилище и модель эмбеддингов."""
        self._store = store
        self._model = model

    def build(self, sources: MarkdownSources) -> IndexStats:
        """Полностью заменяет индекс после успешного чтения и векторизации."""
        model = self._model.fingerprint()
        return self._store.replace(model, self._batches(sources, model), vault=sources.vault_identity)

    def refresh(
        self, sources: MarkdownSources, *, should_stop: Callable[[], bool] | None = None
    ) -> RefreshStats | None:
        """Обновляет только изменившиеся пути и сохраняет версии со сбоями."""
        if should_stop is not None and should_stop():
            return None
        with self._store.open_refresh() as refresh:
            snapshot = refresh.snapshot
            vault = sources.vault_identity
            if snapshot.vault is not None and snapshot.vault != vault:
                raise IndexingError("Индекс привязан к другому хранилищу Obsidian. Проверь путь хранилища.")
            start = perf_counter()
            changes = _find_changes(sources, snapshot.hashes, should_stop)
            scan_seconds = perf_counter() - start
            if changes is None:
                return None
            if snapshot.vault is None and snapshot.hashes and (
                changes.issues or changes.removed or changes.scanned == len(changes.changed)
            ):
                raise IndexingError(
                    "Прежний индекс не удалось связать с хранилищем. Проверь путь или явно пересобери индекс."
                )

            issues = [
                f"В файле «{issue.path}» обнаружен нулевой байт."
                if issue.reason == "nul" else f"Не удалось прочитать «{issue.path}»."
                for issue in changes.issues
            ]
            incomplete = {issue.path for issue in changes.issues}
            updated = 0
            embedding_seconds = 0.0
            checked_model = False
            failed_new_hashes: set[str] = set()

            def timed_embed(texts: list[str]) -> list[list[float]]:
                """Измеряет время запроса к модели, включая сбои."""
                nonlocal embedding_seconds
                started = perf_counter()
                try:
                    return self._model.embed(texts)
                finally:
                    embedding_seconds += perf_counter() - started

            for result in parse_markdown(changes.changed):
                if should_stop is not None and should_stop():
                    return None
                assert isinstance(result, ScannedNote)
                if result.chunks and not checked_model:
                    if self._model.fingerprint() != snapshot.model:
                        raise IndexingError(EMBEDDING_MODEL_MISMATCH)
                    checked_model = True
                try:
                    batch = _index_batch((result,), timed_embed)
                except IndexingError as error:
                    issues.append(f"Не удалось обновить «{result.path}». {error}")
                    incomplete.add(result.path)
                    if result.path not in snapshot.hashes:
                        failed_new_hashes.add(result.content_sha256)
                    continue
                if should_stop is not None and should_stop():
                    return None
                refresh.stage(batch)
                updated += 1

            if should_stop is not None and should_stop():
                return None
            if checked_model and self._model.fingerprint() != snapshot.model:
                raise IndexingError("Версия модели изменилась во время сверки. Повтори запуск.")
            if should_stop is not None and should_stop():
                return None
            started = perf_counter()
            _check_paths(sources, changes)
            scan_seconds += perf_counter() - started
            if should_stop is not None and should_stop():
                return None
            # Откладываем удаление только при совпадении байтов с возможным переносом.
            removed = {path for path in changes.removed if snapshot.hashes[path] not in failed_new_hashes}
            incomplete.update(changes.removed - removed)
            if updated or removed or snapshot.vault is None:
                refresh.publish(removed, vault=vault)
            return RefreshStats(
                changes.scanned, updated, len(removed), tuple(issues), scan_seconds, embedding_seconds,
                frozenset(incomplete),
            )

    def search(
        self, query: str, *, limit: int = 5, vault: str | None = None,
        related_limit: int = 0, lexical: bool = False, exclude_path: str | None = None,
    ) -> list[SearchHit]:
        """Ищет фрагменты по запросу и возвращает источники."""
        query = query.strip()
        if not query:
            raise IndexingError("Введите текст поискового запроса.")
        if not 1 <= limit <= 50:
            raise IndexingError("Число результатов должно быть от 1 до 50.")
        model = self._model.fingerprint()
        self._store.check_compatibility(model, vault=vault)
        vector = self._model.embed_query(query)
        if self._model.fingerprint() != model:
            raise IndexingError("Версия модели изменилась во время поиска. Повтори запрос.")
        return self._store.nearest(
            model, vector, limit, vault=vault, related_limit=related_limit,
            keywords=query if lexical else None, exclude_path=exclude_path,
        )

    def _batches(self, sources: MarkdownSources, model: EmbeddingIdentity) -> Iterator[IndexBatch]:
        """Готовит эмбеддинги частями и проверяет версию перед публикацией."""
        for group in batched(scan_vault(sources), _BATCH_SIZE):
            notes = []
            for result in group:
                if isinstance(result, VaultReadIssue):
                    raise IndexingError(
                        f"Не удалось прочитать «{result.path}». Индекс можно обновить после повторного чтения."
                    )
                notes.append(result)
            yield _index_batch(tuple(notes), self._model.embed)
        if self._model.fingerprint() != model:
            raise IndexingError("Версия модели изменилась во время построения индекса. Повтори запуск.")


def _index_batch(
    notes: tuple[ScannedNote, ...], embed: Callable[[list[str]], list[list[float]]]
) -> IndexBatch:
    """Вычисляет эмбеддинги фрагментов с контекстом заголовков."""
    for note in notes:
        if _contains_nul(note.properties):
            raise IndexingError(f"В свойствах «{note.path}» обнаружен нулевой символ из YAML.")
    passages = ((note, chunk) for note in notes for chunk in note.chunks)
    indexed = []
    for part in batched(passages, _BATCH_SIZE):
        texts = [
            " / ".join(dict.fromkeys((note.title, *chunk.headings)))[:_CONTEXT_CHARS] + "\n" + chunk.text
            for note, chunk in part
        ]
        vectors = embed(texts)
        indexed.extend(IndexedChunk(chunk, vector) for (_, chunk), vector in zip(part, vectors, strict=True))
    return IndexBatch(notes, tuple(indexed))


def _contains_nul(value: Property) -> bool:
    """Проверяет строки и ключи свойств перед передачей JSON в PostgreSQL."""
    if isinstance(value, str):
        return "\0" in value
    if isinstance(value, dict):
        return any("\0" in key or _contains_nul(child) for key, child in value.items())
    return any(_contains_nul(child) for child in value)


def _find_changes(
    sources: MarkdownSources, hashes: dict[str, str], should_stop: Callable[[], bool] | None
) -> _VaultChanges | None:
    """Сравнивает хеши и определяет пропавшие пути с учётом ошибок обхода."""
    seen = set()
    changed = []
    issues = []
    scanned = 0
    for result in sources.iter_markdown():
        if should_stop is not None and should_stop():
            return None
        seen.add(result.path)
        if isinstance(result, VaultReadIssue):
            issues.append(result)
        else:
            scanned += 1
            if hashes.get(result.path) != result.content_sha256:
                changed.append(result)

    removed = hashes.keys() - seen
    for issue in issues:
        if issue.reason == "directory":
            prefix = "" if issue.path == "." else f"{issue.path}/"
            removed = {path for path in removed if not path.startswith(prefix)}
    return _VaultChanges(scanned, changed, removed, issues, seen)


def _check_paths(sources: MarkdownSources, changes: _VaultChanges) -> None:
    """Проверяет состав хранилища ещё раз перед публикацией."""
    skipped = {issue.path for issue in changes.issues if issue.reason == "directory"}
    current = set()
    for result in sources.iter_paths():
        if isinstance(result, VaultReadIssue):
            if result.reason == "directory" and result.path not in skipped:
                raise IndexingError(f"Доступность папки «{result.path}» изменилась. Повтори сверку.")
            if result.reason != "directory":
                current.add(result.path)
        else:
            current.add(result)

    def visible(path: str) -> bool:
        """Исключает недоступные при первом обходе папки из сравнения."""
        return not any(folder == "." or path == folder or path.startswith(f"{folder}/") for folder in skipped)

    if {path for path in current if visible(path)} != {path for path in changes.seen if visible(path)}:
        raise IndexingError("Состав хранилища изменился во время обхода. Повтори сверку.")
