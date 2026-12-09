import re
from collections.abc import Callable
from datetime import date
from pathlib import PurePosixPath
from textwrap import shorten
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from idea_bot.services.semantic_search import IndexingError, SemanticSearch


_NEWLINE = re.compile(r"\r\n|\n|\r")
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\r\n|\n|\r")
_WORD = re.compile(r"[^\W_]+")
_REVIEW_CHARS = 400
MAX_SEARCH_EXCERPTS = 3
_QUERY_FILLER = {"когда", "последний", "последняя", "последнее", "найди", "поищи", "заметки", "записи"}
_LAST_EVENT = re.compile(
    r"\bкогда\b.*\bпоследн\w*\s+(?:раз|разговор\w*|встреч\w*|созвон\w*|общение|переписк\w*)\b",
    re.IGNORECASE | re.DOTALL,
)
_UNCONFIRMED_EVENT = re.compile(
    r"\b(?:нужно\s+будет|надо\s+будет|хочу|планиру\w*|собираюсь|собирался|предстоит|"
    r"созвонимся|встретимся|поговорим|напишу|увижусь|"
    r"не\s+(?:встретил\w*|общал\w*|созв[ао]ни\w*|разговаривал\w*|переписывал\w*|видел\w*|позвонил\w*))\b",
    re.IGNORECASE,
)
_MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа",
    "сентября", "октября", "ноября", "декабря",
)
_DATE = re.compile(
    r"\b(?:\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[./]\d{1,2}[./]\d{4}|"
    rf"\d{{1,2}}\s+(?:{'|'.join(_MONTHS)})\s+\d{{4}}(?:\s+года)?)\b",
    re.IGNORECASE,
)
_RELATIVE_DATE = re.compile(
    rf"\b(?:вчера|позавчера|на\s+прошлой\s+неделе|\d{{1,2}}\s+(?:{'|'.join(_MONTHS)})|\d{{1,2}}[./]\d{{1,2}})\b",
    re.IGNORECASE,
)


class SearchRequest(BaseModel):
    """Передаёт текст явного запроса к хранилищу."""

    query: str


class SearchExcerpt(BaseModel):
    """Содержит краткий фрагмент, координаты и при наличии исходную связь."""

    title: str
    path: str
    start_line: int
    end_line: int
    text: str
    related_from: str | None = None


class NoteSearchResult(BaseModel):
    """Передаёт найденные фрагменты или объясняет, почему поиск не выполнен."""

    kind: Literal["found", "empty", "needs_query", "unavailable"]
    excerpts: tuple[SearchExcerpt, ...] = ()
    answer: str | None = None
    detail: str = ""


class EvidenceCandidate(BaseModel):
    """Содержит индекс и текст фрагмента, проверяемого локальной моделью."""

    source: int
    title: str
    path: str
    headings: tuple[str, ...]
    text: str


class EvidenceRequest(BaseModel):
    """Передаёт вопрос и кандидатов для отбора подтверждений."""

    query: str
    candidates: tuple[EvidenceCandidate, ...]


class EvidenceQuote(BaseModel):
    """Указывает дословную цитату и номер подтверждающего фрагмента."""

    source: int = Field(strict=True)
    quote: str


class EvidenceAnswer(BaseModel):
    """Указывает короткий дословный ответ и источник."""

    source: int = Field(strict=True)
    text: str


class EvidenceReview(BaseModel):
    """Содержит подтверждения по убыванию релевантности и возможный краткий ответ."""

    matches: tuple[EvidenceQuote, ...]
    answer: EvidenceAnswer | None = None


class EvidenceModelError(Exception):
    """Сообщает о недоступности локальной проверки найденных фрагментов."""


class SearchSources(Protocol):
    """Задаёт хранилище, в котором должны открываться найденные пути."""

    vault_identity: str

    def has_markdown(self, path: str) -> bool:
        """Проверяет, что источник по-прежнему есть в хранилище."""
        ...


class NoteSearch:
    """Подбирает короткую выдачу для явного запроса к Obsidian."""

    def __init__(
        self, search: SemanticSearch, sources: SearchSources, review: Callable[[EvidenceRequest], EvidenceReview]
    ) -> None:
        """Подключает семантический поиск и локальную проверку источников."""
        self._search = search
        self._sources = sources
        self._review = review

    def run(self, request: SearchRequest) -> NoteSearchResult:
        """Возвращает по одному фрагменту каждой доступной прямой или связанной заметки."""
        query = request.query.strip()
        if not query:
            return NoteSearchResult(kind="needs_query")
        try:
            hits = self._search.search(
                query, limit=6, vault=self._sources.vault_identity, related_limit=2, lexical=True,
            )
        except IndexingError as error:
            return NoteSearchResult(kind="unavailable", detail=str(error))
        except OSError:
            return NoteSearchResult(kind="unavailable", detail="Проверь доступность PostgreSQL.")

        hits = [hit for hit in hits if self._sources.has_markdown(hit.chunk.path)]
        if not hits:
            return NoteSearchResult(kind="empty")
        query_terms = {
            word[:4] for word in _WORD.findall(query.casefold()) if len(word) >= 4 and word not in _QUERY_FILLER
        }
        candidates = tuple(
            EvidenceCandidate(
                source=number, title=hit.title[:100], path=hit.chunk.path[-160:],
                headings=tuple(heading[:90] for heading in hit.chunk.headings[-2:]),
                text=_review_text(hit.chunk.text, query_terms),
            )
            for number, hit in enumerate(hits, 1)
        )
        try:
            review = self._review(EvidenceRequest(query=query, candidates=candidates))
        except EvidenceModelError as error:
            return NoteSearchResult(kind="unavailable", detail=str(error))

        last_event = _LAST_EVENT.search(query) is not None
        verified = []
        for match in review.matches:
            if not 1 <= match.source <= len(hits):
                continue
            text = hits[match.source - 1].chunk.text
            quote = _find_quote(text, match.quote)
            if quote is None:
                continue
            event_date = None
            if last_event:
                context = _quote_sentence(text, quote)
                if _UNCONFIRMED_EVENT.search(context):
                    continue
                event_date = _event_date(context, candidates[match.source - 1])
            verified.append((match.source, quote, event_date))
        if last_event:
            verified.sort(key=lambda item: item[2][0] if item[2] else date.min, reverse=True)

        excerpts = []
        selected = {}
        used_paths = set()
        answer = None
        related = 0
        for source, quote, event_date in verified:
            hit = hits[source - 1]
            chunk = hit.chunk
            linked = hit.related_from is not None
            if chunk.path in used_paths or (linked and related >= 2):
                continue
            excerpts.append(SearchExcerpt(
                title=hit.title, path=chunk.path,
                start_line=chunk.start_line + len(_NEWLINE.findall(chunk.text[:quote.start()])),
                end_line=chunk.start_line + len(_NEWLINE.findall(chunk.text[:quote.end()])),
                text=shorten(quote.group(), width=260, placeholder="…"), related_from=hit.related_from,
            ))
            selected[source] = quote.group()
            if answer is None and event_date is not None:
                answer = event_date[1]
            used_paths.add(chunk.path)
            related += linked
            if len(excerpts) == MAX_SEARCH_EXCERPTS:
                break

        if not last_event and review.answer is not None and review.answer.source in selected:
            candidate = candidates[review.answer.source - 1]
            answer = _verified_answer(review.answer.text, selected[review.answer.source], candidate)
        if not excerpts:
            return NoteSearchResult(kind="empty")
        detail = "В этих фрагментах не удалось подтвердить точную дату." if last_event and answer is None else ""
        return NoteSearchResult(kind="found", excerpts=tuple(excerpts), answer=answer, detail=detail)


def _review_text(text: str, terms: set[str]) -> str:
    """Выбирает короткий непрерывный фрагмент вокруг слов запроса."""
    if len(text) <= _REVIEW_CHARS:
        return text
    hits = [
        (word.start(), word.group()[:4].casefold())
        for word in _WORD.finditer(text) if word.group()[:4].casefold() in terms
    ]
    if not hits:
        return text[:_REVIEW_CHARS]
    start = max(
        (max(0, position - 160) for position, _ in hits),
        key=lambda offset: len({term for position, term in hits if offset <= position < offset + _REVIEW_CHARS}),
    )
    return text[start : start + _REVIEW_CHARS]


def _event_date(quote: str, candidate: EvidenceCandidate) -> tuple[date, str] | None:
    """Читает явную дату из цитаты, раздела или датированной заметки."""
    if not _DATE.search(quote) and _RELATIVE_DATE.search(quote):
        return None
    for text in (quote, *reversed(candidate.headings), candidate.title, PurePosixPath(candidate.path).stem):
        labels = set(_DATE.findall(text))
        if len(labels) > 1:
            return None
        if labels:
            label, = labels
            parts = re.split(r"[-./\s]+", label)
            try:
                if len(parts[0]) == 4:
                    return date(*map(int, parts)), label
                day, month, year = parts[:3]
                month_number = int(month) if month.isdecimal() else _MONTHS.index(month.casefold()) + 1
                return date(int(year), month_number, int(day)), label
            except ValueError:
                return None
    return None


def _quote_sentence(text: str, quote: re.Match[str]) -> str:
    """Читает предложение целиком, чтобы цитата не скрывала отрицание или план."""
    start = max((end.end() for end in _SENTENCE_END.finditer(text, 0, quote.start())), default=0)
    end = quote.end()
    if text[end - 1] in ".!?" and (end == len(text) or text[end].isspace()):
        return text[start:end]
    stop = _SENTENCE_END.search(text, end)
    return text[start : stop.end() if stop else len(text)]


def _find_quote(text: str, quote: str) -> re.Match[str] | None:
    """Находит дословную цитату, допуская выравнивание пробелов и переводов строк."""
    words = quote.split()
    if not words or not 8 <= len(quote) <= 400:
        return None
    return re.search(r"\s+".join(map(re.escape, words)), text)


def _verified_answer(answer: str, quote: str, candidate: EvidenceCandidate) -> str | None:
    """Принимает только точный фрагмент цитаты или буквальную дату из её заголовка или пути."""
    value = " ".join(answer.split())
    if not value or len(value) > 160:
        return None
    if value in " ".join(quote.split()):
        return value
    if _DATE.fullmatch(value) and any(value in field for field in (candidate.title, candidate.path, *candidate.headings)):
        return value
    return None
