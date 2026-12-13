import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from pathlib import PurePosixPath
from textwrap import shorten
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from idea_bot.repositories.obsidian import MarkdownSource, VaultReadIssue
from idea_bot.services.obsidian_scan import ScannedNote, parse_markdown
from idea_bot.services.semantic_search import IndexingError, SearchHit, SemanticSearch


_NEWLINE = re.compile(r"\r\n|\n|\r")
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\r\n|\n|\r")
_STALE_SOURCE = "Часть заметок изменилась после индексации. Проверь результат после сверки индекса."
_WORD = re.compile(r"[^\W_]+")
_REVIEW_CHARS = 400
MAX_SEARCH_EXCERPTS = 3
_QUERY_FILLER = {"когда", "последний", "последняя", "последнее", "найди", "поищи", "заметки", "записи"}
_IDEA_FILLER = {"хочу", "идея", "надо", "нужно", "сделать", "чтобы", "можно", "давай", "перед", "после"}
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
type FindingKind = Literal["discussed", "attempted", "applied", "implemented"]
type EvidenceStance = Literal["confirmed", "denied", "uncertain"]


_PLANNED_FINDING = re.compile(
    r"\b(?:планиру\w*|запланирова\w*|собира(?:юсь|лся|лась|лись)|"
    r"хочу|хотел[аи]?|предстоит|надо|нужно|стоит|предложил[аи]?|решил[аи]?|было\s+бы)\s+\w+|"
    r"\b(?:план|идея|задача)\s*:",
    re.IGNORECASE,
)
_EXPLICIT_NEGATION = re.compile(r"\b(?:не|нет|никогда|отказ\w*|отмен\w*)\b", re.IGNORECASE)
_FINDING_VERBS: dict[FindingKind, str] = {
    "discussed": r"обсужда\w*|обсуди\w*",
    "attempted": r"пробовал\w*|попроб\w*|пытал\w*",
    "applied": r"применял\w*|применил\w*|использовал\w*|использую|пользуюсь",
    "implemented": r"реализова\w*|внедри\w*|завершил\w*|доделал\w*|доработал\w*|сделал\w*|готов[аоы]?",
}
_IMPLEMENTATION_PROOF = re.compile(
    r"\b(?:реализовал[аи]?|реализован[аоы]?|внедрил[аи]?|внедр[её]н[аоы]?|"
    r"сделал[аи]?|сделан[аоы]?|написал[аи]?|настроил[аи]?|добавил[аи]?|"
    r"доработал[аи]?|доделал[аи]?|завершил[аи]?|заверш[её]н[аоы]?|"
    r"запустил[аи]?|готов[аоы]?|работает)\b",
    re.IGNORECASE,
)
_CLAUSE_BOUNDARY = re.compile(
    r"\s*(?:;\s*|,\s+(?:а|но|зато|однако|тогда как|и параллельно)\s+|"
    rf"(?:,\s*|\s+и\s+)(?=(?:(?:уже|ещё|потом|отдельно)\s+)*(?:{_IMPLEMENTATION_PROOF.pattern}))"
    r"|(?P<and>\s+и\s+))",
    re.IGNORECASE,
)
_COMPARISON_ACTION = re.compile(
    rf"(?:{_IMPLEMENTATION_PROOF.pattern}|\b(?:{'|'.join(_FINDING_VERBS.values())})\b)", re.IGNORECASE,
)
_OTHER_AUTHOR = re.compile(
    r"\b(?:коллег[аи]\w*|команд[аы]\w*|автор\w*|они|он[аи]?|партн[её]р\w*)\b", re.IGNORECASE,
)
_NO_OVERLAP = re.compile(r"\s*(?:ничего(?:\s+общего)?|нет(?:\s+совпадений)?|совпадений\s+нет)[.!]?\s*", re.IGNORECASE)


class SearchRequest(BaseModel):
    """Передаёт текст явного запроса к хранилищу."""

    query: str
    history: bool = False
    compare: bool = False
    exclude_path: str | None = None


class SearchExcerpt(BaseModel):
    """Содержит краткий фрагмент, координаты и при наличии исходную связь."""

    title: str
    path: str
    start_line: int
    end_line: int
    text: str
    related_from: str | None = None
    finding: FindingKind | None = None
    stance: EvidenceStance = "uncertain"
    overlap: str = ""
    difference: str = ""


class SearchFinding(BaseModel):
    """Связывает вывод о действии с номерами подтверждающих цитат в выдаче."""

    kind: FindingKind
    status: Literal["confirmed", "denied", "uncertain", "conflicting"]
    sources: tuple[int, ...] = ()


class NoteSearchResult(BaseModel):
    """Передаёт найденные фрагменты или объясняет, почему поиск не выполнен."""

    kind: Literal["found", "empty", "needs_query", "unavailable"]
    excerpts: tuple[SearchExcerpt, ...] = ()
    answer: str | None = None
    detail: str = ""
    findings: tuple[SearchFinding, ...] = ()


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
    history: bool = False
    compare: bool = False


class EvidenceQuote(BaseModel):
    """Указывает дословную цитату и номер подтверждающего фрагмента."""

    source: int = Field(strict=True)
    quote: str
    finding: FindingKind | None = None
    stance: EvidenceStance = "uncertain"
    overlap: str = ""
    difference: str = ""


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

    def read_markdown(self, path: str) -> MarkdownSource | VaultReadIssue:
        """Читает версию заметки на момент проверки цитаты."""
        ...


@dataclass(frozen=True, slots=True)
class _VerifiedQuote:
    """Хранит проверенные координаты цитаты и оценку её содержания."""

    source: int
    hit: SearchHit
    start: int
    end: int
    event_date: tuple[date, str] | None
    finding: FindingKind | None
    stance: EvidenceStance
    overlap: str
    difference: str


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
                exclude_path=request.exclude_path,
            )
        except IndexingError as error:
            return NoteSearchResult(kind="unavailable", detail=str(error))
        except OSError:
            return NoteSearchResult(kind="unavailable", detail="Проверь доступность PostgreSQL.")

        hits = [
            hit for hit in hits
            if hit.chunk.path != request.exclude_path and self._sources.has_markdown(hit.chunk.path)
        ]
        if not hits:
            return NoteSearchResult(kind="empty")
        query_terms = {
            word[:4] for word in _WORD.findall(query.casefold())
            if len(word) >= 4 and word not in _QUERY_FILLER and (not request.compare or word not in _IDEA_FILLER)
        }
        candidates = tuple(
            EvidenceCandidate(
                source=number, title=hit.title[:100], path=hit.chunk.path[-160:],
                headings=tuple(heading[:90] for heading in hit.chunk.headings[-2:]),
                text=_comparison_text(hit.chunk.text, query_terms) if request.compare else _review_text(
                    hit.chunk.text, query_terms,
                ),
            )
            for number, hit in enumerate(hits, 1)
        )
        requested = () if request.compare else _requested_findings(query)
        last_event = not request.compare and _LAST_EVENT.search(query) is not None
        history = not last_event and (request.compare or request.history or bool(requested))
        try:
            review = self._review(EvidenceRequest(
                query=query, candidates=candidates, history=history, compare=request.compare,
            ))
        except EvidenceModelError as error:
            return NoteSearchResult(kind="unavailable", detail=str(error))

        verified = []
        current_sources: dict[str, MarkdownSource | VaultReadIssue] = {}
        changed_notes: dict[str, ScannedNote] = {}
        stale = False
        for match in review.matches:
            source = _quote_source(candidates, match, ignore_case=request.compare)
            if source is None:
                continue
            hit = hits[source - 1]
            if hit.content_sha256 is not None:
                path = hit.chunk.path
                if path not in current_sources:
                    current_sources[path] = self._sources.read_markdown(path)
                current = current_sources[path]
                if isinstance(current, VaultReadIssue):
                    stale = True
                    continue
                if current.content_sha256 != hit.content_sha256:
                    if path not in changed_notes:
                        note, = parse_markdown((current,))
                        assert isinstance(note, ScannedNote)
                        changed_notes[path] = note
                    live_hit = _relocate(hit, changed_notes[path], match.quote, ignore_case=request.compare)
                    if live_hit is None:
                        stale = True
                        continue
                    hit = live_hit
            text = hit.chunk.text
            quote = _find_quote(text, match.quote, ignore_case=request.compare)
            if quote is None:
                continue
            start, end = quote.start(), quote.end()
            event_date = None
            stance = match.stance
            overlap = match.overlap
            if last_event:
                sentence_start, sentence_end = _sentence_bounds(text, quote)
                context = text[sentence_start:sentence_end]
                if _UNCONFIRMED_EVENT.search(context):
                    continue
                event_date = _event_date(context, _current_candidate(candidates[source - 1], hit))
            finding = match.finding if history and not last_event else None
            if request.compare:
                start, end, bounded = _comparison_bounds(text, quote, query_terms)
                context = text[start:end]
                if _NO_OVERLAP.fullmatch(overlap):
                    continue
                if not overlap.strip():
                    shared = {word[:4] for word in _WORD.findall(context.casefold())} & query_terms
                    if len(shared) < 2:
                        continue
                    overlap = context
                evidence = text[max(start, quote.start()):min(end, quote.end())]
                finding, stance = _comparison_proof(context, evidence) if bounded else (None, "uncertain")
            elif finding is not None:
                start, end = _sentence_bounds(text, quote)
                context = text[start:end]
                stance = _checked_stance(finding, stance, context)
                if stance is None:
                    continue
            difference = _comparison_difference(match, query, text[start:end]) if request.compare else ""
            verified.append(_VerifiedQuote(source, hit, start, end, event_date, finding, stance, overlap, difference))
        conflicts: set[FindingKind] = set()
        if last_event:
            verified.sort(key=lambda item: item.event_date[0] if item.event_date else date.min, reverse=True)
        else:
            positive = {item.finding for item in verified if item.finding is not None and item.stance == "confirmed"}
            negative = {item.finding for item in verified if item.finding is not None and item.stance == "denied"}
            conflicts = positive & negative
            reserved = []
            if not request.compare and conflicts:
                first = next(item for item in verified if item.finding in conflicts and item.stance != "uncertain")
                opposite = next(
                    item for item in verified
                    if item.finding == first.finding and item.stance not in (first.stance, "uncertain")
                )
                reserved = [first, opposite]
            verified = reserved + [item for item in verified if item not in reserved]

        excerpts = []
        selected = {}
        used_sources = set()
        answer = None
        related = 0
        for item in verified:
            hit = item.hit
            chunk = hit.chunk
            linked = hit.related_from is not None
            key = (chunk.path, None, "uncertain") if request.compare else (chunk.path, item.finding, item.stance)
            if key in used_sources or (linked and related >= 2):
                continue
            quote_text = chunk.text[item.start:item.end]
            excerpts.append(SearchExcerpt(
                title=hit.title, path=chunk.path,
                start_line=chunk.start_line + len(_NEWLINE.findall(chunk.text[:item.start])),
                end_line=chunk.start_line + len(_NEWLINE.findall(chunk.text[:item.end])),
                text=shorten(quote_text, width=260, placeholder="…"), related_from=hit.related_from,
                finding=item.finding, stance=item.stance,
                overlap=shorten(item.overlap, width=220, placeholder="…"),
                difference=shorten(item.difference, width=220, placeholder="…"),
            ))
            selected[item.source] = (quote_text, hit)
            if answer is None and item.event_date is not None:
                answer = item.event_date[1]
            used_sources.add(key)
            related += linked
            if len(excerpts) == MAX_SEARCH_EXCERPTS:
                break

        findings = () if last_event else _findings(excerpts, requested, conflicts)
        can_answer = not findings or (
            re.search(r"\bкогда\b", query, re.IGNORECASE)
            and all(finding.status == "confirmed" for finding in findings)
        )
        if not last_event and can_answer and review.answer is not None and review.answer.source in selected:
            quote_text, hit = selected[review.answer.source]
            candidate = _current_candidate(candidates[review.answer.source - 1], hit)
            answer = _verified_answer(review.answer.text, quote_text, candidate)
        details = [_STALE_SOURCE] if stale else []
        if not excerpts:
            return NoteSearchResult(kind="empty", detail=" ".join(details))
        if last_event and answer is None:
            details.append("В этих фрагментах не удалось подтвердить точную дату.")
        return NoteSearchResult(
            kind="found", excerpts=tuple(excerpts), answer=answer, detail=" ".join(details), findings=findings,
        )


def _relocate(hit: SearchHit, note: ScannedNote, quote: str, *, ignore_case: bool) -> SearchHit | None:
    """Переносит цитату, если сохранились её фрагмент и тема раздела."""
    if note.title != hit.title:
        return None
    matches = []
    for chunk in note.chunks:
        match = _find_quote(chunk.text, quote, ignore_case=ignore_case)
        if match is not None:
            if _find_quote(chunk.text[match.end():], quote, ignore_case=ignore_case):
                return None
            matches.append(chunk)
    if len(matches) != 1:
        return None
    chunk, = matches
    if chunk.headings != hit.chunk.headings or hit.chunk.text.strip() not in chunk.text:
        return None
    return replace(hit, chunk=chunk, content_sha256=note.content_sha256)


def _current_candidate(candidate: EvidenceCandidate, hit: SearchHit) -> EvidenceCandidate:
    """Использует заголовки актуального фрагмента при проверке точной даты."""
    return candidate.model_copy(update={"title": hit.title, "headings": hit.chunk.headings})


def _comparison_bounds(text: str, quote: re.Match[str], terms: set[str]) -> tuple[int, int, bool]:
    """Ограничивает доказательство частью предложения на сравниваемую тему."""
    start, end = _sentence_bounds(text, quote)
    clauses = []
    left = start
    for boundary in _CLAUSE_BOUNDARY.finditer(text, start, end):
        if boundary["and"] is not None and not (
            _COMPARISON_ACTION.search(text, left, boundary.start())
            and _COMPARISON_ACTION.search(text, boundary.end(), end)
        ):
            continue
        clauses.append((left, boundary.start()))
        left = boundary.end()
    clauses.append((left, end))
    touched = [(left, right) for left, right in clauses if left < quote.end() and right > quote.start()]
    if len(touched) == 1:
        return (*touched[0], True)
    scores = [
        len({word[:4] for word in _WORD.findall(text[left:right].casefold())} & terms)
        for left, right in touched
    ]
    if scores and (best := max(scores)) and scores.count(best) == 1:
        return (*touched[scores.index(best)], True)
    return start, end, False


def _comparison_proof(sentence: str, quote: str) -> tuple[FindingKind | None, EvidenceStance]:
    """Ищет явное выполнение в том предложении, которое подтвердило совпадение."""
    proof = _IMPLEMENTATION_PROOF.search(sentence)
    if proof is None or not _IMPLEMENTATION_PROOF.search(quote) or _OTHER_AUTHOR.search(sentence[:proof.start()]):
        return None, "uncertain"
    before = sentence[:proof.start()]
    if re.search(r"\bне\s+(?:(?:успел[аи]?|удалось)\s+)?$", before, re.IGNORECASE):
        return "implemented", "denied"
    if _PLANNED_FINDING.search(before) or _EXPLICIT_NEGATION.search(before):
        return "implemented", "uncertain"
    return "implemented", "confirmed"


def _comparison_difference(match: EvidenceQuote, idea: str, context: str) -> str:
    """Принимает цитируемую деталь идеи, если она не повторяет общий фрагмент."""
    difference = " ".join(match.difference.split()).strip(" .!?…")
    if not difference or difference.casefold() not in " ".join(idea.casefold().split()):
        return ""
    shared = {word[:2] for word in _WORD.findall(f"{match.overlap} {context}".casefold())}
    for part in re.split(r"[,;]|\s+и\s+", difference, flags=re.IGNORECASE):
        keywords = {
            word[:2] for word in _WORD.findall(part.casefold()) if len(word) >= 4 and word not in _IDEA_FILLER
        }
        if keywords - shared:
            return part.strip()
    return ""


def _checked_stance(kind: FindingKind, stance: EvidenceStance, sentence: str) -> EvidenceStance | None:
    """Ослабляет утверждение, когда целое предложение описывает намерение или отрицание."""
    if stance == "denied" and not _EXPLICIT_NEGATION.search(sentence):
        return None
    verbs = _FINDING_VERBS[kind]
    if stance != "confirmed":
        return stance
    plan = _PLANNED_FINDING.search(sentence)
    if (plan and not re.search(rf"\b(?:{verbs})\b", sentence[:plan.start()], re.IGNORECASE)) or re.search(
        rf"\bне\s+(?:(?:успел[аи]?|удалось)\s+)?(?:{verbs})\b", sentence, re.IGNORECASE,
    ):
        return "uncertain"
    return stance


def _requested_findings(query: str) -> tuple[FindingKind, ...]:
    """Находит явно запрошенные типы действий."""
    return tuple(
        kind for kind, verbs in _FINDING_VERBS.items()
        if re.search(rf"\b(?:{verbs})\b", query, re.IGNORECASE)
    )


def _findings(
    excerpts: list[SearchExcerpt], requested: tuple[FindingKind, ...], conflicts: set[FindingKind]
) -> tuple[SearchFinding, ...]:
    """Сводит подтверждения по каждому действию, сохраняя обе стороны разногласия."""
    grouped: dict[FindingKind, list[tuple[int, EvidenceStance]]] = {}
    for number, excerpt in enumerate(excerpts, 1):
        if excerpt.finding is not None:
            grouped.setdefault(excerpt.finding, []).append((number, excerpt.stance))

    for kind in requested:
        grouped.setdefault(kind, [])

    findings = []
    for kind, evidence in grouped.items():
        confirmed = tuple(number for number, stance in evidence if stance == "confirmed")
        denied = tuple(number for number, stance in evidence if stance == "denied")
        if kind in conflicts and confirmed and denied:
            findings.append(SearchFinding(kind=kind, status="conflicting", sources=tuple(sorted(confirmed + denied))))
        elif kind not in conflicts and (confirmed or denied):
            findings.append(SearchFinding(kind=kind, status="confirmed" if confirmed else "denied", sources=confirmed or denied))
        else:
            findings.append(SearchFinding(kind=kind, status="uncertain", sources=tuple(number for number, _ in evidence)))
    return tuple(findings)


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


def _comparison_text(text: str, terms: set[str]) -> str:
    """Выделяет предложение с несколькими словами идеи или оставляет исходный фрагмент."""
    excerpt = _review_text(text, terms)
    if excerpt != text:
        return excerpt
    ends = [0, *(match.end() for match in _SENTENCE_END.finditer(excerpt)), len(excerpt)]
    sentences = [excerpt[start:end] for start, end in zip(ends, ends[1:]) if end > start]
    if not sentences:
        return excerpt
    scored = [
        (len({word[:4] for word in _WORD.findall(sentence.casefold())} & terms), sentence)
        for sentence in sentences
    ]
    score, best = max(scored, key=lambda item: item[0])
    if score >= 2 and sum(count == score for count, _ in scored) == 1:
        return best.strip()
    return excerpt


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


def _sentence_bounds(text: str, quote: re.Match[str]) -> tuple[int, int]:
    """Находит границы предложения, чтобы цитата не скрывала отрицание или план."""
    start = max((end.end() for end in _SENTENCE_END.finditer(text, 0, quote.start())), default=0)
    while start < quote.start() and text[start].isspace():
        start += 1
    end = quote.end()
    if text[end - 1] not in ".!?" or (end < len(text) and not text[end].isspace()):
        stop = _SENTENCE_END.search(text, end)
        end = stop.end() if stop else len(text)
    while text[end - 1].isspace():
        end -= 1
    return start, end


def _find_quote(text: str, quote: str, *, ignore_case: bool = False) -> re.Match[str] | None:
    """Находит цитату в источнике с учётом допустимых отличий в пробелах и регистре."""
    words = quote.split()
    if not words or not 8 <= len(quote) <= 400:
        return None
    pattern = r"\s+".join(map(re.escape, words))
    match = re.search(pattern, text)
    if match is None and ignore_case:
        return re.search(pattern, text, flags=re.IGNORECASE)
    return match


def _quote_source(
    candidates: tuple[EvidenceCandidate, ...], match: EvidenceQuote, *, ignore_case: bool = False
) -> int | None:
    """Исправляет номер цитаты, только если она встречается в одном присланном фрагменте."""
    if not 1 <= match.source <= len(candidates):
        return None
    if _find_quote(candidates[match.source - 1].text, match.quote, ignore_case=ignore_case):
        return match.source
    sources = [
        candidate.source for candidate in candidates
        if _find_quote(candidate.text, match.quote, ignore_case=ignore_case)
    ]
    return sources[0] if len(sources) == 1 else None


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
