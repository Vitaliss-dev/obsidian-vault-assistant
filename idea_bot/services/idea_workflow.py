import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, Protocol, Required, TypedDict, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import StateSnapshot
from pydantic import BaseModel, ConfigDict, Field
from psycopg import Error

from idea_bot.services.drafts import Draft
from idea_bot.services.note_search import NoteSearchResult, SearchRequest
from idea_bot.services.save_idea import IdeaRepository, TitleGenerator, save_idea


_LOGGER = logging.getLogger(__name__)
_TEXT_COMMAND = re.compile(
    r"\AЗапиши[ \t]+идею[ \t]*:[ \t]*(?P<idea>.*)", re.IGNORECASE | re.DOTALL
)
_VOICE_COMMAND = re.compile(
    r"\A\s*запиши\s+идею(?=$|[\s:,.!?…;—–-])[\s:,.!?…;—–-]*(?P<idea>.*)",
    re.IGNORECASE | re.DOTALL,
)
_EMPTY_SAVE_COMMAND = re.compile(
    r"(?:(?:запиши|сохрани|создай|заведи|добавь|оформи|сделай)\s+"
    r"(?:(?:новую|отдельную|эту|мою)\s+)?(?:идею|заметку|запись)"
    r"(?:\s+в\s+(?:obsidian|обсидиане?))?|"
    r"(?:зафиксируй|занеси|запиши|сохрани)(?:те)?\s+в\s+(?:obsidian|обсидиане?))[\s.!?:…]*",
    re.IGNORECASE,
)
_EDIT_COMMAND = re.compile(
    r"\A\s*(?:переформулируй|отредактируй|улучши формулировку|помоги переформулировать)"
    r"\b[^:\n!?]*:\s*(?P<idea>\S.*)",
    re.IGNORECASE | re.DOTALL,
)
_EMPTY_EDIT_COMMAND = re.compile(
    r"(?:переформулируй|отредактируй|улучши формулировку|помоги переформулировать)"
    r"(?:\s+(?:мою\s+идею|текст|это))?[\s.!?:…]*",
    re.IGNORECASE,
)
_SEARCH_COMMAND = re.compile(
    r"\A\s*(?:/search(?:@[a-z\d_]+)?(?=\s|$)\s*|"
    r"(?:найди|поищи|поищите|найдите)\s+в\s+"
    r"(?:obsidian|обсидиане|моих\s+заметках|заметках)(?=$|[\s:,.!?…—–-])[\s:,.!?…—–-]*)"
    r"(?P<query>.*)\Z", re.IGNORECASE | re.DOTALL,
)
_HISTORY_QUESTION = re.compile(
    r"\A\s*(?:а\s+)?я\s+(?:это\s+)?уже\s+"
    r"(?:делал|пробовал|обсуждал|записывал|применял|применил|использовал|реализовал|внедрил)[аи]?\b"
    r"(?P<topic>[^?]*)\?\s*\Z",
    re.IGNORECASE,
)
_VAGUE_SEARCH_TOPIC = re.compile(
    r"(?:(?:это|такое)|(?:(?:что|чего)[- ](?:то|нибудь)\s+)?похож(?:ее|его)|"
    r"(?:(?:что|чего)[- ](?:то|нибудь)\s+)?подобн(?:ое|ого))?", re.IGNORECASE,
)
_NOTE_REFERENCE = re.compile(r"\b(?:obsidian|обсидиан\w*|дневник\w*|заметк\w*|записи|записей)\b", re.IGNORECASE)
_SEARCH_VERB = re.compile(r"\b(?:найди(?:те)?|поищи(?:те)?|посмотри(?:те)?|проверь(?:те)?|напомни(?:те)?)\b", re.IGNORECASE)
_PERSONAL_REFERENCE = re.compile(r"\b(?:я|мы|у меня|у нас|мои|моих|моём|свои|своих)\b", re.IGNORECASE)
_PAST_REFERENCE = re.compile(
    r"\b(?:вчера|позавчера|раньше|уже|был[аио]?|делал[аи]?|пробовал[аи]?|записывал[аи]?|"
    r"последний\s+раз|(?:общал|встречал|переписывал|видел)(?:ся|ась|ись)|"
    r"(?:обсуждал|говорил|писал|видел|попробовал|применял|применил|использовал|реализовал|внедрил|сделал)[аи]?|"
    r"на\s+прошлой\s+неделе|в\s+прошлом\s+месяце)\b",
    re.IGNORECASE,
)
_QUESTION_START = re.compile(
    r"\A\s*(?:а\s+)?(?:как\w*|когда|где|что|кто|кого|кому|с\s+кем|о\s+ч[её]м|"
    r"сколько|почему|зачем|есть\s+ли)\b", re.IGNORECASE,
)
_FIRST_PERSON_QUESTION = re.compile(r"\A\s*(?:а\s+)?(?:не\s+)?\w+\s+ли\s+(?:я|мы)\b", re.IGNORECASE)
_WORK_HISTORY_QUESTION = re.compile(
    r"\A\s*(?:а\s+)?что\s+(?:я|мы)\s+(?:(?:уже|раньше)\s+)?делал[аи]?\b", re.IGNORECASE,
)
_SAVE_VERB = re.compile(
    r"\b(?:запиш(?:и|ите)|записать|сохран(?:и|ите|ить)|созда(?:й|йте|ть)|"
    r"завед(?:и|ите)|завести|добав(?:ь|ьте|ить)|оформ(?:и|ите|ить)|сдела(?:й|йте|ть)|"
    r"зафиксируй(?:те)?|зафиксировать|занеси(?:те)?|занести)\b",
    re.IGNORECASE,
)
_SAVE_NEGATION = re.compile(
    r"\bне\s+(?:нужно\s+|надо\s+)?(?:запис\w*|запиш\w*|сохран\w*|созда\w*|"
    r"завед\w*|завест\w*|добав\w*|оформ\w*|сдела\w*|(?:за)?фиксир\w*|занес\w*|занос\w*)\b",
    re.IGNORECASE,
)
_TENTATIVE_SAVE = re.compile(
    r"\b(?:(?:стоит|надо|нужно)\s+ли|у\s+меня\s+(?:есть\s+)?идея)\b",
    re.IGNORECASE,
)
_CANCEL_SAVE_COMMAND = re.compile(
    r"(?:[\n.!?…;,]|^)[ \t]*(?:нет\b[\s,.:—–-]*)?"
    r"(?:(?:пока\s+|всё-таки\s+)?(?:ничего\s+)?не\s+"
    r"(?:сохраняй(?:те)?|записывай(?:те)?|сохрани(?:те)?|запиши(?:те)?)"
    r"(?:\s+(?:это|ничего|идею|заметку))?|отмени(?:те)?\s+(?:запись|сохранение))"
    r"[\s.!?…]*\Z",
    re.IGNORECASE,
)
_SEPARATORS = " \t\r\n:;,.!?…-–—«»„“”\"'()"

IdeaIntent = Literal["save", "idea", "edit", "clarify", "unclear", "other", "search"]
ReplyKind = Literal["saved", "draft", "question", "ignore", "unavailable", "search"]


class IntentRequest(BaseModel):
    """Передаёт модели текст сообщения или расшифровки для определения намерения."""

    text: str


class IntentDecision(BaseModel):
    """Описывает выбранное моделью намерение и данные для соответствующего маршрута."""

    model_config = ConfigDict(extra="forbid")

    intent: IdeaIntent
    idea_text: str | None = Field(default=None, description="Дословный исходный фрагмент для save или edit.")
    question: str | None = Field(
        default=None, max_length=300, description="Один конкретный вопрос для clarify."
    )


class RevisionRequest(BaseModel):
    """Передаёт модели исходный фрагмент для редактуры."""

    text: str


class RevisionResult(BaseModel):
    """Возвращает непустой вариант формулировки."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    edited_text: str = Field(min_length=1)


class IntentModelError(Exception):
    """Сообщает о недоступности модели или непригодном ответе."""


class IdeaModel(TitleGenerator, Protocol):
    """Определяет намерение, предлагает редакцию и название заметки."""

    def classify(self, request: IntentRequest) -> IntentDecision:
        """Возвращает проверенное решение модели."""
        ...

    def revise(self, request: RevisionRequest) -> RevisionResult:
        """Предлагает формулировку для указанного исходника."""
        ...


class IdeaInput(TypedDict):
    """Описывает сообщение и ключ, по которому запись можно безопасно повторить."""

    text: str
    source_id: str
    from_voice: bool
    quoted_text: NotRequired[str]


@dataclass(frozen=True, slots=True)
class IdeaReply:
    """Возвращает обработчику результат записи, текст черновика или вопрос."""

    kind: ReplyKind
    text: str = ""
    path: Path | None = None
    draft: Draft | None = None
    search: NoteSearchResult | None = None


class _ReplyData(TypedDict, total=False):
    """Хранит результат графа простыми значениями в контрольной точке."""

    kind: Required[ReplyKind]
    text: str
    filename: str
    original: str
    revision: str | None
    search: dict[str, object]


class _ReplyContext(TypedDict):
    """Передаёт следующему проходу текст и вопрос из связанной контрольной точки."""

    original: str
    question: str
    from_voice: bool


class _GraphInput(IdeaInput, total=False):
    """Принимает новое сообщение и при наличии контекст ответа."""

    previous: _ReplyContext


class _IdeaOutput(TypedDict):
    """Ограничивает выход графа записываемым результатом."""

    reply: _ReplyData


class _DecisionData(TypedDict):
    """Хранит проверенное решение модели в контрольной точке."""

    intent: IdeaIntent
    idea_text: str | None
    question: str | None
    query: NotRequired[str]


class _IdeaState(_GraphInput, total=False):
    """Хранит вход, решение и результат обработки сообщения."""

    decision: _DecisionData
    reply: _ReplyData


def _source_and_request(text: str, suggested: str | None) -> tuple[str, str] | None:
    """Находит исходный фрагмент рядом с просьбой и сохраняет его оригинальное написание."""
    idea = (suggested or "").strip()
    if not idea:
        return None
    for match in re.finditer(re.escape(idea), text, re.IGNORECASE):
        before, after = text[: match.start()], text[match.end() :]
        if (before and before[-1].isalnum() and idea[0].isalnum()) or (
            after and after[0].isalnum() and idea[-1].isalnum()
        ):
            continue
        before, after = before.strip(_SEPARATORS), after.strip(_SEPARATORS)
        if bool(before) != bool(after):
            return match.group(), before or after
    return None


def _explicit_save_request(request: str) -> bool:
    """Проверяет явное поручение сохранить фрагмент без отрицания и сомнения."""
    return bool(
        _SAVE_VERB.search(request)
        and not _SAVE_NEGATION.search(request)
        and not _TENTATIVE_SAVE.search(request)
    )


def explicit_search_query(text: str) -> str | None:
    """Возвращает тему команды, пустую строку для запроса без темы или None."""
    command = _SEARCH_COMMAND.fullmatch(text)
    if command is not None:
        return command["query"].strip()
    history = _HISTORY_QUESTION.fullmatch(text)
    if history is not None:
        return "" if _VAGUE_SEARCH_TOPIC.fullmatch(history["topic"].strip()) else text.strip()
    if (
        (_QUESTION_START.match(text) or _FIRST_PERSON_QUESTION.match(text))
        and _PERSONAL_REFERENCE.search(text)
        and _PAST_REFERENCE.search(text)
    ):
        return text.strip()
    return None


def standalone_request(text: str, *, from_voice: bool) -> bool:
    """Распознаёт команду, которая должна пройти независимо от состояния черновика."""
    command = _VOICE_COMMAND if from_voice else _TEXT_COMMAND
    prefix, separator, _ = text.partition(":")
    return bool(
        command.match(text)
        or (separator and _EMPTY_SAVE_COMMAND.fullmatch(prefix.strip()))
        or _EDIT_COMMAND.match(text)
        or explicit_search_query(text) is not None
    )


class IdeaWorkflow:
    """Маршрутизирует текст и расшифровку через один граф LangGraph."""

    def __init__(
        self, repository: IdeaRepository, model: IdeaModel, *,
        checkpointer: BaseCheckpointSaver | None = None,
        search: Callable[[SearchRequest], NoteSearchResult] | None = None,
    ) -> None:
        """Собирает граф и при наличии подключает хранилище контрольных точек."""
        self._repository = repository
        self._model = model
        self._search_notes = search
        self._persistent = checkpointer is not None
        builder = StateGraph(_IdeaState, input_schema=_GraphInput, output_schema=_IdeaOutput)
        builder.add_node("classify", self._classify)
        builder.add_node("save", self._save)
        builder.add_node("draft", self._draft)
        builder.add_node("edit", self._edit)
        builder.add_node("clarify", self._clarify)
        builder.add_node("ignore", self._ignore)
        builder.add_node("followup", self._followup)
        builder.add_node("search", self._search)
        builder.add_conditional_edges(START, self._entry)
        builder.add_conditional_edges(
            "classify",
            self._route,
            {
                "save": "save",
                "idea": "draft",
                "unclear": "draft",
                "edit": "edit",
                "clarify": "clarify",
                "other": "ignore",
                "search": "search",
            },
        )
        for node in ("save", "draft", "edit", "clarify", "ignore", "followup", "search"):
            builder.add_edge(node, END)
        self._graph = builder.compile(checkpointer=checkpointer)

    def run(self, request: IdeaInput, *, reply_to: str | None = None) -> IdeaReply:
        """Обрабатывает сообщение самостоятельно или в контексте вопроса или черновика."""
        cached = self.resume(request["source_id"])
        if cached is not None:
            return cached

        inputs = cast(_GraphInput, {**request})
        if reply_to is not None:
            previous = self._finished_state(reply_to)
            if previous is None or previous["reply"]["kind"] not in ("question", "draft"):
                return IdeaReply("unavailable")
            inputs["previous"] = _ReplyContext(
                original=previous["reply"]["original"],
                question=previous["reply"].get("text", ""),
                from_voice=previous["from_voice"],
            )
        output = self._invoke(inputs, request["source_id"])
        return self._reply({**inputs, **output})

    def resume(self, source_id: str) -> IdeaReply | None:
        """Завершает прерванный проход или возвращает его готовый результат."""
        snapshot = self._snapshot(source_id)
        if snapshot is not None and snapshot.next:
            self._invoke(None, source_id)
            snapshot = self._snapshot(source_id)
        if snapshot is None or "reply" not in snapshot.values:
            return None
        return self._reply(cast(_IdeaState, snapshot.values))

    def _finished_state(self, source_id: str) -> _IdeaState | None:
        """Читает контрольную точку после завершения всех узлов графа."""
        snapshot = self._snapshot(source_id)
        if snapshot is None or snapshot.next or "reply" not in snapshot.values:
            return None
        return cast(_IdeaState, snapshot.values)

    def _snapshot(self, source_id: str) -> StateSnapshot | None:
        """Читает состояние графа, когда включено хранилище контрольных точек."""
        if not self._persistent:
            return None
        try:
            return self._graph.get_state(self._config(source_id))
        except Error:
            raise OSError("Не удалось прочитать состояние диалога из PostgreSQL.") from None

    def _invoke(self, inputs: _GraphInput | None, source_id: str) -> _IdeaOutput:
        """Запускает граф с новым входом или продолжает записанный проход."""
        try:
            return cast(_IdeaOutput, self._graph.invoke(inputs, self._config(source_id)))
        except Error:
            raise OSError("Не удалось сохранить состояние диалога в PostgreSQL.") from None

    @staticmethod
    def _config(source_id: str) -> RunnableConfig:
        """Выделяет отдельную историю для каждого сообщения Telegram."""
        return {"configurable": {"thread_id": source_id}}

    @staticmethod
    def _entry(state: _IdeaState) -> Literal["classify", "followup"]:
        """Использует контекст только для ответа на известный вопрос или черновик."""
        if "previous" in state and not standalone_request(state["text"], from_voice=state["from_voice"]):
            return "followup"
        return "classify"

    @staticmethod
    def _reply(state: _IdeaState) -> IdeaReply:
        """Преобразует результат из контрольной точки в обычный ответ сервиса."""
        data = state["reply"]
        draft = None
        search = NoteSearchResult.model_validate(data["search"]) if "search" in data else None
        if data["kind"] == "draft":
            draft = Draft(
                original=data["original"],
                source_id=state["source_id"],
                from_voice=state["from_voice"] or state.get("previous", {}).get("from_voice", False),
                revision=data.get("revision"),
                similar=search,
            )
        filename = data.get("filename")
        text = data.get("text", "")
        if data["kind"] == "saved":
            text = data.get("original") or state.get("decision", {}).get("idea_text") or ""
        return IdeaReply(data["kind"], text, Path(filename) if filename else None, draft, search)

    def _classify(self, state: _IdeaState) -> dict[str, _DecisionData]:
        """Хранит проверенное решение без привязки к формату сериализации модели."""
        decision = cast(_DecisionData, self._decide(state).model_dump())
        if decision["intent"] == "search":
            query = explicit_search_query(state["text"])
            decision["query"] = state["text"].strip() if query is None else query
        return {"decision": decision}

    def _decide(self, state: _IdeaState) -> IntentDecision:
        """Распознаёт точную команду сразу и передаёт остальные фразы модели."""
        text = state["text"]
        command = _VOICE_COMMAND if state["from_voice"] else _TEXT_COMMAND
        match = command.match(text)
        if match is not None:
            idea = match["idea"]
            if _CANCEL_SAVE_COMMAND.search(idea):
                return IntentDecision(intent="other")
            decision = (
                IntentDecision(intent="save", idea_text=idea)
                if idea.strip()
                else IntentDecision(intent="clarify", question="Что именно записать в заметку?")
            )
            return decision
        if _EMPTY_SAVE_COMMAND.fullmatch(text.strip()):
            return IntentDecision(intent="clarify", question="Что именно записать в заметку?")
        edit = _EDIT_COMMAND.match(text)
        if edit is not None:
            return IntentDecision(intent="edit", idea_text=edit["idea"])
        if explicit_search_query(text) is not None:
            return IntentDecision(intent="search")
        if not text.strip():
            return IntentDecision(intent="other")

        try:
            decision = self._model.classify(IntentRequest(text=text))
        except IntentModelError as error:
            _LOGGER.warning("Не удалось определить намерение. %s", error)
            return IntentDecision(intent="other" if _QUESTION_START.match(text) else "unclear")

        if decision.intent == "save":
            source = _source_and_request(text, decision.idea_text)
            if source is None or not _explicit_save_request(source[1]):
                decision = IntentDecision(intent="unclear")
            else:
                decision = decision.model_copy(update={"idea_text": source[0]})
        elif decision.intent == "edit":
            source = _source_and_request(text, decision.idea_text)
            if source is None:
                decision = IntentDecision(intent="clarify", question="Какой текст нужно отредактировать?")
            else:
                decision = decision.model_copy(update={"idea_text": source[0]})
        elif decision.intent == "search":
            question = text.rstrip().endswith("?") or _QUESTION_START.match(text)
            addresses_notes = _NOTE_REFERENCE.search(text)
            own_history = _PERSONAL_REFERENCE.search(text) and _PAST_REFERENCE.search(text)
            if not (addresses_notes and _SEARCH_VERB.search(text) or question and (addresses_notes or own_history)):
                decision = IntentDecision(intent="other" if question else "unclear")
        if decision.intent in ("idea", "unclear") and _QUESTION_START.match(text):
            return IntentDecision(intent="other")
        return decision

    @staticmethod
    def _route(state: _IdeaState) -> IdeaIntent:
        """Выбирает ветку после проверки намерения и данных модели."""
        return state["decision"]["intent"]

    def _save(self, state: _IdeaState) -> _IdeaOutput:
        """Записывает исходный текст идеи в существующее хранилище Markdown."""
        idea = state["decision"]["idea_text"]
        assert idea is not None
        path = save_idea(
            idea,
            self._repository,
            source_id=state["source_id"],
            first_sentence_title=state["from_voice"],
            title_generator=self._model,
        )
        return {"reply": {"kind": "saved", "filename": str(path), "original": idea}}

    def compare(self, idea: str, *, exclude_path: str | None = None) -> NoteSearchResult:
        """Ищет похожие заметки независимо от результата записи."""
        if self._search_notes is None:
            return NoteSearchResult(kind="unavailable")
        try:
            return self._search_notes(SearchRequest(query=idea, compare=True, exclude_path=exclude_path))
        except OSError:
            return NoteSearchResult(kind="unavailable", detail="Проверь доступность PostgreSQL.")

    def _search(self, state: _IdeaState) -> _IdeaOutput:
        """Ищет источники по запросу или по теме сообщения, на которое ответили."""
        query = (
            state["decision"].get("query", "")
            or state.get("previous", {}).get("original", "").strip()
            or state.get("quoted_text", "").strip()
        )
        if not query:
            result = NoteSearchResult(kind="needs_query")
        elif self._search_notes is None:
            result = NoteSearchResult(kind="unavailable")
        else:
            text = state["text"]
            history = bool(_HISTORY_QUESTION.fullmatch(text) or _WORK_HISTORY_QUESTION.match(text))
            result = self._search_notes(SearchRequest(query=query, history=history))
        return {"reply": {"kind": "search", "search": result.model_dump(mode="json")}}

    def _draft(self, state: _IdeaState) -> _IdeaOutput:
        """Готовит черновик и предлагает редакцию для свободной идеи."""
        return self._preview(
            state["text"], revise=state["decision"]["intent"] == "idea", compare=True,
        )

    def _edit(self, state: _IdeaState) -> _IdeaOutput:
        """Готовит черновик из фрагмента, который владелец попросил отредактировать."""
        idea = state["decision"]["idea_text"]
        assert idea is not None
        return self._preview(idea, revise=True)

    def _followup(self, state: _IdeaState) -> _IdeaOutput:
        """Дополняет связанный текст ответом и предлагает черновик для выбора."""
        previous = state["previous"]
        answer = state["text"]
        if previous["original"] and previous["question"]:
            answer = f'{previous["question"]} {answer}'
        original = "\n\n".join(part for part in (previous["original"], answer) if part)
        return self._preview(original, revise=True, compare=True)

    def _preview(self, original: str, *, revise: bool, compare: bool = False) -> _IdeaOutput:
        """Собирает доступные версии для выбора владельцем."""
        revision = None
        if revise:
            try:
                edited_text = self._model.revise(RevisionRequest(text=original)).edited_text
                if edited_text.strip() != original.strip():
                    revision = edited_text
            except IntentModelError as error:
                _LOGGER.warning("Показываю исходный черновик. %s", error)

        reply: _ReplyData = {"kind": "draft", "original": original, "revision": revision}
        if compare and self._search_notes is not None:
            similar = self.compare(original)
            reply["search"] = similar.model_dump(mode="json")
        return {"reply": reply}

    @staticmethod
    def _clarify(state: _IdeaState) -> _IdeaOutput:
        """Возвращает один вопрос о недостающей детали."""
        question = (state["decision"]["question"] or "").split("?", maxsplit=1)[0].strip().rstrip(".!…")
        question = question or "Какую деталь добавить, чтобы подготовить заметку"
        text = state["text"].strip()
        command = _VOICE_COMMAND if state["from_voice"] else _TEXT_COMMAND
        if command.fullmatch(text) or _EMPTY_SAVE_COMMAND.fullmatch(text) or _EMPTY_EDIT_COMMAND.fullmatch(text):
            text = ""
        return {"reply": {"kind": "question", "text": f"{question}?", "original": text}}

    @staticmethod
    def _ignore(_state: _IdeaState) -> _IdeaOutput:
        """Пропускает разговор, который не относится к записи или редактуре идеи."""
        return {"reply": {"kind": "ignore"}}
