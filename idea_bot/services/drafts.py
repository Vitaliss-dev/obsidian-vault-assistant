from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol
from uuid import NAMESPACE_URL, uuid5

from idea_bot.services.save_idea import IdeaRepository, TitleGenerator, save_idea


DraftChoice = Literal["original", "revision", "cancel"]


@dataclass(frozen=True, slots=True)
class Draft:
    """Хранит исходник, предложенную редакцию и данные исходного сообщения."""

    original: str
    source_id: str
    from_voice: bool
    revision: str | None = None


@dataclass(frozen=True, slots=True)
class DraftResult:
    """Возвращает итог выбора и путь к заметке при успешной записи."""

    kind: Literal["saved", "cancelled", "unavailable"]
    path: Path | None = None


@dataclass(slots=True)
class DraftSelection:
    """Хранит открытый черновик до завершения выбора."""

    draft: Draft
    closed: bool = False


@dataclass(frozen=True, slots=True)
class ReplyTarget:
    """Связывает ответ в Telegram с состоянием исходной идеи."""

    source_id: str
    closed: bool


class DraftStore(Protocol):
    """Описывает хранение черновиков и привязок к ответам бота."""

    def prepare(self, draft_id: str, draft: Draft) -> Draft | None:
        """Возвращает сохранённые версии открытого черновика."""
        ...

    def select(self, draft_id: str, scope: str) -> AbstractContextManager[DraftSelection | None]:
        """Удерживает черновик на время выбора и фиксирует его закрытие."""
        ...

    def bind_reply(self, scope: str, message_id: int, source_id: str) -> None:
        """Связывает сообщение бота с исходной идеей."""
        ...

    def find_reply(self, scope: str, message_id: int) -> ReplyTarget | None:
        """Находит исходную идею для ответа на сообщение бота."""
        ...


class DraftIdeaRepository(IdeaRepository, Protocol):
    """Позволяет восстановить уже опубликованную заметку при повторе выбора."""

    def find_published(self, source_id: str) -> Path | None:
        """Возвращает путь к ранее опубликованной заметке."""
        ...


class DraftService:
    """Применяет один выбор к каждому открытому черновику."""

    def __init__(
        self, repository: DraftIdeaRepository, store: DraftStore, *, title_generator: TitleGenerator | None = None
    ) -> None:
        """Принимает хранилища и модель для названий."""
        self._repository = repository
        self._store = store
        self._title_generator = title_generator

    def prepare(self, draft: Draft) -> tuple[str, Draft] | None:
        """Связывает черновик с кнопками и возвращает прежние версии при повторной доставке."""
        draft_id = uuid5(NAMESPACE_URL, f"obsidian-idea-bot:{draft.source_id}").hex
        original_draft = self._store.prepare(draft_id, draft)
        if original_draft is None:
            return None
        return draft_id, original_draft

    def choose(self, draft_id: str, scope: str, choice: DraftChoice) -> DraftResult:
        """Сохраняет выбранную версию или закрывает черновик при отмене."""
        with self._store.select(draft_id, scope) as selection:
            if selection is None:
                return DraftResult("unavailable")

            draft = selection.draft
            published = self._repository.find_published(draft.source_id)
            if published is not None:
                selection.closed = True
                return DraftResult("saved", path=published)
            if choice == "cancel":
                selection.closed = True
                return DraftResult("cancelled")

            text = draft.original if choice == "original" else draft.revision
            if text is None:
                return DraftResult("unavailable")

            path = save_idea(
                text,
                self._repository,
                source_id=draft.source_id,
                first_sentence_title=draft.from_voice,
                title_generator=self._title_generator,
                title_source=draft.original,
            )
            selection.closed = True
            return DraftResult("saved", path=path)

    def bind_reply(self, scope: str, message_id: int, source_id: str) -> None:
        """Регистрирует сообщение, на которое владелец может ответить."""
        self._store.bind_reply(scope, message_id, source_id)

    def find_reply(self, scope: str, message_id: int) -> ReplyTarget | None:
        """Находит исходную идею и проверяет, доступно ли её дополнение."""
        return self._store.find_reply(scope, message_id)
