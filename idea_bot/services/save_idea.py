import logging
import re
import unicodedata
from pathlib import Path
from textwrap import shorten
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

_LOGGER = logging.getLogger(__name__)
_SENTENCE_END = re.compile(r"""[.!?…。！？]+[»”"'’)]*(?=\s|$)""")
_EXPLICIT_TITLE = re.compile(r"(?:Заголовок|Название)\s*:\s*(?P<title>.+)", re.IGNORECASE)
_MAX_AUTOMATIC_TITLE_LENGTH = 64


class TitleRequest(BaseModel):
    """Передаёт модели текст версии, которую сохраняет владелец."""

    text: str


class TitleResult(BaseModel):
    """Возвращает однострочное название заметки."""

    model_config = ConfigDict(str_strip_whitespace=True)
    title: str = Field(min_length=1, pattern=r"^[^\r\n]+$")


class TitleModelError(Exception):
    """Сообщает о недоступности модели или непригодном ответе с названием."""


class TitleGenerator(Protocol):
    """Предлагает короткое название по содержанию заметки."""

    def propose_title(self, request: TitleRequest) -> TitleResult:
        """Возвращает проверенное название."""
        ...


class IdeaRepository(Protocol):
    """Описывает операцию, которую сервис ожидает от хранилища идей."""

    def save(self, title: str, text: str, *, source_id: str | None = None) -> Path:
        """Сохраняет идею и при необходимости связывает её с исходным сообщением."""
        ...


def save_idea(
    text: str,
    repository: IdeaRepository,
    *,
    source_id: str | None = None,
    first_sentence_title: bool = False,
    title_generator: TitleGenerator | None = None,
    title_source: str | None = None,
) -> Path:
    """Сохраняет переданный текст идеи и возвращает путь к заметке.

    Название владельца можно взять из исходника черновика через title_source.
    Иначе пробуем модель. Запасное имя строим по первой непустой строке,
    для голосовых берём из неё только первое предложение.
    """
    first_line = _first_line(text)
    if not first_line:
        raise ValueError("Добавьте хотя бы одну непустую строку с текстом идеи.")

    title_line = first_line if title_source is None else _first_line(title_source)
    explicit = _EXPLICIT_TITLE.fullmatch(title_line)
    title = _clean_title(explicit["title"]) if explicit else ""
    if not title and title_generator is not None:
        try:
            proposed = title_generator.propose_title(TitleRequest(text=text))
            title = _short_title(proposed.title)
        except TitleModelError as error:
            _LOGGER.warning("Использую запасное название заметки. %s", error)
    if not title:
        fallback = first_line
        if first_sentence_title:
            fallback = _SENTENCE_END.split(first_line, maxsplit=1)[0] or first_line
        title = _short_title(fallback)

    if source_id is None:
        return repository.save(title, text)
    return repository.save(title, text, source_id=source_id)


def _first_line(text: str) -> str:
    """Возвращает первую непустую строку без пробелов по краям."""
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def _clean_title(title: str) -> str:
    """Убирает расширение и завершающие знаки препинания из названия."""
    title = title.strip()
    if title.lower().endswith(".md"):
        title = title[:-3]
    end = len(title)
    while end and (
        title[end - 1].isspace() or unicodedata.category(title[end - 1]).startswith("P")
    ):
        end -= 1
    return title[:end]


def _short_title(title: str) -> str:
    """Ограничивает автоматическое название, по возможности сохраняя целые слова."""
    clean = _clean_title(" ".join(title.split()))
    width = _MAX_AUTOMATIC_TITLE_LENGTH
    return _clean_title(shorten(clean, width=width, placeholder="") or clean[:width])
