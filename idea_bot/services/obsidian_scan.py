import re
import unicodedata
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal, Protocol

import yaml
from markdown_it import MarkdownIt
from markdown_it.rules_block import StateBlock
from markdown_it.rules_inline import StateInline
from markdown_it.token import Token
from yaml.events import AliasEvent

from idea_bot.repositories.obsidian import MarkdownSource, VaultReadIssue


_CHUNK_CHARS = 1600
_NEWLINE = re.compile(r"\r\n|\n|\r")
_WHITESPACE = re.compile(r"\s+")
_WIKI_LINK = re.compile(
    r"(?P<embed>!)?\[\[(?P<target>[^\[\]\r\n|]+?)(?:\\?\|(?P<label>[^\]\r\n]*))?\]\]"
)

type Property = str | list[Property] | dict[str, Property]


@dataclass(frozen=True, slots=True)
class NoteLink:
    """Хранит цель связи, её синтаксис и признак встраивания."""

    target: str
    syntax: Literal["wikilink", "markdown"]
    embedded: bool = False


@dataclass(frozen=True, slots=True)
class NoteChunk:
    """Содержит фрагмент Markdown и его координаты в исходной заметке."""

    path: str
    headings: tuple[str, ...]
    text: str
    start_line: int
    end_line: int
    start_offset: int
    end_offset: int


@dataclass(frozen=True, slots=True)
class ScannedNote:
    """Хранит свойства и содержимое заметки для последующей индексации."""

    path: str
    title: str
    properties: dict[str, Property]
    tags: tuple[str, ...]
    aliases: tuple[str, ...]
    links: tuple[NoteLink, ...]
    chunks: tuple[NoteChunk, ...]
    invalid_frontmatter: bool
    content_sha256: str


class MarkdownSources(Protocol):
    """Задаёт вход сканирования из файлового хранилища."""

    vault_identity: str

    def iter_markdown(self) -> Iterator[MarkdownSource | VaultReadIssue]:
        """Возвращает исходный Markdown или ошибку чтения."""
        ...

    def iter_paths(self) -> Iterator[str | VaultReadIssue]:
        """Перечисляет пути без повторного чтения содержимого."""
        ...


class _PropertyLoader(yaml.BaseLoader):
    """Сохраняет скаляры как строки и разбирает свойства без YAML-ссылок."""

    def compose_node(self, parent, index):
        """Останавливает разбор свойств со ссылкой на YAML-якорь."""
        if self.check_event(AliasEvent):
            raise yaml.YAMLError("YAML-ссылки в свойствах заметки не поддерживаются.")
        return super().compose_node(parent, index)


def scan_vault(
    repository: MarkdownSources, *, max_chunk_chars: int = _CHUNK_CHARS
) -> Iterator[ScannedNote | VaultReadIssue]:
    """Разбирает заметки по одной и передаёт фрагменты с метаданными."""
    return parse_markdown(repository.iter_markdown(), max_chunk_chars=max_chunk_chars)


def parse_markdown(
    sources: Iterable[MarkdownSource | VaultReadIssue], *, max_chunk_chars: int = _CHUNK_CHARS
) -> Iterator[ScannedNote | VaultReadIssue]:
    """Разбирает уже прочитанные файлы, сохраняя их координаты и хеши."""
    if max_chunk_chars < 1:
        raise ValueError("Лимит фрагмента должен быть положительным.")
    parser = MarkdownIt("commonmark").enable("table")
    parser.block.ruler.before(
        "fence", "obsidian_comment_block", _comment_block, {"alt": ["paragraph", "reference", "blockquote", "list"]},
    )
    parser.inline.add_terminator_char("#")
    parser.inline.add_terminator_char("%")
    parser.inline.ruler.before("link", "obsidian_link", _wikilink)
    parser.inline.ruler.before("link", "obsidian_tag", _tag)
    parser.inline.ruler.before("link", "obsidian_comment", _comment)
    for source in sources:
        if isinstance(source, VaultReadIssue):
            yield source
        else:
            yield _scan_note(source, parser, max_chunk_chars)


def _wikilink(state: StateInline, silent: bool) -> bool:
    """Разбирает внутреннюю ссылку Obsidian и её отображаемый текст."""
    match = _WIKI_LINK.match(state.src, state.pos, state.posMax)
    if match is None or not (target := match["target"].strip()):
        return False
    if not silent:
        token = state.push("obsidian_link", "", 0)
        token.content = match["label"] or target
        token.meta["link"] = NoteLink(target, "wikilink", match["embed"] is not None)
    state.pos = match.end()
    return True


def _tag(state: StateInline, silent: bool) -> bool:
    """Распознаёт теги в обычном тексте, включая вложенные теги."""
    start = state.pos
    if state.src[start] != "#" or (
        start and (_tag_char(state.src[start - 1]) or state.src[start - 1] == "#")
    ):
        return False
    end = start + 1
    while end < state.posMax and _tag_char(state.src[end]):
        end += 1
    value = state.src[start + 1 : end]
    if not value or value.isdecimal():
        return False
    if not silent:
        state.push("obsidian_tag", "", 0).content = value
    state.pos = end
    return True


def _tag_char(character: str) -> bool:
    """Проверяет допустимый символ тега, включая буквы и эмодзи Unicode."""
    if character.isascii():
        return character.isalnum() or character in "_-/"
    return unicodedata.category(character)[0] in "LMNS" or character == "\u200d"


def _comment(state: StateInline, silent: bool) -> bool:
    """Пропускает служебный синтаксис Obsidian внутри встроенного комментария."""
    if not state.src.startswith("%%", state.pos, state.posMax):
        return False
    end = state.src.find("%%", state.pos + 2, state.posMax)
    if end == -1:
        return False
    state.pos = end + 2
    return True


def _comment_block(state: StateBlock, first: int, stop: int, silent: bool) -> bool:
    """Помечает комментарий от начала строки до закрывающего маркера."""
    start = state.bMarks[first] + state.tShift[first]
    if state.is_code_block(first) or not state.src.startswith("%%", start, state.eMarks[first]):
        return False
    if state.src.find("%%", start + 2, state.eMarks[first]) >= 0:
        return False
    if silent:
        return True
    closing = state.src.find("%%", start + 2, state.eMarks[stop - 1])
    last = stop if closing < 0 else bisect_right(state.bMarks, closing, first, stop)
    token = state.push("obsidian_comment_block", "", 0)
    token.map = [first, last]
    token.meta["start_column"] = start - state.src.rfind("\n", 0, start) - 1
    token.meta["end_column"] = (
        None if closing < 0 else closing - state.src.rfind("\n", 0, closing) + 1
    )
    state.line = last
    return True


def _comment_spans(tokens: list[Token], offsets: list[int], body_line: int) -> list[tuple[int, int]]:
    """Переводит границы комментариев в смещения исходного текста."""
    spans = []
    for token in tokens:
        if token.type != "obsidian_comment_block" or token.map is None:
            continue
        first, stop = token.map
        end_column = token.meta["end_column"]
        end = offsets[body_line + stop] if end_column is None else offsets[body_line + stop - 1] + end_column
        spans.append((offsets[body_line + first] + token.meta["start_column"], end))
    return spans


def _scan_note(source: MarkdownSource, parser: MarkdownIt, limit: int) -> ScannedNote:
    """Извлекает свойства, связи и фрагменты одной заметки."""
    text = source.text
    offsets = [0, *(match.end() for match in _NEWLINE.finditer(text))]
    if offsets[-1] != len(text):
        offsets.append(len(text))
    body_line, properties, invalid = _frontmatter(text, offsets)
    tokens = parser.parse(text[offsets[body_line] :])
    comments = _comment_spans(tokens, offsets, body_line)
    if comments:
        # Анализу Markdown нужны прежние номера строк и видимый хвост после %%.
        parts = []
        cursor = offsets[body_line]
        for start, stop in comments:
            parts.extend((text[cursor:start], "".join(_NEWLINE.findall(text[start:stop]))))
            cursor = stop
        parts.append(text[cursor:])
        tokens = parser.parse("".join(parts))

    headings = _headings(tokens, body_line)
    title = properties.get("title")
    if not isinstance(title, str) or not title.strip():
        title = next((name for _, level, name in headings if level == 1 and name), PurePosixPath(source.path).stem)

    links = []
    tags = _strings(properties.get("tags"))
    for value in _property_strings(properties):
        links.extend(
            token.meta["link"]
            for token in _tokens(parser.parseInline(value))
            if token.type == "obsidian_link"
        )
    for token in _tokens(tokens):
        if token.type == "obsidian_tag":
            tags.append(token.content)
        elif token.type == "obsidian_link":
            links.append(token.meta["link"])
        elif token.type in ("link_open", "image"):
            embedded = token.type == "image"
            target = token.attrGet("src" if embedded else "href")
            if isinstance(target, str) and target:
                links.append(NoteLink(target, "markdown", embedded))

    tags_by_key = {}
    for tag in tags:
        tag = tag.removeprefix("#")
        if tag:
            tags_by_key.setdefault(tag.casefold(), tag)

    return ScannedNote(
        path=source.path,
        title=title.strip(),
        properties=properties,
        tags=tuple(tags_by_key.values()),
        aliases=tuple(dict.fromkeys(_strings(properties.get("aliases")))),
        links=tuple(dict.fromkeys(links)),
        chunks=tuple(_chunks(source, offsets, body_line, tokens, headings, limit, comments)),
        invalid_frontmatter=invalid,
        content_sha256=source.content_sha256,
    )


def _frontmatter(text: str, offsets: list[int]) -> tuple[int, dict[str, Property], bool]:
    """Читает YAML в начале файла и оставляет повреждённый блок в исходном тексте."""
    if len(offsets) < 2 or text[: offsets[1]].rstrip() != "---":
        return 0, {}, False
    for line in range(1, len(offsets) - 1):
        if text[offsets[line] : offsets[line + 1]].rstrip() in ("---", "..."):
            try:
                properties = yaml.load(text[offsets[1] : offsets[line]], Loader=_PropertyLoader)
            except (yaml.YAMLError, RecursionError):
                return 0, {}, True
            if properties is None:
                return line + 1, {}, False
            if isinstance(properties, dict):
                return line + 1, properties, False
            return 0, {}, True
    return 0, {}, False


def _property_strings(value: Property) -> Iterator[str]:
    """Перебирает текстовые значения свойств для поиска внутренних ссылок."""
    if isinstance(value, str):
        yield value
    else:
        for child in value.values() if isinstance(value, dict) else value:
            yield from _property_strings(child)


def _strings(value: Property | None) -> list[str]:
    """Извлекает непустые строки из одиночного значения или списка."""
    values = value if isinstance(value, list) else [value]
    return [item.strip() for item in values if isinstance(item, str) and item.strip()]


def _tokens(tokens: Iterable[Token]) -> Iterator[Token]:
    """Обходит токены Markdown и их встроенное содержимое."""
    for token in tokens:
        yield token
        if token.children:
            yield from _tokens(token.children)


def _headings(tokens: list[Token], body_line: int) -> list[tuple[int, int, str]]:
    """Собирает позиции и названия заголовков верхнего уровня документа."""
    headings = []
    for index, token in enumerate(tokens):
        if token.type != "heading_open" or token.level != 0 or token.map is None:
            continue
        inline = tokens[index + 1]
        visible = []
        for part in _tokens(inline.children or ()):
            if part.type in ("text", "code_inline", "obsidian_link"):
                visible.append(part.content)
            elif part.type == "obsidian_tag":
                visible.append(f"#{part.content}")
            elif part.type in ("softbreak", "hardbreak"):
                visible.append(" ")
        name = "".join(visible).strip()
        headings.append((body_line + token.map[0], int(token.tag[1:]), name))
    return headings


def _chunks(
    source: MarkdownSource,
    offsets: list[int],
    body_line: int,
    tokens: list[Token],
    headings: list[tuple[int, int, str]],
    limit: int,
    comments: list[tuple[int, int]],
) -> Iterator[NoteChunk]:
    """Разделяет исходный Markdown по разделам и границам блоков."""
    block_ends = sorted({
        offsets[body_line + token.map[1]] for token in tokens if token.level == 0 and token.map
    })
    current_line = body_line
    parents: list[tuple[int, str]] = []
    for next_line, level, title in [*headings, (len(offsets) - 1, 0, "")]:
        start, stop = offsets[current_line], offsets[next_line]
        labels = tuple(name for _, name in parents if name)
        for first, last in _visible_spans(start, stop, comments):
            while first < last:
                end = _chunk_end(source.text, block_ends, first, last, limit)
                text = source.text[first:end]
                if text.strip():
                    yield NoteChunk(
                        source.path, labels, text, bisect_right(offsets, first),
                        bisect_right(offsets, end - 1), first, end,
                    )
                first = end
        while parents and parents[-1][0] >= level:
            parents.pop()
        parents.append((level, title))
        current_line = next_line


def _visible_spans(
    start: int, stop: int, comments: list[tuple[int, int]]
) -> Iterator[tuple[int, int]]:
    """Оставляет непрерывные исходные диапазоны вне комментариев."""
    for first, last in comments:
        if first >= stop:
            break
        if last > start:
            if first > start:
                yield start, first
            start = last
    if start < stop:
        yield start, stop


def _chunk_end(text: str, boundaries: list[int], start: int, stop: int, limit: int) -> int:
    """Выбирает ближайшую подходящую границу блока, строки или слова."""
    end = start + limit
    if stop <= end:
        return stop
    earliest = start + (limit + 1) // 2
    index = bisect_right(boundaries, end) - 1
    if index >= 0 and boundaries[index] >= earliest:
        return boundaries[index]
    line_end = max(text.rfind("\n", earliest, end), text.rfind("\r", earliest, end))
    if line_end >= earliest:
        return line_end + 1
    word_end = end
    for match in _WHITESPACE.finditer(text, earliest, end):
        word_end = match.end()
    return word_end
