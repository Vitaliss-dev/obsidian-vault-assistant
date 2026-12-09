import asyncio
import logging
import re
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import shorten
from typing import cast

from httpx import ConnectError, ConnectTimeout, PoolTimeout
from telegram import CallbackQuery, ForceReply, InlineKeyboardButton, InlineKeyboardMarkup, Message, Update
from telegram.constants import ChatType, ParseMode
from telegram.error import NetworkError, TelegramError
from telegram.ext import CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

from idea_bot.services.drafts import DraftChoice, DraftService
from idea_bot.services.idea_workflow import IdeaInput, IdeaReply, IdeaWorkflow, explicit_search_query
from idea_bot.services.note_search import NoteSearchResult
from idea_bot.services.transcribe_voice import TranscriptionError, VoiceTranscriber


_LOGGER = logging.getLogger(__name__)
_RETRY_SAVE = "retry_save_idea"
_DRAFT_ACTION = re.compile(r"\Adraft:(?P<choice>original|revision|cancel):(?P<id>[0-9a-f]{32})\Z")


async def _send_search_reply(message: Message, text: str, *, formatted: bool = False, quote: bool = False) -> bool:
    """Повторяет отправку только при сбое до передачи запроса в Telegram."""
    for attempt in range(2):
        try:
            await message.reply_text(
                text, parse_mode=ParseMode.HTML if formatted else None,
                do_quote=quote, disable_web_page_preview=True,
                connect_timeout=10.0, read_timeout=10.0,
            )
            return True
        except NetworkError as error:
            cause = error.__cause__
            if attempt == 0 and isinstance(cause, (ConnectError, ConnectTimeout, PoolTimeout)):
                _LOGGER.info(
                    "Повторяю отправку результата поиска для сообщения %s после сбоя подключения.", message.message_id,
                )
                await asyncio.sleep(.2)
                continue
            _LOGGER.warning(
                "Не удалось отправить результат поиска для сообщения %s (%s).",
                message.message_id, type(cause or error).__name__,
            )
            break
    return False


async def _reply_with_search(message: Message, result: NoteSearchResult) -> None:
    """Показывает короткие фрагменты с путями и строками в Obsidian."""
    if result.kind == "needs_query":
        await _send_search_reply(
            message, "Что поискать в Obsidian? Напиши /search и тему или ответь этой командой на сообщение с идеей.",
        )
        return
    if result.kind == "empty":
        await _send_search_reply(message, "Не нашёл в заметках подтверждения по этому запросу.")
        return
    if result.kind == "unavailable":
        await _send_search_reply(message, f"Поиск в Obsidian сейчас недоступен. {result.detail}".rstrip())
        return

    text = f"По найденной записи — {escape(result.answer)}\n\n" if result.answer is not None else ""
    if result.detail:
        text += f"{escape(result.detail)}\n\n"
    text += "Фрагменты из Obsidian"
    quote = True
    for excerpt in result.excerpts:
        title = escape(shorten(excerpt.title, width=100, placeholder="…"))
        path = excerpt.path
        if len(path) > 300:
            path = f"{path[:145]}…{path[-145:]}"
        prefix = "Связанная заметка · " if excerpt.related_from else ""
        entry = (
            f"{prefix}<b>{title}</b>\n<code>{escape(path)}</code>, "
            f"строки {excerpt.start_line}–{excerpt.end_line}\n{escape(excerpt.text)}"
        )
        if len(text) + len(entry) > 2000:
            if not await _send_search_reply(message, text, formatted=True, quote=quote):
                return
            text = entry
            quote = False
        else:
            text += f"\n\n{entry}"
    if await _send_search_reply(message, text, formatted=True, quote=quote):
        _LOGGER.info("Поиск по сообщению %s вернул %s фрагментов.", message.message_id, len(result.excerpts))


def save_idea_handlers(
    owner_id: int, workflow: IdeaWorkflow, transcriber: VoiceTranscriber, drafts: DraftService
) -> tuple[CommandHandler, MessageHandler, CallbackQueryHandler, CallbackQueryHandler]:
    """Возвращает обработчики поиска, идей, выбора под черновиком и повторной записи."""

    async def reply_with_result(message: Message, result: IdeaReply, *, source_id: str | None = None) -> None:
        """Показывает результат графа в личном чате."""
        if result.kind == "ignore":
            return
        if result.kind == "unavailable":
            await message.reply_text("Этот черновик или вопрос уже недоступен.")
            return
        if result.kind == "search":
            assert result.search is not None
            await _reply_with_search(message, result.search)
            return

        if result.kind == "saved":
            assert result.path is not None
            # Форматирование как код защищает имя файла от автоматической ссылки Telegram.
            await message.reply_text(
                f"Сохранено: <code>{escape(result.path.name)}</code>",
                parse_mode=ParseMode.HTML,
            )
            _LOGGER.info("Сообщение %s обработано. Заметка сохранена.", message.message_id)
            return

        assert source_id is not None
        scope, _, _ = source_id.rpartition(":")
        markup: InlineKeyboardMarkup | ForceReply | None = None
        reply = result.text
        if result.kind == "question":
            markup = ForceReply(selective=True)
        if result.kind == "draft":
            assert result.draft is not None
            prepared = await asyncio.to_thread(drafts.prepare, result.draft)
            if prepared is None:
                return
            draft_id, draft = prepared
            reply = f"Черновик\n\n{draft.original}"
            buttons = [
                [InlineKeyboardButton("Сохранить мои слова", callback_data=f"draft:original:{draft_id}")],
                [InlineKeyboardButton("Отмена", callback_data=f"draft:cancel:{draft_id}")],
            ]
            if draft.revision is not None:
                reply = f"Черновик\n\nТвои слова\n{draft.original}\n\nПредложенная редакция\n{draft.revision}"
                buttons.insert(0, [
                    InlineKeyboardButton("Сохранить этот вариант", callback_data=f"draft:revision:{draft_id}")
                ])
            markup = InlineKeyboardMarkup(buttons)

        # Короткие части помещаются в сообщение Telegram даже с эмодзи.
        for start in range(0, len(reply), 2000):
            text = reply[start : start + 2000]
            if result.kind == "question":
                notice = await message.reply_text(text, reply_markup=markup, do_quote=True)
            elif markup is not None and start + 2000 >= len(reply):
                notice = await message.reply_text(text, reply_markup=markup)
            else:
                notice = await message.reply_text(text)
            await asyncio.to_thread(drafts.bind_reply, scope, notice.message_id, source_id)

    async def transcribe(
        message: Message, file_id: str, context: ContextTypes.DEFAULT_TYPE
    ) -> str | None:
        """Скачивает голосовое во временную папку и передаёт его локальной модели."""
        try:
            with TemporaryDirectory(prefix="idea-bot-voice-") as directory:
                audio_path = Path(directory) / "voice.ogg"
                telegram_file = await context.bot.get_file(file_id)
                await telegram_file.download_to_drive(custom_path=audio_path)
                return await asyncio.to_thread(transcriber.transcribe, audio_path)
        except (TelegramError, OSError, TranscriptionError) as error:
            reason = error if isinstance(error, TranscriptionError) else type(error).__name__
            _LOGGER.warning(
                "Не удалось расшифровать голосовое из сообщения %s (%s).",
                message.message_id,
                reason,
            )
            await message.reply_text(
                "Не удалось расшифровать голосовое. Запиши его ещё раз или пришли идею текстом."
            )
            return None

    async def process_idea(
        message: Message, context: ContextTypes.DEFAULT_TYPE, *, resume_only: bool = False
    ) -> None:
        """Передаёт текст или локальную расшифровку графу обработки идей."""
        if message.message_id <= 0:
            return

        scope = f"{context.bot.id}:{message.chat_id}"
        source_id = f"{scope}:{message.message_id}"
        try:
            result = await asyncio.to_thread(workflow.resume, source_id)
            if result is None:
                if resume_only:
                    await message.reply_text("Исходный текст команды недоступен. Отправь идею заново.")
                    return
                replied = message.reply_to_message
                target = None
                if replied is not None and replied.from_user is not None and replied.from_user.id == context.bot.id:
                    target = await asyncio.to_thread(drafts.find_reply, scope, replied.message_id)
                if target is not None and target.closed:
                    await reply_with_result(message, IdeaReply("unavailable"))
                    return

                if message.voice is None:
                    text = message.text or ""
                else:
                    transcript = await transcribe(message, message.voice.file_id, context)
                    if transcript is None:
                        return
                    if not transcript.strip():
                        await message.reply_text(
                            "В голосовом не удалось разобрать речь. Запиши его ещё раз "
                            "или пришли идею текстом."
                        )
                        return
                    text = transcript

                request = IdeaInput(text=text, source_id=source_id, from_voice=message.voice is not None)
                if replied is not None and replied.from_user is not None and replied.from_user.id == owner_id:
                    if replied.text:
                        request["quoted_text"] = replied.text
                result = await asyncio.to_thread(
                    workflow.run, request, reply_to=target.source_id if target is not None else None
                )
            await reply_with_result(message, result, source_id=source_id)
        except OSError as error:
            if explicit_search_query(message.text or "") is not None:
                _LOGGER.warning("Не удалось обработать запрос к Obsidian (%s).", type(error).__name__)
                await _send_search_reply(message, "Поиск в Obsidian сейчас недоступен. Проверь доступность PostgreSQL.")
                return
            _LOGGER.warning(
                "Не удалось сохранить идею из сообщения %s (%s).",
                message.message_id,
                type(error).__name__,
            )
            await message.reply_text(
                "Не удалось завершить сохранение идеи. "
                "Нажми «Повторить запись», чтобы попробовать ещё раз.",
                do_quote=True,
                reply_markup=InlineKeyboardMarkup(
                    [[InlineKeyboardButton("Повторить запись", callback_data=_RETRY_SAVE)]]
                ),
            )

    async def handle(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Обрабатывает новое сообщение владельца."""
        if update.message is not None:
            await process_idea(update.message, context)

    async def acknowledge(query: CallbackQuery, text: str | None = None) -> bool:
        """Отвечает на нажатие, сохраняя возможность выполнить действие при сбое Telegram."""
        try:
            if text is None:
                await query.answer()
            else:
                await query.answer(text, show_alert=True)
            return True
        except TelegramError as error:
            _LOGGER.warning("Telegram не подтвердил нажатие кнопки (%s).", type(error).__name__)
            return False

    async def callback_message(query: CallbackQuery, bot_id: int, unavailable: str) -> Message | None:
        """Проверяет, что кнопку нажал владелец в ответе бота в его личном чате."""
        if query.from_user.id != owner_id:
            await acknowledge(query)
            return None

        notice = query.message
        if (
            not isinstance(notice, Message)
            or notice.chat.type != ChatType.PRIVATE
            or notice.chat_id != owner_id
            or notice.from_user is None
            or notice.from_user.id != bot_id
        ):
            await acknowledge(query, unavailable)
            return None
        return notice

    async def choose_draft(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Применяет выбор к исходной версии выбранного черновика."""
        query, match = update.callback_query, context.match
        if query is None or match is None:
            return
        notice = await callback_message(query, context.bot.id, "Черновик недоступен.")
        if notice is None:
            return

        try:
            result = await asyncio.to_thread(
                drafts.choose, match["id"], f"{context.bot.id}:{notice.chat_id}",
                cast(DraftChoice, match["choice"]),
            )
        except OSError as error:
            _LOGGER.warning("Не удалось записать черновик (%s).", type(error).__name__)
            text = "Не удалось сохранить. Попробуй нажать кнопку ещё раз."
            if not await acknowledge(query, text):
                await notice.reply_text(text)
            return
        if result.kind == "unavailable":
            text = "Черновик уже закрыт или недоступен."
            if not await acknowledge(query, text):
                await notice.reply_text(text)
            return

        await acknowledge(query)
        try:
            await query.edit_message_reply_markup(reply_markup=None)
        except TelegramError as error:
            _LOGGER.warning("Не удалось скрыть кнопки черновика (%s).", type(error).__name__)

        if result.kind == "cancelled":
            await notice.reply_text("Запись отменена.")
        else:
            await reply_with_result(notice, IdeaReply("saved", path=result.path))

    async def retry(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Повторяет запись по исходному сообщению, на которое бот ответил с ошибкой."""
        query = update.callback_query
        if query is None:
            return
        notice = await callback_message(query, context.bot.id, "Сообщение об ошибке недоступно.")
        if notice is None:
            return

        original = notice.reply_to_message
        if original is None or original.from_user is None or original.from_user.id != owner_id:
            text = "Исходная команда недоступна. Отправь её ещё раз."
            if not await acknowledge(query, text):
                await notice.reply_text(text)
            return

        await acknowledge(query)
        await process_idea(original, context, resume_only=True)

    private_owner = filters.UpdateType.MESSAGE & filters.ChatType.PRIVATE & filters.User(user_id=owner_id)
    return (
        CommandHandler("search", handle, filters=private_owner),
        MessageHandler(
            private_owner & ((filters.TEXT & ~filters.COMMAND) | filters.VOICE),
            handle,
        ),
        CallbackQueryHandler(retry, pattern=rf"\A{_RETRY_SAVE}\Z"),
        CallbackQueryHandler(choose_draft, pattern=_DRAFT_ACTION),
    )
