import asyncio
import logging
import signal
from datetime import timedelta

from telegram import Update
from telegram.error import BadRequest, NetworkError, RetryAfter
from telegram.ext import Application, ContextTypes


_LOGGER = logging.getLogger(__name__)


async def poll_bot(application: Application, stop: asyncio.Event) -> None:
    """Подтверждает обновления после последовательной обработки."""
    active_update: Update | None = None
    retry_delay = 0.0

    async def record_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Сообщает опросу о сбое, который диспетчер перехватил в обработчике."""
        nonlocal retry_delay
        error = context.error
        _LOGGER.warning("Обработка обновления Telegram завершилась ошибкой (%s).", type(error).__name__)
        if update is not active_update:
            return
        if isinstance(error, RetryAfter):
            retry_delay = _retry_seconds(error)
        elif isinstance(error, (NetworkError, OSError)) and not isinstance(error, BadRequest):
            retry_delay = 1.0

    application.add_error_handler(record_error)
    try:
        async with application:
            await application.bot.delete_webhook(drop_pending_updates=False)
            if application.post_init is not None:
                await application.post_init(application)
            offset = None
            while not stop.is_set():
                try:
                    updates = await application.bot.get_updates(
                        offset=offset, timeout=5,
                        allowed_updates=[Update.MESSAGE, Update.CALLBACK_QUERY],
                    )
                except RetryAfter as error:
                    await _pause(stop, _retry_seconds(error))
                    continue
                except NetworkError as error:
                    _LOGGER.warning("Не удалось получить обновления Telegram (%s).", type(error).__name__)
                    await _pause(stop, 1)
                    continue
                # Пустой ответ уже подтвердил прошлую группу. Следующий запрос
                # может снова читать с начала очереди, даже если Telegram изменит счётчик.
                if not updates:
                    offset = None
                for update in updates:
                    if stop.is_set():
                        return
                    active_update = update
                    retry_delay = 0.0
                    await application.process_update(update)
                    active_update = None
                    if retry_delay:
                        await _pause(stop, retry_delay)
                        break
                    offset = update.update_id + 1
    finally:
        application.remove_error_handler(record_error)


def _retry_seconds(error: RetryAfter) -> float:
    """Возвращает длительность паузы, запрошенной Telegram."""
    delay = error.retry_after
    return max(1.0, delay.total_seconds() if isinstance(delay, timedelta) else delay)


async def _pause(stop: asyncio.Event, seconds: float) -> None:
    """Ждёт повторного запроса или сигнала остановки."""
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
    except TimeoutError:
        pass


def run_polling(application: Application) -> None:
    """Запускает опрос и принимает сигналы завершения процесса."""
    async def run() -> None:
        """Передаёт сигналы текущему циклу событий."""
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
        try:
            await poll_bot(application, stop)
        finally:
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.remove_signal_handler(sig)

    asyncio.run(run())
