import asyncio
import logging
import signal
from datetime import timedelta

from telegram import Update
from telegram.error import NetworkError, RetryAfter
from telegram.ext import Application


_LOGGER = logging.getLogger(__name__)


async def poll_bot(application: Application, stop: asyncio.Event) -> None:
    """Подтверждает обновления после последовательной обработки."""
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
                delay = error.retry_after
                await _pause(stop, delay.total_seconds() if isinstance(delay, timedelta) else delay)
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
                await application.process_update(update)
                offset = update.update_id + 1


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
