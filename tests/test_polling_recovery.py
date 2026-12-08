import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import patch

from postgres_fixture import test_database
from telegram.request import HTTPXRequest

import idea_bot
from idea_bot.__main__ import main
from idea_bot.config import Settings
from idea_bot.services.idea_workflow import IdeaWorkflow
from idea_bot.services.ollama_intent import OllamaIdeaModel
from idea_bot.services.save_idea import TitleModelError


_UPDATE = {
    "update_id": 41,
    "message": {
        "message_id": 21, "text": "Запиши идею: Проверка после аварии", "date": 1700000000,
        "chat": {"type": "private", "id": 42},
        "from": {"id": 42, "first_name": "Владелец", "is_bot": False},
    },
}


def _worker(root: Path, phase: str) -> None:
    """Запускает обычную точку входа с имитацией сервера Telegram."""
    settings = Settings("123:test-token", 42, root, root / "notes", os.environ["REVIEW_TEST_DB"])

    def blocked_resume(*_args):
        """Приостанавливает обработчик до создания контрольной точки."""
        (root / "started").touch()
        Event().wait()

    async def telegram_request(_request, *, url, request_data=None, **_kwargs):
        """Хранит подтверждение доставки между процессами бота."""
        method = url.rsplit("/", 1)[-1]
        parameters = request_data.parameters if request_data else {}
        if method == "getMe":
            result = {"id": 123, "is_bot": True, "first_name": "Бот"}
        elif method == "deleteWebhook":
            if parameters.get("drop_pending_updates"):
                (root / "ack").touch()
            result = True
        elif method == "getUpdates":
            if parameters.get("offset", 0) > _UPDATE["update_id"]:
                (root / "ack").touch()
            await asyncio.sleep(.01)
            result = [] if (root / "ack").exists() else [_UPDATE]
        elif method == "sendMessage":
            (root / "reply").write_text(parameters["text"], encoding="utf-8")
            if phase == "before_ack":
                await asyncio.Event().wait()
            result = {
                **_UPDATE["message"], "message_id": 22, "text": parameters["text"],
                "from": {"id": 123, "is_bot": True, "first_name": "Бот"},
            }
        else:
            raise AssertionError(method)
        return 200, json.dumps({"ok": True, "result": result}).encode()

    with (
        patch("idea_bot.__main__.load_settings", return_value=settings),
        patch.object(HTTPXRequest, "do_request", new=telegram_request),
        patch.object(OllamaIdeaModel, "propose_title", side_effect=TitleModelError("Модель недоступна.")),
        patch.object(IdeaWorkflow, "resume", new=blocked_resume if phase == "before_checkpoint" else IdeaWorkflow.resume),
    ):
        main()


class PollingRecoveryTest(TestCase):
    def test_recovers_unacknowledged_update_after_process_kill(self) -> None:
        """Дважды завершает процесс и проверяет восстановление одной записи."""
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "notes").mkdir()
        env = {**os.environ, "REVIEW_TEST_DB": self.enterContext(test_database())}
        project = Path(idea_bot.__file__).resolve().parents[1]
        env["PYTHONPATH"] = str(project)

        def run_until(phase: str, marker: str) -> None:
            """Ждёт контрольной точки сценария и аварийно завершает дочерний процесс."""
            with subprocess.Popen(
                [sys.executable, __file__, phase, str(root)], cwd=project, env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            ) as child:
                try:
                    deadline = monotonic() + 8
                    while not (root / marker).exists() and monotonic() < deadline and child.poll() is None:
                        sleep(.01)
                    if phase == "before_checkpoint":
                        deadline = monotonic() + .3
                        while not (root / "ack").exists() and monotonic() < deadline:
                            sleep(.01)
                finally:
                    if child.poll() is None:
                        child.kill()
                    _, errors = child.communicate()
                self.assertTrue((root / marker).exists(), errors.decode())

        run_until("before_checkpoint", "started")
        self.assertFalse((root / "ack").exists(), "Telegram подтвердил команду до обработки")
        self.assertFalse(list((root / "notes").iterdir()))
        run_until("before_ack", "reply")
        self.assertFalse((root / "ack").exists())
        (root / "reply").unlink()
        run_until("finish", "ack")
        self.assertIn("Проверка после аварии.md", (root / "reply").read_text(encoding="utf-8"))
        self.assertEqual([path.name for path in (root / "notes").iterdir()], ["Проверка после аварии.md"])


if __name__ == "__main__":
    _worker(Path(sys.argv[2]), sys.argv[1])
