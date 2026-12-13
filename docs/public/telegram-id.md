# Как получить Telegram ID

`TELEGRAM_OWNER_ID` — числовой ID вашего аккаунта Telegram. Бот принимает запросы и действия с заметками только от этого аккаунта в личном чате.

1. Создайте бота у BotFather и сохраните его токен как `TELEGRAM_BOT_TOKEN` в локальном `.env`. [Как получить токен бота](https://core.telegram.org/bots/tutorial#obtain-your-bot-token)
2. Откройте личный чат со своим ботом и отправьте `/start`.
3. До запуска бота выполните из корня проекта команду ниже. Она читает `getUpdates` и выводит только числовые ID отправителей из личных чатов. [Telegram Bot API getUpdates](https://core.telegram.org/bots/api#getupdates)

```sh
uv run --locked --env-file .env python - <<'PY'
import json
import os
from urllib.request import urlopen

try:
    token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    if not token:
        raise ValueError
    with urlopen(f"https://api.telegram.org/bot{token}/getUpdates", timeout=10) as response:
        updates = json.load(response)["result"]
except (OSError, KeyError, ValueError):
    raise SystemExit("Проверьте токен и остановите другие экземпляры бота.") from None

ids = set()
for update in updates:
    message = update.get("message", {})
    if message.get("chat", {}).get("type") == "private" and "from" in message:
        ids.add(message["from"]["id"])

for owner_id in sorted(ids):
    print(owner_id)
PY
```

Запишите свой ID в `TELEGRAM_OWNER_ID`. Если вывод пуст, отправьте боту ещё одно личное сообщение и повторите запрос. Затем вернитесь к [настройкам и запуску](setup.md).
