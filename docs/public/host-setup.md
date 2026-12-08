# Запуск Python на хосте

Этот способ подходит для macOS и Linux. PostgreSQL запускается в Docker, а бот и Ollama работают на компьютере. Понадобятся Python 3.12 или новее и `uv`.

Из корня проекта заполните `.env`, включая `DATABASE_URL` с адресом `127.0.0.1` и портом `POSTGRES_PORT`. Запустите Ollama и скачайте модели Ollama и Whisper. [Переменные окружения](setup.md) · [Команды установки моделей](../../README.md)

```sh
uv sync --locked
docker compose up -d --wait postgres
uv run --locked --env-file .env python -m idea_bot.config
uv run --locked --env-file .env python -m idea_bot
```

Команды индексации и поиска запускаются тем же способом:

```sh
uv run --locked --env-file .env python -m idea_bot.search_vault build
uv run --locked --env-file .env python -m idea_bot.search_vault search "планы тренировок" --limit 5
uv run --locked --env-file .env python -m idea_bot.search_vault refresh
```
