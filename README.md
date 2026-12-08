# Obsidian Idea Bot

Личный Telegram-бот для записи идей в Obsidian. Отправьте текст или надиктуйте мысль в Telegram. Бот сохранит её как Markdown-файл в выбранной папке или покажет черновик с вариантами записи.

## Что умеет

- Сохраняет идею по явной просьбе. Например, «Запиши идею: проверять очередь задач по пятницам».
- Локально расшифровывает русскоязычные голосовые через Whisper.
- Задаёт уточняющий вопрос, предлагает редакцию и даёт выбрать исходный текст, редакцию или отмену. Сохраняет состояние черновиков в PostgreSQL, чтобы продолжить после перезапуска.
- Предлагает короткое имя файла. В первой строке идеи можно указать своё имя через `Заголовок: …`.
- Ищет похожие фрагменты Markdown через командную строку. Показывает текст, путь, номера строк и ссылку на заметку в Obsidian. Сверяет индекс при запуске бота и затем раз в час.

Текущая версия рассчитана на одного владельца. Запись идей доступна в Telegram, семантический поиск — через CLI. Расшифровка, редактура и эмбеддинги выполняются локально. Telegram доставляет сообщения и голосовые, а заметки хранятся в вашей папке Obsidian.

## Быстрый запуск

Понадобятся [Docker с Compose](https://docs.docker.com/compose/install/), [Ollama](https://ollama.com/download), [uv](https://docs.astral.sh/uv/getting-started/installation/), бот Telegram и папка Obsidian. Команды для запуска бота в контейнере рассчитаны на Docker Desktop. Для других окружений см. [запуск Python на хосте](docs/public/host-setup.md).

1. Выполните `cp .env.example .env`. Укажите токен бота, свой числовой Telegram ID, абсолютный путь к хранилищу и пароль PostgreSQL. Создайте внутри хранилища папку из `OBSIDIAN_IDEAS_SUBDIR`, по умолчанию `Inbox/Ideas`. [Настройки](docs/public/setup.md) · [Как получить Telegram ID](docs/public/telegram-id.md)
2. Запустите Ollama и скачайте модели:

   ```sh
   ollama pull qwen3:4b-instruct
   ollama pull qwen3-embedding:0.6b
   uv run --locked hf download Systran/faster-whisper-small \
     config.json model.bin tokenizer.json vocabulary.txt --local-dir .state/asr/models/small
   ```

   [Модель для работы с текстом](https://ollama.com/library/qwen3:4b-instruct) · [Модель для поиска](https://ollama.com/library/qwen3-embedding:0.6b) · [Веса Whisper](https://huggingface.co/Systran/faster-whisper-small)

3. Поднимите базу и запустите бота:

   ```sh
   docker compose up -d --wait postgres
   docker compose build bot
   docker compose run --rm --no-deps bot python -m idea_bot.config
   docker compose up -d bot
   ```

4. В личном чате с ботом отправьте `Запиши идею: сделать подборку заметок о тренировках`. Бот ответит именем файла. Проверьте запись в выбранной папке Obsidian.

## Семантический поиск

Один раз соберите индекс хранилища. После первой сборки запущенный бот будет обновлять его в фоне.

```sh
docker compose run --rm --no-deps bot python -m idea_bot.search_vault build
docker compose run --rm --no-deps bot python -m idea_bot.search_vault search "заметки о тренировках" --limit 5
```

В той же команде можно указать `refresh`, чтобы выполнить сверку сразу. См. [подробности запуска и тесты](docs/public/setup.md) и [архитектуру, запись и индексацию](docs/public/architecture.md).
