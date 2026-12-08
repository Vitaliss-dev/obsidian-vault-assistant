# Настройка и запуск

## Настройки

Из корня проекта скопируйте `.env.example` в `.env`. Токен и пароль храните в локальном `.env`, который исключён из Git.

| Переменная | Значение |
| --- | --- |
| `TELEGRAM_BOT_TOKEN` | Токен бота, созданного у [BotFather](https://core.telegram.org/bots/tutorial#obtain-your-bot-token). |
| `TELEGRAM_OWNER_ID` | Числовой ID владельца. Бот принимает команды из его личного чата. |
| `OBSIDIAN_VAULT_PATH` | Абсолютный путь к существующей папке Obsidian на компьютере. |
| `OBSIDIAN_IDEAS_SUBDIR` | Существующая подпапка для записи, относительная к хранилищу. По умолчанию `Inbox/Ideas`. |
| `POSTGRES_PASSWORD` | Пароль для инициализации PostgreSQL в Compose. |
| `DATABASE_URL` | Строка подключения при запуске Python на хосте. Подставьте имя БД, пользователя, порт и пароль. Специальные символы в пароле URI должны быть закодированы. |
| `WHISPER_MODEL_DIR` | Путь к скачанным весам. По умолчанию `.state/asr/models/small`. При подготовке весов укажите ту же папку в `--local-dir`. |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | Адрес Ollama на хосте и модель для работы с текстом. Значения по умолчанию `http://127.0.0.1:11434` и `qwen3:4b-instruct`. |
| `DOCKER_OLLAMA_BASE_URL` | Адрес Ollama из контейнера. На Docker Desktop используется `http://host.docker.internal:11434`. |

В Compose приложение подключается к сервису `postgres`. Имя базы, пользователя и порт хоста можно задать через `POSTGRES_DB`, `POSTGRES_USER` и `POSTGRES_PORT`. Значения для инициализации БД применяются при создании пустого тома. [PostgreSQL в Docker](https://hub.docker.com/_/postgres) · [Сеть Docker Desktop](https://docs.docker.com/desktop/features/networking/networking-how-tos/)

[Как получить числовой Telegram ID](telegram-id.md)

## Запуск в Docker Desktop

Скачайте обе модели Ollama и веса Whisper по командам из [README](../../README.md). Docker Compose подключает хранилище для записи, а веса Whisper — только для чтения. Для сохранения заметок файловая система папки назначения должна поддерживать жёсткие ссылки. Если такая папка доступна только владельцу, на Unix можно собрать образ с его UID и GID:

```sh
BOT_UID=$(id -u) BOT_GID=$(id -g) docker compose build bot
```

Запускайте один экземпляр на один токен Telegram. Для просмотра логов используйте `docker compose logs -f bot`, для остановки — `docker compose stop bot`. Данные PostgreSQL находятся в именованном томе `postgres_data`.

Для запуска приложения на macOS или Linux с PostgreSQL в Docker см. [запуск Python на хосте](host-setup.md).

## Проверки и частые проблемы

| Симптом | Что проверить |
| --- | --- |
| Бот молчит | Проверьте `TELEGRAM_OWNER_ID`, используйте личный чат и отправьте `Запиши идею: тестовая заметка`. Посмотрите лог подключения. |
| Голосовое не расшифровывается | Проверьте наличие `config.json`, `model.bin` и `tokenizer.json` в каталоге весов Whisper и попробуйте короткое голосовое на русском. |
| Индекс ещё не построен | Выполните `search_vault build` с локальным Ollama и скачанной `qwen3-embedding:0.6b`. |
| Поиск сообщает о другой версии модели | Пересоберите индекс командой `build`, чтобы заметки и запросы использовали одну версию. |
| Сверка или поиск сообщают о другом хранилище | Проверьте абсолютный путь Obsidian. Если вы намеренно сменили vault, выполните `build` для нового пути. |

### Тесты

```sh
uv run --locked python -m unittest discover -s tests -v
```

Для полного прогона задайте `TEST_DATABASE_URL` строкой подключения к отдельной тестовой базе PostgreSQL с доступным расширением `vector`. Тесты создают и удаляют собственные временные схемы. Сценарии, которым нужна БД, пропускаются при пустой переменной. Тесты используют синтетические данные и имитацию Telegram.
