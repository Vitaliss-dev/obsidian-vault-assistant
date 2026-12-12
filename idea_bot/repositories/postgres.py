from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection, Error
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


_SCHEMA = """
CREATE TABLE IF NOT EXISTS idea_messages (
    source_id text PRIMARY KEY,
    filename text NOT NULL,
    saved boolean NOT NULL DEFAULT false
);
CREATE TABLE IF NOT EXISTS idea_drafts (
    id text PRIMARY KEY,
    source_id text NOT NULL UNIQUE,
    original text NOT NULL,
    revision text,
    from_voice boolean NOT NULL,
    closed boolean NOT NULL DEFAULT false
);
CREATE TABLE IF NOT EXISTS idea_prompts (
    scope text NOT NULL,
    message_id bigint NOT NULL,
    source_id text NOT NULL,
    PRIMARY KEY (scope, message_id)
);
ALTER TABLE idea_drafts ADD COLUMN IF NOT EXISTS comparison jsonb;
ALTER TABLE idea_drafts ADD COLUMN IF NOT EXISTS addition jsonb;
ALTER TABLE idea_messages ADD COLUMN IF NOT EXISTS original_sha256 text;
ALTER TABLE idea_messages ADD COLUMN IF NOT EXISTS published_at timestamptz;
ALTER TABLE idea_messages ADD COLUMN IF NOT EXISTS cancelled boolean NOT NULL DEFAULT false;
CREATE TABLE IF NOT EXISTS idea_undo_requests (
    request_id text PRIMARY KEY,
    source_id text REFERENCES idea_messages(source_id)
);
"""


class PostgresDatabase:
    """Открывает соединения хранилищ и подготавливает схему приложения."""

    def __init__(self, database_url: str) -> None:
        """Принимает адрес PostgreSQL для всех компонентов бота."""
        self._url = database_url

    @contextmanager
    def connect(self) -> Iterator[Connection]:
        """Открывает соединение и сообщает об ошибке без параметров подключения."""
        try:
            with Connection.connect(self._url, autocommit=True, connect_timeout=5) as connection:
                yield connection
        except Error:
            raise OSError("Не удалось выполнить операцию в PostgreSQL.") from None

    @contextmanager
    def open_checkpointer(self) -> Iterator[PostgresSaver]:
        """Подготавливает таблицы и держит пул контрольных точек до остановки бота."""
        try:
            with ConnectionPool(
                self._url,
                min_size=1,
                max_size=2,
                timeout=5,
                open=False,
                kwargs={
                    "autocommit": True, "row_factory": dict_row,
                    "prepare_threshold": 0, "connect_timeout": 5,
                },
            ) as pool:
                checkpointer = PostgresSaver(pool)
                with self.connect() as connection, connection.transaction():
                    # Один процесс за раз создаёт таблицы приложения и контрольных точек.
                    connection.execute("SELECT pg_advisory_xact_lock(928701, 0)")
                    connection.execute(_SCHEMA)
                    checkpointer.setup()
                yield checkpointer
        except Error:
            raise OSError("Не удалось подключить хранилище состояния PostgreSQL.") from None
