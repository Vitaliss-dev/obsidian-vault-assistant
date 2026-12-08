from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict

from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from idea_bot.repositories.postgres import PostgresDatabase
from idea_bot.services.obsidian_scan import NoteChunk
from idea_bot.services.semantic_search import (
    EMBEDDING_DIMENSIONS,
    IndexBatch,
    IndexRefresh,
    IndexSnapshot,
    IndexingError,
    IndexStats,
    SearchHit,
)


_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS obsidian_notes (
    path text PRIMARY KEY,
    title text NOT NULL,
    properties jsonb NOT NULL,
    tags text[] NOT NULL,
    aliases text[] NOT NULL,
    links jsonb NOT NULL,
    content_sha256 text NOT NULL
);
CREATE TABLE IF NOT EXISTS obsidian_chunks (
    path text NOT NULL REFERENCES obsidian_notes(path),
    headings text[] NOT NULL,
    content text NOT NULL,
    start_line integer NOT NULL,
    end_line integer NOT NULL,
    start_offset integer NOT NULL,
    end_offset integer NOT NULL,
    embedding vector({EMBEDDING_DIMENSIONS}) NOT NULL,
    PRIMARY KEY (path, start_offset)
);
CREATE TABLE IF NOT EXISTS obsidian_index_state (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    model text NOT NULL,
    vault text
);
CREATE INDEX IF NOT EXISTS obsidian_chunks_cosine
    ON obsidian_chunks USING hnsw (embedding vector_cosine_ops);
"""


_CREATE_STAGING = """
CREATE TEMP TABLE staged_obsidian_notes (LIKE obsidian_notes);
ALTER TABLE staged_obsidian_notes ADD COLUMN IF NOT EXISTS content_sha256 text;
CREATE TEMP TABLE staged_obsidian_chunks (LIKE obsidian_chunks);
"""

_UPSERT_STAGED_NOTES = """
INSERT INTO obsidian_notes (path, title, properties, tags, aliases, links, content_sha256)
SELECT path, title, properties, tags, aliases, links, content_sha256 FROM staged_obsidian_notes
ON CONFLICT (path) DO UPDATE SET
    title = excluded.title,
    properties = excluded.properties,
    tags = excluded.tags,
    aliases = excluded.aliases,
    links = excluded.links,
    content_sha256 = excluded.content_sha256
"""


def _lock_index(connection: Connection) -> None:
    """Исключает одновременную сверку и полную пересборку индекса."""
    acquired, = connection.execute("SELECT pg_try_advisory_lock(928701, 2)").fetchone()
    if not acquired:
        raise IndexingError("Индекс уже обновляется другим процессом.")


def _read_index_identity(connection: Connection) -> tuple[str, str | None]:
    """Возвращает версию модели и путь хранилища опубликованного индекса."""
    table, = connection.execute("SELECT to_regclass('obsidian_index_state')").fetchone()
    if table is not None:
        state = connection.execute(
            "SELECT model, to_jsonb(s)->>'vault' FROM obsidian_index_state AS s"
        ).fetchone()
        if state is not None:
            return state[0], state[1]
    raise IndexingError("Индекс Obsidian ещё не построен.")


def _stage_batch(connection: Connection, batch: IndexBatch) -> None:
    """Записывает одну группу заметок и фрагментов во временные таблицы."""
    with connection.cursor() as cursor:
        with cursor.copy(
            """COPY staged_obsidian_notes (path, title, properties, tags, aliases, links, content_sha256)
               FROM STDIN"""
        ) as copy:
            for note in batch.notes:
                copy.write_row((
                    note.path, note.title, Jsonb(note.properties), list(note.tags), list(note.aliases),
                    Jsonb([asdict(link) for link in note.links]), note.content_sha256,
                ))
        with cursor.copy("COPY staged_obsidian_chunks FROM STDIN") as copy:
            for indexed in batch.chunks:
                chunk = indexed.chunk
                copy.write_row((
                    chunk.path, list(chunk.headings), chunk.text, chunk.start_line, chunk.end_line,
                    chunk.start_offset, chunk.end_offset, Vector(indexed.embedding),
                ))


class _PostgresRefresh:
    """Подготавливает и публикует изменения индекса в одном подключении."""

    def __init__(self, connection: Connection, snapshot: IndexSnapshot) -> None:
        """Принимает подключение с блокировкой и исходный снимок."""
        self._connection = connection
        self.snapshot = snapshot
        self._has_updates = False

    def stage(self, batch: IndexBatch) -> None:
        """Сохраняет подготовленные заметки до публикации."""
        if not self._has_updates:
            register_vector(self._connection)
            self._connection.execute(_CREATE_STAGING)
            self._has_updates = True
        _stage_batch(self._connection, batch)

    def publish(self, removed: set[str], *, vault: str) -> None:
        """Заменяет фрагменты и хеши, удаляя пропавшие пути одной транзакцией."""
        with self._connection.transaction():
            if removed:
                paths = sorted(removed)
                self._connection.execute("DELETE FROM obsidian_chunks WHERE path = ANY(%s)", (paths,))
                self._connection.execute("DELETE FROM obsidian_notes WHERE path = ANY(%s)", (paths,))
            if self._has_updates:
                self._connection.execute(
                    """DELETE FROM obsidian_chunks c USING staged_obsidian_notes n WHERE c.path = n.path"""
                )
                self._connection.execute(_UPSERT_STAGED_NOTES)
                self._connection.execute("INSERT INTO obsidian_chunks SELECT * FROM staged_obsidian_chunks")
            if self.snapshot.vault is None:
                self._connection.execute("ALTER TABLE obsidian_index_state ADD COLUMN IF NOT EXISTS vault text")
                self._connection.execute("UPDATE obsidian_index_state SET vault = %s", (vault,))


class PostgresVectorIndex:
    """Хранит снимок Obsidian и выполняет поиск по косинусному расстоянию."""

    def __init__(self, database: PostgresDatabase) -> None:
        """Принимает подключение к PostgreSQL проекта."""
        self._database = database

    def replace(self, model: str, batches: Iterable[IndexBatch], *, vault: str) -> IndexStats:
        """Готовит временный снимок и целиком публикует его одной транзакцией."""
        with self._database.connect() as connection:
            _lock_index(connection)
            with connection.transaction():
                connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
                connection.execute(_SCHEMA)
            register_vector(connection)
            connection.execute(_CREATE_STAGING)
            note_count = chunk_count = 0
            for batch in batches:
                _stage_batch(connection, batch)
                note_count += len(batch.notes)
                chunk_count += len(batch.chunks)

            with connection.transaction():
                connection.execute(
                    """ALTER TABLE obsidian_notes ADD COLUMN IF NOT EXISTS content_sha256 text;
                       DELETE FROM obsidian_chunks;
                       DELETE FROM obsidian_notes;
                       INSERT INTO obsidian_notes (path, title, properties, tags, aliases, links, content_sha256)
                       SELECT path, title, properties, tags, aliases, links, content_sha256
                       FROM staged_obsidian_notes;
                       ALTER TABLE obsidian_notes ALTER COLUMN content_sha256 SET NOT NULL;
                       INSERT INTO obsidian_chunks SELECT * FROM staged_obsidian_chunks"""
                )
                connection.execute(
                    "ALTER TABLE obsidian_index_state ADD COLUMN IF NOT EXISTS vault text"
                )
                connection.execute(
                    """INSERT INTO obsidian_index_state (model, vault) VALUES (%s, %s)
                       ON CONFLICT (singleton) DO UPDATE SET model = excluded.model, vault = excluded.vault""",
                    (model, vault),
                )
            return IndexStats(note_count, chunk_count)

    @contextmanager
    def open_refresh(self) -> Iterator[IndexRefresh]:
        """Читает хеши и удерживает блокировку индекса до завершения прохода."""
        with self._database.connect() as connection:
            _lock_index(connection)
            model, vault = _read_index_identity(connection)
            column = connection.execute(
                """SELECT attnotnull FROM pg_attribute
                   WHERE attrelid = 'obsidian_notes'::regclass
                     AND attname = 'content_sha256' AND NOT attisdropped"""
            ).fetchone()
            if column is None or not column[0]:
                raise IndexingError("В индексе ещё нет обязательных SHA-256. Перестрой индекс командой build.")
            hashes = dict(connection.execute("SELECT path, content_sha256 FROM obsidian_notes"))
            yield _PostgresRefresh(connection, IndexSnapshot(model, hashes, vault))

    def nearest(
        self, model: str, embedding: list[float], limit: int, *, vault: str | None = None
    ) -> list[SearchHit]:
        """Возвращает ближайшие фрагменты из одного опубликованного снимка."""
        with self._database.connect() as connection, connection.transaction():
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            indexed_model, indexed_vault = _read_index_identity(connection)
            if indexed_model != model:
                raise IndexingError("Индекс построен другой версией модели. Перестрой индекс.")
            if vault is not None and indexed_vault is not None and indexed_vault != vault:
                raise IndexingError("Индекс привязан к другому хранилищу Obsidian. Проверь путь хранилища.")
            register_vector(connection)
            connection.execute(
                """SELECT set_config(
                       'hnsw.ef_search',
                       greatest(coalesce(nullif(current_setting('hnsw.ef_search', true), '')::int, 40), %s)::text,
                       true
                   )""",
                (limit,),
            )
            connection.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            with connection.cursor(row_factory=dict_row) as cursor:
                rows = cursor.execute(
                    """SELECT n.title, c.path, c.headings, c.content,
                              c.start_line, c.end_line, c.start_offset, c.end_offset,
                              c.embedding <=> %s AS distance
                       FROM obsidian_chunks c JOIN obsidian_notes n USING (path)
                       ORDER BY distance LIMIT %s""",
                    (Vector(embedding), limit),
                ).fetchall()

        return [
            SearchHit(
                row["title"],
                NoteChunk(
                    row["path"], tuple(row["headings"]), row["content"],
                    row["start_line"], row["end_line"], row["start_offset"], row["end_offset"],
                ),
                row["distance"],
            )
            for row in rows
        ]
