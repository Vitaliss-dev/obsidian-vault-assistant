import os
from collections.abc import Iterator
from contextlib import contextmanager
from unittest import SkipTest
from uuid import uuid4

from psycopg import connect, sql
from psycopg.conninfo import make_conninfo


@contextmanager
def test_database(*, include_public: bool = False) -> Iterator[str]:
    """Создаёт отдельную схему PostgreSQL для одного теста."""
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        raise SkipTest("Для проверки PostgreSQL задайте TEST_DATABASE_URL.")
    schema = f"test_{uuid4().hex}"
    identifier = sql.Identifier(schema)
    with connect(url, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))
        try:
            path = f"{schema},public" if include_public else schema
            yield make_conninfo(url, options=f"-c search_path={path}")
        finally:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))
