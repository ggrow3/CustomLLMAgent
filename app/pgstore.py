"""Postgres for the checkpointer and the memory store (`phase-11.md`).

`DB_BACKEND=postgres` moves two things into Postgres: LangGraph's checkpoints
and the long-term store (memories and lessons). Their tables are created on
first use. Everything else stays on disk under `DATA_DIR`: the event record,
workspaces, drafts, caches and the snapshot repository.

A database serves one `DATA_DIR`. Checkpoints point at workspaces and
snapshots that live under that directory, so each `DATA_DIR` gets a schema of
its own in the database (named in `DATA_DIR/postgres_schema`, made on first
use). Two data directories on one database never see each other's threads or
memories, exactly as two `agent.sqlite` files would not.

The driver is used in its synchronous mode, each call on a worker thread.
Psycopg's async mode needs a selector event loop, and on Windows the agent
runs on the proactor loop, which the sandbox's subprocess calls require.
"""

from __future__ import annotations

import asyncio
import re
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Sequence
from urllib.parse import urlparse

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row

from app.config import ConfigError

CONNECT_TIMEOUT = 5
SCHEMA_FILE = "postgres_schema"
_SCHEMA = re.compile(r"^agent_[0-9a-f]{12}$")


def schema_for(data_dir: Path) -> str:
    """The schema that holds this data directory's checkpoints and memory."""
    marker = data_dir / SCHEMA_FILE
    if marker.is_file():
        name = marker.read_text(encoding="utf-8").strip()
        if not _SCHEMA.match(name):
            raise ConfigError(f"{marker}: not a schema name this program wrote; delete the file to start a new one")
        return name
    name = "agent_" + uuid.uuid4().hex[:12]
    data_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(name + "\n", encoding="utf-8")
    return name


def connect_scoped(uri: str, data_dir: Path, **kwargs: Any) -> "psycopg.Connection[Any]":
    """A connection that sees only this data directory's schema."""
    schema = schema_for(data_dir)
    with connect(uri) as first:
        first.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
    return connect(uri, options=f"-c search_path={schema}", **kwargs)


def describe(uri: str | None) -> dict[str, Any]:
    """Where the database is, for the UI and for error messages. Never the password."""
    parsed = urlparse(uri or "")
    return {"host": parsed.hostname or "", "port": parsed.port or 5432,
            "database": (parsed.path or "").lstrip("/") or "", "user": parsed.username or ""}


def where(uri: str | None) -> str:
    d = describe(uri)
    return f"{d['host']}:{d['port']}/{d['database']}"


def _scrub(uri: str, text: str) -> str:
    password = urlparse(uri).password
    return text.replace(password, "***") if password else text


def connect(uri: str, **kwargs: Any) -> psycopg.Connection[Any]:
    """Open a connection, or say plainly that the database cannot be reached."""
    try:
        return psycopg.connect(uri, autocommit=True, connect_timeout=CONNECT_TIMEOUT, **kwargs)
    except psycopg.Error as exc:
        detail = _scrub(uri, str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__)
        raise ConfigError(
            f"DB_BACKEND=postgres: cannot connect to Postgres at {where(uri)}: {detail}. "
            "Start it with `docker compose up -d postgres` and check POSTGRES_URI.") from exc


async def ping(uri: str) -> str:
    """The server's version, or a ConfigError that says why it cannot be reached."""
    def ask() -> str:
        with connect(uri) as conn:
            return str(conn.execute("SHOW server_version").fetchone()[0])

    return await asyncio.to_thread(ask)


class ThreadedPostgresSaver(PostgresSaver):
    """LangGraph's Postgres checkpointer, usable from async graphs on any event loop.

    Each async method runs its synchronous twin on a worker thread. The base
    class serialises access to the one connection with a lock.
    """

    async def aget_tuple(self, config: Any) -> Any:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(self, config: Any, *, filter: dict[str, Any] | None = None, before: Any = None,
                    limit: int | None = None) -> AsyncIterator[Any]:
        rows = await asyncio.to_thread(lambda: list(self.list(config, filter=filter, before=before, limit=limit)))
        for row in rows:
            yield row

    async def aput(self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any) -> Any:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(self, config: Any, writes: Sequence[tuple[str, Any]], task_id: str,
                          task_path: str = "") -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)

    async def adelete_for_runs(self, run_ids: Sequence[str]) -> None:
        await asyncio.to_thread(self.delete_for_runs, run_ids)

    async def acopy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
        await asyncio.to_thread(self.copy_thread, source_thread_id, target_thread_id)

    async def aprune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        await asyncio.to_thread(lambda: self.prune(thread_ids, strategy=strategy))

    async def aget_delta_channel_history(self, *, config: Any, channels: Sequence[str]) -> Any:
        return await asyncio.to_thread(lambda: self.get_delta_channel_history(config=config, channels=channels))


@asynccontextmanager
async def open_saver(uri: str, data_dir: Path) -> AsyncIterator[ThreadedPostgresSaver]:
    """The checkpointer on Postgres. Its tables are created or migrated here."""
    def start() -> tuple[psycopg.Connection[Any], ThreadedPostgresSaver]:
        conn = connect_scoped(uri, data_dir, prepare_threshold=0, row_factory=dict_row)
        try:
            saver = ThreadedPostgresSaver(conn)
            saver.setup()
        except BaseException:
            conn.close()
            raise
        return conn, saver

    conn, saver = await asyncio.to_thread(start)
    try:
        yield saver
    finally:
        await asyncio.to_thread(conn.close)


class PostgresDb:
    """The few statements the memory store needs, on Postgres.

    Statements are written with `?` placeholders, as for SQLite, and none of
    them contains a literal `?` or `%`.
    """

    def __init__(self, uri: str, data_dir: Path) -> None:
        self._uri, self._data_dir = uri, data_dir
        self._conn: psycopg.Connection[Any] | None = None
        self._lock = threading.Lock()

    async def open(self, schema: str) -> None:
        def start() -> None:
            self._conn = connect_scoped(self._uri, self._data_dir)
            self._conn.execute(schema)

        await asyncio.to_thread(start)

    async def close(self) -> None:
        if self._conn is not None:
            conn, self._conn = self._conn, None
            await asyncio.to_thread(conn.close)

    async def run(self, sql: str, params: Sequence[Any] = ()) -> tuple[list[tuple[Any, ...]], int]:
        """Run one statement. Returns (rows, rows affected)."""
        def work() -> tuple[list[tuple[Any, ...]], int]:
            assert self._conn is not None
            with self._lock:
                cur = self._conn.execute(sql.replace("?", "%s"), tuple(params))
                rows = cur.fetchall() if cur.description is not None else []
                return [tuple(row) for row in rows], cur.rowcount

        return await asyncio.to_thread(work)
