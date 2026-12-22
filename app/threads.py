"""The thread registry: workspace bindings, parentage, and spend.

Kept in `agent.sqlite` beside the checkpoints and events. It records which
directory a thread works in (with the exclusive lock that `--workspace`
takes, `architecture.md` A6) and which thread a fork came from.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite

from app.state import empty_cost

_SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    thread_id         TEXT PRIMARY KEY,
    user_id           TEXT NOT NULL,
    workspace         TEXT,
    workspace_key     TEXT,
    parent            TEXT,
    parent_checkpoint TEXT,
    created           REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS threads_workspace_lock
    ON threads (workspace_key) WHERE workspace_key IS NOT NULL;
"""


# Columns added after Phase 2; older databases get them on open.
_ADDED = {
    "mode": "TEXT NOT NULL DEFAULT 'coding'",
    "safety": "TEXT NOT NULL DEFAULT 'safe'",
    "content_policy": "TEXT NOT NULL DEFAULT 'open'",
    "task": "TEXT",
    "control": "TEXT",  # 'stopped' or 'paused': set by run control, cleared on resume
    "limits": "TEXT",  # JSON: limits lowered for this thread
    "style": "TEXT",  # Writing: the style from config/styles.yaml
    "from_thread": "TEXT",  # the thread whose brief this one was given
    "mix": "TEXT",  # the model mix the thread runs on; NULL: the endpoint from .env
    "metacognition": "TEXT",  # JSON: the features this run chose; NULL: the server level's defaults
}
_COLUMNS = ("thread_id, user_id, workspace, parent, parent_checkpoint, created, "
            "mode, safety, content_policy, task, control, limits, style, from_thread, mix, metacognition")


class WorkspaceLocked(Exception):
    """Another thread is already bound to this directory."""

    def __init__(self, path: Path, holder: str) -> None:
        super().__init__(f"workspace {path} is already in use by thread {holder!r}")
        self.path, self.holder = path, holder


@dataclass(frozen=True)
class ThreadInfo:
    thread_id: str
    user_id: str
    workspace: Path | None  # None: the default directory under DATA_DIR
    parent: str | None
    parent_checkpoint: str | None
    created: float
    mode: str = "coding"
    safety: str = "safe"
    content_policy: str = "open"
    task: str | None = None
    control: str | None = None
    limits: dict[str, Any] | None = None
    style: str | None = None
    from_thread: str | None = None
    mix: str | None = None
    metacognition: dict[str, bool] | None = None  # None: the server level's defaults


def workspace_key(path: Path) -> str:
    """One key per real directory, however the path was written."""
    return os.path.normcase(str(path.resolve()))


class ThreadStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def __aenter__(self) -> "ThreadStore":
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._db_path)
        await self._db.executescript(_SCHEMA)
        cur = await self._db.execute("PRAGMA table_info(threads)")
        have = {row[1] for row in await cur.fetchall()}
        for name, kind in _ADDED.items():
            if name not in have:
                await self._db.execute(f"ALTER TABLE threads ADD COLUMN {name} {kind}")
        await self._db.commit()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        """The open connection, for read-only reports over threads and their events."""
        assert self._db is not None, "ThreadStore is not open"
        return self._db

    async def set_control(self, thread_id: str, control: str | None) -> None:
        assert self._db is not None
        await self._db.execute("UPDATE threads SET control = ? WHERE thread_id = ?", (control, thread_id))
        await self._db.commit()

    async def set_limits(self, thread_id: str, limits: dict[str, Any]) -> None:
        assert self._db is not None
        await self._db.execute(
            "UPDATE threads SET limits = ? WHERE thread_id = ?", (json.dumps(limits), thread_id))
        await self._db.commit()

    async def register(
        self,
        thread_id: str,
        user_id: str,
        *,
        workspace: Path | None = None,
        parent: str | None = None,
        parent_checkpoint: str | None = None,
        safety: str = "safe",
        content_policy: str = "open",
        task: str | None = None,
        limits: dict[str, Any] | None = None,
        mode: str = "coding",
        style: str | None = None,
        from_thread: str | None = None,
        mix: str | None = None,
        metacognition: dict[str, bool] | None = None,
    ) -> ThreadInfo:
        """Record a new thread. Binding a directory takes its exclusive lock."""
        assert self._db is not None
        key = None
        if workspace is not None:
            workspace = workspace.resolve()
            if not workspace.is_dir():
                raise ValueError(f"--workspace: not a directory: {workspace}")
            key = workspace_key(workspace)
            cur = await self._db.execute("SELECT thread_id FROM threads WHERE workspace_key = ?", (key,))
            row = await cur.fetchone()
            if row:
                raise WorkspaceLocked(workspace, row[0])
        info = ThreadInfo(thread_id, user_id, workspace, parent, parent_checkpoint, time.time(),
                          safety=safety, content_policy=content_policy, task=task, limits=limits, mode=mode,
                          style=style, from_thread=from_thread, mix=mix, metacognition=metacognition)
        try:
            await self._db.execute(
                "INSERT INTO threads (thread_id, user_id, workspace, workspace_key, parent, "
                "parent_checkpoint, created, safety, content_policy, task, limits, mode, style, from_thread, mix, "
                "metacognition) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (thread_id, user_id, str(workspace) if workspace else None, key, parent,
                 parent_checkpoint, info.created, safety, content_policy, task,
                 json.dumps(limits) if limits else None, mode, style, from_thread, mix,
                 json.dumps(metacognition) if metacognition is not None else None),
            )
            await self._db.commit()
        except aiosqlite.IntegrityError as exc:
            await self._db.rollback()
            if key is not None and "workspace_key" in str(exc):
                raise WorkspaceLocked(workspace, "another thread") from exc  # type: ignore[arg-type]
            raise ValueError(f"thread {thread_id!r} already exists") from exc
        return info

    async def get(self, thread_id: str) -> ThreadInfo | None:
        assert self._db is not None
        cur = await self._db.execute(f"SELECT {_COLUMNS} FROM threads WHERE thread_id = ?", (thread_id,))
        row = await cur.fetchone()
        return _info(row) if row else None

    async def all(self, user_id: str | None = None) -> list[ThreadInfo]:
        assert self._db is not None
        cur = await self._db.execute(f"SELECT {_COLUMNS} FROM threads ORDER BY created")
        return [i for i in map(_info, await cur.fetchall()) if user_id is None or i.user_id == user_id]

    async def spent(self, thread_id: str) -> dict[str, Any]:
        """What the thread actually spent, from its model-call events.

        Events are never rewound, so this includes work that a rewind
        discarded. A fork has its own events, so it counts from the fork.
        """
        assert self._db is not None
        total = empty_cost()
        cur = await self._db.execute(
            "SELECT data FROM events WHERE thread_id = ? AND type = 'model_call'", (thread_id,))
        for (raw,) in await cur.fetchall():
            data = json.loads(raw)
            total["tokens_in"] += data.get("tokens_in") or 0
            total["tokens_out"] += data.get("tokens_out") or 0
            total[f"{data.get('cost_state')}_calls"] += 1
            total["usd"] += data.get("cost_usd") or 0.0
        # Replies set aside as refusals were paid for like any other call:
        # they are in the total above, and shown separately here (A5).
        cur = await self._db.execute(
            "SELECT data FROM events WHERE thread_id = ? AND type = 'refusal'", (thread_id,))
        refused = {"calls": 0, "usd": 0.0, "tokens_in": 0, "tokens_out": 0,
                   "priced_calls": 0, "local_calls": 0, "unknown_calls": 0}
        for (raw,) in await cur.fetchall():
            data = json.loads(raw)
            if not data.get("discarded"):
                continue
            refused["calls"] += 1
            refused["usd"] += data.get("cost_usd") or 0.0
            refused["tokens_in"] += data.get("tokens_in") or 0
            refused["tokens_out"] += data.get("tokens_out") or 0
            refused[f"{data.get('cost_state')}_calls"] += 1
        total["refused"] = refused
        return total


def _info(row: Any) -> ThreadInfo:
    return ThreadInfo(
        row[0], row[1], Path(row[2]) if row[2] else None, row[3], row[4], row[5],
        mode=row[6], safety=row[7], content_policy=row[8], task=row[9], control=row[10],
        limits=json.loads(row[11]) if row[11] else None, style=row[12], from_thread=row[13],
        mix=row[14], metacognition=json.loads(row[15]) if row[15] else None,
    )
