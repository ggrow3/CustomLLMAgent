"""SQLite cache for search results and extracted pages (`phase-07.md`).

One table, keyed by kind and key. An entry older than the TTL is not
returned by `get`. Cached content came from the web, so it is exactly as
untrusted as a fresh fetch.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import aiosqlite

CACHE_FILE = "cache.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
    kind  TEXT NOT NULL,
    key   TEXT NOT NULL,
    at    REAL NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (kind, key)
);
"""


class Cache:
    def __init__(self, path: Path, ttl_hours: float = 24.0) -> None:
        self.path, self.ttl = path, ttl_hours * 3600.0
        self._db: aiosqlite.Connection | None = None

    async def __aenter__(self) -> "Cache":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self.path)
        await self._db.executescript(_SCHEMA)
        await self._db.commit()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def get(self, kind: str, key: str, *, any_age: bool = False) -> Any | None:
        """The stored value, or None when there is none or it is older than the TTL."""
        assert self._db is not None, "Cache is not open"
        cur = await self._db.execute("SELECT at, value FROM cache WHERE kind = ? AND key = ?", (kind, key))
        row = await cur.fetchone()
        if row is None or (not any_age and time.time() - row[0] > self.ttl):
            return None
        return json.loads(row[1])

    async def put(self, kind: str, key: str, value: Any) -> None:
        assert self._db is not None, "Cache is not open"
        await self._db.execute(
            "INSERT OR REPLACE INTO cache (kind, key, at, value) VALUES (?, ?, ?, ?)",
            (kind, key, time.time(), json.dumps(value, ensure_ascii=False)),
        )
        await self._db.commit()

    async def count(self, kind: str | None = None) -> int:
        assert self._db is not None, "Cache is not open"
        if kind is None:
            cur = await self._db.execute("SELECT COUNT(*) FROM cache")
        else:
            cur = await self._db.execute("SELECT COUNT(*) FROM cache WHERE kind = ?", (kind,))
        return int((await cur.fetchone())[0])  # type: ignore[index]
