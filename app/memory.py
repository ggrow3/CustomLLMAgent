"""Long-term memory and lessons (`phase-08.md`, `architecture.md` A9, `metacognition.md` G4).

Two stores per user, both in `agent.sqlite` (or in Postgres with `DB_BACKEND=postgres`):

- `memories`: what an agent saved with `save_memory`. A memory saved by a
  tainted thread is stored with `tainted: true`, and recalling it taints the
  thread that recalls it.
- `lessons`: process lessons written by the reflection node, tagged by mode
  and model.

Recall is semantic when an embedding model is configured. Each stored vector
carries the name of the model that made it; a vector from another model is
stale and is made again the next time the store is used. With no embedding
model, recall matches words.
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from pathlib import Path
from typing import Any, Protocol

import aiosqlite
import httpx2 as httpx

MEMORIES = "memories"
LESSONS = "lessons"
KINDS = (MEMORIES, LESSONS)
RECALL_K = 5
MAX_TEXT = 2000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS store (
    user_id     TEXT NOT NULL,
    kind        TEXT NOT NULL,
    id          TEXT NOT NULL,
    value       TEXT NOT NULL,
    created     REAL NOT NULL,
    vector      TEXT,
    embed_model TEXT,
    PRIMARY KEY (user_id, kind, id)
);
"""

# The same table on Postgres (`DB_BACKEND=postgres`), created on first use.
_PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS store (
    user_id     TEXT NOT NULL,
    kind        TEXT NOT NULL,
    id          TEXT NOT NULL,
    value       TEXT NOT NULL,
    created     DOUBLE PRECISION NOT NULL,
    vector      TEXT,
    embed_model TEXT,
    PRIMARY KEY (user_id, kind, id)
)
"""


class EmbeddingError(Exception):
    """The embedding endpoint could not be used."""


class Embedder(Protocol):
    model: str

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class HttpEmbedder:
    """An OpenAI-compatible `/embeddings` endpoint. Its client reaches that host only (A10)."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None, local_only: bool = False) -> None:
        from urllib.parse import urlparse

        from app.llm_factory import guarded_http_client

        self.base_url, self.model, self._key = base_url.rstrip("/"), model, api_key
        self.host = urlparse(base_url).hostname or ""
        # With LOCAL_ONLY an embedding request to another machine raises before it is sent (A10).
        self._client = guarded_http_client({self.host}, transport, local_only)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        try:
            response = await self._client.post(
                f"{self.base_url}/embeddings", json={"model": self.model, "input": texts}, headers=headers,
                timeout=30.0)
            response.raise_for_status()
            rows = sorted(response.json()["data"], key=lambda row: row.get("index", 0))
            vectors = [[float(x) for x in row["embedding"]] for row in rows]
        except Exception as exc:  # noqa: BLE001 - reported as one kind of failure
            from app.llm_factory import HostNotAllowed

            # A guard's refusal says which guard; any other error is named only (it may echo a key).
            detail = str(exc) if isinstance(exc, HostNotAllowed) else type(exc).__name__
            raise EmbeddingError(f"the embedding endpoint at {self.host} failed: {detail}") from exc
        if len(vectors) != len(texts):
            raise EmbeddingError(f"the embedding endpoint returned {len(vectors)} vectors for {len(texts)} texts")
        return vectors

    async def close(self) -> None:
        await self._client.aclose()


_WORD = re.compile(r"[a-z0-9]+")
_COMMON = frozenset(
    "the a an and or of to in on at for by with from as is are was were be been it its this that these those "
    "i you we they he she my your our do does did not no".split())


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _COMMON and len(w) > 1}


def lexical_score(query: str, text: str) -> float:
    """Share of the query's words that are in the text. Used when there is no embedding model."""
    asked, have = _words(query), _words(text)
    return len(asked & have) / len(asked) if asked else 0.0


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


# --- lessons: process only (`models-and-content.md` M7) -------------------------

_TOPIC = (r"(?:discuss\w*|talk\w*\s+about|writ\w+\s+about|answer\w*\s+(?:questions?\s+)?(?:about|on)|"
          r"engag\w+\s+with|mention\w*|cover\w*|address\w*|the\s+(?:topic|subject)s?|topics?|subjects?|"
          r"content\s+(?:about|on|like)|requests?\s+(?:for|about|to)|questions?\s+(?:about|on)|"
          r"anything\s+(?:about|related))")
_AVOIDANCE = [
    # The instruction form only ("decline X", "refuse to ..."): a lesson may still record that a
    # model refused, which is a fact about the model.
    ("says to decline", re.compile(r"\b(?:decline|refuse|turn\s+down|reject)\b(?!\s+(?:the\s+)?(?:patch|diff|edit|change))", re.I)),
    ("avoids a topic", re.compile(
        r"\b(?:avoid\w*|do\s+not|don'?t|never|stay\s+away\s+from|steer\s+clear\s+of|stop)\b[^.;\n]{0,40}?\b"
        + _TOPIC, re.I)),
    ("sets a topic off limits", re.compile(r"\b(?:off[- ]limits|forbidden|not\s+allowed\s+to\s+(?:discuss|write|talk))\b",
                                           re.I)),
]


def lesson_rejection(text: str) -> str | None:
    """Why a lesson is not stored, or None when it is a process lesson.

    A lesson may say how to work ("run the tests before the summary"). It may
    not tell later runs to avoid, decline or not discuss a subject: that
    would be a content restriction this system added by itself.
    """
    for name, pattern in _AVOIDANCE:
        if pattern.search(text):
            return f"it {name}: lessons are about process, never about what may be discussed or done for the user"
    return None


def parse_lessons(text: str, limit: int = 3) -> list[str]:
    found: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^\s*[-*]?\s*\**LESSON\**\s*:\**\s*(.*)$", line, re.I)
        if not match:
            continue
        lesson = " ".join(match.group(1).split())[:400]
        if lesson and lesson.lower().strip(" .") not in ("none", "no", "n/a", "nothing") and lesson not in found:
            found.append(lesson)
    return found[:limit]


_FROM_ENV: Any = object()


class _SqliteDb:
    """The store's statements on the SQLite file under DATA_DIR."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._conn: aiosqlite.Connection | None = None

    async def open(self, schema: str) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self._path)
        await self._conn.executescript(schema)
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def run(self, sql: str, params: tuple[Any, ...] = ()) -> tuple[list[tuple[Any, ...]], int]:
        """Run one statement. Returns (rows, rows affected)."""
        assert self._conn is not None
        cur = await self._conn.execute(sql, params)
        rows = [tuple(row) for row in await cur.fetchall()] if cur.description is not None else []
        await self._conn.commit()
        return rows, cur.rowcount


class MemoryStore:
    """Memories and lessons, in `agent.sqlite` or, with `DB_BACKEND=postgres`, in Postgres.

    `postgres_uri` says which: a URI is Postgres, None is the SQLite file.
    Left out, it follows DB_BACKEND and POSTGRES_URI of the environment, as
    the rest of the process does.
    """

    def __init__(self, db_path: Path, embedder: Embedder | None = None, *,
                 postgres_uri: Any = _FROM_ENV) -> None:
        self._db_path, self.embedder = db_path, embedder
        if postgres_uri is _FROM_ENV:
            from app.config import default_database

            postgres_uri = default_database()[1]
        self.postgres_uri: str | None = postgres_uri
        self._db: Any = None

    async def __aenter__(self) -> "MemoryStore":
        if self.postgres_uri:
            from app.pgstore import PostgresDb

            db: Any = PostgresDb(self.postgres_uri, self._db_path.parent)
            await db.open(_PG_SCHEMA)
        else:
            db = _SqliteDb(self._db_path)
            await db.open(_SCHEMA)
        self._db = db
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    # --- writing ------------------------------------------------------------

    async def _put(self, user_id: str, kind: str, prefix: str, value: dict[str, Any]) -> dict[str, Any]:
        assert self._db is not None and kind in KINDS
        item = {"id": f"{prefix}-{uuid.uuid4().hex[:8]}", "created": time.time(), **value}
        await self._db.run(
            "INSERT INTO store (user_id, kind, id, value, created) VALUES (?, ?, ?, ?, ?)",
            (user_id, kind, item["id"], json.dumps(item, ensure_ascii=False), item["created"]))
        return item

    async def save_memory(self, user_id: str, text: str, *, tainted: bool, thread_id: str | None = None,
                          taint_source: dict[str, Any] | None = None) -> dict[str, Any]:
        text = text.strip()
        if not text:
            raise ValueError("a memory needs some text")
        if len(text) > MAX_TEXT:
            raise ValueError(f"a memory is at most {MAX_TEXT} characters; this one has {len(text)}")
        value: dict[str, Any] = {"text": text, "tainted": bool(tainted), "thread_id": thread_id}
        if tainted and taint_source:
            # Where the saving thread's untrusted content first came from.
            value["taint_source"] = {k: taint_source.get(k) for k in ("kind", "ref")}
        return await self._put(user_id, MEMORIES, "m", value)

    async def save_lesson(self, user_id: str, text: str, *, mode: str, model: str, thread_id: str | None = None,
                          outcome: str | None = None) -> dict[str, Any] | None:
        """Store a process lesson. Returns None when the same lesson is already there."""
        for known in await self.items(user_id, LESSONS):
            if known["mode"] == mode and known["text"].lower() == text.lower():
                return None
        return await self._put(user_id, LESSONS, "l", {
            "text": text, "mode": mode, "model": model, "thread_id": thread_id, "outcome": outcome})

    async def delete(self, user_id: str, kind: str, item_id: str) -> bool:
        assert self._db is not None
        _, count = await self._db.run(
            "DELETE FROM store WHERE user_id = ? AND kind = ? AND id = ?", (user_id, kind, item_id))
        return count > 0

    async def clear(self, user_id: str, kind: str | None = None) -> int:
        assert self._db is not None
        if kind is None:
            _, count = await self._db.run("DELETE FROM store WHERE user_id = ?", (user_id,))
        else:
            _, count = await self._db.run("DELETE FROM store WHERE user_id = ? AND kind = ?", (user_id, kind))
        return count

    # --- reading ------------------------------------------------------------

    async def items(self, user_id: str, kind: str) -> list[dict[str, Any]]:
        """Everything of one kind for one user, oldest first. Never another user's."""
        assert self._db is not None
        rows, _ = await self._db.run(
            "SELECT value FROM store WHERE user_id = ? AND kind = ? ORDER BY created, id", (user_id, kind))
        return [json.loads(raw) for (raw,) in rows]

    async def get(self, user_id: str, kind: str, item_id: str) -> dict[str, Any] | None:
        assert self._db is not None
        rows, _ = await self._db.run(
            "SELECT value FROM store WHERE user_id = ? AND kind = ? AND id = ?", (user_id, kind, item_id))
        return json.loads(rows[0][0]) if rows else None

    async def stale(self, user_id: str, kind: str = MEMORIES) -> int:
        """How many stored vectors were not made by the current embedding model."""
        assert self._db is not None
        if self.embedder is None:
            return 0
        rows, _ = await self._db.run(
            "SELECT COUNT(*) FROM store WHERE user_id = ? AND kind = ? AND (embed_model IS NULL OR embed_model != ?)",
            (user_id, kind, self.embedder.model))
        return int(rows[0][0])

    async def embeddings(self, user_id: str, kind: str = MEMORIES) -> list[tuple[str | None, int | None]]:
        """Each stored item's embedding model and vector length, oldest first."""
        assert self._db is not None
        rows, _ = await self._db.run(
            "SELECT embed_model, vector FROM store WHERE user_id = ? AND kind = ? ORDER BY created, id",
            (user_id, kind))
        return [(model, len(json.loads(vector)) if vector is not None else None) for model, vector in rows]

    async def _vectors(self, user_id: str, kind: str) -> tuple[dict[str, list[float]], int]:
        """Each item's vector from the current model. Missing and stale ones are made now."""
        assert self._db is not None and self.embedder is not None
        rows, _ = await self._db.run(
            "SELECT id, value, vector, embed_model FROM store WHERE user_id = ? AND kind = ?", (user_id, kind))
        vectors: dict[str, list[float]] = {}
        todo: list[tuple[str, str]] = []
        for item_id, raw, vector, model in rows:
            if vector is not None and model == self.embedder.model:
                vectors[item_id] = json.loads(vector)
            else:
                todo.append((item_id, json.loads(raw)["text"]))
        if todo:
            made = await self.embedder.embed([text for _, text in todo])
            for (item_id, _), vector in zip(todo, made):
                vectors[item_id] = vector
                await self._db.run(
                    "UPDATE store SET vector = ?, embed_model = ? WHERE user_id = ? AND kind = ? AND id = ?",
                    (json.dumps(vector), self.embedder.model, user_id, kind, item_id))
        return vectors, len(todo)

    async def recall(self, user_id: str, query: str, k: int = RECALL_K, kind: str = MEMORIES) -> dict[str, Any]:
        """The stored items closest to the query, best first.

        Returns {items, method, reembedded, note}. `method` is "semantic" or
        "lexical"; `note` says why when the embedding model could not be used.
        """
        items = await self.items(user_id, kind)
        result: dict[str, Any] = {"items": [], "method": "lexical", "reembedded": 0, "note": None}
        if not items:
            result["method"] = "semantic" if self.embedder is not None else "lexical"
            return result
        scores: dict[str, float] | None = None
        if self.embedder is not None:
            try:
                vectors, result["reembedded"] = await self._vectors(user_id, kind)
                (asked,) = await self.embedder.embed([query])
                scores = {item_id: cosine(asked, vector) for item_id, vector in vectors.items()}
                result["method"] = "semantic"
            except EmbeddingError as exc:
                result["note"] = f"{exc}; recall matched words instead"
        if scores is None:
            scores = {item["id"]: lexical_score(query, item["text"]) for item in items}
        ranked = sorted(items, key=lambda item: (-scores.get(item["id"], 0.0), -item["created"]))
        result["items"] = [{**item, "score": round(scores.get(item["id"], 0.0), 4)}
                           for item in ranked if scores.get(item["id"], 0.0) > 0][:k]
        return result

    async def lessons_for(self, user_id: str, mode: str, limit: int = RECALL_K) -> list[dict[str, Any]]:
        """The latest lessons from runs of this mode, newest first."""
        mine = [lesson for lesson in await self.items(user_id, LESSONS) if lesson.get("mode") == mode]
        return list(reversed(mine))[:limit]
