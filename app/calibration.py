"""Calibration: each self-reported confidence, kept with what then happened (`metacognition.md` G5).

Self-reported confidence is unreliable, most of all on small models. Storing
it next to the outcome, per model, shows whether a model's confidence tracks
its results. A model whose confidence does not is flagged, so that a
threshold on it can be ignored.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import aiosqlite

_SCHEMA = """
CREATE TABLE IF NOT EXISTS calibration (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         REAL NOT NULL,
    user_id    TEXT NOT NULL,
    thread_id  TEXT NOT NULL,
    model      TEXT NOT NULL,
    host       TEXT NOT NULL,
    role       TEXT NOT NULL,
    confidence REAL NOT NULL,
    outcome    INTEGER NOT NULL,   -- 1: it went well (tests passed), 0: it did not
    kind       TEXT NOT NULL       -- what the outcome is: tests
);
CREATE INDEX IF NOT EXISTS calibration_model ON calibration (model, host);
"""

# Below this many records nothing is said about a model's calibration.
MIN_RECORDS = 10


class Calibration:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def __aenter__(self) -> "Calibration":
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._db_path)
        await self._db.executescript(_SCHEMA)
        await self._db.commit()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def record(self, user_id: str, thread_id: str, *, model: str, host: str, role: str,
                     confidence: float, outcome: bool, kind: str) -> None:
        assert self._db is not None
        await self._db.execute(
            "INSERT INTO calibration (ts, user_id, thread_id, model, host, role, confidence, outcome, kind) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (time.time(), user_id, thread_id, model, host, role, float(confidence), int(bool(outcome)), kind))
        await self._db.commit()

    async def records(self, model: str | None = None) -> list[dict[str, Any]]:
        assert self._db is not None
        where, args = ("WHERE model = ?", (model,)) if model else ("", ())
        cur = await self._db.execute(
            "SELECT ts, user_id, thread_id, model, host, role, confidence, outcome, kind "
            f"FROM calibration {where} ORDER BY id", args)
        names = ("ts", "user_id", "thread_id", "model", "host", "role", "confidence", "outcome", "kind")
        return [dict(zip(names, row)) | {"outcome": bool(row[7])} for row in await cur.fetchall()]

    async def summary(self) -> list[dict[str, Any]]:
        """Per model: how many records, the success rate, and whether confidence tracks outcomes."""
        by_model: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in await self.records():
            by_model.setdefault((row["model"], row["host"]), []).append(row)
        return [summarise(model, host, rows) for (model, host), rows in by_model.items()]


def summarise(model: str, host: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    good = [r["confidence"] for r in rows if r["outcome"]]
    bad = [r["confidence"] for r in rows if not r["outcome"]]
    mean = lambda values: round(sum(values) / len(values), 4) if values else None  # noqa: E731
    flagged = None
    if len(rows) >= MIN_RECORDS and good and bad:
        # Confidence that is no higher before a success than before a failure tells nothing.
        flagged = mean(good) <= mean(bad)
    return {
        "model": model, "host": host, "records": len(rows),
        "success_rate": round(len(good) / len(rows), 4) if rows else None,
        "mean_confidence_success": mean(good), "mean_confidence_failure": mean(bad),
        # None: too few records, or only one kind of outcome, to say.
        "flagged": flagged,
    }
