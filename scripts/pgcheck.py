"""Exit 0 when the Postgres the tests use is reachable (scripts/check.ps1, Phase 11 on)."""

from __future__ import annotations

import os
import sys

import psycopg

URI = os.environ.get("TEST_POSTGRES_URI") or "postgresql://agent:agent@127.0.0.1:5433/agent"

try:
    with psycopg.connect(URI, connect_timeout=5) as conn:
        version = conn.execute("SHOW server_version").fetchone()[0]
except Exception as exc:  # noqa: BLE001 - any failure means "not reachable"
    print(f"cannot connect: {type(exc).__name__}")
    sys.exit(1)
print(f"Postgres {version}")
