"""P11-D01: the Postgres backend (`DB_BACKEND=postgres`).

The earlier phases' tests are run as they are, with the environment pointing
at a fresh Postgres database. They build their own settings and memory
stores; those read `DB_BACKEND` and `POSTGRES_URI` from the environment.
"""

from __future__ import annotations

import sqlite3

import pytest

from app import pgstore
from app.config import ConfigError, load_database, load_settings
from app.memory import MEMORIES, MemoryStore
from tests.conftest import Script, approve_all, call, harness, make_settings, text
from tests.phase01 import test_approval as phase1_approval
from tests.phase01 import test_cli as phase1_cli
from tests.phase08 import test_memory_writing as phase8
from tests.phase08.support import FakeEmbedder
from tests.phase11.support import fresh_database, pg_count


@pytest.fixture
def postgres(monkeypatch):
    """This test's own database, set as the process's database."""
    with fresh_database() as uri:
        monkeypatch.setenv("DB_BACKEND", "postgres")
        monkeypatch.setenv("POSTGRES_URI", uri)
        yield uri


def sqlite_tables(path) -> set[str]:
    with sqlite3.connect(path) as raw:
        return {name for (name,) in raw.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


async def test_p11_d01_the_phase_1_resume_test_passes_unchanged_on_postgres(tmp_path, postgres):
    settings = make_settings(tmp_path)  # as the Phase 1 fixture builds it
    assert (settings.db_backend, settings.postgres_uri) == ("postgres", postgres)

    await phase1_approval.test_p01_d02_resume_after_kill_runs_the_stored_call_before_any_model_call(settings)

    # It ran on Postgres: the checkpoints are there, and were set up without any step of ours.
    assert pg_count(postgres, "checkpoints", "thread_id = %s", ("t1",)) > 0
    # Run data stays on disk under DATA_DIR; no checkpoint or memory table is in the SQLite file.
    tables = sqlite_tables(settings.data_dir / "agent.sqlite")
    assert "events" in tables and "threads" in tables
    assert "checkpoints" not in tables and "store" not in tables
    assert (settings.data_dir / "local" / "workspaces" / "t1" / "out" / "hello.txt").is_file()


async def test_p11_d01_the_phase_1_killed_process_resume_test_passes_unchanged_on_postgres(
        tmp_path, monkeypatch, fake_server, postgres):
    # A real process is killed at the pause; another one resumes from Postgres.
    await phase1_cli.test_p01_d02_killing_the_cli_process_at_the_pause_then_resume(tmp_path, monkeypatch, fake_server)
    assert pg_count(postgres, "checkpoints", "thread_id = %s", ("killed",)) > 0
    assert "checkpoints" not in sqlite_tables(tmp_path / "data" / "agent.sqlite")


async def test_p11_d01_the_phase_8_memory_tests_pass_unchanged_on_postgres(tmp_path, postgres):
    for name, test in (
        ("d04", phase8.test_p08_d04_save_memory_in_a_tainted_thread_is_gated_and_stored_as_tainted),
        ("d05", phase8.test_p08_d05_recalling_a_tainted_memory_in_a_clean_thread_taints_it),
        ("d06", phase8.test_p08_d06_memory_is_recalled_across_threads_for_the_same_user_only),
    ):
        with fresh_database() as uri:  # each test starts with an empty memory, as it does on SQLite
            with pytest.MonkeyPatch.context() as patch:
                patch.setenv("POSTGRES_URI", uri)
                directory = tmp_path / name
                directory.mkdir()
                await test(directory)
                assert pg_count(uri, "store") > 0, name  # the memories were in Postgres
                assert pg_count(uri, "checkpoints") > 0, name
            for db in directory.rglob("agent.sqlite"):
                assert "store" not in sqlite_tables(db), name


async def test_p11_d01_changing_the_embedding_model_re_embeds_memories_on_postgres(tmp_path, postgres):
    # Phase 8's D07 opens the SQLite file itself to look at the stored vectors,
    # so it cannot run as it is. This is the same check through the store.
    db = tmp_path / "agent.sqlite"
    async with MemoryStore(db, FakeEmbedder("embed-a", 48)) as store:
        tides = await store.save_memory("local", "Spring tides are the highest tides of the month.", tainted=False)
        await store.save_memory("local", "The bakery opens at seven.", tainted=False)
        found = await store.recall("local", "when are the tides highest")
        assert found["method"] == "semantic" and found["reembedded"] == 2
        assert found["items"][0]["id"] == tides["id"]
        assert await store.embeddings("local") == [("embed-a", 48), ("embed-a", 48)]

    second = FakeEmbedder("embed-b", 96)
    async with MemoryStore(db, second) as store:  # another process, another embedding model
        assert await store.stale("local") == 2
        found = await store.recall("local", "when are the tides highest")
        assert found["reembedded"] == 2 and found["method"] == "semantic"
        assert found["items"][0]["id"] == tides["id"]
        assert await store.stale("local") == 0
        assert await store.embeddings("local") == [("embed-b", 96), ("embed-b", 96)]
    assert not db.exists()  # nothing of the memory store went to the SQLite file
    assert pg_count(postgres, "store") == 2


async def test_p11_d01_checkpoints_and_memory_survive_a_new_runtime_and_stay_per_user(tmp_path, postgres):
    settings = make_settings(tmp_path, safety="sandboxed")
    first = Script(call("save_memory", text="The user prefers metric units."), call("write_file", path="a.txt", content="a\n"),
                   text("done"))
    async with harness(settings, first) as h:
        values = await h.run(approver=approve_all([]))
        assert values["status"] == "done"
        history = [s async for s in h.graph.aget_state_history({"configurable": {"thread_id": "t1"}})]
        assert len(history) > 3  # every step's checkpoint is listed from Postgres
    async with harness(settings, Script()) as h:  # a later process
        assert (await h.state()).values["status"] == "done"
        assert [m["text"] for m in await h.runtime.memory.items("local", MEMORIES)] == ["The user prefers metric units."]
        assert await h.runtime.memory.items("someone-else", MEMORIES) == []


def test_p11_d01_the_database_settings_are_checked_and_the_password_is_never_shown(tmp_path):
    base = {"BASE_URL": "http://localhost:1/v1", "MODEL": "m", "CONTEXT_WINDOW": "1000", "DATA_DIR": str(tmp_path)}
    assert load_settings(base).db_backend == "sqlite"
    uri = "postgresql://agent:s3cret-pw@db.internal:5544/agentdb"
    settings = load_settings({**base, "DB_BACKEND": "postgres", "POSTGRES_URI": uri})
    assert (settings.db_backend, settings.postgres_uri) == ("postgres", uri)
    assert "s3cret-pw" not in repr(settings)
    assert pgstore.describe(uri) == {"host": "db.internal", "port": 5544, "database": "agentdb", "user": "agent"}
    assert pgstore.where(uri) == "db.internal:5544/agentdb"

    with pytest.raises(ConfigError, match="POSTGRES_URI"):
        load_database({"DB_BACKEND": "postgres"})
    with pytest.raises(ConfigError, match="DB_BACKEND"):
        load_database({"DB_BACKEND": "mysql"})
    with pytest.raises(ConfigError, match="postgresql://"):
        load_database({"DB_BACKEND": "postgres", "POSTGRES_URI": "mysql://x"})
    with pytest.raises(ConfigError, match="DB_BACKEND"):
        load_database({"POSTGRES_URI": uri})  # a URI that would be silently ignored

    # A database that is not there is reported plainly, without the password.
    gone = "postgresql://agent:s3cret-pw@127.0.0.1:1/agent"
    with pytest.raises(ConfigError) as caught:
        pgstore.connect(gone)
    message = str(caught.value)
    assert "127.0.0.1:1/agent" in message and "docker compose up -d postgres" in message
    assert "s3cret-pw" not in message
