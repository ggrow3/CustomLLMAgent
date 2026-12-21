"""Snapshots, rewind, fork, workspace binding, spend. No container needed."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from app.config import Endpoint
from app.main import print_threads, run_cli
from app.snapshots import current, restore, shadow_repo, snapshot
from app.threads import WorkspaceLocked
from app.timetravel import TimeTravelError, fork, list_checkpoints, rewind
from tests.conftest import Script, approve_all, call, harness, make_settings, text

V1 = dict(path="a.txt", content="version one\n")
V2 = dict(path="a.txt", content="version two\n")
NEW = dict(path="sub/new.txt", content="new\n")


def two_writes() -> Script:
    return Script(call("write_file", **V1), call("write_file", **V2), call("write_file", **NEW), text("done"))


async def gate_checkpoints(h, thread_id="t1"):
    """Checkpoint IDs of the pauses at the approval gate, oldest first."""
    rows = await list_checkpoints(h.graph, thread_id)
    return [r["checkpoint_id"] for r in reversed(rows) if r["next"] == ["ApprovalGate"]]


def tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


async def test_p02_d08_snapshot_only_after_a_node_that_changed_the_workspace(settings):
    script = Script(call("list_files", path="."), call("write_file", **V1), text("done"))
    async with harness(settings, script) as h:
        paused = await h.run()
        baseline = paused["snapshot_sha"]
        # Execute ran (it listed files and proposed a write) but changed nothing.
        assert baseline and not any(e.type == "snapshot" for e in await h.events())
        assert current(settings.data_dir, "t1") == baseline

        values = await h.resume(approver=approve_all([]))
        snaps = [e.data for e in await h.events() if e.type == "snapshot"]
        assert len(snaps) == 1 and snaps[0]["node"] == "Execute"
        assert values["snapshot_sha"] == snaps[0]["sha"] == current(settings.data_dir, "t1") != baseline

        # Per checkpoint: the SHA changes exactly where the write happened.
        rows = list(reversed(await list_checkpoints(h.graph, "t1")))
        shas = [r["snapshot_sha"] for r in rows if r["snapshot_sha"]]
        assert shas.count(baseline) >= 3 and set(shas) == {baseline, values["snapshot_sha"]}
        assert shas == sorted(shas, key=lambda s: s != baseline)  # baseline first, then the new one

    # A run that only reads takes no snapshot at all.
    script = Script(call("list_files", path="."), text("nothing to do"))
    async with harness(settings, script) as h:
        values = await h.run("readonly")
        assert values["status"] == "done"
        assert not any(e.type == "snapshot" for e in await h.events("readonly"))
        assert values["snapshot_sha"] == current(settings.data_dir, "readonly")


async def test_p02_d09_rewind_restores_state_and_files_and_leaves_ignored_dirs_and_git_alone(settings):
    async with harness(settings, two_writes()) as h:
        ws = h.workspace()
        (ws / "node_modules").mkdir()
        (ws / "node_modules" / "dep.js").write_text("installed", encoding="utf-8")
        (ws / ".git").mkdir()
        (ws / ".git" / "HEAD").write_bytes(b"ref: refs/heads/mine\n")
        values = await h.run(approver=approve_all([]))
        assert values["status"] == "done"
        (ws / "node_modules" / "later.js").write_text("installed later", encoding="utf-8")
        assert tree(ws)["a.txt"] == b"version two\n" and "sub/new.txt" in tree(ws)
        git_before = tree(ws / ".git")

        target = (await gate_checkpoints(h))[1]  # paused on the second write; a.txt is version one
        requests_before = sum(e.type == "approval_request" for e in await h.events())
        await rewind(h.runtime, h.graph, "t1", target)

        files = tree(ws)
        assert files["a.txt"] == b"version one\n"
        assert "sub/new.txt" not in files and not (ws / "sub").exists()  # created later: deleted
        assert files["node_modules/dep.js"] == b"installed"
        assert files["node_modules/later.js"] == b"installed later"  # ignored: untouched
        assert tree(ws / ".git") == git_before == {"HEAD": b"ref: refs/heads/mine\n"}

        state = await h.state()
        assert state.next == ("ApprovalGate",)
        assert state.values["status"] == "awaiting_approval"
        assert state.values["pending_call"]["calls"][0]["args"] == V2
        assert state.values["step_count"] == 3 < values["step_count"]

        # The run carries on from there, asking again for the same call.
        seen: list = []
        script = Script(call("write_file", path="other.txt", content="different path\n"), text("done"))
        h.runtime.model = script.model
        values = await h.resume(approver=approve_all(seen))
        assert values["status"] == "done" and seen[0]["args"] == V2
        assert sum(e.type == "approval_request" for e in await h.events()) == requests_before + 2
        assert set(tree(ws)) == {".git/HEAD", "a.txt", "node_modules/dep.js", "node_modules/later.js", "other.txt"}

    # A workspace without a .git does not get one.
    async with harness(settings, two_writes()) as h:
        await h.run("plain", approver=approve_all([]))
        await rewind(h.runtime, h.graph, "plain", (await gate_checkpoints(h, "plain"))[0])
        assert list(h.workspace("plain").iterdir()) == []
        assert shadow_repo(settings.data_dir).is_dir()
        with pytest.raises(TimeTravelError):
            await rewind(h.runtime, h.graph, "plain", "no-such-checkpoint")


async def test_p02_d10_fork_makes_a_new_thread_with_its_own_workspace_from_the_snapshot(settings):
    async with harness(settings, two_writes()) as h:
        await h.run(approver=approve_all([]))
        parent_ws = h.workspace()
        parent_files = tree(parent_ws)
        parent_state = await h.state()
        gates = await gate_checkpoints(h)

        made = await fork(h.runtime, h.graph, "t1", gates[1], new_id="f1")
        fork_ws = h.workspace("f1")
        assert made["thread_id"] == "f1" and Path(made["workspace"]) == fork_ws != parent_ws
        assert fork_ws.parent == parent_ws.parent  # under DATA_DIR/<user>/workspaces
        assert tree(fork_ws) == {"a.txt": b"version one\n"}

        # The original thread and its files are unchanged.
        assert tree(parent_ws) == parent_files
        after = await h.state()
        assert after.config == parent_state.config and after.values == parent_state.values

        # The fork continues on its own.
        fork_state = await h.state("f1")
        assert fork_state.next == ("ApprovalGate",) and fork_state.values["pending_call"]["calls"][0]["args"] == V2
        script = Script(text("fork done"))
        h.runtime.model = script.model
        values = await h.resume("f1", approver=approve_all([]))
        assert values["status"] == "done" and values["result"] == "fork done"
        assert tree(fork_ws) == {"a.txt": b"version two\n"}
        assert tree(parent_ws) == parent_files

        # It can rewind to one of its parent's earlier checkpoints...
        await rewind(h.runtime, h.graph, "f1", gates[0])
        assert tree(fork_ws) == {}
        assert (await h.state("f1")).values["pending_call"]["calls"][0]["args"] == V1
        assert tree(parent_ws) == parent_files
        # ...but not to something the parent did after the fork point.
        with pytest.raises(TimeTravelError, match="later than the fork point"):
            await rewind(h.runtime, h.graph, "f1", gates[2])
        with pytest.raises(TimeTravelError, match="already exists"):
            await fork(h.runtime, h.graph, "t1", gates[1], new_id="f1")
        info = await h.runtime.threads.get("f1")
        assert (info.parent, info.parent_checkpoint) == ("t1", gates[1])


async def test_p02_d11_two_threads_have_independent_workspaces(settings):
    async with harness(settings, two_writes()) as h:
        await h.run("one", approver=approve_all([]))
        h.runtime.model = two_writes().model
        await h.run("two", approver=approve_all([]))
        one, two = h.workspace("one"), h.workspace("two")
        assert one != two and tree(one) == tree(two)
        (two / "only-in-two.txt").write_text("mine", encoding="utf-8")
        two_files, two_state = tree(two), await h.state("two")

        await rewind(h.runtime, h.graph, "one", (await gate_checkpoints(h, "one"))[0])

        assert tree(one) == {}
        assert tree(two) == two_files
        after = await h.state("two")
        assert after.config == two_state.config and after.values == two_state.values
        assert current(settings.data_dir, "one") != current(settings.data_dir, "two")


async def test_p02_d12_second_thread_on_the_same_workspace_path_is_refused(settings, tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "existing.txt").write_text("already here", encoding="utf-8")

    async with harness(settings, two_writes()) as h:
        await h.run("first", approver=approve_all([]), workspace=project)
        # The thread worked in the bound directory, not under DATA_DIR.
        assert tree(project) == {"existing.txt": b"already here", "a.txt": b"version two\n", "sub/new.txt": b"new\n"}
        assert not (settings.data_dir / "local" / "workspaces" / "first").exists()

        for same in (project, Path(str(project) + os.sep), Path(str(project).upper()), project / "sub" / ".."):
            h.runtime.model = two_writes().model
            with pytest.raises(WorkspaceLocked, match="already in use by thread 'first'"):
                await h.run("second", workspace=same)
        assert not (await h.state("second")).values

        # Rewind works on the bound directory, and a fork gets its own.
        gates = await gate_checkpoints(h, "first")
        made = await fork(h.runtime, h.graph, "first", gates[1], new_id="forked")
        assert Path(made["workspace"]) == settings.data_dir / "local" / "workspaces" / "forked"
        assert tree(Path(made["workspace"])) == {"existing.txt": b"already here", "a.txt": b"version one\n"}
        await rewind(h.runtime, h.graph, "first", gates[0])
        assert tree(project) == {"existing.txt": b"already here"}

    # The same refusal from the command line.
    for name in ("BASE_URL", "MODEL", "CONTEXT_WINDOW", "DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"BASE_URL=http://127.0.0.1:9/v1\nMODEL=m\nCONTEXT_WINDOW=8192\nDATA_DIR={settings.data_dir.as_posix()}\n",
        encoding="utf-8")
    out: list[str] = []
    code = await run_cli(["--thread-id", "third", "--workspace", str(project), "--env-file", str(env_file), "x"],
                         write=out.append)
    assert code == 2 and "already in use by thread 'first'" in out[-1]


async def test_p02_d13_crlf_file_is_byte_identical_after_snapshot_and_restore(settings, tmp_path):
    crlf = b"line one\r\nline two\r\n\r\nmixed\nlast without newline"
    binary = bytes(range(256)) * 4

    # Directly, with attributes in the workspace that ask git to convert.
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "win.txt").write_bytes(crlf)
    (ws / "data.bin").write_bytes(binary)
    (ws / ".gitattributes").write_bytes(b"* text=auto eol=lf\n")
    sha = snapshot(tmp_path / "d", "t", ws)
    (ws / "win.txt").write_bytes(crlf.replace(b"\r\n", b"\n"))
    (ws / "data.bin").unlink()
    restore(tmp_path / "d", sha, ws)
    assert (ws / "win.txt").read_bytes() == crlf and (ws / "data.bin").read_bytes() == binary
    for key, value in (("core.autocrlf", "false"), ("core.longpaths", "true")):
        got = subprocess.run(["git", "--git-dir", str(shadow_repo(tmp_path / "d")), "config", key],
                             capture_output=True, text=True).stdout.strip()
        assert got == value

    # And through a run: written by the tool, changed, then rewound.
    script = Script(
        call("write_file", path="win.txt", content=crlf.decode()),
        call("write_file", path="win.txt", content="replaced\n"),
        text("done"),
    )
    async with harness(settings, script) as h:
        await h.run(approver=approve_all([]))
        target = h.workspace() / "win.txt"
        assert target.read_bytes() == b"replaced\n"
        await rewind(h.runtime, h.graph, "t1", (await gate_checkpoints(h))[1])
        assert target.read_bytes() == crlf


PRICED = Endpoint(base_url="https://models.example.test/v1", model="m", api_key="k",
                  context_window=100_000, price_in=1000.0, price_out=1000.0)


async def test_p02_d14_fork_cost_counts_from_the_fork_and_list_threads_shows_real_spend(tmp_path):
    settings = make_settings(tmp_path, PRICED)

    def spend(events) -> float:
        return sum(e.data["cost_usd"] for e in events if e.type == "model_call")

    async with harness(settings, two_writes()) as h:
        done = await h.run(approver=approve_all([]))
        gates = await gate_checkpoints(h)
        first_pass = spend(await h.events())
        assert done["cost"]["usd"] == pytest.approx(first_pass) and done["cost"]["priced_calls"] == 5

        # Rewind and run the tail again: state goes back, the money does not.
        await rewind(h.runtime, h.graph, "t1", gates[1])
        rewound = (await h.state()).values["cost"]
        assert rewound["priced_calls"] == 3 and rewound["usd"] < first_pass
        h.runtime.model = Script(text("done again")).model
        again = await h.resume(approver=approve_all([]))
        total = spend(await h.events())
        assert again["cost"]["priced_calls"] == 4  # what this line of history used
        actual = await h.runtime.threads.spent("t1")
        assert actual["priced_calls"] == 6 and actual["usd"] == pytest.approx(total) and total > first_pass
        # The run's total line reports the real figure.
        assert f"cost=${total:.4f}" in [line for line in h.lines if line.startswith("[total]")][-1]

        # A fork starts at zero and is charged only for its own calls.
        await fork(h.runtime, h.graph, "t1", gates[1], new_id="f1")
        assert (await h.state("f1")).values["cost"]["usd"] == 0
        assert (await h.runtime.threads.spent("f1"))["priced_calls"] == 0
        h.runtime.model = Script(text("fork done")).model
        forked = await h.resume("f1", approver=approve_all([]))
        fork_spend = spend(await h.events("f1"))
        assert forked["cost"]["priced_calls"] == 1 and forked["cost"]["usd"] == pytest.approx(fork_spend)
        assert 0 < fork_spend < total
        assert (await h.runtime.threads.spent("t1"))["usd"] == pytest.approx(total)  # parent unaffected

        out: list[str] = []
        await print_threads(h.runtime, h.graph, out.append, "t1")
        t1_line = next(line for line in out if line.startswith("t1 "))
        f1_line = next(line for line in out if line.startswith("f1 "))
        assert f"spent=${total:.4f}" in t1_line and "status=done" in t1_line
        assert f"spent=${fork_spend:.4f}" in f1_line and "forked-from=t1" in f1_line
        assert sum(line.startswith("  ") for line in out) == len(await list_checkpoints(h.graph, "t1"))
        assert any(gates[1] in line for line in out)

    # The cap counts real spend too: after a rewind there is no fresh budget.
    capped = make_settings(tmp_path / "cap", PRICED, max_cost_usd=3.0, max_output_tokens=100)
    async with harness(capped, two_writes()) as h:
        await h.run(approver=approve_all([]))
        spent_before = (await h.runtime.threads.spent("t1"))["usd"]
        await rewind(h.runtime, h.graph, "t1", (await gate_checkpoints(h))[0])
        h.runtime.model = Script(lambda messages: call("list_files", path=f"dir{len(messages)}"),
                                 repeat_last=True).model
        values = await h.resume(approver=approve_all([]))
        assert values["status"] == "cost_cap"
        assert spent_before < (await h.runtime.threads.spent("t1"))["usd"] <= 3.0


def test_p02_d15_check_fails_clearly_when_docker_is_not_running_and_no_docker_test_is_skipped(tmp_path):
    root = Path(__file__).resolve().parents[2]

    # A `docker` that cannot reach an engine, first on PATH.
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "docker.cmd").write_text("@echo failed to connect to the docker API 1>&2\r\n@exit /b 1\r\n",
                                     encoding="ascii")
    env = {**os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-File", str(root / "scripts" / "check.ps1"), "-Phase", "2"],
        capture_output=True, text=True, env=env, cwd=root, timeout=300,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, out
    assert "Docker is not running. Start Docker Desktop" in out
    assert "CHECK FAILED at: docker is running" in out
    assert "== pytest" not in out and "CHECK PASSED" not in out  # it stopped before the tests

    # No Docker test can be skipped: the fixture fails, and nothing skips.
    for path in (root / "tests" / "phase02").glob("test_*.py"):
        source = path.read_text(encoding="utf-8")
        for word in ("pytest." + "skip", "mark." + "skip", "import" + "orskip", "xfail"[:1] + "fail("):
            assert word not in source, (path, word)
    conftest = (root / "tests" / "conftest.py").read_text(encoding="utf-8")
    fixture = conftest[conftest.index("def docker():"):]
    assert "pytest.fail(" in fixture and "skip" not in fixture.replace("never skipped", "")


async def test_tool_calls_written_as_text_are_not_accepted_as_a_result(tmp_path):
    typed = text('Here is the call:\n{"name": "write_file", "parameters": {"path": "a.txt", "content": "x"}}')

    # The model is told, and can then make the call properly.
    script = Script(typed, call("write_file", path="a.txt", content="x"), text("wrote a.txt"))
    async with harness(make_settings(tmp_path / "a"), script) as h:
        values = await h.run(approver=approve_all([]))
        assert values["status"] == "done" and values["result"] == "wrote a.txt"
        assert (h.workspace() / "a.txt").is_file()
        assert "wrote tool calls as text" in str(script.requests[2][1][-1].parts)

    # A model that keeps doing it does not end the run as "done".
    script = Script(typed, repeat_last=True)
    async with harness(make_settings(tmp_path / "b", max_tool_retries=2), script) as h:
        values = await h.run(approver=approve_all([]))
        assert values["status"] == "max_tool_retries"
        assert list(h.workspace().iterdir()) == []

    # Ordinary prose that mentions a tool is still a normal answer.
    script = Script(text("I used write_file to create a.txt."))
    async with harness(make_settings(tmp_path / "c"), script) as h:
        assert (await h.run())["status"] == "done"
