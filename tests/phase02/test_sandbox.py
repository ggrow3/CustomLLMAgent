"""Shell in the container, safety tiers, the taint gate, TestAndVerify.

These tests run real containers. Without Docker they fail; none is skipped.
"""

from __future__ import annotations

import asyncio

from app.main import run_cli
from app.sandbox import Sandbox, docker_args, mount_source
from tests.conftest import (
    Script, approve_all, call, harness, make_settings, text, tool_returns, untrusted_extras,
)

PROBE = "uname -s; test -f /.dockerenv && echo in-container; hostname"


async def test_p02_d01_every_shell_command_runs_in_the_container_in_every_tier(tmp_path, docker, monkeypatch):
    spawned: list[str] = []
    real = asyncio.create_subprocess_exec

    async def spy(program, *args, **kwargs):
        spawned.append(str(program))
        return await real(program, *args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy)

    for tier in ("safe", "sandboxed", "autonomous"):
        script = Script(call("run_shell", command=PROBE), text("done"))
        async with harness(make_settings(tmp_path / tier, safety=tier), script) as h:
            values = await h.run(approver=approve_all([]))
            assert values["status"] == "done", tier
            output = tool_returns(script.requests[-1][1], "run_shell")[0]
            # The host is Windows; the command saw Linux, inside a container.
            assert "exit code: 0" in output and "Linux" in output and "in-container" in output, (tier, output)
            ran = [e.data for e in await h.events() if e.type == "tool_call"]
            assert ran == [{"tool": "run_shell", "args": {"command": PROBE, "network": False}}]

    # The only program the app started on the host was docker itself.
    assert spawned and set(spawned) == {"docker"}

    # And the command line always puts the command inside `docker run`.
    args = docker_args("img", tmp_path, "rm -rf /", network=False, name="n")
    assert args[:2] == ["docker", "run"] and args[-3:] == ["bash", "-c", "rm -rf /"]
    assert args[args.index("--network") + 1] == "none" and "--read-only" in args


async def test_p02_d02_container_has_no_network_and_cannot_write_outside_the_workspace(tmp_path, docker):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "seen.txt").write_text("from host", encoding="utf-8")
    sandbox = Sandbox()
    command = (
        "cat seen.txt; echo; "
        "echo inside > made.txt; "
        "(echo x > /outside.txt) 2>&1; (echo x > /etc/new.conf) 2>&1; (echo x > /usr/bin/tool) 2>&1; "
        "echo tmp > /tmp/scratch.txt && echo tmp-ok; "
        "ls /sys/class/net; "
        "python -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\" 2>&1 | tail -1; "
        "python -c \"import socket; socket.gethostbyname('example.com')\" 2>&1 | tail -1"
    )
    result = await sandbox.run(command, ws)
    out = result.output
    assert "from host" in out and "tmp-ok" in out
    assert (ws / "made.txt").read_text(encoding="utf-8").strip() == "inside"
    assert out.count("Read-only file system") == 3
    assert [p.name for p in tmp_path.iterdir()] == ["ws"]  # nothing appeared beside the workspace
    assert sorted(p.name for p in ws.iterdir()) == ["made.txt", "seen.txt"]
    # No network: only loopback exists, connecting and resolving both fail.
    assert out.split("tmp-ok\n")[1].splitlines()[0].split() == ["lo"]
    assert "Network is unreachable" in out
    assert "gaierror" in out or "Temporary failure in name resolution" in out

    # A command that runs too long is stopped.
    slow = await Sandbox(timeout=3).run("sleep 60", ws)
    assert slow.timed_out and not slow.ok and "stopped after 3 seconds" in slow.output


async def test_p02_d03_safe_gates_every_shell_command_and_sandboxed_runs_untainted_without_approval(
    tmp_path, docker
):
    # safe: the model's shell command and the test run are both gated.
    script = Script(call("run_shell", command="echo hi"), text("done"))
    async with harness(make_settings(tmp_path / "safe"), script) as h:
        h.workspace().joinpath("test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
        paused = await h.run()
        assert paused["status"] == "awaiting_approval"
        assert not any(e.type == "tool_call" for e in await h.events())
        seen: list = []
        values = await h.resume(approver=approve_all(seen))
        assert values["status"] == "done"
        assert [(c["tool"], c["reasons"]) for c in seen] == [("run_shell", ["tier"]), ("run_tests", ["tier"])]
        ran = [e.data["tool"] for e in await h.events() if e.type == "tool_call"]
        assert ran == ["run_shell", "run_tests"]

    # sandboxed, untainted: writes, shell and the test run need nobody.
    script = Script(
        call("write_file", path="test_ok.py", content="def test_ok():\n    assert True\n"),
        call("run_shell", command="cat test_ok.py | wc -l"),
        text("done"),
    )
    async with harness(make_settings(tmp_path / "sandboxed", safety="sandboxed"), script) as h:
        values = await h.run()  # no approver at all
        assert values["status"] == "done"
        events = await h.events()
        assert not any(e.type in ("approval_request", "approval_decision") for e in events)
        assert [e.data["tool"] for e in events if e.type == "tool_call"] == ["write_file", "run_shell", "run_tests"]
        assert [e.data["exit_code"] for e in events if e.type == "tool_result" and "exit_code" in e.data] == [0, 0]
        assert (h.workspace() / "test_ok.py").is_file()


async def test_p02_d04_sandboxed_gates_every_write_and_shell_call_once_tainted(tmp_path, docker):
    script = Script(
        call("write_file", path="before.txt", content="clean"),
        call("fetch_untrusted", url="https://example.test/page"),
        call("write_file", path="after.txt", content="x"),
        call("run_shell", command="echo hi"),
        call("apply_patch", path="after.txt", diff="@@ -1 +1 @@\n-x\n+y\n"),
        text("done"),
    )
    settings = make_settings(tmp_path, safety="sandboxed")
    async with harness(settings, script, **untrusted_extras()) as h:
        seen: list = []
        values = await h.run(approver=approve_all(seen))
        assert values["status"] == "done" and values["tainted_by_untrusted"] is True
        # The write before the untrusted content ran freely; everything after was gated.
        assert [(c["tool"], c["reasons"]) for c in seen] == [
            ("write_file", ["taint"]), ("run_shell", ["taint"]), ("apply_patch", ["taint"])]
        assert seen[0]["args"]["path"] == "after.txt"
        assert (h.workspace() / "after.txt").read_text(encoding="utf-8") == "y"

    # Without a human, the tainted thread stops at the first gated call.
    script = Script(call("fetch_untrusted", url="u"), call("run_shell", command="echo hi"))
    async with harness(make_settings(tmp_path / "b", safety="sandboxed"), script, **untrusted_extras()) as h:
        values = await h.run()
        assert values["status"] == "awaiting_approval"
        assert not any(e.type == "tool_call" and e.data["tool"] == "run_shell" for e in await h.events())


async def test_p02_d05_network_enabled_command_is_gated_in_safe_and_sandboxed_and_taints(tmp_path, docker):
    expected = {"safe": ["tier", "network"], "sandboxed": ["network"]}
    for tier, reasons in expected.items():
        script = Script(
            call("run_shell", command="ls /sys/class/net", network=True),
            call("write_file", path="later.txt", content="x"),
            text("done"),
        )
        async with harness(make_settings(tmp_path / tier, safety=tier), script) as h:
            paused = await h.run()
            assert paused["status"] == "awaiting_approval", tier
            assert paused["pending_call"]["calls"][0]["reasons"] == reasons
            assert paused["tainted_by_untrusted"] is False

            seen: list = []
            values = await h.resume(approver=approve_all(seen))
            assert values["status"] == "done"
            # It ran with a network interface, and what it printed is untrusted.
            output = tool_returns(script.requests[-1][1], "run_shell")[0]
            assert "eth0" in output and "<untrusted_source" in output
            assert values["tainted_by_untrusted"] is True
            assert [(s["kind"], s["ref"]) for s in values["taint_sources"]] == [("shell_network", "ls /sys/class/net")]
            # So the write that followed was gated because of the taint.
            assert seen[1]["tool"] == "write_file" and "taint" in seen[1]["reasons"]
            assert any("(network)" in line for line in h.lines)


async def test_p02_d06_autonomous_without_confirm_exits_non_zero(tmp_path, monkeypatch, docker):
    monkeypatch.chdir(tmp_path)
    for name in ("BASE_URL", "MODEL", "CONTEXT_WINDOW", "DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    out: list[str] = []
    assert await run_cli(["--safety", "autonomous", "do it"], write=out.append) != 0
    assert "--confirm-autonomous" in out[0] and not (tmp_path / "data").exists()

    out = []
    assert await run_cli(["--safety", "safe", "--confirm-autonomous", "do it"], write=out.append) != 0
    assert "only applies" in out[0]

    # With the confirmation the flag check passes (it then stops on the missing endpoint).
    out = []
    assert await run_cli(["--safety", "autonomous", "--confirm-autonomous", "do it"], write=out.append) == 2
    assert out == ["error: BASE_URL is required"]

    # And the tier does what it says: nothing is gated, even once tainted.
    script = Script(
        call("fetch_untrusted", url="u"),
        call("write_file", path="a.txt", content="x"),
        call("run_shell", command="cat a.txt"),
        text("done"),
    )
    async with harness(make_settings(tmp_path, safety="autonomous"), script, **untrusted_extras()) as h:
        values = await h.run()
        assert values["status"] == "done" and values["tainted_by_untrusted"] is True
        assert not any(e.type == "approval_request" for e in await h.events())


CALC_TEST = "from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"


async def test_p02_d07_test_and_verify_feeds_failures_back_and_stops_at_the_retry_limit(tmp_path, docker):
    feedback: list[str] = []

    def fix(messages):
        feedback.append(str(messages[-1].parts[-1].content))
        return call("write_file", path="calc.py", content="def add(a, b):\n    return a + b\n")

    script = Script(text("finished"), fix, text("fixed it"))
    async with harness(make_settings(tmp_path / "fixed", safety="sandboxed"), script) as h:
        ws = h.workspace()
        ws.joinpath("calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        ws.joinpath("test_calc.py").write_text(CALC_TEST, encoding="utf-8")
        values = await h.run()
        assert values["status"] == "done" and values["verify_failures"] == 1
        events = await h.events()
        runs = [e.data for e in events if e.type == "tool_call" and e.data["tool"] == "run_tests"]
        assert runs == [{"tool": "run_tests", "args": {"command": "python -m pytest -q -p no:cacheprovider"}}] * 2
        assert [e.data["exit_code"] for e in events if e.type == "tool_result" and e.data["tool"] == "run_tests"] == [1, 0]
        nodes = [e.data["name"] for e in events if e.type == "node"]
        assert nodes == ["RecallMemory", "Plan", "Execute", "Monitor", "TestAndVerify",
                         "Execute", "Monitor", "TestAndVerify", "Reflect"]
    # Execute was given the real failure from the container.
    assert len(feedback) == 1
    assert "python -m pytest -q -p no:cacheprovider` failed" in feedback[0] and "exit code: 1" in feedback[0]
    assert "assert add(1, 2) == 3" in feedback[0] or "assert -1 == 3" in feedback[0]

    # A model that never fixes it: the loop ends at the retry limit.
    script = Script(text("nothing to change"), repeat_last=True)
    async with harness(make_settings(tmp_path / "stuck", safety="sandboxed", max_tool_retries=2), script) as h:
        ws = h.workspace()
        ws.joinpath("calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        ws.joinpath("test_calc.py").write_text(CALC_TEST, encoding="utf-8")
        values = await h.run()
        assert values["status"] == "tests_failed" and values["verify_failures"] == 3
        events = await h.events()
        assert sum(e.type == "tool_call" and e.data["tool"] == "run_tests" for e in events) == 3
        assert "still fails after 2 fix attempt(s)" in values["result"]
        # Planner, first try, two fix attempts; and, since Phase 5, the Monitor's
        # replan after two identical failures: the planner again and one more try.
        # Since Phase 8 a failed run is reflected on: one more call, for the lesson.
        assert script.calls == 1 + 3 + 2 + 1
        assert script.requests[-1][0] == "reflector"
        assert [e.data["decision"] for e in events if e.type == "monitor"].count("replan") == 1


async def test_p02_d16_workspace_path_with_spaces_mounts_correctly(tmp_path, docker):
    assert mount_source("C:\\Users\\me\\my work space") == "C:/Users/me/my work space"

    ws = tmp_path / "my work space" / "project one"
    ws.mkdir(parents=True)
    (ws / "host file.txt").write_text("hello from host", encoding="utf-8")
    assert " " in mount_source(ws) and "\\" not in mount_source(ws)

    script = Script(
        call("run_shell", command='cat "host file.txt" && echo made > "from container.txt" && pwd'),
        text("done"),
    )
    async with harness(make_settings(tmp_path, safety="sandboxed"), script) as h:
        values = await h.run(workspace=ws)
        assert values["status"] == "done"
        output = tool_returns(script.requests[-1][1], "run_shell")[0]
        assert "exit code: 0" in output and "hello from host" in output and "/workspace" in output
    assert (ws / "from container.txt").read_text(encoding="utf-8").strip() == "made"
