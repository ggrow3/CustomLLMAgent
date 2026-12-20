"""The CLI: a real HTTP endpoint from `.env`, the event stream, flags, trace."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from app.main import run_cli
from tests.conftest import Script, approve_all, call, harness, text

ENV_NAMES = ("BASE_URL", "API_KEY", "MODEL", "CONTEXT_WINDOW", "PRICE_IN", "PRICE_OUT",
             "MAX_STEPS", "MAX_TOOL_RETRIES", "MAX_COST_USD", "DATA_DIR")


class FakeOpenAI(BaseHTTPRequestHandler):
    """A minimal OpenAI-compatible chat-completions server."""

    requests: list[dict] = []

    def log_message(self, *args):  # keep test output quiet
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        tools = [t["function"]["name"] for t in body.get("tools", [])]
        has_result = any(m["role"] == "tool" for m in body["messages"])
        if "write_file" not in tools:  # the planner answers in plain text
            message = {"role": "assistant", "content": "1. write the greeting"}
        elif not has_result:
            message = _tool_call("write_file", {"path": "greeting.txt", "content": "hi from http\n"})
        else:
            message = {"role": "assistant", "content": "wrote greeting.txt"}
        payload = {
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if "tool_calls" in message else "stop"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50},
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _tool_call(name: str, args: dict) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


@pytest.fixture
def fake_server():
    FakeOpenAI.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


async def test_p01_d10_env_file_pointing_at_an_openai_compatible_endpoint_runs_the_graph(
    tmp_path, monkeypatch, fake_server
):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    data = tmp_path / "data"
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"BASE_URL={fake_server}\nAPI_KEY=test-key\nMODEL=some-local-model\n"
        f"CONTEXT_WINDOW=8192\nDATA_DIR={data.as_posix()}\n",
        encoding="utf-8",
    )
    out: list[str] = []
    argv = ["--mode", "coding", "--safety", "safe", "--content-policy", "open", "--user-id", "local",
            "--thread-id", "http1", "--env-file", str(env_file), "write a greeting"]

    code = await run_cli(argv, read=lambda _: "a", write=out.append)

    assert code == 0, out
    written = data / "local" / "workspaces" / "http1" / "greeting.txt"
    assert written.read_text(encoding="utf-8") == "hi from http\n"
    assert (data / "agent.sqlite").is_file()
    requests = FakeOpenAI.requests
    assert [r["path"] for r in requests] == ["/v1/chat/completions"] * 3
    assert all(r["auth"] == "Bearer test-key" for r in requests)
    assert all(r["body"]["model"] == "some-local-model" for r in requests)
    # The request is the plain role prompt, then the conversation.
    assert requests[1]["body"]["messages"][0]["role"] == "system"
    assert out[-1] == "wrote greeting.txt"
    assert sum(line.startswith("[model]") and "in=40 out=10 cost=local, no charge" in line for line in out) == 3
    assert any(line.startswith("[total]") and "in=120 out=30 cost=local, no charge" in line for line in out)


async def test_p01_d11_cli_prints_every_transition_tool_call_approval_and_cost(settings):
    script = Script(call("list_files", path="."), call("write_file", path="a.txt", content="x"), text("done"))
    async with harness(settings, script) as h:
        await h.run(approver=approve_all([]))
        events = await h.events()
        lines = list(h.lines)

    def label(event):
        if event.type == "node":
            return "node:" + event.data["name"]
        if event.type in ("tool_call", "tool_result", "approval_request"):
            return f"{event.type}:{event.data['tool']}"
        if event.type == "approval_decision":
            return "approval_decision:" + event.data["decision"]
        if event.type == "model_call":
            return "model_call:" + event.data["role"]
        return event.type

    assert [label(e) for e in events] == [
        "run_start",
        "node:RecallMemory",
        "node:Plan",
        "model_call:planner",
        "node:Execute",
        "model_call:executor",
        "tool_call:list_files",
        "tool_result:list_files",
        "model_call:executor",
        "node:ApprovalGate",
        "approval_request:write_file",
        "approval_decision:approve",
        "node:Execute",
        "tool_call:write_file",
        "tool_result:write_file",
        "model_call:executor",
        "node:TestAndVerify",
        "node:Reflect",
        "run_end",
    ]
    assert [e.id for e in events] == list(range(1, len(events) + 1))

    # One printed line per event, live, in the same order.
    assert len(lines) == len(events)
    prefixes = [line.split("]")[0] + "]" for line in lines]
    assert prefixes == [
        "[run]", "[node]", "[node]", "[model]", "[node]", "[model]", "[tool]", "[tool]", "[model]",
        "[node]", "[approval]", "[approval]", "[node]", "[tool]", "[tool]", "[model]", "[node]",
        "[node]", "[total]",
    ]
    assert "[tool] write_file -> wrote 1 characters to a.txt" in lines
    for line in (line for line in lines if line.startswith("[model]")):
        assert "tokens in=" in line and "out=" in line and "cost=local, no charge" in line
    total = lines[-1]
    tokens_in = sum(e.data["tokens_in"] for e in events if e.type == "model_call")
    tokens_out = sum(e.data["tokens_out"] for e in events if e.type == "model_call")
    assert f"status=done steps=4 tokens in={tokens_in} out={tokens_out} cost=local, no charge" in total


@pytest.mark.parametrize(
    "flags",
    [
        ["--safety", "sandboxed"],
        ["--safety", "autonomous"],
        ["--safety", "autonomous", "--confirm-autonomous"],
        ["--ui"],
        ["--mode", "research"],
        ["--mode", "writing"],
        ["--mix", "free_local"],
        ["--content-policy", "custom"],
        ["--metacognition", "full"],
        ["--deploy", "remote"],
        ["--workspace", "somewhere"],
        ["--rewind", "abc"],
        ["--fork", "abc"],
        ["--list-threads"],
        ["--clear-memory"],
        ["--no-web"],
        ["--require-zdr"],
        ["--style", "plain"],
        ["--from-thread", "t0"],
    ],
)
async def test_p01_d17_later_phase_flags_are_rejected_as_not_available_yet(flags, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    out: list[str] = []
    code = await run_cli([*flags, "do something"], write=out.append)
    assert code != 0
    assert len(out) == 1 and out[0].startswith("error: --") and out[0].endswith("not available yet")
    assert any(flag in out[0] for flag in flags if flag.startswith("--"))
    assert not (tmp_path / "data").exists()  # rejected before anything is created


async def test_p01_d17_later_phase_env_vars_are_rejected_as_not_available_yet(tmp_path, monkeypatch):
    from app.config import NotAvailableYet, load_settings

    base = {"BASE_URL": "http://localhost:1/v1", "MODEL": "m", "CONTEXT_WINDOW": "1000"}
    assert load_settings(base).endpoint.model == "m"
    for extra in ({"DB_BACKEND": "postgres"}, {"AGENT_MIX": "free_local"}, {"LADDER_1_MODEL": "x"},
                  {"SANDBOX_IMAGE": "img"}, {"LOCAL_ONLY": "1"}):
        with pytest.raises(NotAvailableYet, match="not available yet"):
            load_settings({**base, **extra})


def test_p01_d16_trace_fails_when_a_done_id_lacks_a_test_and_passes_when_all_have_one(tmp_path, capsys):
    import importlib.util

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("trace_script", root / "scripts" / "trace.py")
    trace = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trace)

    phases = tmp_path / "spec" / "phases"
    phases.mkdir(parents=True)
    (phases / "phase-01.md").write_text(
        "- **P01-D01 [S]** first\n- **P01-D02** second, see also P02-D01\n", encoding="utf-8")
    (phases / "phase-02.md").write_text("- **P02-D01** third\n", encoding="utf-8")
    tests = tmp_path / "tests"
    (tests / "phase01").mkdir(parents=True)
    test_file = tests / "phase01" / "test_x.py"
    test_file.write_text(
        "def test_p01_d01_first():\n    pass\n\nasync def test_p01_d02_second():\n    pass\n"
        "# test_p02_d01 mentioned in a comment is not a test\n", encoding="utf-8")
    args = ["--spec-dir", str(tmp_path / "spec"), "--tests-dir", str(tests)]

    assert trace.main(["1", *args]) == 0
    assert "all 2 Done IDs" in capsys.readouterr().out

    assert trace.main(["2", *args]) == 1  # P02-D01 has no test
    assert "P02-D01" in capsys.readouterr().out

    # An ID that only shares a prefix does not count.
    test_file.write_text("def test_p01_d01_first():\n    pass\n\ndef test_p01_d021_other():\n    pass\n",
                         encoding="utf-8")
    assert trace.main(["1", *args]) == 1
    assert "P01-D02" in capsys.readouterr().out

    # And the real repository traces cleanly for this phase.
    assert trace.main(["1"]) == 0


async def test_p01_d02_killing_the_cli_process_at_the_pause_then_resume(tmp_path, monkeypatch, fake_server):
    """The same check as the in-process one, with a real process that is killed."""
    import os
    import subprocess
    import sys

    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    data = tmp_path / "data"
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"BASE_URL={fake_server}\nMODEL=m\nCONTEXT_WINDOW=8192\nDATA_DIR={data.as_posix()}\n", encoding="utf-8")
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.Popen(
        [sys.executable, "-m", "app.main", "--thread-id", "killed", "--env-file", str(env_file), "write a greeting"],
        cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        seen = []
        for line in proc.stdout:  # ends at the approval prompt or at process exit
            seen.append(line)
            if line.startswith("[approval]"):
                break
        assert seen and seen[-1].startswith("[approval]"), "".join(seen)
    finally:
        proc.kill()
        proc.wait(timeout=10)

    written = data / "local" / "workspaces" / "killed" / "greeting.txt"
    assert not written.exists()
    assert len(FakeOpenAI.requests) == 2  # planner, and the call that proposed the write

    out: list[str] = []
    code = await run_cli(["--thread-id", "killed", "--resume", "--env-file", str(env_file)],
                         read=lambda _: "a", write=out.append)
    assert code == 0, out
    assert written.read_text(encoding="utf-8") == "hi from http\n"
    # After the resume: the stored write ran first, then exactly one model call.
    kinds = [line.split("]")[0] + "]" for line in out]
    assert kinds.index("[tool]") < kinds.index("[model]")
    assert len(FakeOpenAI.requests) == 3
    assert any(m["role"] == "tool" for m in FakeOpenAI.requests[2]["body"]["messages"])
