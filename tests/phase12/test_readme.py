"""The README quickstarts (`phase-12.md` P12-D10): every command in them is a real command of this
project, and the ones that need no account run here against a local recorded server.

Each command was also executed once by hand against real endpoints where there were any; the phase
report lists every one with its result."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from app.main import build_parser
from tests.conftest import FakeOpenAI

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")
TITLES = ["Free, local", "Free, cloud", "Paid: research, then hand off to writing",
          "Safe coding, with resume and rewind", "Qualify and swap models from the UI",
          "Read the cost dashboard", "Run the evals"]


def _quickstarts() -> dict[str, str]:
    """The text of each quickstart, by its title."""
    section = README.split("## Quickstarts", 1)[1].split("\n## ", 1)[0]
    parts = re.split(r"^### \d+\. (.+)$", section, flags=re.M)
    return {parts[i].strip(): parts[i + 1] for i in range(1, len(parts), 2)}


def _blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", text, flags=re.S)


def _commands() -> list[tuple[str, str, str]]:
    """(quickstart, shell, command line) for every command in the quickstarts."""
    found = []
    for title, body in _quickstarts().items():
        for shell in ("powershell", "bash"):
            for block in _blocks(body, shell):
                for line in block.splitlines():
                    line = re.sub(r"\s+#.*$", "", line).strip() if shell == "powershell" else line.strip()
                    if line and not line.startswith("#"):
                        found.append((title, shell, line))
    return found


def test_p12_d10_the_readme_has_the_seven_quickstarts_and_states_the_limits():
    assert list(_quickstarts()) == TITLES
    for title, body in _quickstarts().items():
        assert _blocks(body, "powershell"), f"quickstart {title!r} has no command"
    limits = README.split("\n## Limits", 1)[1].split("\n## ", 1)[0]
    # What rewind does not undo, workspace confinement and its lock, one snapshot repository (A6).
    for needed in ("Ignored directories", "own git history", "Anything outside the workspace", "Money already spent",
                   "reject any path that leaves the workspace", "`--workspace`", "one snapshot repository"):
        assert needed in limits, needed
    # The guards and what each does not cover (A10).
    for needed in ("not in the mix's `hosts`", "never loads the keys of paid models", "`LOCAL_ONLY=true`",
                   "refuses `hybrid_failover`", "Web search and page fetching still", "`--no-web`", "`--require-zdr`"):
        assert needed in limits, needed
    assert "abliterate_hook.sh" in README and 'Modified weights' in (ROOT / "scripts/abliterate_hook.sh").read_text(
        encoding="utf-8")
    assert "### Modified weights" in README


def test_p12_d10_every_quickstart_command_is_a_real_command_of_this_project():
    commands = _commands()
    assert len(commands) >= 12
    parser = build_parser()
    kinds: dict[str, int] = {}
    for title, shell, line in commands:
        filled = re.sub(r"<[^>]+>", "PLACEHOLDER", line)
        if shell == "bash":
            # WSL: the vLLM start script, with settings it reads.
            assert filled.endswith("scripts/start_vllm.sh") and (ROOT / "scripts/start_vllm.sh").is_file(), line
            script = (ROOT / "scripts/start_vllm.sh").read_text(encoding="utf-8")
            for name in re.findall(r"\b([A-Z_]+)=", filled):
                assert f"${{{name}" in script or f"${name}" in script, f"{name} is not read by start_vllm.sh"
            kinds["wsl"] = kinds.get("wsl", 0) + 1
        elif filled.startswith("python -m uv run agent"):
            args = shlex.split(filled)[5:]
            try:
                parsed = parser.parse_args(args)
            except SystemExit:
                pytest.fail(f"quickstart {title!r}: the agent does not accept: {line}")
            assert parsed is not None
            kinds["agent"] = kinds.get("agent", 0) + 1
        elif filled.startswith("python -m uv run pytest evals/"):
            assert "--mix" in filled and (ROOT / "evals/test_mixes.py").is_file()
            assert '"--mix"' in (ROOT / "evals/conftest.py").read_text(encoding="utf-8")
            kinds["evals"] = kinds.get("evals", 0) + 1
        elif filled.startswith("$env:"):
            name = re.match(r"\$env:([A-Z_]+) = ", filled).group(1)
            assert name in (ROOT / ".env.example").read_text(encoding="utf-8"), name
            kinds["env"] = kinds.get("env", 0) + 1
        else:
            pytest.fail(f"quickstart {title!r} has a command this test does not know: {line}")
    assert kinds["agent"] >= 9 and kinds["evals"] == 1 and kinds["wsl"] == 1
    # The modes, mixes and styles the commands name exist.
    mixes = yaml.safe_load((ROOT / "config/mixes.yaml").read_text(encoding="utf-8"))["mixes"]
    styles = yaml.safe_load((ROOT / "config/styles.yaml").read_text(encoding="utf-8"))["styles"]
    for _, _, line in commands:
        for mix in re.findall(r"--mix (\S+)", line):
            assert mix in mixes, mix
        for style in re.findall(r"--style (\S+)", line):
            assert style in styles, style
        for mode in re.findall(r"--mode (\S+)", line):
            assert mode in ("coding", "research", "writing")


def test_p12_d10_the_free_local_quickstart_runs_as_written_against_a_local_server(tmp_path):
    """Quickstart 1, steps 2 and 3: the README's mixes.local.yaml, then its command, with LOCAL_ONLY on."""
    FakeOpenAI.requests = []
    FakeOpenAI.delay = 0.0
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://localhost:{server.server_address[1]}/v1"
        body = _quickstarts()["Free, local"]
        (snippet,) = _blocks(body, "yaml")
        snippet = snippet.replace("<the served model name>", "some-local-model").replace(
            "<its context length>", "32768").replace("http://localhost:8000/v1", url)
        local = yaml.safe_load(snippet)
        assert set(local["models"]) == {"local-main", "local-tools"}
        local["models"]["local-main"]["base_url"] = url  # the shipped entry says port 8000; the test server has its own
        config = tmp_path / "config"
        config.mkdir()
        (config / "mixes.yaml").write_text((ROOT / "config/mixes.yaml").read_text(encoding="utf-8"), encoding="utf-8")
        (config / "mixes.local.yaml").write_text(yaml.safe_dump(local), encoding="utf-8")

        commands = [line for title, shell, line in _commands() if title == "Free, local" and shell == "powershell"]
        assert commands[0] == '$env:LOCAL_ONLY = "true"'
        args = shlex.split(commands[1])[5:]
        env = {**os.environ, "LOCAL_ONLY": "true", "DATA_DIR": str(tmp_path / "data"),
               "MIXES_FILE": str(config / "mixes.yaml"), "AGENT_MIX": "", "PHOENIX_URL": "", "DB_BACKEND": "sqlite"}
        result = subprocess.run([sys.executable, "-m", "app.main", *args, "--env-file", str(tmp_path / "none.env")],
                                cwd=ROOT, env=env, text=True, capture_output=True, timeout=240)
    finally:
        server.shutdown()
        server.server_close()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "mix=free_local" in result.stdout and "status=done" in result.stdout
    assert "cost=local, no charge" in result.stdout
    # Both roles' requests went to the one local server and nowhere else.
    assert len(FakeOpenAI.requests) >= 3
    assert {r["body"]["model"] for r in FakeOpenAI.requests} == {"some-local-model"}
