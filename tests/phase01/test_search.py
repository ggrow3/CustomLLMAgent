"""The search tool gives the same answer with ripgrep and without it."""

from __future__ import annotations

import shutil

import pytest

from app.config import Limits
from app.tools.files import ToolDeps, search_workspace


async def _noop(type_, data):
    pass


@pytest.mark.parametrize("backend", ["python", "ripgrep"])
async def test_search_backends_share_one_interface(tmp_path, backend):
    if backend == "ripgrep" and shutil.which("rg") is None:
        pytest.skip("ripgrep is not on PATH")
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / ".git").mkdir()
    (ws / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (ws / "pkg" / "b.py").write_text("x = 1\ndef beta():\n    pass\n", encoding="utf-8")
    (ws / ".git" / "c.py").write_text("def hidden():\n", encoding="utf-8")
    deps = ToolDeps(workspace=ws, logs=tmp_path / "logs", limits=Limits(), emit=_noop)

    assert await search_workspace(deps, r"def \w+\(", backend=backend) == (
        "a.py:1:def alpha():\npkg/b.py:2:def beta():"
    )
    assert await search_workspace(deps, "beta", "pkg", backend=backend) == "pkg/b.py:2:def beta():"
    assert await search_workspace(deps, "nothing-here", backend=backend) == "(no matches)"
    assert (await search_workspace(deps, "(", backend=backend)).startswith("error: invalid pattern")
