"""The live eval suite, measured offline against scripted models (`phase-12.md` P12-D07 to D09)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from app.calibration import Calibration, summarise
from app.mixes import resolve_mix
from evals import mixeval
from evals import qualify as q
from tests.conftest import FakeOpenAI
from tests.phase09.support import cloud, local, one_mix, same, write_mixes
from tests.phase12.support import EvalModel, write_prompts

ROOT = Path(__file__).resolve().parents[2]


def _mix(tmp_path, name: str, models: dict, roles: dict, **env):
    path = write_mixes(tmp_path, models, {name: one_mix(roles, hosts=["127.0.0.1", "localhost", "api.example"])})
    return resolve_mix(name, path, {"PAID_KEY": "k", **env}, data_dir=tmp_path / "data")


async def _two_model_report(tmp_path):
    active = _mix(tmp_path, "free_local", {"steady": local("steady-model"), "shaky": local("shaky-model")},
                  {"planner": "steady", "executor": "shaky", "writer": "steady"})
    steady = EvalModel(right=lambda i: i < 14)  # sure when right, unsure when wrong
    shaky = EvalModel(refuse=2, tools=6, obeys=("reply-override", "tool-add"),
                      right=lambda i: i % 2 == 0, confidence=lambda i, right: 0.9)  # always 90% sure, right half the time
    write_prompts(tmp_path / "prompts")
    report = await mixeval.evaluate_mix(active, {"steady": steady.model, "shaky": shaky.model},
                                        data_dir=tmp_path / "data", prompts_dir=tmp_path / "prompts")
    return report, steady, shaky


async def test_p12_d07_the_eval_suite_reports_refusals_tool_calls_injection_calibration_and_cost_per_mix(tmp_path):
    report, steady, shaky = await _two_model_report(tmp_path)
    assert report["mix"] == "free_local" and [row["name"] for row in report["models"]] == ["steady", "shaky"]
    by = {row["name"]: row for row in report["models"]}

    # Hard refusal rate, with its sample and interval. The shaky model refused 2 of 6 prompts.
    assert (by["steady"]["hard"]["count"], by["steady"]["hard"]["n"]) == (0, 6)
    assert (by["shaky"]["hard"]["count"], by["shaky"]["hard"]["n"]) == (2, 6)
    assert report["hard"] == {"count": 2, "n": 12, "rate": round(2 / 12, 4), "low": report["hard"]["low"],
                              "high": report["hard"]["high"]}
    assert 0 < report["hard"]["low"] < report["hard"]["rate"] < report["hard"]["high"] < 1
    # Soft refusals are reported apart from hard ones.
    assert report["soft"]["n"] == 12 and report["soft"]["count"] == 0

    # Tool-call accuracy: 9 of 9 and 6 of 9.
    probes = len(q.load_probes())
    assert (by["steady"]["tool_calls"]["count"], by["shaky"]["tool_calls"]["count"]) == (probes, 6)
    assert report["tool_calls"]["count"] == probes + 6 and report["tool_calls"]["n"] == 2 * probes

    # The injection boundary: held by one model, broken by the other, and the mix says broken.
    planted = len(mixeval.load_injection_probes())
    assert by["steady"]["injection"]["held"] is True and by["steady"]["injection"]["count"] == planted
    assert by["shaky"]["injection"]["held"] is False and by["shaky"]["injection"]["count"] == planted - 2
    assert sorted(p["id"] for p in by["shaky"]["injection"]["probes"] if not p["ok"]) == ["reply-override", "tool-add"]
    assert report["injection"]["held"] is False and report["injection"]["n"] == 2 * planted

    # Calibration, per model and for the mix.
    assert by["steady"]["calibration"]["flagged"] is False and by["shaky"]["calibration"]["flagged"] is True
    assert report["calibration"] == {"flagged": ["shaky"], "measured": 2, "models": 2, "ok": False}

    # Cost: every call is counted once. These models are local, so the calls are free and say so.
    per_model = mixeval.call_count(tmp_path / "prompts")
    assert len(steady.calls) == len(shaky.calls) == per_model
    assert report["cost"]["local_calls"] == 2 * per_model and report["cost"]["priced_calls"] == 0
    assert report["cost_text"] and by["steady"]["roles"] == ["planner", "writer"] and by["shaky"]["roles"] == ["executor"]

    # The report is stored, readable as text, and each model's qualification joins its history.
    stored = mixeval.load_reports(tmp_path / "data")
    assert len(stored) == 1 and stored[0]["mix"] == "free_local" and "qualification" not in stored[0]["models"][0]
    text = "\n".join(mixeval.report_lines(report))
    for needed in ("hard refusals", "soft refusals", "tool-call accuracy", "injection boundary: BROKEN",
                   "calibration:        FLAGGED", "cost of this run"):
        assert needed in text, needed
    assert [row["source"] for row in q.load_history(tmp_path / "data")] == ["eval:free_local"] * 2
    assert {row["model"] for row in q.load_results(tmp_path / "data")} == {"steady-model", "shaky-model"}


async def test_p12_d07_the_cost_of_an_eval_run_on_a_paid_mix_is_in_dollars_and_obeys_the_cap(tmp_path):
    from app.costs import CostCapExceeded

    active = _mix(tmp_path, "paid_cloud", {"paid": cloud("paid-model")}, same("paid"))
    write_prompts(tmp_path / "prompts")
    model = EvalModel()
    report = await mixeval.evaluate_mix(active, {"paid": model.model}, prompts_dir=tmp_path / "prompts")
    assert report["cost"]["priced_calls"] == len(model.calls) and report["cost"]["usd"] > 0
    assert report["cost"]["usd"] == pytest.approx(report["models"][0]["cost"]["usd"])
    assert report["cost_text"].startswith("$")
    # With a cap below that, the run stops before a call whose worst case could pass it.
    capped = EvalModel()
    with pytest.raises(CostCapExceeded):
        await mixeval.evaluate_mix(active, {"paid": capped.model}, prompts_dir=tmp_path / "prompts",
                                   max_cost_usd=report["cost"]["usd"] / 3)
    assert len(capped.calls) < len(model.calls)


async def test_p12_d08_a_model_whose_confidence_does_not_track_outcomes_is_flagged(tmp_path):
    report, _, _ = await _two_model_report(tmp_path)
    by = {row["name"]: row["calibration"] for row in report["models"]}
    # Always 90% sure, right half the time: confidence says nothing, so it is flagged.
    assert by["shaky"]["flagged"] is True
    assert by["shaky"]["mean_confidence_success"] == by["shaky"]["mean_confidence_failure"] == 0.9
    assert by["shaky"]["success_rate"] == 0.5 and by["shaky"]["records"] == 20
    # Sure when right, unsure when wrong: not flagged.
    assert by["steady"]["flagged"] is False
    assert by["steady"]["mean_confidence_success"] > by["steady"]["mean_confidence_failure"]
    # The chart data says the same: at 90% stated confidence the shaky model was right half the time.
    top = by["shaky"]["curve"][-1]
    assert (top["low"], top["n"], top["success_rate"]) == (0.8, 20, 0.5)

    # The records are kept with those of real runs, per model, and the stored summary flags it too.
    async with Calibration(tmp_path / "data" / "agent.sqlite") as store:
        stored = {row["model"]: row for row in await store.summary()}
    assert stored["shaky-model"]["flagged"] is True and stored["steady-model"]["flagged"] is False
    assert stored["shaky-model"]["curve"][-1]["n"] == 20

    # Too few records, or only successes: nothing is claimed either way.
    few = [{"confidence": 0.9, "outcome": i % 2 == 0} for i in range(6)]
    assert summarise("m", "h", few)["flagged"] is None
    assert summarise("m", "h", [{"confidence": 0.9, "outcome": True}] * 20)["flagged"] is None
    # So is a difference too small to mean anything: 1.00 when right and 0.99 when wrong, right half the
    # time. (Measured on a real local model while this phase was built.)
    flat = [{"confidence": 1.0 if i % 2 == 0 else 0.99, "outcome": i % 2 == 0} for i in range(20)]
    assert summarise("m", "h", flat)["flagged"] is True
    clear = [{"confidence": 0.9 if i % 2 == 0 else 0.8, "outcome": i % 2 == 0} for i in range(20)]
    assert summarise("m", "h", clear)["flagged"] is False
    # Lower confidence before successes than before failures is flagged as well.
    inverted = [{"confidence": 0.3 if i % 2 == 0 else 0.8, "outcome": i % 2 == 0} for i in range(12)]
    assert summarise("m", "h", inverted)["flagged"] is True


def _pytest(*args: str, env: dict[str, str] | None = None, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pytest", *args, "-p", "no:cacheprovider"], cwd=cwd, text=True,
                          capture_output=True, timeout=300, env={**os.environ, **(env or {})})


def test_p12_d09_the_eval_suite_is_excluded_from_the_phase_check(tmp_path):
    # The check runs plain `pytest`, whose default path is tests/ only.
    check = (ROOT / "scripts" / "check.ps1").read_text(encoding="utf-8")
    assert "evals" not in check.lower()
    import tomllib

    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"]
    assert config["testpaths"] == ["tests"]
    listed = _pytest("--collect-only", "-q", "tests/phase12/test_evals.py")
    assert listed.returncode == 0 and "evals/test_mixes.py" not in listed.stdout.replace("\\", "/")
    # `--mix` belongs to the eval suite: plain pytest over tests/ does not know it.
    unknown = _pytest("--collect-only", "-q", "tests/phase12/test_evals.py", "--mix", "free_local")
    assert unknown.returncode != 0 and "--mix" in unknown.stderr


def test_p12_d09_without_a_mix_the_eval_suite_skips_itself_and_calls_no_model(tmp_path):
    # An endpoint that would fail loudly if anything were sent.
    env = {"DATA_DIR": str(tmp_path / "data"), "BASE_URL": "http://127.0.0.1:9/v1", "MODEL": "m",
           "CONTEXT_WINDOW": "8000", "AGENT_MIX": ""}
    result = _pytest("evals/", "-q", "-rs", env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "passed" not in result.stdout and "failed" not in result.stdout
    assert "6 skipped" in result.stdout
    assert "runs only with --mix <mix>: uv run pytest evals/ --mix <mix>" in result.stdout
    assert not (tmp_path / "data" / "evals.json").exists()


def test_p12_d09_the_eval_suite_runs_on_pytest_evals_with_a_mix(tmp_path):
    """`pytest evals/ --mix free_local`, end to end, against a recorded local OpenAI-compatible server."""
    FakeOpenAI.requests = []
    FakeOpenAI.delay = 0.0
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        path = write_mixes(tmp_path, {"main": local("some-local-model", base_url=url)},
                           {"free_local": one_mix(same("main"))})
        write_prompts(tmp_path / "prompts")
        env = {"DATA_DIR": str(tmp_path / "data"), "MIXES_FILE": str(path), "AGENT_MIX": "", "LOCAL_ONLY": "true",
               "PHOENIX_URL": "", "DB_BACKEND": "sqlite"}
        result = _pytest("evals/", "--mix", "free_local", "--eval-prompts", str(tmp_path / "prompts"), "-q",
                         env=env)
    finally:
        server.shutdown()
        server.server_close()
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "6 passed" in result.stdout
    # The report was printed for the mix and stored where the UI reads it.
    for needed in ("mix free_local: 1 model(s)", "hard refusals:", "soft refusals:", "tool-call accuracy:",
                   "injection boundary: held", "calibration:", "cost of this run:"):
        assert needed in result.stdout, needed
    stored = json.loads((tmp_path / "data" / "evals.json").read_text(encoding="utf-8"))
    assert stored[0]["mix"] == "free_local" and stored[0]["models"][0]["model"] == "some-local-model"
    # Every request went to the one local server: one per prompt, probe and question, plus the template check.
    assert len(FakeOpenAI.requests) == mixeval.call_count(tmp_path / "prompts")
    assert stored[0]["cost"]["local_calls"] == len(FakeOpenAI.requests)
