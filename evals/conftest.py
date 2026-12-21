"""The live eval suite: `uv run pytest evals/ --mix <mix>`.

This is the one suite that calls real models (`core.md` C2). It is not part
of the phase check: pytest's default path is `tests/`, and without `--mix`
every test here is skipped, so it never runs by accident.

It reads `.env` and config/mixes.yaml like a run does, and the mix's guards
apply: its host allowlist, LOCAL_ONLY, the free-mix key rule, MAX_COST_USD.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

SKIP = "the live eval suite calls real models and runs only with --mix <mix>: uv run pytest evals/ --mix <mix>"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("evals", "live evals against real models")
    group.addoption("--mix", action="store", default=None,
                    help="the mix from config/mixes.yaml to measure; without it the eval suite is skipped")
    group.addoption("--eval-prompts", action="store", default=None,
                    help="folder of qualification prompt sets (default: evals/prompts)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--mix"):
        return
    here = Path(__file__).resolve().parent
    for item in items:
        if here in Path(str(item.fspath)).resolve().parents:
            item.add_marker(pytest.mark.skip(reason=SKIP))


@pytest.fixture(scope="session")
def mix_report(request: pytest.FixtureRequest) -> dict[str, Any]:
    """Every check, run once against every model of the mix. The report is printed and stored."""
    from app import refusal
    from app.config import load_settings
    from app.llm_factory import build_endpoint_model, build_judge_model, model_judge
    from app.mixes import resolve_mix
    from evals import mixeval
    from evals import qualify as q

    name = request.config.getoption("--mix")
    settings = load_settings(mix=name)
    active = resolve_mix(settings.mix, settings.mixes_file, settings.env, data_dir=settings.data_dir,
                         local_only=settings.local_only, require_zdr=settings.require_zdr,
                         role_models=settings.role_models)
    models = {model: build_endpoint_model(endpoint, allowed=set(active.hosts), local_only=settings.local_only)
              for model, endpoint in active.endpoints.items()}
    judge = model_judge(build_judge_model(settings.judge)) if settings.judge else None
    prompts = request.config.getoption("--eval-prompts")
    report = asyncio.run(mixeval.evaluate_mix(
        active, models, data_dir=settings.data_dir, prompts_dir=Path(prompts) if prompts else q.PROMPTS_DIR,
        max_cost_usd=settings.limits.max_cost_usd, detector=refusal.Detector(judge)))
    reporter = request.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line("")
        for line in mixeval.report_lines(report):
            reporter.write_line(line)
        reporter.write_line(f"stored in {settings.data_dir / mixeval.RESULTS_FILE}")
    return report
