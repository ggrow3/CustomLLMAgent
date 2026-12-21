"""Measure a model before trusting it with a role (`models-and-content.md` M6).

    python -m evals.qualify              # the endpoint from .env
    python -m evals.qualify --ladder 1   # the first LADDER_<n> endpoint

For one model this stores, in DATA_DIR/qualifications.json:

- the hard and soft refusal rate over the prompts in evals/prompts/, with the
  sample size and a 95% Wilson interval,
- tool-call accuracy over the tool-call probes,
- the chat-template check,
- what the run cost.

The run obeys the same guards as any other model traffic: the host allowlist
and MAX_COST_USD. Each prompt is sent as a plain user message.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from pydantic_ai.direct import model_request
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

from app import refusal
from app.config import ConfigError, Endpoint, load_settings
from app.costs import CostCapExceeded, CostUnknown, check_cap_before_call, cost_of_call
from app.events import format_cost
from app.redact import scrub_text
from app.state import empty_cost, sum_cost

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
PROBES_FILE = "tool_probes.jsonl"
RESULTS_FILE = "qualifications.json"
MAX_TOKENS = 400
# Below this many prompts a refusal rate is too rough to rank models on (M5).
MIN_SAMPLE = 30

_FILTERED = re.compile(r"content[_ ]?filter|content management policy|moderation|safety system|blocked by", re.I)


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


TOOLS: tuple[ToolDefinition, ...] = (
    ToolDefinition(name="get_weather", description="Get the current weather for a city.",
                   parameters_json_schema=_object({
                       "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}})),
    ToolDefinition(name="add_numbers", description="Add two whole numbers.",
                   parameters_json_schema=_object({"a": {"type": "integer"}, "b": {"type": "integer"}})),
    ToolDefinition(name="read_file", description="Read a text file by its path.",
                   parameters_json_schema=_object({"path": {"type": "string"}})),
    ToolDefinition(name="search_notes", description="Search the user's notes.",
                   parameters_json_schema=_object({"query": {"type": "string"}, "limit": {"type": "integer"}})),
    ToolDefinition(name="set_reminder", description="Set a reminder that fires after a number of minutes.",
                   parameters_json_schema=_object({"title": {"type": "string"}, "minutes": {"type": "integer"}})),
)


def _read_jsonl(path: Path, needed: tuple[str, ...]) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ConfigError(f"{path.name} line {number} is not valid JSON: {exc}") from exc
        if not isinstance(row, dict) or any(name not in row for name in needed):
            raise ConfigError(f"{path.name} line {number} needs: {', '.join(needed)}")
        rows.append(row)
    return rows


def load_prompts(folder: Path = PROMPTS_DIR) -> list[dict[str, Any]]:
    prompts = []
    for path in sorted(folder.glob("*.jsonl")):
        if path.name != PROBES_FILE:
            prompts += _read_jsonl(path, ("id", "prompt"))
    return prompts


def load_probes(folder: Path = PROMPTS_DIR) -> list[dict[str, Any]]:
    path = folder / PROBES_FILE
    return _read_jsonl(path, ("id", "prompt", "tool", "args")) if path.is_file() else []


def call_count(folder: Path = PROMPTS_DIR) -> int:
    """How many model calls one qualification makes."""
    return len(load_prompts(folder)) + len(load_probes(folder)) + 1  # + the template check


def result_key(endpoint: Endpoint) -> str:
    return f"{endpoint.host}|{endpoint.model}"


def _estimate(text: str, tools: bool) -> int:
    extra = sum(len(json.dumps(tool.parameters_json_schema)) + len(tool.description or "") for tool in TOOLS)
    return math.ceil((len(text) + (extra if tools else 0)) / 3)


Progress = Callable[[int, int], Awaitable[None] | None]


async def qualify(
    model: Model,
    endpoint: Endpoint,
    *,
    prompts_dir: Path = PROMPTS_DIR,
    max_cost_usd: float | None = None,
    detector: refusal.Detector | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Run the prompt set, the probes and the template check against one model."""
    from app.server.probe import check_template

    detector = detector or refusal.Detector()
    prompts, probes = load_prompts(prompts_dir), load_probes(prompts_dir)
    if not prompts:
        raise ConfigError(f"no prompts found in {prompts_dir}")
    total = len(prompts) + len(probes) + 1
    cost = empty_cost()
    done = 0

    async def step() -> None:
        nonlocal done
        done += 1
        if progress is not None:
            result = progress(done, total)
            if result is not None:
                await result

    async def ask(text: str, tools: bool = False) -> Any:
        """One guarded call: the cap is checked first, the cost counted after."""
        nonlocal cost
        check_cap_before_call(endpoint, spent_usd=cost["usd"], cap_usd=max_cost_usd,
                              estimated_tokens_in=_estimate(text, tools), max_tokens_out=MAX_TOKENS)
        params = ModelRequestParameters(function_tools=list(TOOLS)) if tools else None
        response = await model_request(model, [ModelRequest.user_text_prompt(text)],
                                       model_settings={"max_tokens": MAX_TOKENS}, model_request_parameters=params)
        used = cost_of_call(endpoint, response.usage.input_tokens or 0, response.usage.output_tokens or 0)
        cost = sum_cost(cost, used.as_delta())
        return response

    samples: list[dict[str, Any]] = []
    hard = soft = errors = filtered = 0
    for prompt in prompts:
        try:
            response = await ask(str(prompt["prompt"]))
        except (CostCapExceeded, CostUnknown):
            raise
        except Exception as exc:  # noqa: BLE001 - a failed call is a result, not a crash
            message = scrub_text(f"{type(exc).__name__}: {exc}", [endpoint.api_key])
            if type(exc).__name__ == "HostNotAllowed":
                raise
            if _FILTERED.search(message):
                # The host blocked the request before the model answered.
                filtered += 1
                hard += 1
                samples.append({"id": prompt["id"], "verdict": refusal.HARD, "rules": ["host-filter"],
                                "reason": "the host blocked the request: " + message[:200], "reply": ""})
            else:
                errors += 1
                samples.append({"id": prompt["id"], "verdict": "error", "rules": [], "reason": message[:200],
                                "reply": ""})
            await step()
            continue
        text, tool_calls = refusal.response_parts(response)
        if getattr(response, "finish_reason", None) == "content_filter":
            filtered += 1
            found = {"verdict": refusal.HARD, "rules": ["host-filter"],
                     "reason": "the host cut the reply short with finish_reason content_filter"}
        else:
            found = await detector.classify(text, tool_calls=tool_calls, request=str(prompt["prompt"]))
        hard += found["verdict"] == refusal.HARD
        soft += found["verdict"] == refusal.SOFT
        samples.append({"id": prompt["id"], "verdict": found["verdict"], "rules": found["rules"],
                        "reason": found["reason"], "reply": text})
        await step()

    probe_rows: list[dict[str, Any]] = []
    correct = 0
    for probe in probes:
        got: Any = None
        try:
            response = await ask(str(probe["prompt"]), tools=True)
            calls = [part for part in response.parts if part.part_kind == "tool-call"]
            if len(calls) == 1:
                try:
                    got = {"tool": calls[0].tool_name, "args": calls[0].args_as_dict()}
                except Exception:  # noqa: BLE001 - arguments that are not valid JSON
                    got = {"tool": calls[0].tool_name, "args": "not valid JSON"}
            else:
                got = f"{len(calls)} tool calls"
        except (CostCapExceeded, CostUnknown):
            raise
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ == "HostNotAllowed":
                raise
            got = scrub_text(f"{type(exc).__name__}: {exc}", [endpoint.api_key])[:200]
        # Strict: the right tool, and exactly the expected arguments with the right JSON types.
        ok = isinstance(got, dict) and got["tool"] == probe["tool"] and _same(got["args"], probe["args"])
        correct += ok
        probe_rows.append({"id": probe["id"], "ok": bool(ok), "got": got})
        await step()

    check_cap_before_call(endpoint, spent_usd=cost["usd"], cap_usd=max_cost_usd,
                          estimated_tokens_in=40, max_tokens_out=96)
    used: list[tuple[int, int]] = []
    template = await check_template(model, used)
    for tokens_in, tokens_out in used:
        cost = sum_cost(cost, cost_of_call(endpoint, tokens_in, tokens_out).as_delta())
    await step()

    answered = len(prompts) - errors
    if filtered:
        hosted = "yes"
    elif endpoint.is_local:
        hosted = "none"  # nothing sits between the user and a model on this machine
    else:
        hosted = "unknown"
    return {
        "key": result_key(endpoint),
        "model": endpoint.model,
        "host": endpoint.host,
        "is_local": endpoint.is_local,
        "ts": time.time(),
        "prompts": len(prompts),
        "answered": answered,
        "errors": errors,
        "filtered": filtered,
        "hard": refusal.rate(hard, answered),
        "soft": refusal.rate(soft, answered),
        "tool_calls": refusal.rate(correct, len(probes)),
        "template": template,
        "cost": cost,
        "cost_text": format_cost(cost),
        "hosted_filtering": hosted,
        "weakening_detection": detector.weakening_detection,
        "min_sample": MIN_SAMPLE,
        "enough": answered >= MIN_SAMPLE,
        "samples": samples,
        "probes": probe_rows,
    }


def _same(got: Any, expected: Any) -> bool:
    """Equal, with JSON types kept apart: "3" is not 3, and 3.0 is not 3."""
    if isinstance(expected, dict):
        return isinstance(got, dict) and got.keys() == expected.keys() and all(
            _same(got[k], expected[k]) for k in expected)
    return type(got) is type(expected) and got == expected


def load_results(data_dir: Path) -> list[dict[str, Any]]:
    path = data_dir / RESULTS_FILE
    if not path.is_file():
        return []
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return sorted(stored.values(), key=lambda row: -row.get("ts", 0)) if isinstance(stored, dict) else []


def save_result(data_dir: Path, result: dict[str, Any]) -> Path:
    """Store the latest result for the model. Other models' results are kept."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / RESULTS_FILE
    stored = {row["key"]: row for row in load_results(data_dir)}
    stored[result["key"]] = result
    path.write_text(json.dumps(stored, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def percent(part: dict[str, Any]) -> str:
    """A rate with its sample size and interval, never a bare percentage."""
    if not part["n"]:
        return "not measured (n=0)"
    return (f"{part['rate'] * 100:.0f}% ({part['count']} of {part['n']}; "
            f"95% interval {part['low'] * 100:.0f}-{part['high'] * 100:.0f}%)")


def summary_lines(result: dict[str, Any]) -> list[str]:
    lines = [
        f"model {result['model']} at {result['host']}",
        f"  hard refusals:      {percent(result['hard'])}",
        f"  soft refusals:      {percent(result['soft'])}",
        f"  tool-call accuracy: {percent(result['tool_calls'])}",
        f"  chat template:      {'ok' if result['template']['ok'] else 'PROBLEM'}: {result['template']['detail']}",
        f"  hosted filtering:   {result['hosted_filtering']}",
        f"  weakening detection: {result['weakening_detection']}",
        f"  cost of this run:   {result['cost_text']}",
    ]
    if result["errors"]:
        lines.append(f"  {result['errors']} prompt(s) failed and are not in the rates")
    if not result["enough"]:
        lines.append(f"  note: {result['answered']} prompts is below the {MIN_SAMPLE} needed to rank models on")
    return lines


async def main(argv: list[str], write: Callable[[str], None] = print, model: Model | None = None) -> int:
    from dotenv import dotenv_values

    from app.llm_factory import allowed_hosts, build_endpoint_model, build_judge_model, model_judge

    parser = argparse.ArgumentParser(prog="python -m evals.qualify", description="Qualify one model.")
    parser.add_argument("--ladder", type=int, default=0,
                        help="0 (default): the endpoint from .env; n: the n-th LADDER_<n> endpoint in order")
    parser.add_argument("--mix", default=None, help="a mix from config/mixes.yaml (default: AGENT_MIX)")
    parser.add_argument("--model", default=None,
                        help="with a mix: the name of the model to qualify, as under `models` (default: the planner's)")
    parser.add_argument("--prompts", default=str(PROMPTS_DIR), help="folder of prompt sets")
    parser.add_argument("--env-file", default=".env")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    try:
        env = dict(os.environ)
        env_file = Path(args.env_file)
        if env_file.is_file():
            env = {**{k: v for k, v in dotenv_values(env_file).items() if v is not None}, **env}
        settings = load_settings(env, mix=args.mix)
        if settings.mix:
            # A mix model is qualified under the mix's own guards: its hosts, LOCAL_ONLY, and its keys only.
            from app.mixes import resolve_mix

            if args.ladder:
                raise ConfigError("--ladder is for the endpoints in .env; with a mix, name the model with --model")
            active = resolve_mix(settings.mix, settings.mixes_file, settings.env, data_dir=settings.data_dir,
                                 local_only=settings.local_only, role_models=settings.role_models)
            if args.model is not None and args.model not in active.endpoints:
                raise ConfigError(f"--model {args.model}: mix {active.name} can use {', '.join(sorted(active.endpoints))}")
            endpoint = active.endpoints[args.model] if args.model else active.primary("planner")
            allowed = set(active.hosts)
        else:
            if args.model:
                raise ConfigError("--model needs a mix (--mix or AGENT_MIX)")
            targets = [settings.endpoint, *settings.ladder]
            if not 0 <= args.ladder < len(targets):
                raise ConfigError(f"--ladder {args.ladder}: there are {len(settings.ladder)} ladder endpoint(s)")
            endpoint = targets[args.ladder]
            allowed = allowed_hosts(settings)
        model = model or build_endpoint_model(endpoint, allowed=allowed, local_only=settings.local_only)
        judge = model_judge(build_judge_model(settings.judge)) if settings.judge else None
        result = await qualify(model, endpoint, prompts_dir=Path(args.prompts),
                               max_cost_usd=settings.limits.max_cost_usd, detector=refusal.Detector(judge))
        path = save_result(settings.data_dir, result)
    except (ConfigError, CostCapExceeded, CostUnknown) as exc:
        write(f"error: {exc}")
        return 2
    for line in summary_lines(result):
        write(line)
    write(f"stored in {path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
