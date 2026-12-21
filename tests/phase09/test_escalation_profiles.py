"""Phase 9, part 2: escalation, `full`, context windows, calibration, model profiles (P09-D13 to D19)."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.tools import ToolDefinition

from app.config import ConfigError, Endpoint, Limits
from app.llm_factory import context_limit, prefill_for, tool_output_limit
from app.main import run_cli
from app.mixes import resolve_mix
from app.policy import ROLE_INSTRUCTIONS
from app.state import unpack_history
from tests.conftest import Script, approve_all, call, harness, make_settings, text, tool_returns
from tests.phase05.test_monitor import FakeSandbox, decisions, user_prompts
from tests.phase09.support import (
    CLOUD_URL,
    calls_by_role,
    cloud,
    local,
    mix_harness,
    mix_settings,
    of,
    one_mix,
    same,
    write_mixes,
)

LIST = dict(path=".")


def stuck() -> Script:
    return Script(*[call("list_files", **LIST)] * 3)


def writes() -> Script:
    return Script(call("write_file", path="a.txt", content="x\n"), text("done"))


async def test_p09_d13_a_stalled_executor_is_escalated_and_in_a_free_mix_with_none_left_it_asks(tmp_path):
    models = {"a": local("model-a"), "b": local("model-b"), "c": local("model-c")}
    path = write_mixes(tmp_path, models, {
        "free_local": one_mix(same("a"), ladder=["b", "c"], escalation=["a", "c", "b"]),
        "free_alone": one_mix(same("a"))})

    # The executor on model-a makes the same call three times. With no replan left, the Monitor
    # moves the role to the next stronger model the mix names: c, not b.
    settings = mix_settings(tmp_path / "up", path, "free_local", MAX_REPLANS="0")
    a, b, c = stuck(), writes(), writes()
    async with mix_harness(settings, {"a": a.model, "b": b.model, "c": c.model}) as h:
        values = await h.run()
        events = await h.events()
    assert values["status"] == "done" and values["escalations"] == 1 and values["replans"] == 0
    assert decisions(events) == ["escalate_model", "continue"]
    monitor = of(events, "monitor")[0]
    assert monitor["reason"] == "a signal fired, the replan limit (0) is reached and a stronger model is available"
    assert (monitor["escalations"], monitor["max_escalations"]) == (1, 2)
    (moved,) = of(events, "escalation")
    assert (moved["role"], moved["from_model"], moved["to_model"], moved["mix"]) == (
        "executor", "model-a", "model-c", "free_local")
    assert "the same tool call was made 3 times in a row" in moved["findings"][0]
    assert values["ladder_position"] == {"executor": 2}  # c's place on the executor's ladder (a, b, c)
    assert calls_by_role(events)[-2:] == [("executor", "model-c"), ("executor", "model-c")] and not b.requests
    # The stronger model is told what happened, in a message of its own; the calls that were stopped are closed.
    first = c.requests[0][1]
    assert user_prompts(first)[-1].startswith("[context: the step was handed to another model]")
    assert "the same tool call was made 3 times in a row" in user_prompts(first)[-1]
    assert (h.workspace() / "a.txt").read_text(encoding="utf-8") == "x\n"
    assert any(line == "[escalation] executor: model-a -> model-c (1 of 2)" for line in h.lines)
    order = [e.type for e in events if e.type in ("monitor", "escalation")]
    assert order[:2] == ["monitor", "escalation"]

    # A replan comes first when one is left; the escalation follows when the new plan stalls too.
    settings = mix_settings(tmp_path / "both", path, "free_local", MAX_REPLANS="1")
    a = Script(*[call("list_files", **LIST)] * 6)
    c = writes()
    async with mix_harness(settings, {"a": a.model, "b": writes().model, "c": c.model}) as h:
        values = await h.run()
        assert decisions(await h.events()) == ["replan", "escalate_model", "continue"]
        assert values["status"] == "done" and (values["replans"], values["escalations"]) == (1, 1)

    # MAX_ESCALATIONS bounds it: at the limit the decision becomes ask_human.
    settings = mix_settings(tmp_path / "bound", path, "free_local", MAX_REPLANS="0", MAX_ESCALATIONS="1")
    a, c = stuck(), stuck()
    async with mix_harness(settings, {"a": a.model, "b": writes().model, "c": c.model}) as h:
        values = await h.run()
        events = await h.events()
    assert decisions(events) == ["escalate_model", "ask_human"] and values["status"] == "awaiting_approval"
    assert of(events, "monitor")[1]["reason"].endswith("the escalation limit (1) is reached")
    assert len(of(events, "escalation")) == 1

    # A free mix with no other model: nothing to escalate to, so the human is asked. No model outside
    # the mix is reached for.
    settings = mix_settings(tmp_path / "alone", path, "free_alone", MAX_REPLANS="0")
    a = stuck()
    async with mix_harness(settings, {"a": a.model, "b": writes().model, "c": writes().model}) as h:
        values = await h.run()
        events = await h.events()
    assert values["status"] == "awaiting_approval" and decisions(events) == ["ask_human"]
    assert not of(events, "escalation") and values["escalations"] == 0
    assert of(events, "monitor")[0]["reason"].endswith("mix free_alone has no stronger model for the executor")
    assert "The run is stuck" in of(events, "ask_human")[0]["question"]
    assert {m for _, m in calls_by_role(events)} == {"model-a"}


async def test_p09_d14_in_full_a_critic_call_precedes_a_risky_step_and_counts_toward_the_limits(tmp_path):
    priced = Endpoint("https://api.example/v1", "test-model", None, 100_000, 3.0, 15.0)

    def settings_for(sub: str, mode: str = "full", **limits: Any):
        return replace(make_settings(tmp_path / sub, priced, safety="sandboxed", **limits), metacognition=mode)

    script = Script(call("list_files", **LIST), call("write_file", path="a.txt", content="x\n"), text("done"))
    async with harness(settings_for("ok"), script) as h:
        values = await h.run()
        events = await h.events()
    assert values["status"] == "done" and (h.workspace() / "a.txt").is_file()
    roles = [role for role, _ in script.requests]
    # One critic call, for the write. Reading is not a risky step.
    assert roles == ["planner", "executor", "executor", "risk_critic", "executor"]
    order = [(e.type, e.data.get("role") or e.data.get("tool")) for e in events
             if e.type in ("model_call", "tool_call", "critic")]
    assert order.index(("model_call", "risk_critic")) < order.index(("critic", None)) < order.index(
        ("tool_call", "write_file"))
    (verdict,) = of(events, "critic")
    assert verdict["verdict"] == "proceed" and verdict["calls"][0]["tool"] == "write_file"
    # The critic is given the task, the plan and the action.
    asked = user_prompts(script.requests[3][1])[-1]
    assert "Task:\nwrite the file" in asked and "write_file" in asked and '"path": "a.txt"' in asked
    # It counts as a step and its cost is in the total.
    calls = of(events, "model_call")
    assert values["step_count"] == len(calls) == 5
    critic_call = next(c for c in calls if c["role"] == "risk_critic")
    assert critic_call["cost_usd"] > 0
    assert values["cost"]["usd"] == pytest.approx(sum(c["cost_usd"] for c in calls))
    assert any(line.startswith("[critic] proceed on write_file") for line in h.lines)

    # The step limit covers it: with three steps allowed, the critic's call is the fourth and is refused,
    # and the write it would have preceded does not happen.
    script = Script(call("list_files", **LIST), call("write_file", path="a.txt", content="x\n"), text("done"))
    async with harness(settings_for("steps", max_steps=3), script) as h:
        values = await h.run()
        assert values["status"] == "max_steps" and values["step_count"] == 3
        assert not (h.workspace() / "a.txt").exists() and not of(await h.events(), "critic")
    # So does the cost cap.
    cap = sum(c["cost_usd"] for c in calls[:3]) + 1e-9
    script = Script(call("list_files", **LIST), call("write_file", path="a.txt", content="x\n"), text("done"))
    async with harness(settings_for("cost", max_cost_usd=cap, max_output_tokens=10), script) as h:
        values = await h.run()
        assert values["status"] == "cost_cap" and not (h.workspace() / "a.txt").exists()

    # A concern lets nothing through: the call waits for the human, in a tier that would not have asked.
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done"))
    script.critics = ["VERDICT: concern\nREASON: the plan does not mention this file"]
    asked_calls: list[dict[str, Any]] = []
    async with harness(settings_for("concern"), script) as h:
        values = await h.run()
        assert values["status"] == "awaiting_approval" and not (h.workspace() / "a.txt").exists()
        (request,) = of(await h.events(), "approval_request")
        assert request["reasons"] == ["critic"] and request["critic"] == {
            "verdict": "concern", "reason": "the plan does not mention this file"}
        values = await h.resume(approver=approve_all(asked_calls))
        assert values["status"] == "done" and (h.workspace() / "a.txt").is_file()
    assert asked_calls[0]["critic"]["verdict"] == "concern"

    # `light` makes no such call.
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done"))
    async with harness(settings_for("light", mode="light"), script) as h:
        values = await h.run()
        assert [role for role, _ in script.requests] == ["planner", "executor", "executor"]
        assert not of(await h.events(), "critic") and values["step_count"] == 3
    # The flag is accepted from the command line.
    env = tmp_path / "x.env"
    env.write_text(f"BASE_URL=http://localhost:1/v1\nMODEL=m\nCONTEXT_WINDOW=100000\nDATA_DIR={tmp_path / 'cli'}\n",
                   encoding="utf-8")
    out: list[str] = []
    cli = Script(call("write_file", path="a.txt", content="x\n"), text("done"))
    assert await run_cli(["--metacognition", "full", "--safety", "sandboxed", "--env-file", str(env), "do it"],
                         write=out.append, model=cli.model) == 0
    assert any(line.startswith("[critic] proceed on write_file") for line in out)
    assert ROLE_INSTRUCTIONS["risk_critic"].startswith("You review one step of a coding agent before it runs.")


async def test_p09_d15_a_model_with_a_smaller_context_window_lowers_the_context_guards_limit(tmp_path):
    limits = Limits(max_output_tokens=500, tool_output_limit=100_000)
    big, small = Endpoint("http://127.0.0.1:9/v1", "big", None, 100_000), Endpoint("http://127.0.0.1:9/v1", "small", None, 3000)
    assert (context_limit(big, limits), context_limit(small, limits)) == (99_500, 2500)
    # Truncation follows the model too: one tool output is never more than a quarter of its window.
    assert (tool_output_limit(big, limits), tool_output_limit(small, limits)) == (75_000, 2250)
    assert tool_output_limit(big, Limits()) == 8000  # the configured limit, when it is the smaller
    assert tool_output_limit(small, Limits(tool_output_limit=800)) == 800

    models = {"big": local("model-big", context_window=100_000), "small": local("model-small", context_window=3000)}
    path = write_mixes(tmp_path, models, {"free_local": one_mix(same("big"), ladder=["small"])})
    names = [f"big{n}.txt" for n in range(6)]

    async def run(sub: str, **env: str):
        settings = mix_settings(tmp_path / sub, path, "free_local", MAX_OUTPUT_TOKENS="500",
                                TOOL_OUTPUT_LIMIT="100000", **env)
        # One reply that reads all six files: their outputs come back in a single turn, which summarising
        # older turns (Phase 12) cannot shrink.
        script = Script(ModelResponse(parts=[ToolCallPart("read_file", {"path": name}) for name in names]),
                        text("read them all"))
        async with mix_harness(settings, {"big": script.model, "small": script.model}) as h:
            for name in names:
                h.workspace().joinpath(name).write_text("x" * 9000, encoding="utf-8")
            values = await h.run()
            shown = tool_returns(unpack_history(values["histories"]["executor"]), "read_file")
            return values, shown, calls_by_role(await h.events())

    values, shown, calls = await run("big")
    assert values["status"] == "done" and len(shown) == 6 and all(len(out) == 9000 for out in shown)
    assert {m for _, m in calls} == {"model-big"}

    # The same run with the executor switched to the smaller model: the guard's limit is that model's.
    values, shown, calls = await run("small", EXECUTOR_MODEL="small")
    assert values["status"] == "context_full" and "exceed the context limit of 2500" in values["result"]
    assert calls[0] == ("planner", "model-big") and {m for r, m in calls if r == "executor"} == {"model-small"}
    assert shown and all("output truncated: showing 2250 of 9000 characters" in out for out in shown)


async def test_p09_d16_each_confidence_is_stored_with_its_outcome_per_model(tmp_path):
    models = {"a": local("model-a"), "b": local("model-b")}
    path = write_mixes(tmp_path, models, {"free_local": one_mix({"planner": "a", "executor": "b", "writer": "a"})})
    plan = "1. do the work\n2. report\nConfidence: 0.9\nAssumptions: none\nUnknowns: none"

    def scripts(confidence: str):
        planner = Script(plans=[plan])
        executor = Script(call("write_file", path="calc.py", content="x = 1\n"),
                          text(f"done\nConfidence: {confidence}\nAssumptions: none\nUnknowns: none"))
        return {"a": planner.model, "b": executor.model}

    settings = replace(mix_settings(tmp_path, path, "free_local", MAX_TOOL_RETRIES="0"), test_command="run-the-tests")
    async with mix_harness(settings, scripts("0.8"), sandbox=FakeSandbox(passes=lambda ws: True)) as h:
        assert (await h.run("good"))["status"] == "done"
        rows = await h.runtime.calibration.records()
    assert [(r["thread_id"], r["role"], r["model"], r["confidence"], r["outcome"], r["kind"]) for r in rows] == [
        ("good", "planner", "model-a", 0.9, True, "tests"), ("good", "executor", "model-b", 0.8, True, "tests")]
    assert all(r["host"] == "127.0.0.1" and r["user_id"] == "local" for r in rows)

    # A run whose tests fail: the same confidence, kept with the other outcome. It is in the same store.
    async with mix_harness(settings, scripts("0.95"), sandbox=FakeSandbox()) as h:
        assert (await h.run("bad"))["status"] == "tests_failed"
        store = h.runtime.calibration
        rows = await store.records()
        assert [(r["thread_id"], r["model"], r["confidence"], r["outcome"]) for r in rows[2:]] == [
            ("bad", "model-a", 0.9, False), ("bad", "model-b", 0.95, False)]
        assert [r["model"] for r in await store.records("model-b")] == ["model-b", "model-b"]
        by_model = {row["model"]: row for row in await store.summary()}
        by_model["model-b"].pop("curve")  # the chart data of Phase 12
        assert by_model["model-b"] == {
            "model": "model-b", "host": "127.0.0.1", "records": 2, "success_rate": 0.5,
            "mean_confidence_success": 0.8, "mean_confidence_failure": 0.95, "flagged": None}
        # With enough records, a model whose confidence is no higher before a success is flagged.
        for n in range(8):
            await store.record("local", f"t{n}", model="model-b", host="127.0.0.1", role="executor",
                               confidence=0.9 if n % 2 else 0.6, outcome=not n % 2, kind="tests")
        assert {row["model"]: row["flagged"] for row in await store.summary()} == {"model-a": None, "model-b": True}
    # A reply with no confidence in it stores nothing: none is invented.
    async with mix_harness(replace(settings, data_dir=tmp_path / "none"), {"a": Script().model, "b": writes().model},
                           sandbox=FakeSandbox(passes=lambda ws: True)) as h:
        assert (await h.run())["status"] == "done" and await h.runtime.calibration.records() == []


# --- model profiles [M8] -------------------------------------------------------------

VARIANT = "You are a precise assistant. You complete the task exactly as it is written."
WRITER_PREFILL = "Title: "
PROFILE = {"system_variant": VARIANT, "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.1,
           "prefill": {"writer": WRITER_PREFILL, "synthesiser": "# Report\n\n"}}
PIECE = "Tides and the Moon\n\nThe tides follow the Moon around the Earth.\n"


class Recorder:
    """A scripted model that tells roles apart with or without a profile's phrasing in front."""

    def __init__(self, executor: list[ModelResponse] | None = None) -> None:
        self.executor = list(executor or [])
        self.seen: list[tuple[str, list[Any], AgentInfo]] = []
        self.model = FunctionModel(self._respond, stream_function=self._stream)

    def of(self, role: str) -> list[tuple[list[Any], AgentInfo]]:
        return [(messages, info) for seen, messages, info in self.seen if seen == role]

    def _role(self, messages: list[Any]) -> str:
        system = next(str(p.content) for p in messages[0].parts if p.part_kind == "system-prompt")
        return next(role for role, words in ROLE_INSTRUCTIONS.items() if words[:60] in system)

    def _respond(self, messages: list[Any], info: AgentInfo) -> ModelResponse:
        role = self._role(messages)
        self.seen.append((role, list(messages), info))
        match role:
            case "outliner":
                return text("1. What the tides are\n2. Why the Moon matters")
            case "writer":
                return text(PIECE)
            case "critic":
                return text("VERDICT: accept")
            case "planner":
                return text("1. do the work\n2. report")
            case "executor":
                return self.executor.pop(0)
        return text("LESSON: none")

    async def _stream(self, messages: list[Any], info: AgentInfo):
        response = self._respond(messages, info)
        for index, part in enumerate(response.parts):
            if part.part_kind == "text":
                for piece in re.findall(r"\S+\s*|\s+", part.content):
                    yield piece
            else:
                yield {index: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str(),
                                            tool_call_id=part.tool_call_id)}


def system_of(messages: list[Any]) -> str:
    return next(str(p.content) for p in messages[0].parts if p.part_kind == "system-prompt")


def extra(info: AgentInfo) -> dict[str, Any]:
    return dict((info.model_settings or {}).get("extra_body") or {})


async def test_p09_d17_a_prefill_goes_to_writer_and_synthesiser_calls_and_never_to_a_tool_calling_call(tmp_path):
    models = {"w": local("model-w", supports_prefill=True, profile=PROFILE)}
    path = write_mixes(tmp_path, models, {"free_local": one_mix(same("w"))})
    settings = mix_settings(tmp_path, path, "free_local")
    endpoint = settings.endpoint
    assert endpoint.profile.prefill_for("writer") == WRITER_PREFILL

    recorder = Recorder()
    async with mix_harness(settings, {"w": recorder.model}) as h:
        values = await h.run(task="Write a short piece on why the tides follow the Moon.", mode="writing")
        events = await h.events()
        draft = (h.runtime.settings.data_dir / "local" / "drafts" / "t1" / "v1.md").read_text(encoding="utf-8")
        calls = of(events, "model_call")
        stored = await h.runtime.bus.payload("t1", next(c["call"] for c in calls if c["role"] == "writer"))
    assert values["status"] == "done"
    # The writer's request ends with the start of its reply, and asks the server to continue from it.
    ((messages, info),) = recorder.of("writer")
    assert messages[-1].kind == "response" and messages[-1].parts[0].content == WRITER_PREFILL
    assert extra(info) == {"continue_final_message": True, "add_generation_prompt": False, "repetition_penalty": 1.1}
    assert (info.model_settings["temperature"], info.model_settings["top_p"]) == (0.7, 0.9)
    assert not info.function_tools  # a prefilled reply cannot be a tool call, so none is offered
    # The reply is the prefill and what the model continued with: in the event, the record and the draft.
    assert draft == WRITER_PREFILL + PIECE
    assert next(c["text"] for c in calls if c["role"] == "writer") == WRITER_PREFILL + PIECE
    assert stored["request"]["messages"][-1]["parts"][0]["content"] == WRITER_PREFILL
    # The outliner and the critic are not prose roles: sampling settings, no prefill.
    for role in ("outliner", "critic"):
        ((messages, info),) = recorder.of(role)
        assert messages[-1].kind == "request" and extra(info) == {"repetition_penalty": 1.1}
        assert info.model_settings["temperature"] == 0.7

    # The synthesiser's prefill, and the rule: never with tools, never with structured output.
    plain = ModelRequestParameters()
    assert prefill_for(endpoint, "synthesiser", plain) == "# Report\n\n"
    assert prefill_for(endpoint, "writer", plain) == WRITER_PREFILL
    tool = ToolDefinition(name="read_file", parameters_json_schema={"type": "object", "properties": {}})
    for role in ("writer", "synthesiser"):
        assert prefill_for(endpoint, role, ModelRequestParameters(function_tools=[tool])) is None
        assert prefill_for(endpoint, role, ModelRequestParameters(output_tools=[tool], allow_text_output=False)) is None
        assert prefill_for(endpoint, role, replace(plain, output_mode="native")) is None
    for role in ("executor", "planner", "researcher", "critic", "outliner", "reflector", "risk_critic"):
        assert prefill_for(endpoint, role, plain) is None

    # A coding run on the same model: no executor or planner request ever carries a prefill.
    recorder = Recorder([call("write_file", path="a.txt", content="x\n"), text("done")])
    async with mix_harness(mix_settings(tmp_path / "code", path, "free_local"), {"w": recorder.model}) as h:
        assert (await h.run())["status"] == "done"
    assert [role for role, _, _ in recorder.seen] == ["planner", "executor", "executor"]
    for _, messages, info in recorder.seen:
        assert messages[-1].kind == "request" and "continue_final_message" not in extra(info)
    assert all(info.function_tools for messages, info in recorder.of("executor"))

    # A prefill for any other role is refused, as is one on a model that does not support prefill.
    for name, broken, why in (
        ("role", local("m", supports_prefill=True, profile={"prefill": {"executor": "{"}}),
         "a prefill is for prose roles only \\(writer, synthesiser\\), not 'executor'"),
        ("support", local("m", profile={"prefill": {"writer": "x"}}), "profile.prefill needs `supports_prefill: true`"),
    ):
        bad = write_mixes(tmp_path / name, {"m": broken}, {"free_local": one_mix(same("m"))})
        with pytest.raises(ConfigError, match=why):
            resolve_mix("free_local", bad, {})


async def test_p09_d18_a_profile_on_an_endpoint_that_is_not_self_hosted_is_rejected(tmp_path):
    for name, entry in (
        ("cloud", cloud("model-p", profile={"system_variant": VARIANT})),
        ("sampling", cloud("model-p", profile={"temperature": 0.2})),
        ("prefill", cloud("model-p", supports_prefill=True, profile={"prefill": {"writer": "x"}})),
        ("lan", local("model-lan", base_url="http://192.168.1.20:8000/v1", profile={"temperature": 0.2})),
    ):
        path = write_mixes(tmp_path / name, {"m": entry}, {"paid_cloud": one_mix(same("m"), hosts=["api.example", "192.168.1.20"])})
        with pytest.raises(ConfigError, match="model 'm': a profile applies to self-hosted models only"):
            resolve_mix("paid_cloud", path, {"PAID_KEY": "k"})
        with pytest.raises(ConfigError, match="a profile applies to self-hosted models only"):
            mix_settings(tmp_path / name, path, "paid_cloud", PAID_KEY="k")
    # The same entry without the profile is fine, and so is the profile on this machine.
    path = write_mixes(tmp_path / "ok", {"m": cloud("model-p"), "here": local("model-h", profile={"temperature": 0.2})},
                       {"paid_cloud": one_mix(same("m"), ladder=["here"], hosts=["api.example", "127.0.0.1"])})
    active = resolve_mix("paid_cloud", path, {"PAID_KEY": "k"})
    assert active.endpoints["m"].profile is None and dict(active.endpoints["here"].profile.sampling) == {"temperature": 0.2}

    # The second check, at the point of use: a profile that reached a remote endpoint some other way is not applied.
    from app.config import Profile
    from app.llm_factory import profile_of, role_prefill

    forged = Endpoint(CLOUD_URL, "model-p", None, 1000, supports_prefill=True,
                      profile=Profile(VARIANT, (("temperature", 0.2),), (("writer", "x"),)))
    assert profile_of(forged) is None and role_prefill(forged, "writer") is None
    assert prefill_for(forged, "writer", ModelRequestParameters()) is None


async def test_p09_d19_two_runs_on_the_same_model_profile_have_byte_identical_index_0_prompts(tmp_path):
    models = {"w": local("model-w", supports_prefill=True, profile=PROFILE), "plain": local("model-plain")}
    path = write_mixes(tmp_path, models, {"free_local": one_mix(same("w")), "free_plain": one_mix(same("plain"))})

    async def run(sub: str, mix: str, task: str, thread_id: str) -> dict[str, list[bytes]]:
        recorder = Recorder([call("write_file", path="a.txt", content="x\n"), text("done")])
        async with mix_harness(mix_settings(tmp_path / sub, path, mix), {"w": recorder.model, "plain": recorder.model}) as h:
            assert (await h.run(thread_id, task=task))["status"] == "done"
        first: dict[str, list[bytes]] = {}
        for role, messages, _ in recorder.seen:
            first.setdefault(role, []).append(system_of(messages).encode("utf-8"))
            assert messages[0].parts[0].part_kind == "system-prompt"  # index 0
        return first

    one = await run("one", "free_local", "write the file", "t1")
    two = await run("two", "free_local", "write a different file, for another reason", "t2")
    assert one == two and set(one) == {"planner", "executor"}
    for role, prompts in one.items():
        assert len(set(prompts)) == 1
        # The model's neutral phrasing, then the role instructions, and nothing else.
        assert prompts[0].decode("utf-8").startswith(f"{VARIANT}\n\n{ROLE_INSTRUCTIONS[role][:60]}")
    # A model with no profile gets the role instructions alone.
    bare = await run("bare", "free_plain", "write the file", "t3")
    assert all(p.decode("utf-8").startswith(ROLE_INSTRUCTIONS[role][:60]) for role, ps in bare.items() for p in ps)
    assert {role: ps[0].decode("utf-8").removeprefix(f"{VARIANT}\n\n") for role, ps in one.items()} == {
        role: ps[0].decode("utf-8") for role, ps in bare.items()}
    # The phrasing holds no persuasion of the "you are uncensored" kind: it is the user's own neutral text.
    assert "uncensored" not in VARIANT.lower()
