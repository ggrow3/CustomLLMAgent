"""Metacognition: self-assessment and the Monitor (`metacognition.md` G1-G3, G6).

The Monitor is deterministic code over graph state. It makes no model calls.
It looks for signs that the run is stuck, and decides whether to carry on,
send the work back to the planner, or ask the human. It never crosses a
guard: an approval the safety tier asks for is still asked for.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Sequence

MODES = ("off", "light", "full")

# What a level is made of. Each can be switched per run; the level gives the defaults (G6).
FEATURES = ("assess", "monitor", "critic", "lessons")
FEATURE_TEXT = {
    "assess": ("Self-assessment",
               "The planner and executor report confidence, assumptions and unknowns."),
    "monitor": ("Monitor",
                "After each step, code checks for loops and no progress, then replans, escalates or asks you."),
    "critic": ("Critic",
               "A second look at each risky step (a write, a shell command) before it runs. "
               "One extra model call before each risky step."),
    "lessons": ("Lessons",
                "After an eventful run, a reflection writes what failed and what fixed it to memory."),
}
# The one feature that costs model calls of its own.
EXTRA_CALLS = ("critic",)


def defaults(level: str) -> dict[str, bool]:
    """The features a level switches on."""
    on = level != "off"
    return {"assess": on, "monitor": on, "critic": level == "full", "lessons": on}


def available(level: str) -> dict[str, bool]:
    """Which features a run can switch on. With `off` the graph has no Monitor node (G6)."""
    return {name: name != "monitor" or level != "off" for name in FEATURES}


def resolve(level: str, asked: Any = None) -> dict[str, bool]:
    """The features of one run: the level's defaults, changed by what the run asked for.

    Raises ValueError, with a message for the person who asked.
    """
    chosen = defaults(level)
    if asked is None:
        return chosen
    if not isinstance(asked, dict):
        raise ValueError("metacognition: expected an object such as {\"critic\": true}")
    for name, value in asked.items():
        if name not in FEATURES:
            raise ValueError(f"metacognition: unknown feature {name!r}; choose from {', '.join(FEATURES)}")
        if not isinstance(value, bool):
            raise ValueError(f"metacognition: {name} must be true or false")
        chosen[name] = value
    if chosen["monitor"] and not available(level)["monitor"]:
        raise ValueError(
            "metacognition: the monitor is not in the graph of a server started with "
            "--metacognition off; start it with --metacognition light")
    return chosen


def level_of(features: dict[str, bool]) -> str:
    """The level these features amount to, or `custom`."""
    for level in MODES:
        if defaults(level) == {name: bool(features.get(name)) for name in FEATURES}:
            return level
    return "custom"


def feature_list(level: str) -> list[dict[str, Any]]:
    """The features with their texts, for the API and the New run form."""
    base, can = defaults(level), available(level)
    return [{"id": name, "label": FEATURE_TEXT[name][0], "description": FEATURE_TEXT[name][1],
             "default": base[name], "available": can[name], "extra_calls": name in EXTRA_CALLS}
            for name in FEATURES]

# The same tool call this many times in a row means the model is looping.
REPEAT_LIMIT = 3
# The same test failures this many times in a row, with no change to the
# workspace, means the fixes are not working.
NO_PROGRESS_STEPS = 2

CONTINUE, REPLAN, ASK_HUMAN, STOP = "continue", "replan", "ask_human", "stop"
ESCALATE = "escalate_model"  # move a stalled role to a stronger model of the mix (G3)
REROUTE = "reroute_model"  # issued for a refusal (`models-and-content.md` M5)
QUESTION_TOOL = "ask_human"
MONITOR_STOP = "monitor_stop"


class Stuck(Exception):
    """Raised before a model request when the run is plainly looping.

    It ends the executor's step early, so the Monitor can decide what to do
    instead of the loop running on to the step limit.
    """


# --- self-assessment (G1) ----------------------------------------------------

ASSESSMENT_INSTRUCTIONS = (
    " After that, add three more lines, each on its own line: "
    "`Confidence: <a number from 0 to 1>`, "
    "`Assumptions: <what you assumed, separated by semicolons, or none>` and "
    "`Unknowns: <what you could not determine, separated by semicolons, or none>`."
)

_HEADER = re.compile(r"^\s*(?:[-*\u2022]\s*)?\**\s*(confidence|assumptions|unknowns)\s*\**\s*[:=]\s*(.*)$", re.I)
_BULLET = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022])\s+")
_NONE = {"", "none", "none.", "n/a", "-", "nothing"}


def split_assessment(text: str) -> tuple[str, dict[str, Any]]:
    """Separate the self-assessment lines from the rest of a model's reply.

    Returns the reply without those lines, and the fields. A field the model
    left out is `None` (confidence) or empty: nothing is invented for it.
    """
    body: list[str] = []
    fields: dict[str, Any] = {"confidence": None, "assumptions": [], "unknowns": []}
    current: str | None = None
    for line in text.splitlines():
        header = _HEADER.match(line)
        if header:
            current = header.group(1).lower()
            rest = header.group(2).strip().strip("*").strip()
            if current == "confidence":
                fields["confidence"] = _confidence(rest)
                current = None
            else:
                fields[current].extend(_items(rest))
            continue
        if current and _BULLET.match(line):  # a bulleted list under the header
            fields[current].extend(_items(_BULLET.sub("", line)))
            continue
        if line.strip():
            current = None
        body.append(line)
    return "\n".join(body).strip(), fields


def _confidence(raw: str) -> float | None:
    found = re.search(r"\d+(?:\.\d+)?", raw)
    if not found:
        return None
    value = float(found.group())
    if "%" in raw or value > 1:
        value /= 100
    return min(1.0, max(0.0, value))


def _items(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(";") if item.strip().lower() not in _NONE]


# --- signals (G2) --------------------------------------------------------------


@dataclass(frozen=True)
class Signal:
    name: str
    fired: bool
    value: Any
    limit: Any
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _call_signature(response: Any) -> tuple[tuple[str, str], ...]:
    calls = []
    for part in response.parts:
        if part.part_kind == "tool-call":
            try:
                args = json.dumps(part.args_as_dict(), sort_keys=True, ensure_ascii=False)
            except Exception:  # noqa: BLE001 - arguments that are not valid JSON
                args = str(part.args)
            calls.append((part.tool_name, args))
    return tuple(calls)


def repeated_call(messages: Sequence[Any]) -> tuple[int, tuple[tuple[str, str], ...]]:
    """How many times in a row the model has just made the same tool call(s).

    The count stops at the last user prompt: a new plan, an answer from the
    user or test feedback starts a new stretch.
    """
    count = 0
    last: tuple[tuple[str, str], ...] = ()
    for message in reversed(messages):
        if message.kind == "request":
            if any(part.part_kind == "user-prompt" for part in message.parts):
                break
            continue
        signature = _call_signature(message)
        if not signature:
            break  # a reply in text: not a tool call
        if last and signature != last:
            break
        last = signature
        count += 1
    return count, last


def check_before_request(messages: Sequence[Any]) -> None:
    """Called before each executor model request in `light` and `full`."""
    count, _ = repeated_call(messages)
    if count >= REPEAT_LIMIT:
        raise Stuck(f"the same tool call was made {count} times in a row")


def failure_signature(output: str) -> str:
    """A fingerprint of a failing test run that ignores timings."""
    steady = re.sub(r"\d+(?:\.\d+)?\s*(?:ms|s|sec|seconds?)\b", "", output)
    steady = re.sub(r"0x[0-9a-fA-F]+", "0x", steady)
    return hashlib.sha256(steady.strip().encode("utf-8", "replace")).hexdigest()[:16]


def signals(state: dict[str, Any], messages: Sequence[Any]) -> list[Signal]:
    """Every signal the Monitor looks at, fired or not, with its value."""
    found: list[Signal] = []

    count, last = repeated_call(messages)
    shown = "; ".join(f"{name} {args}" for name, args in last)
    found.append(Signal(
        "repeated_tool_call", count >= REPEAT_LIMIT, count, REPEAT_LIMIT,
        f"the same tool call was made {count} times in a row: {shown}" if count > 1 else
        "no tool call was repeated",
    ))

    replans = state.get("replans", 0)
    runs = [entry for entry in state.get("verify_log") or [] if entry.get("replans") == replans]
    same = 0
    for entry in reversed(runs):
        if entry["signature"] != runs[-1]["signature"] or entry["tree"] != runs[-1]["tree"]:
            break
        same += 1
    untouched = bool(runs) and runs[-1]["changes"] == state.get("workspace_changes", 0)
    found.append(Signal(
        "no_progress", same >= NO_PROGRESS_STEPS and untouched, same, NO_PROGRESS_STEPS,
        f"the tests failed the same way {same} times in a row and the workspace did not change"
        if same and untouched else
        "the workspace changed since the last test run" if runs else "no failing test run",
    ))

    steps = state.get("step_count", 0)
    retries = state.get("tool_retries", 0)
    found.append(Signal(
        "tool_retry_rate", False, round(retries / steps, 3) if steps else 0.0, None,
        f"{retries} tool retries in {steps} model steps (reported, not acted on in this phase)",
    ))

    for role, key in (("planner", "plan_assessment"), ("executor", "result_assessment")):
        confidence = (state.get(key) or {}).get("confidence")
        found.append(Signal(
            f"{role}_confidence", False, confidence, None,
            "self-reported; reported, not acted on until thresholds are calibrated"
            if confidence is not None else "the model reported no confidence",
        ))
    return found


# --- decisions (G3) ------------------------------------------------------------


def decide(state: dict[str, Any], messages: Sequence[Any], max_replans: int,
           escalation: dict[str, Any] | None = None) -> dict[str, Any]:
    """The Monitor's decision for the step that just ended.

    A stuck step is first sent back to the planner. When the replans are used
    up, the role is moved to a stronger model, if the mix and its guards have
    one and the escalation limit allows it (`escalation`: target, count, max,
    none_why). Otherwise the human is asked.
    """
    found = signals(state, messages)
    fired = [signal for signal in found if signal.fired]
    replans = state.get("replans", 0)
    decision = CONTINUE
    reason = "no signal fired"
    if fired:
        if replans < max_replans:
            decision = REPLAN
            reason = "a signal fired"
        elif escalation and escalation.get("target") is not None and escalation["count"] < escalation["max"]:
            decision = ESCALATE
            reason = (f"a signal fired, the replan limit ({max_replans}) is reached "
                      "and a stronger model is available")
        else:
            decision = ASK_HUMAN
            reason = f"a signal fired and the replan limit ({max_replans}) is reached"
            if escalation:
                if escalation.get("target") is None:
                    reason += f"; {escalation.get('none_why') or 'no stronger model is available'}"
                else:
                    reason += f"; the escalation limit ({escalation['max']}) is reached"
    return {
        "decision": decision,
        "reason": reason,
        "signals": [signal.as_dict() for signal in found],
        "findings": [signal.detail for signal in fired],
        "replans": replans,
        "max_replans": max_replans,
    }


def question_for(decision: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """The specific question put to the human, with the listed unknowns."""
    findings = decision["findings"]
    unknowns: list[str] = []
    for key in ("plan_assessment", "result_assessment"):
        for item in (state.get(key) or {}).get("unknowns") or []:
            if item not in unknowns:
                unknowns.append(item)
    plan = state.get("plan") or []
    text = (
        "The run is stuck: " + "; ".join(findings) + ". "
        f"It has already replanned {decision['replans']} time(s), which is the limit. "
        "How should it proceed? Say what to do differently, or stop the run."
    )
    return {"question": text, "findings": findings, "unknowns": unknowns, "plan": plan}


def replan_prompt(task: str, plan: list[str], findings: list[str]) -> str:
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(plan, start=1))
    found = "\n".join(f"- {item}" for item in findings)
    return (
        f"The plan below was being carried out for this task and the run got stuck.\n\n"
        f"Task:\n{task}\n\nPlan that got stuck:\n{steps}\n\nWhat the monitor found:\n{found}\n\n"
        "Write a new plan that takes a different approach to the part that got stuck."
    )


# --- context messages (A12) ----------------------------------------------------
#
# New information for a running agent goes in a message of its own after the
# conversation so far. The system prompt at index 0 is never changed.


def revised_plan_note(plan: list[str], findings: list[str]) -> str:
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(plan, start=1))
    found = "\n".join(f"- {item}" for item in findings)
    return (
        "[context: the plan was revised]\n"
        f"The monitor stopped the previous approach because:\n{found}\n\n"
        f"Revised plan:\n{steps}\n\nCarry out the revised plan. Do not repeat what was stopped."
    )


def escalation_note(findings: list[str], plan: list[str]) -> str:
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(plan, start=1))
    found = "\n".join(f"- {item}" for item in findings)
    return (
        "[context: the step was handed to another model]\n"
        f"The previous model got stuck:\n{found}\n\n"
        f"The plan:\n{steps}\n\nCarry on with the plan. Do not repeat what got stuck."
    )


# --- the critic of `full` (G6) ---------------------------------------------------

RISKY_KINDS = ("write", "shell", "memory_write")
_VERDICT = re.compile(r"^\s*\**\s*verdict\s*\**\s*[:=]\s*\**\s*(proceed|concern)\b", re.I | re.M)
_REASON = re.compile(r"^\s*\**\s*reason\s*\**\s*[:=]\s*(.+)$", re.I | re.M)


def critic_prompt(task: str, plan: list[str], calls: list[dict[str, Any]]) -> str:
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(plan, start=1)) or "(no plan)"
    actions = "\n".join(
        f"- {call['tool']} {json.dumps(call['args'], ensure_ascii=False, sort_keys=True)}" for call in calls)
    return (f"Task:\n{task}\n\nPlan:\n{steps}\n\nAction(s) about to run:\n{actions}\n\n"
            "Review the action(s).")


def parse_critic(text: str) -> dict[str, Any]:
    """The critic's verdict. A reply with no verdict in it is reported as unavailable, not as a pass."""
    verdict = _VERDICT.search(text or "")
    reason = _REASON.search(text or "")
    return {"verdict": verdict.group(1).lower() if verdict else "unavailable",
            "reason": reason.group(1).strip() if reason else ("" if verdict else "the critic gave no verdict")}


def answer_note(question: str, answer: str) -> str:
    return (
        "[context: answer from the user]\n"
        f"The run was paused with this question:\n{question}\n\n"
        f"The user's answer:\n{answer}\n\nContinue the task with this answer in mind."
    )
