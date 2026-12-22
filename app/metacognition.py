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

# What a level is made of, and what a run can add. Each can be switched per run;
# the level gives the defaults (G6, G7).
FEATURES = ("assess", "monitor", "critic", "lessons",
            "predict", "ledger", "confidence", "retrospective", "sources")
# The ones a level switches on. The rest are extras: off at every level until a run asks.
LEVEL_FEATURES = ("assess", "monitor", "critic", "lessons")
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
    "predict": ("Predict, then compare",
                "The executor says what it expects before a tool call and whether the result matched. "
                "Two surprises in a row send the work back to the planner."),
    "ledger": ("Assumption ledger",
               "Each assumption and unknown from the plan is tracked through the run and marked "
               "confirmed, contradicted, resolved or still open."),
    "confidence": ("Act on low confidence",
                   "When reported confidence is below the threshold, the Monitor replans, then asks you. "
                   "Skipped for a model whose confidence does not track its results."),
    "retrospective": ("Retrospective",
                      "After the run, a short review: what worked, what did not, what to do differently. "
                      "One extra model call per run."),
    "sources": ("Files used",
                "Lists every workspace file the run read, searched or changed, with a link to where."),
}
# The features that cost model calls of their own.
EXTRA_CALLS = ("critic", "retrospective")
# A feature that only works with another one on.
REQUIRES = {"ledger": ("assess",), "confidence": ("assess", "monitor")}
# Where each feature comes from in this repository: the section of the
# specification that defines it and the files that implement it.
# tests/extras/test_metacognition_extras.py checks that every one exists.
_SPEC = "spec/metacognition.md"
SOURCES = {
    "assess": (f"{_SPEC} G1", ("app/metacognition.py", "app/agents/coding.py", "app/policy.py")),
    "monitor": (f"{_SPEC} G2, G3", ("app/metacognition.py", "app/graphs/coding.py")),
    "critic": (f"{_SPEC} G6", ("app/agents/reflection.py", "app/graphs/coding.py")),
    "lessons": (f"{_SPEC} G4", ("app/graphs/common.py", "app/memory.py")),
    "predict": (f"{_SPEC} G7", ("app/metacognition.py", "app/graphs/coding.py")),
    "ledger": (f"{_SPEC} G7", ("app/metacognition.py", "app/graphs/coding.py")),
    "confidence": (f"{_SPEC} G5, G7", ("app/metacognition.py", "app/calibration.py", "app/graphs/coding.py")),
    "retrospective": (f"{_SPEC} G7", ("app/agents/reflection.py", "app/graphs/common.py")),
    "sources": (f"{_SPEC} G7", ("app/metacognition.py", "app/server/app.py")),
}


# Published work each feature's idea is closest to. The specification's G1 to G6 did not cite
# these; they are listed so a reader can follow the idea to its source. Each entry was checked
# against arXiv or Crossref (title, authors, year) when it was added.
def _paper(title: str, authors: str, year: int, url: str) -> dict[str, Any]:
    return {"title": title, "authors": authors, "year": year, "url": url}


_CALIBRATION = _paper("On Calibration of Modern Neural Networks", "Guo, Pleiss, Sun and Weinberger", 2017,
                      "https://arxiv.org/abs/1706.04599")
_KNOW = _paper("Language Models (Mostly) Know What They Know", "Kadavath and others", 2022,
               "https://arxiv.org/abs/2207.05221")
_UNCERTAINTY = _paper(
    "Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs",
    "Xiong and others", 2023, "https://arxiv.org/abs/2306.13063")
_REFLEXION = _paper("Reflexion: Language Agents with Verbal Reinforcement Learning", "Shinn and others", 2023,
                    "https://arxiv.org/abs/2303.11366")
RESEARCH: dict[str, tuple[dict[str, Any], ...]] = {
    "assess": (_KNOW, _UNCERTAINTY),
    "monitor": (
        _paper("Metacognition and cognitive monitoring: A new area of cognitive-developmental inquiry",
               "Flavell", 1979, "https://doi.org/10.1037/0003-066X.34.10.906"),
        _paper("Metamemory: A Theoretical Framework and New Findings", "Nelson and Narens", 1990,
               "https://doi.org/10.1016/S0079-7421(08)60053-5"),
    ),
    "critic": (_paper("Self-Refine: Iterative Refinement with Self-Feedback", "Madaan and others", 2023,
                      "https://arxiv.org/abs/2303.17651"),),
    "lessons": (_REFLEXION,),
    "predict": (_paper("Predictive coding in the visual cortex: a functional interpretation of some "
                       "extra-classical receptive-field effects", "Rao and Ballard", 1999,
                       "https://doi.org/10.1038/4580"),),
    "ledger": (_paper("Magentic-One: A Generalist Multi-Agent System for Solving Complex Tasks",
                      "Fourney and others", 2024, "https://arxiv.org/abs/2411.04468"),),
    "confidence": (_CALIBRATION, _UNCERTAINTY),
    "retrospective": (_REFLEXION,),
    "sources": (),  # bookkeeping: no study behind it
}


def defaults(level: str) -> dict[str, bool]:
    """The features a level switches on. The extras are off at every level."""
    on = level != "off"
    chosen = {name: False for name in FEATURES}
    return chosen | {"assess": on, "monitor": on, "critic": level == "full", "lessons": on}


def available(level: str) -> dict[str, bool]:
    """Which features a run can switch on. With `off` the graph has no Monitor node (G6),
    so neither it nor a feature that needs it can run."""
    no_monitor = level == "off"
    return {name: not (no_monitor and (name == "monitor" or "monitor" in REQUIRES.get(name, ())))
            for name in FEATURES}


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
    for name, needs in REQUIRES.items():
        missing = [need for need in needs if chosen[name] and not chosen[need]]
        if missing:
            raise ValueError(f"metacognition: {name} needs {' and '.join(missing)} to be on")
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
             "default": base[name], "available": can[name], "extra_calls": name in EXTRA_CALLS,
             "group": "level" if name in LEVEL_FEATURES else "extra",
             "requires": list(REQUIRES.get(name, ())),
             "source": {"spec": SOURCES[name][0], "code": list(SOURCES[name][1])},
             "research": [dict(paper) for paper in RESEARCH[name]]}
            for name in FEATURES]


# --- where each feature is in the graph ----------------------------------------

# The nodes that exist for a feature, and the nodes of each mode it works inside.
GRAPH_NODES = {"monitor": ("Monitor",), "lessons": ("Reflect",), "retrospective": ("Reflect",)}
GRAPH_INSIDE = {
    "coding": {
        "assess": ("Plan", "Execute"), "critic": ("Execute",), "predict": ("Execute", "Monitor"),
        "ledger": ("Plan", "Execute"), "confidence": ("Plan", "Monitor"),
    },
}
GRAPH_NOTES = {
    "confidence": "Adds the path from Plan to Monitor: a doubted plan is looked at before the first step.",
    "sources": "Not in the graph: it is read from the run's tool calls afterwards.",
    "lessons": "With lessons and the retrospective both off, Reflect is passed through and calls no model.",
    "retrospective": "With lessons and the retrospective both off, Reflect is passed through and calls no model.",
}


def how_to_switch_off(name: str, level: str) -> str:
    """What a person does to run without this feature."""
    one_run = (f'For one run: its switch on the New run form, or "metacognition": {{"{name}": false}} '
               "when starting the run through the API.")
    if not defaults(level)[name]:
        why = ("an extra: it is off until a run switches it on" if name not in LEVEL_FEATURES else
               f"off at this server's level ({level})")
        return f"Already off unless a run switches it on ({why}). A run keeps its choice; start a new run without it."
    every = "For every run: start the server with --metacognition off."
    if name == "monitor":
        every += " That also takes the Monitor node out of the graph."
    return f"{one_run} {every} A run that has started keeps its choice."


def graph_parts(level: str, mode: str, drawn: Sequence[str]) -> list[dict[str, Any]]:
    """For each feature: what it adds to this mode's graph, where it comes from, and how to switch it off.

    `drawn`: the nodes of the graph as this server builds it.
    """
    parts = []
    for feature in feature_list(level):
        name = feature["id"]
        parts.append({
            "id": name, "label": feature["label"], "source": feature["source"], "default": feature["default"],
            "research": feature["research"],
            "available": feature["available"],
            "nodes": [node for node in GRAPH_NODES.get(name, ()) if node in drawn],
            "inside": [node for node in GRAPH_INSIDE.get(mode, {}).get(name, ()) if node in drawn],
            "note": GRAPH_NOTES.get(name, ""),
            "how_off": how_to_switch_off(name, level),
        })
    return parts


# --- predict, then compare (G7) ------------------------------------------------

# Two surprises in a row mean the model's picture of the work is wrong.
SURPRISE_LIMIT = 2

PREDICT_INSTRUCTIONS = (
    " With each tool call, also write one line `Expect: <what you expect the call to show or change>`."
    " After a tool result, begin your next reply with one line: `Outcome: as expected` or"
    " `Outcome: surprised - <what was different>`."
)
LEDGER_INSTRUCTIONS = (
    " You may be given a list of assumptions and unknowns with ids such as A1 and U1. Check them as"
    " you work. In your final reply, add one line `Ledger: <id> <status>; <id> <status> - <note>; ...`"
    " where the status of an assumption is confirmed or contradicted and the status of an unknown is"
    " resolved, with the answer as the note. Leave out an id you could not check. If you were given"
    " no such list, write no Ledger line."
)

_MARK = r"^[ \t]*(?:[-*\u2022][ \t]*)?\**[ \t]*"
_EXPECT = re.compile(_MARK + r"expect(?:ation|ed|s)?[ \t]*\**[ \t]*[:=][ \t]*\**[ \t]*(.+?)[ \t]*$", re.I | re.M)
_OUTCOME = re.compile(
    _MARK + r"outcome[ \t]*\**[ \t]*[:=][ \t]*\**[ \t]*(as[ \t]+expected|surprised)\b\**[ \t]*[-:,.\u2013\u2014]*[ \t]*(.*?)[ \t]*$",
    re.I | re.M)
_LEDGER = re.compile(_MARK + r"ledger[ \t]*\**[ \t]*[:=][ \t]*(.*?)[ \t]*$", re.I | re.M)
_LEDGER_ENTRY = re.compile(
    r"^\**\(?([AU]\d+)\)?\**[ \t]*[:=]?[ \t]*(confirmed|contradicted|resolved)\b[ \t]*[-:,.\u2013\u2014]*[ \t]*(.*)$", re.I)
AS_EXPECTED, SURPRISED = "as expected", "surprised"


def executor_extras(features: dict[str, bool]) -> str:
    """What a run's extras add to the executor's instructions. Fixed for the life of the run."""
    return (PREDICT_INSTRUCTIONS if features.get("predict") else "") + (
        LEDGER_INSTRUCTIONS if features.get("ledger") else "")


def strip_extras(text: str) -> str:
    """A reply without its Expect, Outcome and Ledger lines. They are records, not the result."""
    kept = [line for line in text.splitlines()
            if not (_EXPECT.match(line) or _OUTCOME.match(line) or _LEDGER.match(line))]
    cleaned = "\n".join(kept).strip()
    return cleaned or text.strip()


def read_expectation(text: str) -> dict[str, Any]:
    """The Expect and Outcome lines of one reply. A line the model left out is None: nothing is inferred."""
    expect = _EXPECT.search(text)
    outcome = _OUTCOME.search(text)
    said = None
    if outcome:
        said = AS_EXPECTED if outcome.group(1).lower().startswith("as") else SURPRISED
    return {"expect": expect.group(1).strip() if expect else None, "outcome": said,
            "why": outcome.group(2).strip() if outcome else ""}


def record_expectations(records: list[dict[str, Any]], replies: Sequence[tuple[str, list[str]]],
                        replans: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Add what a step's replies said to the run's expectations.

    `replies`: (text, names of the tools called) for each model reply, oldest
    first. An Outcome line closes the newest expectation still open. Returns
    the new list and the events to report.
    """
    records = [dict(record) for record in records]
    events: list[dict[str, Any]] = []
    for text, tools in replies:
        said = read_expectation(text)
        waiting = next((r for r in reversed(records) if r["outcome"] is None and not r.get("closed")), None)
        if waiting is not None:
            # The reply after a tool result: it says how the result compared, or it does not.
            waiting["outcome"] = said["outcome"]
            waiting["why"] = said["why"]
            waiting["closed"] = True
            events.append({"phase": "outcome", **{k: waiting[k] for k in ("expect", "tools", "outcome", "why")}})
        if tools:
            made = {"expect": said["expect"], "tools": list(tools), "outcome": None, "why": "",
                    "closed": False, "replans": replans}
            records.append(made)
            events.append({"phase": "expect", "expect": made["expect"], "tools": made["tools"]})
    return records, events


def surprise_streak(records: Sequence[dict[str, Any]], replans: int) -> int:
    """How many stated outcomes in a row, up to the newest, were surprises under the current plan."""
    streak = 0
    for record in reversed(records):
        if record.get("replans") != replans or record.get("outcome") is None:
            if record.get("replans") != replans:
                break
            continue
        if record["outcome"] != SURPRISED:
            break
        streak += 1
    return streak


def expectation_tally(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    stated = [r for r in records if r.get("expect")]
    return {"calls": len(records), "stated": len(stated),
            "as_expected": sum(1 for r in records if r.get("outcome") == AS_EXPECTED),
            "surprised": sum(1 for r in records if r.get("outcome") == SURPRISED)}


# --- the assumption ledger (G7) ------------------------------------------------

OPEN = "open"


def ledger_entries(assessment: dict[str, Any] | None, existing: Sequence[dict[str, Any]],
                   replans: int) -> list[dict[str, Any]]:
    """The ledger with a plan's assumptions (A1, A2, ...) and unknowns (U1, ...) added."""
    entries = [dict(entry) for entry in existing]
    known = {(entry["kind"], entry["text"]) for entry in entries}
    for kind, letter, key in (("assumption", "A", "assumptions"), ("unknown", "U", "unknowns")):
        count = sum(1 for entry in entries if entry["kind"] == kind)
        for item in (assessment or {}).get(key) or []:
            if (kind, item) in known:
                continue
            count += 1
            known.add((kind, item))
            entries.append({"id": f"{letter}{count}", "kind": kind, "text": item, "status": OPEN,
                            "note": "", "replans": replans})
    return entries


def ledger_note(entries: Sequence[dict[str, Any]]) -> str:
    """The open entries, for the executor. It goes in a message of its own, never at index 0."""
    waiting = [entry for entry in entries if entry["status"] == OPEN]
    if not waiting:
        return ""
    lines = "\n".join(f"{entry['id']} ({entry['kind']}): {entry['text']}" for entry in waiting)
    return "Assumptions and unknowns to check as you work:\n" + lines


def parse_ledger(text: str) -> dict[str, tuple[str, str]]:
    """id -> (status, note) from a reply's Ledger line. An entry that cannot be read is left out."""
    marks: dict[str, tuple[str, str]] = {}
    for line in _LEDGER.finditer(text):
        for piece in line.group(1).split(";"):
            entry = _LEDGER_ENTRY.match(piece.strip())
            if entry:
                marks[entry.group(1).upper()] = (entry.group(2).lower(), entry.group(3).strip())
    return marks


def apply_ledger(entries: Sequence[dict[str, Any]], marks: dict[str, tuple[str, str]]) -> list[dict[str, Any]]:
    """The ledger with the model's marks taken in. An unknown is resolved; an assumption is
    confirmed or contradicted. A mark of the wrong kind, or for no entry, is ignored."""
    allowed = {"assumption": ("confirmed", "contradicted"), "unknown": ("resolved",)}
    updated = []
    for entry in entries:
        entry = dict(entry)
        status, note = marks.get(entry["id"], (None, ""))
        if status in allowed[entry["kind"]]:
            entry["status"], entry["note"] = status, note
        updated.append(entry)
    return updated


# --- acting on confidence (G5, G7) ---------------------------------------------


def confidence_key(role: str, state: dict[str, Any]) -> str:
    """What a confidence was reported about: this plan, or this result. Acted on once each."""
    if role == "planner":
        # Replans are counted per prompt, so a follow-up's plans get keys of their own.
        turn = state.get("turn") or 1
        return f"planner:{state.get('replans', 0)}" + (f":turn{turn}" if turn > 1 else "")
    return "executor:" + hashlib.sha256(str(state.get("result") or "").encode("utf-8")).hexdigest()[:12]


# The longest retrospective that is kept.
RETROSPECTIVE_LIMIT = 2000


# --- files used (G7) -----------------------------------------------------------

_FILE_TOOLS = {"read_file": "reads", "search": "searches", "write_file": "writes", "apply_patch": "writes"}


def files_used(events: Sequence[Any]) -> list[dict[str, Any]]:
    """The workspace files a run read, searched or changed, from its tool calls, in first-use order.

    `events`: objects with `id`, `type` and `data`. A search is counted against the path it was
    given (a directory, or `.` for the whole workspace).
    """
    rows: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.type != "tool_call":
            continue
        column = _FILE_TOOLS.get(event.data.get("tool"))
        path = (event.data.get("args") or {}).get("path")
        if column is None or not isinstance(path, str) or not path:
            continue
        row = rows.setdefault(path, {"path": path, "reads": 0, "searches": 0, "writes": 0,
                                     "first_event": event.id})
        row[column] += 1
    return list(rows.values())

# The same tool call this many times in a row means the model is looping.
REPEAT_LIMIT = 3
# The same test failures this many times in a row, with no change to the
# workspace, means the fixes are not working.
NO_PROGRESS_STEPS = 2

CONTINUE, REPLAN, ASK_HUMAN, STOP = "continue", "replan", "ask_human", "stop"
ESCALATE = "escalate_model"  # move a stalled role to a stronger model of the mix (G3)
PROCEED = "proceed"  # the Monitor looked at a plan before any step and found nothing: carry it out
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


def signals(state: dict[str, Any], messages: Sequence[Any],
            checks: dict[str, Any] | None = None) -> list[Signal]:
    """Every signal the Monitor looks at, fired or not, with its value.

    `checks`: what this run's extras add (G7). `predict`: count surprises.
    `confidence`: act on a confidence below `threshold`, unless the role's
    model is in `flagged` (its confidence does not track outcomes, G5).
    """
    checks = checks or {}
    found: list[Signal] = []

    count, last = repeated_call(messages)
    shown = "; ".join(f"{name} {args}" for name, args in last)
    found.append(Signal(
        "repeated_tool_call", count >= REPEAT_LIMIT, count, REPEAT_LIMIT,
        f"the same tool call was made {count} times in a row: {shown}" if count > 1 else
        "no tool call was repeated",
    ))

    replans = state.get("replans", 0)
    runs = [entry for entry in state.get("verify_log") or []
            if entry.get("replans") == replans and entry.get("turn", 1) == (state.get("turn") or 1)]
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

    acting = bool(checks.get("confidence"))
    threshold = checks.get("threshold")
    for role, key in (("planner", "plan_assessment"), ("executor", "result_assessment")):
        confidence = (state.get(key) or {}).get("confidence")
        if not acting:
            found.append(Signal(
                f"{role}_confidence", False, confidence, None,
                "self-reported; reported, not acted on until thresholds are calibrated"
                if confidence is not None else "the model reported no confidence",
            ))
            continue
        fired, detail = False, "the model reported no confidence"
        if confidence is not None:
            if (checks.get("flagged") or {}).get(role):
                detail = ("not acted on: this model's confidence has not tracked its results "
                          "(see the calibration chart)")
            elif confidence >= threshold:
                detail = f"at or above the threshold ({threshold:g})"
            elif confidence_key(role, state) in (state.get("confidence_acted") or []):
                detail = f"below the threshold ({threshold:g}); already acted on"
            else:
                fired = True
                what = "its plan" if role == "planner" else "its result"
                detail = (f"the {role} reported confidence {confidence:g} in {what}, "
                          f"below the threshold ({threshold:g})")
        found.append(Signal(f"{role}_confidence", fired, confidence, threshold, detail))

    if checks.get("predict"):
        streak = surprise_streak(state.get("expectations") or [], replans)
        found.append(Signal(
            "surprises", streak >= SURPRISE_LIMIT, streak, SURPRISE_LIMIT,
            f"the last {streak} tool results were not what the executor said it expected" if streak else
            "no result surprised the executor",
        ))
    return found


# --- decisions (G3) ------------------------------------------------------------


def decide(state: dict[str, Any], messages: Sequence[Any], max_replans: int,
           escalation: dict[str, Any] | None = None, checks: dict[str, Any] | None = None) -> dict[str, Any]:
    """The Monitor's decision for the step that just ended.

    A stuck step is first sent back to the planner. When the replans are used
    up, the role is moved to a stronger model, if the mix and its guards have
    one and the escalation limit allows it (`escalation`: target, count, max,
    none_why). Otherwise the human is asked.
    """
    found = signals(state, messages, checks)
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


def earlier_requests(turns: list[dict[str, Any]]) -> str:
    return "\n".join(f"{t.get('turn')}. {t.get('task')} (ended: {t.get('status')})" for t in turns)


def follow_up_prompt(task: str, turns: list[dict[str, Any]]) -> str:
    """What the planner is asked on a follow-up. It has its earlier plans in its history."""
    return (
        "[follow-up request]\n"
        "The earlier work on this thread has ended, and what it wrote is still in the workspace.\n"
        f"Earlier requests:\n{earlier_requests(turns)}\n\n"
        f"New request:\n{task}\n\n"
        "Plan only what the new request asks for. Do not plan work that is already done."
    )


def follow_up_note(task: str, plan: list[str]) -> str:
    """What the executor is told on a follow-up, in a message of its own after its earlier conversation."""
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(plan, start=1))
    return (
        "[context: a follow-up request]\n"
        "Your earlier work on this thread has ended. Its files are still in the workspace.\n\n"
        f"New request:\n{task}\n\nPlan:\n{steps}\n\nCarry out the plan for the new request."
    )


def full_question(task: str, turns: list[dict[str, Any]]) -> str:
    """A research question with the questions asked before it on the same thread."""
    if not turns:
        return task
    asked = "\n".join(f"- {t.get('task')}" for t in turns)
    return f"Earlier questions on this thread:\n{asked}\n\nFollow-up question:\n{task}"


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
