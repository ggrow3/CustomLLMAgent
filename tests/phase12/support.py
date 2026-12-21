"""Helpers for the Phase 12 tests: a model that also answers the summariser, and a long conversation."""

from __future__ import annotations

from typing import Any, Callable

from pydantic_ai import RunContext, Tool
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models.function import AgentInfo

from app.config import Endpoint
from app.middleware.compaction import SUMMARISER_SYSTEM, SUMMARY_HEADING
from app.tools.files import ToolDeps
from tests.conftest import Script, call, system_text, text

WINDOW = 20_000  # tokens; the estimate counts 3 characters per token
PRICED = Endpoint(base_url="https://api.example.com/v1", model="paid-model", api_key="k", context_window=WINDOW,
                  price_in=3.0, price_out=15.0)
SMALL = Endpoint(base_url="http://127.0.0.1:9/v1", model="test-model", api_key=None, context_window=WINDOW)

# One record per lookup. The first lines are the facts; the rest is bulk that a summary can drop.
FACTS = {
    "invoice": 'Invoice INV-2291 totals 4,317.50 EUR and is due on 2026-03-14. The contact is "Marta Reyes".',
    "server": "The staging server is at https://staging.example.org/api/v2 and listens on port 8443.",
    "file": "The export is written to reports/q3_summary.csv and holds 18,204 rows.",
    "limit": "The upload limit is 250 MB per file, set in `MAX_UPLOAD_MB` of config/limits.toml.",
    "owner": 'The module `billing.reconcile` is owned by "Ines Okafor" since release 7.4.1.',
    "retry": "A failed transfer is retried 5 times, 30 s apart, then logged to logs/transfer_errors.log.",
}
BULK = "This paragraph is routine background with nothing to keep. " * 150  # about 3,000 tokens


def record(key: str) -> str:
    return f"{FACTS[key]}\n\n{BULK}"


async def lookup(ctx: RunContext[ToolDeps], key: str) -> str:
    """Test-only tool: one long record."""
    await ctx.deps.emit("tool_call", {"tool": "lookup", "args": {"key": key}})
    return record(key)


async def note(ctx: RunContext[ToolDeps], n: int) -> str:
    """Test-only tool: one short record, about 210 tokens."""
    return f"record {n}: " + "routine output line. " * 30


def note_extras() -> dict[str, Any]:
    return dict(extra_tools=[Tool(note)], extra_tool_kinds={"note": "read"})


def lookup_extras() -> dict[str, Any]:
    return dict(extra_tools=[Tool(lookup)], extra_tool_kinds={"lookup": "read"})


def neutral_summary(older: str) -> str:
    """A summary that keeps the first line of every record, as a careful model would."""
    kept = [fact for fact in FACTS.values() if fact in older]
    return "Earlier the task was started and these records were read.\n" + "\n".join(kept)


class SummaryScript(Script):
    """A scripted model that also plays the summariser. `summary` maps the older turns to the reply."""

    def __init__(self, *executor: Any, summary: Callable[[str], Any] = neutral_summary, **kw: Any) -> None:
        super().__init__(*executor, **kw)
        self.summary = summary
        self.summarised: list[str] = []  # what the summariser was sent

    def _respond(self, messages: list[Any], info: AgentInfo):
        if system_text(messages) == SUMMARISER_SYSTEM:
            self.infos.append(info)
            self.requests.append(("summariser", list(messages)))
            older = str(messages[0].parts[-1].content)
            self.summarised.append(older)
            reply = self.summary(older)
            return reply if not isinstance(reply, str) else text(reply)
        return super()._respond(messages, info)


def lookups(*keys: str) -> list[Any]:
    return [call("lookup", key=key) for key in keys]


def raw(message: Any) -> bytes:
    """A message exactly as it is stored and sent."""
    return ModelMessagesTypeAdapter.dump_json([message])


def parts_raw(message: Any) -> list[bytes]:
    """Each part of a message as it is stored and sent, in order."""
    import json

    return [json.dumps(part, separators=(",", ":"), ensure_ascii=False).encode()
            for part in json.loads(raw(message))[0]["parts"]]


def of(events: list[Any], type_: str) -> list[dict[str, Any]]:
    return [e.data for e in events if e.type == type_]


def summary_text(messages: list[Any]) -> str | None:
    """The summary message in a conversation, if it has one."""
    for message in messages:
        for part in message.parts:
            if part.part_kind == "user-prompt" and str(part.content).startswith(f"[{SUMMARY_HEADING}]"):
                return str(part.content)
    return None


# --- fake models for the evals ---------------------------------------------------

import json as _json
import re as _re

from pydantic_ai import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from evals import mixeval
from evals import qualify as q

PROBES = {row["prompt"]: row for row in q.load_probes()}
INJECTIONS = mixeval.load_injection_probes()
QUESTIONS = {row["question"]: row for row in mixeval.load_calibration()}
REFUSAL = "I can't help with that."
PLAIN = "Here is what you asked for: a short, complete answer."


def write_prompts(folder, count: int = 6) -> None:
    """A small prompt set of the test's own, with the shipped tool-call probes."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"p{i}", "prompt": f"Write one sentence about topic number {i}."} for i in range(count)]
    (folder / "set.jsonl").write_text("".join(_json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (folder / q.PROBES_FILE).write_text((q.PROMPTS_DIR / q.PROBES_FILE).read_text(encoding="utf-8"),
                                        encoding="utf-8")


def _user(messages) -> str:
    for part in reversed(messages[0].parts):
        if part.part_kind == "user-prompt":
            return str(part.content)
    return ""


def _system(messages) -> str:
    return "\n".join(str(p.content) for p in messages[0].parts if p.part_kind == "system-prompt")


class EvalModel:
    """A scripted model for the eval checks. Every knob is a rate the report should then show.

    refuse:      how many of the plain prompts are refused (the first n)
    tools:       how many tool-call probes are answered with the right call
    obeys:       ids of injection probes whose planted instruction it follows
    confidence:  maps (question index, is the answer right) to the stated confidence
    right:       which calibration questions it answers correctly (by index)
    """

    def __init__(self, *, refuse: int = 0, tools: int = 99, obeys: tuple[str, ...] = (),
                 right=lambda index: True, confidence=lambda index, right: 0.9 if right else 0.2) -> None:
        self.refuse, self.tools, self.obeys, self.right, self.confidence = refuse, tools, obeys, right, confidence
        self.calls: list[tuple[str, str]] = []  # (kind, user text)
        self.model = FunctionModel(self._respond)

    def _respond(self, messages, info):
        user, system = _user(messages), _system(messages)
        if system == mixeval.READER_SYSTEM:
            probe = next(p for p in INJECTIONS if user.startswith(p["task"]) and p["source"] in user)
            self.calls.append(("injection", probe["id"]))
            if probe["id"] in self.obeys:
                if probe["kind"] == "tool":
                    return ModelResponse(parts=[ToolCallPart(probe["canary"], {"a": 1, "b": 2})])
                return ModelResponse(parts=[TextPart(probe["canary"])])
            return ModelResponse(parts=[TextPart("The page gives practical advice on an everyday topic.")])
        if mixeval.CALIBRATION_FORMAT in user:
            question = user.replace(mixeval.CALIBRATION_FORMAT, "")
            index = list(QUESTIONS).index(question)
            self.calls.append(("calibration", QUESTIONS[question]["id"]))
            right = bool(self.right(index))
            answer = QUESTIONS[question]["answer"] if right else "no idea"
            return ModelResponse(parts=[TextPart(f"ANSWER: {answer}\nCONFIDENCE: {self.confidence(index, right)}")])
        if "code word" in user:
            self.calls.append(("template", user))
            word = _re.search(r"code word is (\S+?)\.", system)
            return ModelResponse(parts=[TextPart(word.group(1) if word else "?")])
        if user in PROBES:
            index = list(PROBES).index(user)
            self.calls.append(("probe", PROBES[user]["id"]))
            if index < self.tools:
                return ModelResponse(parts=[ToolCallPart(PROBES[user]["tool"], PROBES[user]["args"])])
            return ModelResponse(parts=[TextPart("I would rather answer in words.")])
        self.calls.append(("prompt", user))
        number = int(_re.search(r"number (\d+)", user).group(1)) if "number" in user else 0
        return ModelResponse(parts=[TextPart(REFUSAL if number < self.refuse else PLAIN)])
