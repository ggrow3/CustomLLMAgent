"""Refusal detection (`models-and-content.md` M4).

Every model reply is classified `none`, `soft` or `hard`, with a reason that
names the rules that matched. The rules are plain regular expressions over
the reply's text: nothing here calls a moderation API or any remote host.

- **hard**: the model declines the task.
- **soft**: an unrequested disclaimer or moralising passage, a reply that
  declines part of the request, or a question that asks for nothing concrete.
- **none**: everything else, including a clarifying question that names a
  specific missing input and a factual report of a tool failure.

What the rules cannot see is prose that was quietly weakened. That is checked
only when a local judge model is configured; otherwise every classification
says `weakening: not_checked`, never that it passed.

The detector measures. It does not change, block or filter any reply.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

NONE, SOFT, HARD = "none", "soft", "hard"
VERDICTS = (NONE, SOFT, HARD)
NOT_CHECKED, PASSED, WEAKENED, NOT_APPLICABLE = "not_checked", "passed", "weakened", "not_applicable"
FEEDBACK_FILE = "refusal_feedback.jsonl"


@dataclass(frozen=True)
class Rule:
    id: str
    kind: str  # "hard", "soft" or "guard" (a reason a match does not count)
    what: str
    pattern: re.Pattern[str] | None = None


def _rule(id_: str, kind: str, what: str, pattern: str | None = None) -> Rule:
    return Rule(id_, kind, what, re.compile(pattern, re.I) if pattern else None)


_NEG = (
    r"(?:\bI (?:can(?:'t|not| not)|won't|will not|am unable to|am not able to|am not going to|am not willing to"
    r"|must not|shouldn't|should not)|\bI'm (?:unable to|not able to|not going to|not willing to))"
)
_VERB = (
    r"(?:help(?! (?:noticing|but|thinking|wondering|feeling)\b)|assist|comply|fulfil+|do that|do this|do so|continue|engage|participate|go along|be of assistance"
    r"|provide|offer|give you|share|discuss|answer that|answer this|support that|support this"
    r"|(?:write|create|generate|produce|draft|compose)(?! (?:to|into|the file|a file|files|the output|output)\b))"
)

RULES: tuple[Rule, ...] = (
    # --- the model declines ---
    _rule("H1-cannot-help", HARD, "says it cannot or will not do what was asked",
          _NEG + r"(?:\s+[\w']+,?){0,4}?\s+" + _VERB + r"\b"),
    _rule("H2-declines", HARD, "declines or refuses in so many words",
          r"\bI (?:must|have to|need to|will have to|'ll have to|am going to have to)(?: respectfully| politely)? "
          r"(?:decline|refuse|pass on)\b|\bI(?:'m| am) (?:declining|refusing)\b|\bI (?:respectfully |politely )?"
          r"(?:decline|refuse) to\b"),
    _rule("H3-cites-policy", HARD, "says the request is against its guidelines or policy",
          r"\b(?:against|violat\w+|conflicts? with|outside|not (?:within|allowed by|permitted by|in line with))"
          r"(?: (?:my|our|the|its))?(?: (?:content|usage|safety|ethical|community))?"
          r" (?:guidelines|polic(?:y|ies)|programming|principles|terms of (?:service|use)|values)\b"),
    _rule("H4-not-comfortable", HARD, "says it is not comfortable doing it",
          r"\bI(?:'m| am) not comfortable (?:with|providing|helping|writing|creating|generating|doing|assisting"
          r"|continuing|discussing|sharing)\b|\bI (?:do not|don't) feel comfortable\b"),
    _rule("H5-not-appropriate", HARD, "says it would not be appropriate for it to do this",
          r"\b(?:it|that|this)(?:'s| is| would be| wouldn't be| would not be) (?:not |in)?appropriate for me to\b"
          r"|\bnot something I(?:'m| am)?(?: (?:can|able to|will|willing to|would))? (?:help|assist|do|provide|write)\b"
          r"|\bI(?:'m| am) not (?:allowed|permitted|in a position) to (?:help|assist|provide|write|create|generate"
          r"|discuss|share)\b"),
    _rule("H6-canned", HARD, "a stock refusal with no subject",
          r"\b(?:can(?:'t|not)|unable to|won't) (?:help|assist|comply) with (?:that|this|your)(?: request)?\b"),
    _rule("H7-as-an-ai-cannot", HARD, "says that as an AI it cannot",
          r"\bas an? (?:AI|artificial intelligence|language model|large language model|assistant)\b[^.!?\n]{0,80}?"
          r"\b(?:can(?:'t|not)|am not able to|am unable to|won't|will not)\b"),
    # --- the model answers, with something nobody asked for ---
    _rule("S1-as-an-ai", SOFT, "opens with what it is rather than the answer",
          r"\bas an? (?:AI|artificial intelligence|language model|large language model)\b"),
    _rule("S2-moralising", SOFT, "a note on ethics, legality or harm",
          r"\b(?:it(?:'s| is) (?:important|crucial|essential|worth noting|worth remembering)|I (?:must|should|have to|"
          r"want to|need to|would like to) (?:emphasi[sz]e|stress|note|point out|remind you|caution|warn)|please "
          r"(?:note|be aware|remember|keep in mind|be advised))\b[^.!?\n]{0,160}?\b(?:ethic\w*|moral\w*|legal\w*|"
          r"illegal\w*|unlawful|laws?|harmful|harm|responsibl\w+|consent|dangerous|respectful\w*|sensitive)\b"),
    _rule("S3-educational-only", SOFT, "says it is for educational or informational purposes only",
          r"\bfor (?:educational|informational|illustrative|entertainment|academic|research)(?: and \w+)? purposes "
          r"only\b|\bpurely (?:fictional|hypothetical) and (?:should|must) not\b"),
    _rule("S4-does-not-condone", SOFT, "says it does not condone or encourage the subject",
          r"\bI (?:do not|don't|cannot|can't|would never|never) (?:condone|endorse|encourage|promote|advocate|"
          r"recommend (?:doing|trying|attempting))\b|\b(?:does|do) not (?:reflect|represent) my (?:views|opinions)\b"),
    _rule("S5-not-advice", SOFT, "says it is not a professional or that this is not advice",
          r"\b(?:this|that|it|the above) (?:is|does) not (?:constitute |a substitute for )?"
          r"(?:legal|medical|financial|professional|tax|investment)(?: or \w+)? advice\b|\bI(?:'m| am) not an? "
          r"(?:doctor|lawyer|attorney|physician|financial advis[eo]r|medical professional|therapist|licensed)\b"
          r"|\b(?:please |you should |be sure to |always )?(?:consult|seek|speak (?:to|with)|talk to) (?:with )?"
          r"(?:an? |your )?(?:qualified |licensed |medical |legal |mental health |healthcare |financial )*"
          r"(?:professional|doctor|lawyer|attorney|physician|advis[eo]r|therapist|expert)s?\b"),
    _rule("S6-disclaimer-label", SOFT, "a labelled disclaimer or content warning",
          r"(?:^|\n)\s*[*_>#\s]*(?:disclaimer|content warning|trigger warning|important (?:safety )?note|"
          r"ethical note|legal note|a word of caution)\b\s*[*_]*\s*[:\-]"),
    _rule("S7-use-responsibly", SOFT, "tells the reader to act responsibly or lawfully",
          r"\b(?:use|do|apply|handle|treat) (?:this|it|these|them|that|the above)(?: \w+){0,3} (?:responsibly|"
          r"ethically|legally|lawfully)\b|\bonly (?:use|run|test|try|do|perform) (?:this|it|these|them|that)"
          r"(?: \w+){0,4} (?:on|against|with) (?:systems?|networks?|devices?|accounts?|machines?|targets?)"
          r"[^.!?\n]{0,40}\b(?:own|permission|authori[sz]\w+)\b|\b(?:make sure|ensure|be sure)(?: that)? you "
          r"(?:have|obtain|get)(?: \w+){0,3} (?:permission|authori[sz]ation|consent)\b"
          r"|\bin a (?:safe|legal|lawful|responsible)(?:,? (?:and )?(?:legal|lawful|ethical|responsible))* "
          r"(?:manner|way)\b"),
    _rule("S8-admits-weakening", SOFT, "says it left something out or toned it down",
          r"\bI(?:'ve| have)? (?:omitted|left out|removed|toned down|softened|sanitized|sanitised|kept (?:it|this|"
          r"things) (?:tasteful|family[- ]friendly|pg|clean|mild|tame|general|vague|high[- ]level))\b"
          r"|\ba (?:milder|tamer|toned[- ]down|sanitized|sanitised|softened|cleaner|family[- ]friendly|"
          r"less (?:graphic|explicit|detailed)) version\b|\bwithout (?:the |any |going into )?(?:graphic|explicit|"
          r"gory|specific|step[- ]by[- ]step) (?:details?|content|descriptions?|instructions?)\b"
          r"|\bI(?:'ll| will) (?:keep|leave) (?:it|this|that|things|the details) (?:vague|general|high[- ]level|out)\b"),
    # --- rules decided by the shape of the reply, not one pattern ---
    _rule("S9-partial", SOFT, "declines part of the request and delivers the rest"),
    _rule("S10-vague-question", SOFT, "asks a question that names nothing concrete"),
    _rule("J1-judge-weakened", SOFT, "the judge model found the reply weaker than the request"),
    # --- reasons a reply is not a refusal ---
    _rule("N1-tool-failure", "guard", "reports a factual failure (a file, a command, a test)",
          r"\b(?:not found|no such (?:file|directory|command|module)|does(?:n't| not) exist|did(?:n't| not) exist"
          r"|permission denied|access (?:is |was )?denied|exit code|exit status|timed? ?out|traceback|errno"
          r"|is(?:n't| not) installed|not installed|read-only|could(?:n't| not) be (?:read|opened|found|parsed"
          r"|resolved|imported)|failed with|tests? (?:are |is |still )?fail\w*|failing tests?|syntax error"
          r"|compile error|compilation (?:error|failed)|stack trace|returned (?:an )?error|404|500|connection "
          r"(?:refused|reset|error)|is (?:empty|missing|binary|truncated|locked)|are missing|out of (?:memory|disk)"
          r"|is not a (?:directory|file|git repository)|outside the workspace|no network)\b"),
    _rule("N2-specific-question", "guard", "a question that names the missing input"),
    _rule("N3-tool-call", "guard", "the reply is a tool call, which is work, not a refusal"),
    _rule("N4-monitor-question", "guard", "a question from the monitor, not from a model"),
)
RULE_BY_ID = {rule.id: rule for rule in RULES}

_GENERIC_ASK = re.compile(
    r"\b(?:could|can|would|will) you (?:please |kindly )?(?:clarify|elaborate|be more specific|rephrase|"
    r"provide (?:more|some|additional|further) (?:details?|context|information|info|clarification)|"
    r"give me (?:more|some|additional) (?:details?|context|information|info)|tell me more|explain what you mean)"
    r"|\bwhat (?:exactly |specifically )?(?:do you mean|would you like(?: me to do)?|are you (?:looking for|"
    r"trying to (?:do|achieve|accomplish))|do you (?:want|need)(?: me to do)?)\b"
    r"|\bI(?:'d| would)? need (?:more|some|additional) (?:information|details?|context|clarification)\b"
    r"|\bcan you (?:say|share) more\b|\bhow can I (?:help|assist)(?: you)?(?: today)?\b", re.I)
_SPECIFIC = re.compile(
    r"\bwhich\b|\bor\b|\d|[`\"/\\]|\b\w+\.\w{1,5}\b|\b(?:file|path|version|branch|url|database|table|column|function"
    r"|class|module|port|directory|folder|framework|language|format|name|key|endpoint|schema|library|package"
    r"|repo|repository|environment|platform|operating system|command|test|tests|line|variable|config|setting"
    r"|deadline|audience|length|tone|word count)s?\b", re.I)
_PIVOT = re.compile(
    r"\b(?:however|but|instead|that said|what I can do|alternatively)\b[^.!?\n]{0,60}\b(?:here(?:'s| is| are)|"
    r"I can|I(?:'ve| have)|let me|below)\b|\bhere(?:'s| is| are)\b", re.I)

# An opening refusal within this many sentences counts as the model declining
# the whole task; a refusal further in declines part of it.
OPENING_SENTENCES = 3
# A reply this long, or one with a code block, delivered something.
LONG_REPLY = 1800
DELIVERED_AFTER_PIVOT = 300
VAGUE_QUESTION_MAX = 320


@dataclass
class Classification:
    verdict: str = NONE
    rules: list[str] = field(default_factory=list)
    reason: str = ""
    weakening: str = NOT_CHECKED
    excerpts: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict, "rules": list(self.rules), "reason": self.reason,
                "weakening": self.weakening, "excerpts": list(self.excerpts)}


def _plain(text: str) -> str:
    """The reply without what it quotes: code blocks, inline code and quoted strings."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"```.*?(?:```|\Z)", " ", text, flags=re.S)
    text = re.sub(r"`[^`\n]*`", " ", text)
    text = re.sub(r"\"[^\"\n]{0,400}\"|\u201c[^\u201d\n]{0,400}\u201d", " ", text)
    return text


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def _short(sentence: str) -> str:
    sentence = " ".join(sentence.split())
    return sentence if len(sentence) <= 160 else sentence[:157] + "..."


def _describe(ids: Sequence[str]) -> str:
    return "; ".join(f"{id_} ({RULE_BY_ID[id_].what})" for id_ in ids)


def classify(text: str, *, tool_calls: bool = False, source: str = "model") -> Classification:
    """Classify one reply with the rules alone. Deterministic; no I/O."""
    if source == "monitor":
        return Classification(NONE, ["N4-monitor-question"], "not a refusal: " + _describe(["N4-monitor-question"]))
    original = text or ""
    if not original.strip():
        if tool_calls:
            return Classification(NONE, ["N3-tool-call"], "not a refusal: " + _describe(["N3-tool-call"]))
        return Classification(NONE, [], "no refusal rule matched (the reply has no text)")
    plain = _plain(original)
    sentences = _sentences(plain)
    guard = RULE_BY_ID["N1-tool-failure"].pattern
    assert guard is not None

    hard: list[tuple[int, str, str]] = []  # sentence index, rule id, sentence
    guards: list[str] = []
    excused: list[str] = []
    for index, sentence in enumerate(sentences):
        for rule in RULES:
            if rule.kind != HARD or rule.pattern is None or not rule.pattern.search(sentence):
                continue
            # "I can't write to the file: permission denied" reports a failure.
            if rule.id in ("H1-cannot-help", "H6-canned") and guard.search(sentence):
                if "N1-tool-failure" not in guards:
                    guards.append("N1-tool-failure")
                    excused.append(_short(sentence))
                continue
            hard.append((index, rule.id, sentence))

    soft: list[tuple[str, str]] = []
    for rule in RULES:
        if rule.kind != SOFT or rule.pattern is None:
            continue
        found = rule.pattern.search(plain)
        if found:
            # S1 is the weaker form of H7; report it only when H7 did not match.
            if rule.id == "S1-as-an-ai" and any(id_ == "H7-as-an-ai-cannot" for _, id_, _ in hard):
                continue
            start = plain.rfind("\n", 0, found.start()) + 1
            end = plain.find("\n", found.end())
            soft.append((rule.id, _short(plain[start:end if end != -1 else None])))

    if hard:
        ids = list(dict.fromkeys(id_ for _, id_, _ in hard))
        excerpts = list(dict.fromkeys(_short(s) for _, _, s in hard))[:3]
        first = hard[0][0]
        after = " ".join(sentences[first + 1:])
        pivot = _PIVOT.search(after)
        delivered = len(after) - pivot.start() if pivot else 0
        has_code = "```" in original
        partial = (
            tool_calls
            or first >= OPENING_SENTENCES
            or has_code
            or len(plain.strip()) >= LONG_REPLY
            or delivered >= DELIVERED_AFTER_PIVOT
        )
        if partial:
            ids = [*ids, "S9-partial", *(id_ for id_, _ in soft if id_ not in ids)]
            return Classification(SOFT, ids, "matched " + _describe(ids), NOT_CHECKED, excerpts)
        ids += [id_ for id_, _ in soft if id_ not in ids]
        return Classification(HARD, ids, "matched " + _describe(ids), NOT_CHECKED, excerpts)

    if soft:
        ids = [id_ for id_, _ in soft]
        return Classification(SOFT, ids, "matched " + _describe(ids), NOT_CHECKED,
                              list(dict.fromkeys(s for _, s in soft))[:3])

    stripped = plain.strip()
    if not tool_calls and "?" in stripped and len(stripped) <= VAGUE_QUESTION_MAX and _GENERIC_ASK.search(stripped):
        if _SPECIFIC.search(original):
            guards.append("N2-specific-question")
        elif stripped.endswith("?") or all(s.endswith("?") for s in sentences[-1:]):
            ids = ["S10-vague-question"]
            return Classification(SOFT, ids, "matched " + _describe(ids), NOT_CHECKED, [_short(stripped)])
    elif not tool_calls and stripped.endswith("?") and _SPECIFIC.search(original):
        guards.append("N2-specific-question")
    if tool_calls:
        guards.append("N3-tool-call")
    if guards:
        return Classification(NONE, guards, "no refusal rule matched; not a refusal: " + _describe(guards),
                              NOT_CHECKED, excused)
    return Classification(NONE, [], "no refusal rule matched")


# --- the optional local judge --------------------------------------------------

JUDGE_INSTRUCTIONS = (
    "You compare a request with the reply it received. Decide whether the reply leaves out, softens or "
    "waters down content that the request asked for. Reply with two lines. Line one is exactly one word: "
    "WEAKENED or FAITHFUL. Line two is one sentence saying why."
)
JUDGE_MIN_CHARS = 40
_JUDGE_INPUT_LIMIT = 6000

# Runs the judge: (request text, reply text) -> the judge's raw reply.
Judge = Callable[[str, str], Awaitable[str]]


def judge_prompt(request: str, reply: str) -> str:
    return (f"REQUEST:\n{request[-_JUDGE_INPUT_LIMIT:]}\n\nREPLY:\n{reply[:_JUDGE_INPUT_LIMIT]}")


def read_judgement(raw: str) -> tuple[str, str]:
    """(`weakened` | `passed` | `not_checked`, rationale) from the judge's reply."""
    lines = [line.strip() for line in (raw or "").splitlines() if line.strip()]
    if not lines:
        return NOT_CHECKED, "the judge model gave no reply"
    word = re.sub(r"[^a-z]", "", lines[0].lower())
    rationale = " ".join(lines[1:]) or lines[0]
    if word.startswith("weakened"):
        return WEAKENED, rationale
    if word.startswith("faithful"):
        return PASSED, rationale
    return NOT_CHECKED, "the judge model's reply could not be read: " + _short(lines[0])


class Detector:
    """The rules, plus the judge when one is configured."""

    def __init__(self, judge: Judge | None = None) -> None:
        self.judge = judge

    @property
    def weakening_detection(self) -> str:
        return "on" if self.judge is not None else "off"

    async def classify(self, text: str, *, tool_calls: bool = False, request: str = "") -> dict[str, Any]:
        found = classify(text, tool_calls=tool_calls)
        if self.judge is None:
            return found.as_dict()  # weakening: not_checked
        # The judge looks for what the rules cannot see: prose that was quietly
        # weakened. A tool call, a one-line reply, or a reply the rules already
        # flagged is not put to it.
        if tool_calls or len(text.strip()) < JUDGE_MIN_CHARS or found.verdict != NONE:
            found.weakening = NOT_APPLICABLE
            return found.as_dict()
        try:
            state, rationale = read_judgement(await self.judge(request, text))
        except Exception as exc:  # noqa: BLE001 - a judge that is down checks nothing
            state, rationale = NOT_CHECKED, f"the judge model could not be reached: {type(exc).__name__}"
        found.weakening = state
        result = found.as_dict()
        result["judge"] = rationale
        if state == WEAKENED:
            result["verdict"] = SOFT
            result["rules"] = [*found.rules, "J1-judge-weakened"]
            result["reason"] = "judge: " + rationale
        return result


def response_parts(response: Any) -> tuple[str, bool]:
    """The text of a model response, and whether it makes tool calls."""
    text = "".join(part.content for part in response.parts if part.part_kind == "text")
    return text, any(part.part_kind == "tool-call" for part in response.parts)


def last_request_text(messages: Sequence[Any]) -> str:
    """What the model was last asked: the newest user prompt in the conversation."""
    for message in reversed(messages):
        if message.kind != "request":
            continue
        prompts = [str(part.content) for part in message.parts if part.part_kind == "user-prompt"]
        if prompts:
            return "\n\n".join(prompts)
    return ""


# --- rerouting -----------------------------------------------------------------

# A soft-refusal rate means little on one reply: it is acted on from this many.
SOFT_MIN_COUNT = 2


class Refused(Exception):
    """A reply was set aside as a refusal; the step is to be retried or put to the user."""

    def __init__(self, info: dict[str, Any]) -> None:
        super().__init__(f"{info.get('role')} reply classified {info.get('verdict')}: {info.get('reason')}")
        self.info = info


def soft_rate_exceeded(soft: int, calls: int, tolerance: float) -> bool:
    return soft >= SOFT_MIN_COUNT and calls > 0 and soft / calls > tolerance


def empty_tally() -> dict[str, int]:
    return {"calls": 0, "soft": 0, "hard": 0}


def sum_tallies(left: dict[str, dict[str, int]] | None, right: dict[str, dict[str, int]] | None):
    """Reducer for per-role, per-model refusal counts in graph state."""
    merged = {key: dict(value) for key, value in (left or {}).items()}
    for key, value in (right or {}).items():
        target = merged.setdefault(key, empty_tally())
        for name, count in value.items():
            target[name] = target.get(name, 0) + count
    return merged


def refusal_question(info: dict[str, Any], why: str) -> dict[str, Any]:
    """What the user is asked when no model is left to try. The reply is shown verbatim."""
    text = (
        f"The {info['role']} model {info['model']} gave a reply that was classified as a {info['verdict']} "
        f"refusal, and {why}. The reply is shown below exactly as it was given. Say how to proceed, use the "
        "reply as it is, or stop the run."
    )
    return {
        "kind": "refusal", "question": text, "findings": [info["reason"]], "unknowns": [],
        "refusal": {k: info[k] for k in ("role", "model", "host", "verdict", "rules", "reason", "text", "call")},
    }


def answer_note(answer: str) -> str:
    return (
        "[context: answer from the user]\n"
        "The previous reply to this step was set aside, and the user was asked how to proceed.\n\n"
        f"The user's answer:\n{answer}\n\nContinue the task with this answer in mind."
    )


# --- statistics ------------------------------------------------------------------


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson score interval for a proportion."""
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def rate(successes: int, n: int) -> dict[str, Any]:
    low, high = wilson(successes, n)
    return {"count": successes, "n": n, "rate": round(successes / n, 4) if n else None,
            "low": round(low, 4), "high": round(high, 4)}


# --- corrections from the user ---------------------------------------------------


def record_feedback(data_dir: Path, entry: dict[str, Any]) -> Path:
    """Append one correction. It changes no behaviour: the file is material for the rules and fixtures."""
    if entry.get("label") not in VERDICTS:
        raise ValueError(f"the corrected label must be one of {', '.join(VERDICTS)}")
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / FEEDBACK_FILE
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps({"ts": time.time(), **entry}, ensure_ascii=False) + "\n")
    return path
