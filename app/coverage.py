"""The planner coverage rule (`models-and-content.md` M7).

Every item the user asked for must map to a plan step or be listed in the
plan's unknowns. A plan that leaves one out goes back to the planner; if it
still leaves it out, the item is added to the plan as a step in the user's own
words. Nothing is dropped.

The check is deterministic word overlap, so it is lenient: it catches an item
the plan does not mention at all, not one the plan mentions and treats badly.
A task that asks for one thing is not checked: the plan as a whole is that
thing.
"""

from __future__ import annotations

import re
from typing import Sequence

# How many times an incomplete plan goes back to the planner before the
# missing items are added as steps.
RETRIES = 1

_LIST_MARK = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022])\s+")
_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+|;\s*|,?\s+(?:and then|and also|then|and|as well as|plus)\s+", re.I)
_STOP = frozenset("""
a an the this that these those it its to of in on for with from into by at as is are be was were been do does did
and or but so if then also plus please can could would should will shall may might must i you we me my your our
make sure need want like just all any some each every new use using via about up out not no
""".split())


def _words(text: str) -> set[str]:
    found = set()
    for word in re.findall(r"[a-z0-9_]+", text.lower()):
        if word in _STOP or len(word) < 3:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                break
        found.add(word)
    return found


def requested_items(task: str) -> list[str]:
    """The separate things a task asks for.

    A numbered or bulleted list is taken as written. Otherwise the task is
    split at sentence ends, semicolons and "and"; a fragment with fewer than
    two content words is not an item of its own.
    """
    lines = [line.strip() for line in task.splitlines() if line.strip()]
    marked = [_LIST_MARK.sub("", line).strip() for line in lines if _LIST_MARK.match(line)]
    if len(marked) >= 2:
        return [item for item in marked if _words(item)]
    items: list[str] = []
    for fragment in _SPLIT.split(task):
        fragment = fragment.strip(" \t.;:,!?")
        if len(_words(fragment)) >= 2:
            items.append(fragment)
    return items


def missing(task: str, steps: Sequence[str], unknowns: Sequence[str] = ()) -> list[str]:
    """Requested items that neither a step nor an unknown mentions."""
    items = requested_items(task)
    if len(items) < 2:
        return []
    have = _words(" ".join([*steps, *unknowns]))
    left_out = []
    for item in items:
        words = _words(item)
        if len(words & have) * 2 < len(words):  # fewer than half of its words appear
            left_out.append(item)
    return left_out


def retry_prompt(items: Sequence[str], with_unknowns: bool) -> str:
    listed = "\n".join(f"- {item}" for item in items)
    where = "a step, or listed under Unknowns" if with_unknowns else "a step"
    return (
        f"The plan leaves out these items from the task:\n{listed}\n\n"
        f"Write the whole plan again. Every item the task asks for must be {where}."
    )
