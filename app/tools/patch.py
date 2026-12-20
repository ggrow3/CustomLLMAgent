"""Apply a unified diff to one file's text."""

from __future__ import annotations

import re

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(Exception):
    """The diff is malformed or does not apply to the file."""


def _parse_hunks(diff: str) -> list[tuple[int, list[str], list[str]]]:
    """Return hunks as (old_start, old_lines, new_lines), line endings stripped."""
    hunks: list[tuple[int, list[str], list[str]]] = []
    current: tuple[int, list[str], list[str]] | None = None
    for raw in diff.splitlines():
        if raw.startswith("@@"):
            match = _HUNK.match(raw)
            if not match:
                raise PatchError(f"malformed hunk header: {raw!r}")
            current = (int(match.group(1)), [], [])
            hunks.append(current)
            continue
        if current is None:
            # File headers ("--- a/x", "+++ b/x", "diff --git ...") come first.
            continue
        if raw.startswith("\\"):  # "\ No newline at end of file"
            continue
        tag, text = (raw[0], raw[1:]) if raw else (" ", "")
        if tag == " ":
            current[1].append(text)
            current[2].append(text)
        elif tag == "-":
            current[1].append(text)
        elif tag == "+":
            current[2].append(text)
        else:
            raise PatchError(f"unexpected line in hunk: {raw!r}")
    if not hunks:
        raise PatchError("the diff contains no hunks (expected lines starting with '@@')")
    return hunks


def _find(lines: list[str], block: list[str], expected: int, floor: int) -> int:
    """Where `block` occurs in `lines`: at `expected` if it matches there,
    otherwise at its single other occurrence at or after `floor`."""
    if not block:
        return min(max(expected, floor), len(lines))
    if 0 <= expected <= len(lines) - len(block) and lines[expected : expected + len(block)] == block:
        return expected
    matches = [
        i for i in range(floor, len(lines) - len(block) + 1) if lines[i : i + len(block)] == block
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise PatchError("a hunk's context does not match the file")
    raise PatchError("a hunk's context matches the file in more than one place")


def apply_unified_diff(original: str, diff: str) -> str:
    """Apply `diff` to `original` and return the new text.

    The file's line-ending style (LF or CRLF) and trailing newline are kept.
    """
    newline = "\r\n" if "\r\n" in original else "\n"
    had_trailing_newline = original.endswith(("\n", "\r\n")) or original == ""
    lines = original.splitlines()

    offset = 0
    floor = 0
    for old_start, old_block, new_block in _parse_hunks(diff):
        expected = max(old_start - 1, 0) + offset
        at = _find(lines, old_block, expected, floor)
        lines[at : at + len(old_block)] = new_block
        offset = at + len(new_block) - (max(old_start - 1, 0) + len(old_block))
        floor = at + len(new_block)

    text = newline.join(lines)
    if lines and had_trailing_newline:
        text += newline
    return text
