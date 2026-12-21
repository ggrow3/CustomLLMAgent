"""A thread's drafts directory (`core.md` C6, `phase-08.md`).

Writing mode writes versioned drafts (`v1.md`, `v2.md`, ...) and nothing
else. Every path goes through `Drafts.path`, which accepts only a version
file name and resolves it inside the thread's own drafts directory.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from app.workspace import PathEscape, atomic_write_bytes, resolve_inside

_NAME = re.compile(r"^v([1-9]\d{0,5})\.md$")


class DraftError(Exception):
    """A draft could not be read or written."""


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'’-]+\b", text))


class Drafts:
    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, name: str) -> Path:
        """The file for a version name, or DraftError. Nothing else can be named."""
        if not isinstance(name, str) or not _NAME.match(name):
            raise DraftError(f"not a draft name: {name!r} (drafts are named v1.md, v2.md, ...)")
        try:
            return resolve_inside(self.root, name)
        except PathEscape as exc:
            raise DraftError(str(exc)) from exc

    @staticmethod
    def name(version: Any) -> str:
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise DraftError(f"not a draft version: {version!r}")
        return f"v{version}.md"

    def versions(self) -> list[int]:
        if not self.root.is_dir():
            return []
        found = [int(m.group(1)) for m in map(_NAME.match, (p.name for p in self.root.iterdir())) if m]
        return sorted(found)

    def read(self, version: Any) -> str:
        return self.read_name(self.name(version))

    def read_name(self, name: str) -> str:
        target = self.path(name)
        if not target.is_file():
            raise DraftError(f"no draft {name}")
        return target.read_bytes().decode("utf-8")

    def write(self, version: Any, text: str) -> Path:
        return self.write_name(self.name(version), text)

    def write_name(self, name: str, text: str) -> Path:
        target = self.path(name)
        atomic_write_bytes(target, text.encode("utf-8"))
        return target

    def diff(self, a: int, b: int) -> str:
        """A unified diff from version a to version b."""
        old, new = self.read(a), self.read(b)
        lines = difflib.unified_diff(
            old.splitlines(), new.splitlines(), self.name(a), self.name(b), lineterm="", n=2)
        return "\n".join(lines) or f"{self.name(a)} and {self.name(b)} are the same"

    def side_by_side(self, a: int, b: int) -> list[dict[str, Any]]:
        """Rows for a two-column view: {kind, left, right} with kind same|changed|removed|added."""
        old, new = self.read(a).splitlines(), self.read(b).splitlines()
        rows: list[dict[str, Any]] = []
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
            if op == "equal":
                rows += [{"kind": "same", "left": line, "right": line} for line in old[i1:i2]]
                continue
            left, right = old[i1:i2], new[j1:j2]
            for n in range(max(len(left), len(right))):
                l = left[n] if n < len(left) else None
                r = right[n] if n < len(right) else None
                rows.append({"kind": "changed" if l is not None and r is not None else
                             "removed" if r is None else "added", "left": l, "right": r})
        return rows
