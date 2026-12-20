"""Check that every Done ID has a test (`core.md` C7, step 2).

    python scripts/trace.py N

Fails if any Done ID in phases 1..N (for example `P01-D03`) has no test
function carrying that ID in its name (`test_p01_d03_...`).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_DONE_ID = re.compile(r"\*\*(P(\d{2})-D(\d{2}))\b")
_TEST_DEF = re.compile(r"^\s*(?:async\s+)?def\s+(test_\w+)", re.MULTILINE)


def done_ids(spec_dir: Path, phase: int) -> list[str]:
    """Done IDs defined by phases 1..phase, in order."""
    ids: list[str] = []
    for number in range(1, phase + 1):
        path = spec_dir / "phases" / f"phase-{number:02d}.md"
        if not path.is_file():
            raise FileNotFoundError(f"missing phase file: {path}")
        for match in _DONE_ID.finditer(path.read_text(encoding="utf-8")):
            if int(match.group(2)) == number and match.group(1) not in ids:
                ids.append(match.group(1))
    return ids


def test_names(tests_dir: Path) -> list[str]:
    names: list[str] = []
    for path in sorted(tests_dir.rglob("test_*.py")):
        names.extend(_TEST_DEF.findall(path.read_text(encoding="utf-8")))
    return names


def trace(spec_dir: Path, tests_dir: Path, phase: int) -> dict[str, list[str]]:
    """Map each Done ID to the tests that carry it."""
    names = test_names(tests_dir)
    table: dict[str, list[str]] = {}
    for done_id in done_ids(spec_dir, phase):
        tag = done_id.lower().replace("-", "_") + "_"
        table[done_id] = [name for name in names if tag in name + "_"]
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", type=int)
    parser.add_argument("--spec-dir", type=Path, default=ROOT / "spec")
    parser.add_argument("--tests-dir", type=Path, default=ROOT / "tests")
    parser.add_argument("--table", action="store_true", help="print the ID-to-test table")
    args = parser.parse_args(argv)

    table = trace(args.spec_dir, args.tests_dir, args.phase)
    if not table:
        print(f"trace: no Done IDs found for phases 1..{args.phase}")
        return 1
    if args.table:
        for done_id, names in table.items():
            print(f"{done_id}  {', '.join(names) or '(no test)'}")
    missing = [done_id for done_id, names in table.items() if not names]
    if missing:
        print(f"trace: {len(missing)} Done ID(s) have no test: {', '.join(missing)}")
        return 1
    print(f"trace: all {len(table)} Done IDs in phases 1..{args.phase} have a test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
