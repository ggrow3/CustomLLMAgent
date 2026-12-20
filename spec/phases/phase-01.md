# Phase 1: Skeleton, Coding graph, approval gate (CLI only)

**Goal:** a Coding run that proposes file changes, pauses for approval,
survives a process restart, and cannot overspend. No Docker, no UI.

## Read first

- `core.md` (all)
- `architecture.md` A1–A5, A6 (Workspaces only), A8, A9, A10, A11, A12
- `models-and-content.md` M1, M2 (single-endpoint part)

## Scope

- Repository layout, `pyproject.toml`, `.env.example`, config loading.
- `scripts/check.ps1` and `scripts/trace.py` (`core.md` C7).
- `app/main.py` CLI with `--mode coding`, `--safety safe`, `--thread-id`,
  `--user-id`, `--resume`, `--content-policy open`.
- SQLite checkpointer under `DATA_DIR`.
- `app/state.py` with every field and reducer in A2, including the taint
  flag and `history_schema`.
- `app/events.py` event stream, persisted, with live CLI output.
- Coding graph: `RecallMemory → Plan → Execute ⇄ ApprovalGate →
  TestAndVerify → Reflect`.
- File tools confined to the thread's workspace: read, write, apply a unified
  diff, search (ripgrep if on PATH, otherwise a pure-Python search with the
  same interface), and `read_log`.
- `app/safety.py`: the `safe` tier, the approval decision function (tier ×
  tool kind × taint), step and retry limits.
- `app/costs.py`: three cost states and `MAX_COST_USD` enforcement (A5).
- `app/llm_factory.py`, minimal: one OpenAI-compatible endpoint from `.env`
  for all roles, behind the host-allowlist transport (A10).
- `app/policy.py` with the `open` policy.
- Tool-output truncation and the context guard (A11).

## Placeholder nodes allowed in this phase

- `RecallMemory` and `Reflect`: pass-through until Phase 8.
- `TestAndVerify`: pass-through until Phase 2 (there is no shell yet).

## Done means

- **P01-D01 [S]** A proposed file write pauses the run. The file does not
  exist on disk until approval.
- **P01-D02 [S]** Kill the process at the pause, then `--resume`: the exact
  stored call executes, with no model call before it executes.
- **P01-D03** Reject and edit both work from the CLI prompt; an edited call
  executes as edited.
- **P01-D04** Exceeding `MAX_STEPS` or `MAX_TOOL_RETRIES` ends the run with a
  clear status.
- **P01-D05 [S]** `MAX_COST_USD` stops the run before the call that would
  exceed it. With a cap set, a call whose cost is `unknown` is refused.
- **P01-D06 [S]** File tools reject absolute paths, `..` traversal and
  symlinks that leave the thread's workspace.
- **P01-D07 [S]** A model request to any host other than the configured
  endpoint's raises before any network call.
- **P01-D08 [S]** After a tool result marked untrusted (a test-only tool),
  `tainted_by_untrusted` is true and stays true, and `taint_sources` records
  the source. Two parallel state updates, one true and one false, merge to
  true.
- **P01-D09** In `open`, the assembled system prompt contains only role and
  tool instructions.
- **P01-D10** Pointing `.env` at an OpenAI-compatible endpoint (a local fake
  HTTP server in the test) runs the Coding graph with no code change.
- **P01-D11** The CLI prints every node transition, tool call and approval
  request, a tokens-and-cost line per model call, and a run total. A test
  asserts the full event sequence for one run.
- **P01-D12** Cost is a dollar amount when prices are set, `local` for a
  localhost endpoint, and `unknown` for a remote endpoint without prices. It
  is never $0 in the last case.
- **P01-D13** An oversized tool output is truncated in state with a pointer;
  `read_log` returns the full text.
- **P01-D14** Message history round-trips through a checkpoint as a string.
  State contains no `ModelMessage` objects. A mismatched `history_schema`
  raises an error naming both versions.
- **P01-D15** A request that would exceed `CONTEXT_WINDOW` is not sent; the
  run pauses with status `context_full`.
- **P01-D16** `scripts/trace.py` fails when a Done ID has no matching test,
  and passes when all do.
- **P01-D17** `--safety sandboxed`, `--safety autonomous`, `--ui` and other
  later-phase flags are rejected with "not available yet".
- **P01-D18** Every approval-request event carries the reason the call was
  gated, and the CLI prints it.
- **P01-D19** File writes are atomic: an interrupted write leaves either the
  old file or the new one, never a partial file.

## Not in this phase

Shell, sandbox, snapshots, rewind, fork, UI, Monitor, self-assessment,
refusal handling, memory, other modes, mixes.
