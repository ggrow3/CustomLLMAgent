# Phase 5: Metacognition (self-assessment and the Monitor)

**Goal:** the agent notices when it is stuck and changes course or asks,
instead of looping until a limit.

## Read first

- `metacognition.md` G1–G3, G6
- `architecture.md` A2, A3

## Scope

- `app/metacognition.py`.
- Self-assessment fields on planner and executor outputs (G1).
- `Monitor` node inserted after Execute in the Coding graph (G2), with loop
  detection and no-progress detection.
- Decisions `continue`, `replan`, `ask_human`, `stop` (G3). `MAX_REPLANS`.
- `--metacognition off|light`. (`full` arrives in Phase 9.)

## UI

- The plan's confidence, assumptions and unknowns in the approval panel.
- Monitor decisions as timeline events.
- Replan counter against its limit.
- `ask_human` questions answered from the same panel as approvals, and
  listed in the Inbox.
- Inspector: a monitor decision shows the signals that fired and their
  values.

## Done means

- **P05-D01** Every Phase 1–4 test passes with the Monitor node in the graph.
- **P05-D02** A fake model that repeats the same tool call three times
  triggers `replan`.
- **P05-D03** The same test failures across N steps with no workspace change
  trigger `replan`.
- **P05-D04** Reaching `MAX_REPLANS` triggers `ask_human` and the run pauses.
- **P05-D05** Answering an `ask_human` question resumes the run with the
  answer placed in the context message, not at index 0.
- **P05-D06** With `--metacognition off`, the Monitor node is absent from the
  compiled graph and from the drawing, and outputs carry no self-assessment
  fields.
- **P05-D07** In `light`, the Monitor makes no model call (asserted by call
  count).
- **P05-D08** The UI shows the self-assessment fields, the monitor decisions
  and the replan counter. Selecting a monitor decision shows the signals
  that fired. A pending `ask_human` appears in the Inbox.
- **P05-D09** Screenshots of a replan and an `ask_human` question are saved
  to `tests/ui/screenshots/phase05/`.

## Not in this phase

Refusal handling, `reroute_model`, `escalate_model`, the critic call,
lessons, calibration.
