# Metacognition

## G1. Self-assessment

Planner and executor outputs carry typed fields:

- `confidence` (0 to 1)
- `assumptions: list[str]`
- `unknowns: list[str]`

Self-reported confidence is unreliable, especially on small models. It is one
signal among several and is checked against outcomes (G5).

## G2. The Monitor node

A `Monitor` node runs after each Execute step, each research branch and each
draft revision. It is deterministic code over state and makes no model calls.

Signals:

- the same tool call repeated,
- no workspace change, or the same test failures, across N steps,
- tool retry rate,
- executed steps diverging from the plan,
- citation verification failure rate,
- confidence below a per-model threshold,
- refusal classification (`models-and-content.md` M4).

## G3. Decisions

`continue | replan | reroute_model | escalate_model | ask_human | stop`

| Decision | Effect | Bound |
|---|---|---|
| `replan` | back to the planner with the monitor's findings | `MAX_REPLANS` |
| `reroute_model` | retry the step on the next ladder model (M5) | `MAX_REROUTES` |
| `escalate_model` | switch the role to the next stronger model the active mix and guards allow; if none, becomes `ask_human` | `MAX_ESCALATIONS` |
| `ask_human` | pause via the same `interrupt()` path as approvals, with a specific question and the listed unknowns | none |
| `stop` | end the run with a clear status | none |

No decision ever crosses a guard. When a bound is reached, the decision
becomes `ask_human`.

## G4. Lessons

- The post-run reflection node writes process lessons (what failed, what
  fixed it, which model) to the store under `(user_id, "lessons")`, tagged by
  mode and model. `RecallMemory` recalls them.
- The reflection agent sees run metadata and monitor decisions only. It never
  sees raw scraped or MCP content, so lessons are not tainted.
- Lessons that tell the agent to avoid a topic are rejected (M7).

## G5. Calibration

Each `confidence` is stored with its outcome (tests passed, claim verified,
draft accepted) per model. Thresholds are per model and configurable. A model
whose confidence does not track outcomes is flagged so its threshold can be
ignored.

## G6. Modes

| Mode | Self-assessment | Monitor | Extra model calls |
|---|---|---|---|
| `off` | no | absent from the graph | none |
| `light` (default) | yes | yes | none |
| `full` | yes | yes | a critic call before risky steps |

Refusal detection and rerouting are not part of metacognition. With `off`
they still run, inline in the node. All metacognition calls count toward the
step and cost limits.
