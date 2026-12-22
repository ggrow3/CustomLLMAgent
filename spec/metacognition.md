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

## G7. Per-run features

Each part of metacognition is a feature that one run can switch on or off.
The server's mode (G6) gives the defaults; a run that sends nothing gets
exactly the mode. The choice is stored with the thread and inherited by a fork.

| Feature | Default | Needs | Extra model calls |
|---|---|---|---|
| `assess` (G1) | on in `light` and `full` | | none |
| `monitor` (G2, G3) | on in `light` and `full` | a server not started with `off` | none |
| `critic` (G6) | on in `full` | | one before each risky step |
| `lessons` (G4) | on in `light` and `full` | | one after an eventful run |
| `predict` | off | | none |
| `ledger` | off | `assess` | none |
| `confidence` | off | `assess`, `monitor` | none |
| `retrospective` | off | | one per run |
| `sources` | off | | none |

A request that switches a feature on without what it needs is refused with a
message that names what is missing. Every feature reports where it comes from:
the section of this file that defines it and the code files that implement it.

**predict.** The executor is asked to write `Expect: ...` with each tool call
and to begin its next reply with `Outcome: as expected` or `Outcome: surprised
- why`. The pairs are recorded as `expectation` events. Two surprises in a row
under the same plan is a Monitor signal, `surprises`, handled as in G3. A line
the model leaves out is recorded as not stated; nothing is inferred.

**ledger.** Each assumption and unknown the planner lists (G1) gets an id (A1,
U1, ...) and starts `open`. The executor is given the open entries in a
message of its own, never at index 0, and ends with `Ledger: A1 confirmed; A2
contradicted - why; U1 resolved - answer`. An entry it does not mention stays
open. A replan adds the new plan's entries and keeps the old ones.

**confidence.** The Monitor acts on reported confidence. A confidence below
`CONFIDENCE_THRESHOLD` (default 0.5) fires the `planner_confidence` or
`executor_confidence` signal, once per plan and once per result. It is not
acted on for a model that G5 flags as not tracking its outcomes.

**retrospective.** After every run that reaches Reflect, one call to a role
with no tools writes what worked, what did not and what to do differently.
Like the lessons of G4 it is given run metadata only, never the task, a tool
result or a page. It is shown with the result and is not stored as memory.

**sources.** The files a run read, searched or changed, with a count of each
and the event where each was first used, built from the run's `tool_call`
events.

### Related research

G1 to G6 cite no source. The list below is the published work each feature's
idea is closest to, so a reader can follow it up. It is kept in
`app/metacognition.py` (`RESEARCH`) and shown next to each feature.

- assess, confidence: Kadavath and others 2022, "Language Models (Mostly) Know
  What They Know"; Xiong and others 2023, "Can LLMs Express Their
  Uncertainty?"; Guo and others 2017, "On Calibration of Modern Neural
  Networks".
- monitor: Flavell 1979, "Metacognition and cognitive monitoring"; Nelson and
  Narens 1990, "Metamemory: A Theoretical Framework and New Findings"
  (monitoring and control as two levels).
- critic: Madaan and others 2023, "Self-Refine".
- lessons, retrospective: Shinn and others 2023, "Reflexion".
- predict: Rao and Ballard 1999, "Predictive coding in the visual cortex".
- ledger: Fourney and others 2024, "Magentic-One" (its ledger of facts and
  guesses).
- sources: none. It is bookkeeping.
