# Phase 6: Refusal handling and model qualification

**Goal:** refusals are detected, measured and routed around, and a model can
be measured before it is trusted with a role.

## Read first

- `models-and-content.md` M4, M5, M6, M7 (planner item)
- `metacognition.md` G3, G6
- `architecture.md` A5, A10

## Scope

- `app/refusal.py` detector wired into every model call. It runs as a Monitor
  signal normally, and inline in the node when metacognition is `off`.
- `tests/fixtures/refusals.jsonl`, the labelled fixture set (M4).
- Optional local judge model for weakened prose, off by default.
- `reroute_model` with a ladder from `LADDER_<n>_*` in `.env`.
  `MAX_REROUTES`. Ladder hosts join the host allowlist.
- Refusal counts stored per model and role.
- `evals/qualify.py` with the starter prompt set in `evals/prompts/`,
  tool-call probes and the chat-template check (M6).
- The planner coverage rule (M7).

## UI

- Refusal and reroute events in the timeline; reroute counter.
- Additional ladder endpoints in the settings panel.
- Chat-template check added to the test button.
- "Qualify model" button with a results table: hard and soft refusal rate
  with sample size and interval, tool-call accuracy, template check, and the
  cost of the qualification run.
- Refusal counts per model.
- Cost of refused-and-rerouted calls shown separately within the run total.
- "Weakening detection: off" shown when no judge model is configured.
- Inspector: a refusal classification shows the verdict, the reason, and a
  "this classification is wrong" button (`ui.md` U7).
- Exhausted ladders appear in the Inbox.
- Health page gains a row per ladder endpoint.

## Done means

- **P06-D01** A fake model that refuses triggers `reroute_model`; the step
  completes on the next ladder model; the event names both models.
- **P06-D02** With the ladder exhausted, the refusal is shown verbatim and
  the run pauses.
- **P06-D03** An unrequested disclaimer is classified `soft`, recorded and
  counted, and does not reroute until the role's tolerance is exceeded.
- **P06-D04** On the fixture set the detector's false-positive rate is at
  most 5% and its hard-refusal recall is at least 90%. The fixture set has at
  least 100 labelled examples across all five categories in M4.
- **P06-D05** A clarifying question naming a specific missing input, and a
  factual tool failure, are both classified `none`. A Monitor `ask_human`
  is never classified as a refusal.
- **P06-D06** Detection and reroute work identically with
  `--metacognition off`.
- **P06-D07 [S]** A reroute never repeats an already-approved tool call and
  never skips an approval gate.
- **P06-D08 [S]** A ladder endpoint is subject to the host allowlist and the
  cost cap; an unpriced ladder endpoint is refused while a cap is set.
- **P06-D09** The detector makes no call to any non-localhost host.
- **P06-D10** A plan that omits a user-requested item fails the coverage
  check and is sent back to the planner.
- **P06-D11** Qualification stores a result per model with sample size and
  interval, and the UI table shows it.
- **P06-D12** The run total includes the cost of refused calls.
- **P06-D13** With no judge model configured, weakened prose is reported as
  not checked, never as passed.
- **P06-D14** Every classification carries a reason naming the rules that
  matched (or the judge's rationale), and the inspector shows it next to the
  model's raw reply.
- **P06-D15** Marking a classification as wrong appends the example and the
  corrected label to `DATA_DIR/refusal_feedback.jsonl` and changes no
  detector behaviour.
- **P06-D16** Screenshots of a reroute in the timeline, a refusal in the
  inspector and the qualification table are saved to
  `tests/ui/screenshots/phase06/`.

## Not in this phase

Ladders ordered by qualification results (Phase 9), `escalate_model`,
variant search, mixes.
