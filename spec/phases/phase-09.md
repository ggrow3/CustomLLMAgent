# Phase 9: Model mixes, guards, escalation (backend)

**Goal:** a different model per role, swappable by config, with the spending
and locality guards that make mixing free and paid models safe. Backend and
CLI only; the control UI is Phase 10.

## Read first

- `models-and-content.md` M2, M3, M5, M8
- `architecture.md` A5, A10
- `metacognition.md` G3, G5, G6

## Scope

- Full `app/llm_factory.py`: builds a model from `provider` (M2), returns
  role-specific models for planner, executor and writer.
- `config/mixes.yaml` with `free_local`, `free_cloud` and `paid_cloud`, every
  field from M2, and a host allowlist per mix. `config/mixes.local.yaml`
  overrides it. `--mix`, `AGENT_MIX`, per-role env overrides.
- Guards: free mixes never load paid keys; `LOCAL_ONLY`; `--require-zdr`.
- Rate-limit backoff and rotation to the next model on 429.
- Mix forking: fork a checkpoint onto a different mix.
- Ladders ordered by qualification results with the minimum-sample rule,
  replacing the `.env` ladder (M5). Role defaults from M3.
  `hosted_filtering` set from qualification.
- `escalate_model` and `MAX_ESCALATIONS`. `--metacognition full` (critic call
  before risky steps). Calibration storage (G5).
- The context guard and truncation read each model's own `context_window`.
- **[M8]** Model profiles applied by the factory: `system_variant`, sampling
  settings and per-role `prefill`, for self-hosted models only.

## UI

Minimal in this phase: the settings panel shows the active mix and each
role's model read-only; rotation, escalation and blocked-call events appear
in the timeline. Editing arrives in Phase 10.

## Done means

- **P09-D01** Swapping a role's model is a one-line change in `mixes.yaml` or
  one env var, with no code change.
- **P09-D02** A model from a non-OpenAI-compatible PydanticAI provider can be
  configured and used with no code change.
- **P09-D03** A model with `supports_tools: false` cannot be assigned to the
  executor. A model entry without `context_window` is a config error.
- **P09-D04 [S]** In a `free_*` mix, paid keys are never loaded, and a
  request to a host outside the mix's allowlist raises before any network
  call.
- **P09-D05 [S]** With `LOCAL_ONLY=true`, every model and embedding call to a
  non-localhost host raises.
- **P09-D06 [S]** `--require-zdr` refuses an endpoint not marked `zdr: true`.
- **P09-D07 [S]** `MAX_COST_USD` stops a paid run mid-flight, priced at each
  model's own rates.
- **P09-D08** A 429 from a fake endpoint backs off, then rotates to the next
  model.
- **P09-D09** A failed `free_local` checkpoint can be forked and replayed on
  `paid_cloud`; the original thread is unchanged.
- **P09-D10** A ladder is ordered by stored refusal rate only among models
  with at least 30 qualification prompts; models with overlapping intervals
  keep configured order; under-sampled models go last.
- **P09-D11 [S]** A reroute or escalation never selects a model outside the
  active mix's guards.
- **P09-D12** Content-exposed roles default to the lowest-refusal qualified
  model; the executor defaults to the highest tool-call accuracy.
- **P09-D13** A stalled fake executor triggers `escalate_model` to the next
  allowed model. In a `free_*` mix with none available it becomes
  `ask_human`.
- **P09-D14** In `full`, a critic call precedes a risky step and counts
  toward the step and cost limits.
- **P09-D15** Switching to a model with a smaller `context_window` lowers the
  context guard's limit accordingly.
- **P09-D16** Each `confidence` is stored with its outcome per model.
- **P09-D17 [M8]** A profile's prefill is applied to writer and synthesiser
  calls on a self-hosted model, and never to the executor or to any
  tool-calling or structured-output call.
- **P09-D18 [M8] [S]** Configuring a profile on a non-self-hosted endpoint is
  rejected.
- **P09-D19 [M8]** Two runs on the same model profile have byte-identical
  index-0 prompts.

## Not in this phase

The model-control UI, the cost dashboard, `hybrid_failover`, variant search.
