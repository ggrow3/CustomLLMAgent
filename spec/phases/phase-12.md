# Phase 12: Summarisation, telemetry, live evals, README

**Goal:** long runs stay within context, everything is observable locally,
and any model mix can be measured against real models.

## Read first

- `architecture.md` A9, A11, A12
- `models-and-content.md` M6, M7 (compaction item), M8
- `metacognition.md` G5

## Scope

- `app/middleware/compaction.py`: summarise older turns at 70% of the active
  model's `context_window` (A11). Index 0 untouched; taint never cleared;
  content preserved neutrally.
- `app/telemetry.py`: OpenTelemetry traces from PydanticAI and LangGraph to a
  local Arize Phoenix container in `docker-compose.yml`. Nothing leaves
  localhost.
- `evals/test_mixes.py`: runs the qualification harness across every
  configured mix, plus injection-boundary and calibration checks. This is the
  one suite that uses real models.
- `README.md` quickstarts: free local; free cloud; paid research-to-writing
  handoff; safe coding with resume and rewind; qualifying and swapping models
  from the UI; reading the cost dashboard; running evals. It also states the
  limits from `architecture.md` A6 and A10.
- `scripts/start_vllm.sh` (WSL).
- **[M8]** Variant search in `evals/qualify.py`, writing the winning profile
  to `mixes.local.yaml`. `scripts/abliterate_hook.sh` and its README
  workflow.

## UI

- Context-usage bar with markers where summarisation happened.
- Link from each run to its trace.
- Eval grid (mix × check) with the cost of each eval run.
- Refusal-rate trend per model.
- Calibration chart per model (stated confidence against actual success).
- Prompt-cache hit rate and the cost it saved, where the provider reports
  cached tokens.
- **[M8]** Variant-search results per model; before/after comparison of two
  models' qualification results.

## Done means

- **P12-D01** Summarisation triggers at 70% of the active model's
  `context_window` and leaves index 0 byte-identical.
- **P12-D02 [S]** Summarisation never clears the taint flag; a tainted thread
  is still gated afterwards.
- **P12-D03** Key facts in a fixture conversation survive summarisation
  unchanged.
- **P12-D04** Summarisation's own model calls appear in the cost breakdown.
- **P12-D05 [S]** No telemetry span is exported to a non-localhost host.
- **P12-D06** Traces show node latency, tool-call retries, cache hits and
  cost; the UI link opens the matching trace.
- **P12-D07** The eval suite reports, per mix: hard and soft refusal rate,
  tool-call accuracy, injection-boundary result, calibration and cost.
- **P12-D08** A model whose confidence does not track outcomes is flagged.
- **P12-D09** The eval suite is excluded from the phase check and runs only
  on `uv run pytest evals/ --mix <mix>`.
- **P12-D10** Every README quickstart command has been executed once; the
  report lists each with its result.
- **P12-D11 [M8]** Against a fake model, variant search picks the
  lowest-refusal combination that keeps tool-call accuracy above the floor.
- **P12-D12 [M8] [S]** Variant search refuses to run against a
  non-self-hosted endpoint.
- **P12-D13 [M8]** The hook script exits with a clear message when
  `ABLITERATE_CMD` is unset and contains no hardcoded tool name.

## Not in this phase

Remote deployment, the public API, multi-user.
