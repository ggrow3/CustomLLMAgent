# Phase 10: UI model control and cost dashboard

**Goal:** choose, test, qualify and swap models from the UI, and see exactly
where money goes, without the UI becoming a way around any guard.

## Read first

- `ui.md` U2, U4, U12, U14
- `models-and-content.md` M2, M5, M6, M8
- `architecture.md` A5, A10

## Scope

- Server endpoints for reading and changing model config, all authenticated
  and all enforcing the guards server-side (U14).
- Writes go to `config/mixes.local.yaml`; "reset to defaults" deletes it.
- Audit log of model-control changes.
- Pre-run cost estimate for paid mixes.

## UI

- **Mix editor** and **per-role model picker**, showing each model's
  qualification results and prices.
- **Ladder editor.**
- **Endpoint manager:** add, edit, remove; test and qualify buttons;
  local/cloud badge; `zdr` and `hosted_filtering` per endpoint; key present
  or missing.
- **Audit log.**
- **Fork with a different mix** on any checkpoint, and a **compare view** of
  two forks: outputs, costs, refusal counts.
- **Refusal counts** per model and role.
- **Cost dashboard:** meter of run cost against `MAX_COST_USD`; breakdown by
  role, by model and by node; totals for today, this week and all time; a
  projected cost before starting a run on a paid mix, labelled as an
  estimate.
- **[M8]** Profile editor per self-hosted model (variant, sampling, prefill).

These live on the global Models and Costs pages (`ui.md` U4). The new run
form gains the mix selector, and the status bar shows the active mix.

## Done means

- **P10-D01** Swapping a role's model in the UI persists to
  `mixes.local.yaml` and the next run uses it.
- **P10-D02** "Reset to defaults" removes the override and restores the
  shipped mixes.
- **P10-D03 [S]** A UI change that would violate a guard (host allowlist,
  `LOCAL_ONLY`, `--require-zdr`, paid key in a free mix) is rejected and
  names the guard.
- **P10-D04 [S]** The UI cannot loosen `LOCAL_ONLY`, the cost cap or the
  safety tier; it can tighten each.
- **P10-D05 [S]** No model-control response contains a key value, and there
  is no endpoint that accepts one.
- **P10-D06 [S]** Adding a non-localhost endpoint requires the confirm step
  and appears in the audit log.
- **P10-D07** Forking a paused run onto a new mix from the UI leaves the
  original thread unchanged.
- **P10-D08** The compare view shows both forks' outputs, costs and refusal
  counts.
- **P10-D09** Breakdowns by role, by model and by node each sum to the run
  total.
- **P10-D10** The cost meter reaches the cap at the moment the run stops.
- **P10-D11** Daily, weekly and all-time totals include rewound and refused
  work.
- **P10-D12** A blocked call appears as a distinct event naming the host.
- **P10-D13 [M8] [S]** The profile editor is unavailable for non-self-hosted
  endpoints, and the server rejects such a change regardless of the UI.
- **P10-D14** Screenshots of the Models page, the compare view and the Costs
  page are saved to `tests/ui/screenshots/phase10/`.

## Not in this phase

`hybrid_failover`, MCP, Postgres, variant search, per-user totals.
