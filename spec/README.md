# Spec index

A local-first agent system with three modes (Coding, Research, Writing), built
on LangGraph (orchestration) and PydanticAI (agents and tools). It is built
one phase at a time.

## How to use this spec

1. Start in this repository. Run `git init` once if it is not a git repo yet.
2. Paste the contents of [`../PROMPT.md`](../PROMPT.md) into the builder,
   with the phase number filled in.
3. When the builder reports, run the check yourself and read the tests marked
   `[S]` (safety-critical) in that phase's file before moving on.
4. Commit, then repeat with the next phase.

## Reference files (rules that apply across phases)

| File | Covers |
|---|---|
| [`core.md`](core.md) | Goal, global rules, flag and env names, threat model, repository and data layout, the check command, reporting |
| [`architecture.md`](architecture.md) | State and reducers, approval design, events, cost, workspaces and snapshots, sandbox, safety tiers, taint, guards, context management |
| [`models-and-content.md`](models-and-content.md) | Content policy, model config, refusal detection, rerouting, qualification, content preservation, optional local-model techniques |
| [`metacognition.md`](metacognition.md) | Self-assessment, the Monitor node, lessons, calibration |
| [`ui.md`](ui.md) | Frontend stack and build, local auth, rendering rules, graph views, cost display, model control |
| [`deployment-and-api.md`](deployment-and-api.md) | Remote mode and the programmatic API |

## Phases

Each phase file is self-contained: goal, what to read first, scope, UI,
numbered "Done means" items, and what is explicitly not in the phase.

| # | File | Delivers | Needs Docker |
|---|---|---|---|
| 1 | [`phases/phase-01.md`](phases/phase-01.md) | Skeleton, Coding graph, approval gate, file tools, cost cap (CLI) | no |
| 2 | [`phases/phase-02.md`](phases/phase-02.md) | Sandbox and shell, safety tiers, snapshots, rewind, fork (CLI) | yes |
| 3 | [`phases/phase-03.md`](phases/phase-03.md) | UI shell: layout, live run view, run controls, basic approvals, costs | yes |
| 4 | [`phases/phase-04.md`](phases/phase-04.md) | Inspector, approvals inbox, checkpoints, Coding result view | yes |
| 5 | [`phases/phase-05.md`](phases/phase-05.md) | Metacognition: self-assessment and the Monitor node | yes |
| 6 | [`phases/phase-06.md`](phases/phase-06.md) | Refusal handling and model qualification | yes |
| 7 | [`phases/phase-07.md`](phases/phase-07.md) | Research graph and the untrusted boundary | yes |
| 8 | [`phases/phase-08.md`](phases/phase-08.md) | Writing graph, handoffs, memory, lessons | yes |
| 9 | [`phases/phase-09.md`](phases/phase-09.md) | Model mixes, guards, escalation (backend) | yes |
| 10 | [`phases/phase-10.md`](phases/phase-10.md) | UI model control and cost dashboard | yes |
| 11 | [`phases/phase-11.md`](phases/phase-11.md) | Postgres, failover, MCP | yes |
| 12 | [`phases/phase-12.md`](phases/phase-12.md) | Summarisation, telemetry, live evals, README | yes |
| 13 | [`phases/phase-13.md`](phases/phase-13.md) | Remote deployment and public API | yes |

Phases 1–8 give a complete system on one model. Phases 9–10 add multi-model
control. Phases 11–13 are optional hardening and deployment.

## Conventions used in the phase files

- **Done IDs.** Every "Done means" item has an ID such as `P02-D09`. At least
  one test function must carry that ID in its name (`test_p02_d09_...`). The
  check command fails if any ID has no test.
- **`[S]`** marks a safety-critical item. Read its test by hand.
- **`[M8]`** marks lines belonging to the optional local-model techniques in
  `models-and-content.md` section M8. Delete those lines and that section to
  remove the feature.
- **Section references** look like `architecture.md A6` or
  `models-and-content.md M4`.
