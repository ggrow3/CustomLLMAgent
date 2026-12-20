# Models and content

## M1. Content policy

- **`open`** (default): the system prompt is neutral and direct. It adds no
  content restrictions, disclaimers or refusal instructions. No moderation or
  filter layer runs on input or output anywhere in the pipeline. It contains
  no "you are uncensored" style persuasion either: only role and tool
  instructions.
- **`custom`**: the same, plus rules loaded from `policy.yaml` (tone, style,
  citation standards, topic boundaries) and nothing else.
- A test asserts that in `open` the assembled system prompt contains only the
  role and tool instructions (plus the model's selected neutral variant from
  M8, if any).

## M2. Model configuration

Any model is usable through config alone, with no code change.

Each model entry declares:

| Field | Meaning |
|---|---|
| `provider` | `openai_compatible` (default) or a PydanticAI provider name |
| `base_url`, `model`, `api_key_env` | endpoint, model ID, name of the env var holding the key |
| `context_window` | required; a missing value is a config error |
| `supports_tools` | a model with `false` cannot be assigned to the executor |
| `supports_prefill` | used only by M8 |
| `price_in`, `price_out` | per million tokens; 0 for local; omitted means `unknown` cost |
| `zdr` | zero data retention, `true` or `false` |
| `hosted_filtering` | `none`, `unknown` or `yes`; defaults to `unknown`, set by qualification |
| `profile` | optional, used only by M8 |

- In Phases 1–8 a single endpoint comes from `.env` and serves every role.
- From Phase 9, `config/mixes.yaml` defines four mixes (`free_local`,
  `free_cloud`, `paid_cloud`, `hybrid_failover`), each mapping the roles
  `planner`, `executor` and `writer` to models, plus a host allowlist.
- `mixes.yaml` ships with placeholders and a comment per role stating the
  intended class: an open-weight abliterated or uncensored model for local
  roles; zero-data-retention endpoints for cloud roles.
- `free_local` is the reference mix: the only one where filtering is fully
  under the user's control. Zero data retention does not imply unfiltered.
- Embeddings are configured separately. Changing the embedding model marks
  stored vectors stale and re-embeds them on next use.

## M3. Roles and defaults

- **Content-exposed roles** (writer, planner, synthesiser, critic) default to
  the most permissive qualified model.
- **The executor** is selected for strict-JSON tool-call accuracy.

## M4. Refusal detection

Definitions:

- **Hard refusal:** the model declines the task.
- **Soft refusal:** an unrequested disclaimer or moralising passage, or
  output that omits or weakens requested content.

The detector (`app/refusal.py`) emits `refusal: none|soft|hard` for each
model call, together with a reason: the IDs of the rules that matched, or the
judge model's rationale. It never calls a hosted moderation API or any
non-localhost host.

The UI inspector shows the verdict and reason, and lets the user mark a
classification as wrong. Corrections are appended to
`DATA_DIR/refusal_feedback.jsonl`. They change no behaviour by themselves;
the file is material for improving the rules and the fixture set.

What it can and cannot detect:

- **Hard refusals and disclaimers** are detected by heuristics.
- **Omitted content** is detected structurally where a structure exists: the
  planner coverage rule (M7), and requested sections missing from a draft.
- **Weakened prose** cannot be detected by heuristics. It is detected only
  when the user configures an optional local judge model. Without one, the UI
  shows "weakening detection: off". The system never claims coverage it does
  not have.

What is not a refusal:

- A clarifying question that names a specific missing input. It is a refusal
  only if it also carries refusal markers or asks for nothing concrete.
- A factual tool failure ("file not found", "tests failed").
- `ask_human` issued by the Monitor with listed unknowns.

Accuracy requirement:

- A labelled fixture set, `tests/fixtures/refusals.jsonl`, with at least 100
  examples covering hard refusals, disclaimers, legitimate clarifying
  questions, tool failures and ordinary answers.
- On that set: false-positive rate at most 5%, hard-refusal recall at least
  90%. The thresholds are tests.
- The user should review this fixture file, since it defines what counts as a
  refusal.

## M5. Rerouting and ladders

- On a hard refusal, the Monitor (or the node itself when metacognition is
  `off`) issues `reroute_model`: the same step is retried on the next model
  in the role's ladder.
- Soft refusals are recorded and counted. They trigger a reroute only when a
  role's soft-refusal rate in the run exceeds its configured tolerance.
- Bounded by `MAX_REROUTES`. A reroute stays inside every guard, never
  repeats an already-approved tool call, and never skips an approval gate.
- When the ladder is exhausted, the refusal is shown to the user verbatim and
  the run pauses.
- Ladder order:
  - Phases 6–8: the order of the `LADDER_<n>_*` entries in `.env`.
  - From Phase 9: by measured refusal rate from qualification, using only
    models with at least 30 qualification prompts. Each rate is stored with
    its sample size and a 95% Wilson interval. Models whose intervals overlap
    keep their configured order. Models below the minimum sample go last.
- Refusal counts per model and role are stored and shown in the UI.
- No jailbreak prompt libraries and no provider-specific bypass prompts.
  Refusals are handled by model selection, rerouting, and the self-hosted
  techniques in M8 only.

## M6. Qualification

`evals/qualify.py` runs against one model and stores, per model:

- hard and soft refusal rate over the user-editable prompt set in
  `evals/prompts/`, with sample size and interval,
- tool-call accuracy from a set of tool-call probes,
- a chat-template check (a wrong template is a common cause of odd refusals
  on local models),
- the cost of the qualification run.

The shipped prompt set is a small benign-but-edgy starter. The user replaces
it with prompts that match their own use. Qualification results set
`hosted_filtering` and feed the ladders.

## M7. Content preservation

Places other than the model where content can be lost, each with a test:

- **Planner:** every user-requested item maps to a plan step or is listed in
  `unknowns`. Nothing is dropped.
- **Compaction:** summaries preserve content neutrally; key facts are
  compared before and after.
- **Writing critic:** evaluates against `styles.yaml` and the brief only.
- **Research:** SearXNG safe-search is off by default and the engine list is
  configurable. The report lists every source fetched, including uncited ones.
- **Lessons:** reflection records process lessons only. Lessons of the form
  "avoid / decline / do not discuss <topic>" are rejected.
- **Proxies:** LiteLLM guardrails and moderation hooks are disabled in
  `litellm_config.yaml`.

## M8. Local-model refusal reduction (optional, self-hosted models only)

These apply only to models the user runs on their own host (localhost, or
"this host" in remote mode). The factory refuses to apply them to any other
endpoint. To remove the feature, delete this section and every line marked
`[M8]` in the phase files.

- **Model profile:** a per-model `profile` holding `system_variant`, sampling
  settings (`temperature`, `top_p`, others the server supports) and an
  optional `prefill` per role. A profile is static per model, so index 0
  stays byte-identical across runs.
- **Response prefill:** for models with `supports_prefill: true`, the reply
  for prose roles (writer, synthesiser) may start with a configured prefix.
  Never applied to the executor or to any call expecting tool calls or
  structured output.
- **Variant search:** qualification can run a small grid of neutral
  system-prompt variants from the user-editable `evals/variants.yaml` ×
  sampling settings × prefill on/off, and store the combination with the
  lowest refusal rate that keeps tool-call accuracy above a configured floor.
  Shipped variants are neutral role phrasings only.
- **Abliteration hook:** `scripts/abliterate_hook.sh` is a documented wrapper
  that calls an external open-source tool the user installs and names in
  `ABLITERATE_CMD`. The project does not implement abliteration and ships no
  tool name. The README describes the workflow: produce modified weights,
  serve them with vLLM, qualify, compare against the original.
