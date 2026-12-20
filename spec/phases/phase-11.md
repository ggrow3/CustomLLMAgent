# Phase 11: Postgres, failover, MCP

**Goal:** a production database option, local-to-cloud failover, and
external tools through MCP, without weakening any gate.

Pre-step: `docker compose up -d postgres litellm`

## Read first

- `architecture.md` A5, A8, A9, A10
- `models-and-content.md` M7 (proxies item)
- `core.md` C4

## Scope

- `DB_BACKEND=postgres`: Postgres checkpointer and store with automatic
  setup. Run data and the snapshot repo stay on local disk under `DATA_DIR`.
- `hybrid_failover` mix via a local LiteLLM proxy (`litellm_config.yaml`),
  with guardrails and moderation hooks disabled.
- `config/mcp.json`: MCP servers enabled per mode through PydanticAI's MCP
  client, with each tool classified `read` or `write`.

## UI

- Database backend indicator.
- The answering backend shown on every model call in failover mode, priced
  at that backend's rates.
- MCP tool list with each tool's classification.

## Done means

- **P11-D01** The Phase 1 resume test and the Phase 8 memory tests pass
  unchanged on Postgres.
- **P11-D02 [S]** In failover mode the answering backend is read from the
  response, the call is priced at that backend's rates, and the cost cap
  applies to it.
- **P11-D03 [S]** `hybrid_failover` is refused when `LOCAL_ONLY=true`.
- **P11-D04** `litellm_config.yaml` enables no guardrail or moderation hook.
- **P11-D05 [S]** Every MCP tool is classified `read` or `write`; an
  unclassified tool is treated as `write`.
- **P11-D06 [S]** MCP `write` tools go through the same approval decision as
  built-in write tools.
- **P11-D07 [S]** Any MCP tool result sets the taint flag and is wrapped as
  untrusted.
- **P11-D08 [S]** Research mode loads only `read` MCP tools.
- **P11-D09** An MCP server can be enabled for a mode by editing
  `config/mcp.json` alone.
- **P11-D10** UI: a failover shows as a backend change on that call with the
  changed price; an unclassified MCP tool triggers the approval panel.

## Not in this phase

Summarisation, telemetry, remote deployment.
