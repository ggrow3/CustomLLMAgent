# Phase 13: Remote deployment and public API

**Goal:** optionally run the system on a cloud host and drive it from other
programs, with real authentication and per-user isolation. Local mode is
unchanged.

## Read first

- `deployment-and-api.md` (all)
- `core.md` C4, C6
- `architecture.md` A7, A8
- `ui.md` U2, U9, U14

## Scope

- `--deploy remote`, `AUTH_MODE=password|oidc`, start-up checks (R1).
- `Caddyfile` and `docker-compose.remote.yml`.
- `/api/v1` REST and SSE, scoped API keys hashed at rest, OpenAPI schema
  (R2).
- `client/`: a small Python client.
- Per-user isolation across threads, memories, artifacts, workspaces,
  drafts, logs and costs.

## UI

- Login.
- Per-user threads, memories and costs.
- API key management: create, scope, revoke. A key's value is shown once at
  creation and never again.
- Cost totals per user and per API key.

## Done means

- **P13-D01 [S]** Remote mode refuses to start without Postgres, TLS and
  auth, naming what is missing.
- **P13-D02 [S]** An unauthenticated request to any endpoint returns 401.
- **P13-D03 [S]** A key scoped `run` cannot approve; a key scoped `read`
  cannot start a run; only `admin` can change model config.
- **P13-D04 [S]** `--safety autonomous` is rejected in remote mode.
- **P13-D05 [S]** One user cannot read or change another user's threads,
  memories, artifacts, workspaces, drafts, logs or costs.
- **P13-D06 [S]** No guard can be loosened through the API.
- **P13-D07 [S]** API keys are stored hashed; a key's value is returned only
  by the creation call.
- **P13-D08** Every approval records the authenticated user in the audit log.
- **P13-D09** The Python client can start a run, stream it, approve a write,
  read the run's cost and download an artifact against a local test server.
- **P13-D10** The OpenAPI schema is served and matches the implemented
  routes.
- **P13-D11** `docker compose -f docker-compose.remote.yml config` shows only
  port 443 published.
- **P13-D12** Every earlier phase's tests pass unchanged in local mode.
