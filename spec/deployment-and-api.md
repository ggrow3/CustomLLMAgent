# Deployment and API

Both are built in Phase 13. Nothing earlier depends on them.

## R1. Deployment modes

**`--deploy local`** (default): everything as specified elsewhere; UI and API
on `127.0.0.1` only.

**`--deploy remote`**: for a cloud VM or container.

- Requires all of: `DB_BACKEND=postgres`, TLS (terminated by the bundled
  Caddy reverse proxy), and `AUTH_MODE=password|oidc` with a configured user.
  The server refuses to start if any is missing.
- The `autonomous` tier is disabled. `sandboxed` is the maximum.
- Every approval is tied to an authenticated user and audit-logged.
- `LOCAL_ONLY` means "this host only".
- Users are isolated: threads, memories, artifacts, workspaces, drafts, logs
  and costs are all per user (`core.md` C6).
- `docker-compose.remote.yml` bundles the app, Postgres, Caddy, SearXNG,
  Phoenix and the sandbox. No port other than 443 is published.

Limits, stated in the README:

- Run data and the shadow snapshot repo live on the app host's disk. Remote
  mode supports a single app instance, not several behind a load balancer.
- A cloud host can see prompts and outputs. Only a machine the user controls
  gives the full "under user control" property.

## R2. Programmatic API

- Versioned REST plus server-sent events under `/api/v1`: create run, stream
  events, list threads and checkpoints, approve / edit / reject, rewind,
  fork, fetch artifacts, read costs, qualify a model, read and change model
  config.
- Authentication: per-user API keys, hashed at rest, scoped
  `read | run | approve | admin`. A key's value is shown once at creation and
  never again.
- The UI uses the same API.
- Every guard applies to API callers exactly as to the UI. No guard can be
  loosened through the API.
- OpenAPI schema at `/api/v1/openapi.json`. A small Python client lives in
  `client/`.
