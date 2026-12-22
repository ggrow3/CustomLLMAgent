"""Dependency checks for the Health page (`ui.md` U5)."""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urlsplit

from app.config import ConfigError, Endpoint, Settings
from app.llm_factory import guarded_http_client
from app.sandbox import SandboxError, _exec, docker_running


def _row(id_: str, name: str, ok: bool, detail: str, fix: str = "") -> dict[str, Any]:
    return {"id": id_, "name": name, "ok": ok, "detail": detail, "fix": "" if ok else fix}


async def check_endpoint(settings: Settings, rung: int = 0) -> dict[str, Any]:
    """Is the endpoint answering? `rung` 0 is the endpoint from .env; n is the n-th ladder endpoint."""
    endpoint = settings.endpoint if rung == 0 else settings.ladder[rung - 1]
    id_, name = ("endpoint", "Model endpoint") if rung == 0 else (f"ladder_{rung}", f"Ladder endpoint {rung}")
    if not endpoint.base_url or endpoint.provider != "openai_compatible":
        # Another provider's API has no common "are you there" request; the first call will tell.
        return _row(id_, name, True, f"{endpoint.host}, model {endpoint.model} (provider {endpoint.provider}: not probed)")
    url = endpoint.base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {endpoint.api_key}"} if endpoint.api_key else {}
    fix = (f"Start the model server at {endpoint.base_url}, or correct the address in Settings." if rung == 0
           else f"Start the model server at {endpoint.base_url}, or correct LADDER_{rung}_BASE_URL in .env. "
                "Until then a reroute to this model will fail.")
    try:
        async with guarded_http_client({endpoint.host}) as client:
            response = await client.get(url, headers=headers, timeout=4.0)
    except Exception as exc:  # noqa: BLE001 - any failure is "not reachable"
        return _row(id_, name, False, f"{endpoint.host}: {type(exc).__name__}", fix)
    if response.status_code in (401, 403):
        return _row(id_, name, False,
                    f"{endpoint.host} refused the request (HTTP {response.status_code})",
                    "Check the API key in .env.")
    if response.status_code >= 500:
        return _row(id_, name, False, f"{endpoint.host} answered HTTP {response.status_code}", fix)
    return _row(id_, name, True, f"{endpoint.host} is reachable, model {endpoint.model}")


def check_key(settings: Settings) -> dict[str, Any]:
    endpoint = settings.endpoint
    if endpoint.is_local:
        return _row("api_key", "API key", True, "not needed for a local endpoint")
    if endpoint.api_key:
        return _row("api_key", "API key", True, "present")
    return _row("api_key", "API key", False, "missing", "Set API_KEY in .env and restart.")


async def check_docker() -> dict[str, Any]:
    ok = await docker_running()
    return _row("docker", "Docker", ok, "running" if ok else "not running",
                "Start Docker Desktop. Shell commands only run in the sandbox container.")


async def start_docker() -> tuple[bool, str]:
    """Ask Docker Desktop to start, without waiting for it. (started, what to tell the user)

    This is the one program the server starts on the user's behalf outside a
    run, and only when the user clicks for it on the Health page. The engine
    takes up to a minute to come up after this returns; the Docker row says when.
    """
    if await docker_running():
        return False, "Docker is already running."
    manual = "Start Docker yourself (Docker Desktop, or the Docker service on Linux)."
    try:
        code, out = await _exec("docker", "desktop", "start", "--detach", timeout=60)
    except SandboxError:
        return False, "Docker is not installed: the `docker` command was not found."
    except asyncio.TimeoutError:
        return False, f"Docker Desktop did not answer the start request. {manual}"
    if code != 0:
        # No Docker Desktop (a plain engine), or a version without `docker desktop`.
        last = (out.strip().splitlines() or ["no output"])[-1][:200]
        return False, f"`docker desktop start` failed: {last}. {manual}"
    return True, "Docker Desktop is starting. It takes up to a minute to be ready."


async def check_image(settings: Settings, docker_ok: bool) -> dict[str, Any]:
    name = settings.sandbox_image
    fix = f"Build it: docker build -t {name} sandbox"
    if not docker_ok:
        return _row("sandbox_image", "Sandbox image", False, "cannot be checked while Docker is down", fix)
    try:
        code, _ = await _exec("docker", "image", "inspect", name, "--format", "{{.Id}}", timeout=20)
    except Exception:  # noqa: BLE001
        code = 1
    return _row("sandbox_image", "Sandbox image", code == 0, f"{name} is built" if code == 0 else f"{name} is missing", fix)


async def check_service(settings: Settings, id_: str, name: str, base_url: str, path: str, fix: str,
                        transport: Any = None) -> dict[str, Any]:
    """Is a research service answering? With --no-web it is not used, and not asked."""
    if settings.no_web:
        return _row(id_, name, True, "not used: started with --no-web")
    host = urlsplit(base_url).hostname or ""
    try:
        async with guarded_http_client({host}, transport) as client:
            response = await client.get(base_url.rstrip("/") + path, timeout=4.0)
    except Exception as exc:  # noqa: BLE001 - any failure is "not reachable"
        return _row(id_, name, False, f"{base_url}: {type(exc).__name__}", fix)
    if response.status_code >= 400:
        return _row(id_, name, False, f"{base_url} answered HTTP {response.status_code}", fix)
    return _row(id_, name, True, f"{base_url} is reachable")


async def check_searxng(settings: Settings, transport: Any = None) -> dict[str, Any]:
    row = await check_service(
        settings, "searxng", "SearXNG (web search)", settings.web.searxng_url, "/healthz",
        "Start it: docker compose up -d searxng. Or set SEARXNG_URL in .env, or start with --no-web.", transport)
    if row["ok"] and not settings.no_web:
        level = ("off", "moderate", "strict")[settings.web.safesearch]
        engines = ", ".join(settings.web.engines) or "the instance's own list"
        row["detail"] += f"; safe search {level}; engines: {engines}"
    return row


async def check_crawl4ai(settings: Settings, transport: Any = None) -> dict[str, Any]:
    return await check_service(
        settings, "crawl4ai", "Crawl4AI (page fetch)", settings.web.crawl4ai_url, "/health",
        "Start it: docker compose up -d crawl4ai. Or set CRAWL4AI_URL in .env, or start with --no-web.", transport)


async def check_embedding(settings: Settings, transport: Any = None) -> dict[str, Any]:
    """Is the embedding endpoint answering? Memory recall uses it; without one, recall matches words."""
    name = "Embedding endpoint (memory recall)"
    embed = settings.embed
    if embed is None:
        return _row("embedding", name, True, "not configured: memory recall matches words. "
                    "Set EMBED_BASE_URL and EMBED_MODEL in .env for semantic recall.")
    fix = (f"Start the embedding server at {embed.base_url}, or correct EMBED_BASE_URL and EMBED_MODEL in .env. "
           "Until then memory recall matches words.")
    headers = {"Authorization": f"Bearer {embed.api_key}"} if embed.api_key else {}
    try:
        async with guarded_http_client({embed.host}, transport) as client:
            response = await client.post(embed.base_url.rstrip("/") + "/embeddings",
                                         json={"model": embed.model, "input": ["health check"]},
                                         headers=headers, timeout=6.0)
    except Exception as exc:  # noqa: BLE001 - any failure is "not reachable"
        return _row("embedding", name, False, f"{embed.base_url}: {type(exc).__name__}", fix)
    if response.status_code >= 400:
        return _row("embedding", name, False, f"{embed.base_url} answered HTTP {response.status_code}", fix)
    try:
        size = len(response.json()["data"][0]["embedding"])
    except Exception:  # noqa: BLE001
        return _row("embedding", name, False, f"{embed.base_url} did not return an embedding", fix)
    return _row("embedding", name, True, f"{embed.model} at {embed.host} answers ({size} dimensions)")


async def check_postgres(settings: Settings) -> dict[str, Any]:
    """Is the database answering? Only asked when DB_BACKEND=postgres."""
    from app import pgstore

    name = "Postgres (checkpoints and memory)"
    if settings.db_backend != "postgres":
        return _row("postgres", name, True, "not used: DB_BACKEND=sqlite keeps them in agent.sqlite under DATA_DIR")
    at = pgstore.where(settings.postgres_uri)
    try:
        version = await pgstore.ping(settings.postgres_uri or "")
    except ConfigError:
        return _row("postgres", name, False, f"{at} is not reachable",
                    "Start it: docker compose up -d postgres. Check POSTGRES_URI in .env.")
    return _row("postgres", name, True, f"{at} is reachable (Postgres {version})")


async def check_phoenix(settings: Settings, transport: Any = None) -> dict[str, Any]:
    """Is the local Phoenix answering? Only asked when PHOENIX_URL is set. It never stops a run."""
    name = "Phoenix (traces)"
    url = settings.phoenix_url
    if not url:
        return _row("phoenix", name, True, "not used: PHOENIX_URL is not set, so no traces are produced")
    fix = "Start it: docker compose up -d phoenix. Runs work without it; their traces are then lost."
    host = urlsplit(url).hostname or ""
    try:
        async with guarded_http_client({host}, transport) as client:
            response = await client.get(url + "/healthz", timeout=4.0)
    except Exception as exc:  # noqa: BLE001 - any failure is "not reachable"
        return _row("phoenix", name, False, f"{url}: {type(exc).__name__}", fix)
    if response.status_code >= 400:
        return _row("phoenix", name, False, f"{url} answered HTTP {response.status_code}", fix)
    return _row("phoenix", name, True, f"{url} is reachable; traces stay on this machine")


def failover_proxy(mix: Any) -> Endpoint | None:
    """The failover proxy the mix sends its requests through, if it has one."""
    for endpoint in (mix.endpoints.values() if mix is not None else ()):
        if endpoint.backends:
            return endpoint
    return None


async def check_litellm(proxy: Endpoint | None, transport: Any = None) -> dict[str, Any]:
    """Is the LiteLLM proxy answering? Only asked when the active mix fails over through it."""
    name = "LiteLLM proxy (failover)"
    if proxy is None:
        return _row("litellm", name, True, "not used: the active mix has no failover model")
    parts = urlsplit(proxy.base_url)
    url = f"{parts.scheme}://{parts.netloc}/health/liveliness"
    fix = ("Start it: docker compose up -d litellm. Its models are set in litellm_config.yaml; "
           f"the address is the base_url of model {proxy.name!r} in mixes.yaml.")
    try:
        async with guarded_http_client({proxy.host}, transport) as client:
            response = await client.get(url, timeout=4.0)
    except Exception as exc:  # noqa: BLE001 - any failure is "not reachable"
        return _row("litellm", name, False, f"{parts.netloc}: {type(exc).__name__}", fix)
    if response.status_code >= 400:
        return _row("litellm", name, False, f"{parts.netloc} answered HTTP {response.status_code}", fix)
    backends = ", then ".join(b.name for b in proxy.backends)
    return _row("litellm", name, True, f"{parts.netloc} is reachable; it answers from {backends}")


def mcp_rows(hub: Any) -> list[dict[str, Any]]:
    """One row per MCP server that a mode enables. A failing one stops runs in its modes."""
    rows = []
    for server in (hub.servers if hub is not None else ()):
        if not server.modes:
            continue
        where = ", ".join(server.modes)
        row = _row(f"mcp_{server.name}", f"MCP server {server.name}", server.error is None,
                   f"{len(server.tools)} tool(s), enabled for {where}" if server.error is None
                   else f"could not be started: {server.error}",
                   f"Fix its entry in config/mcp.json and restart, or take {where} out of its `modes`.")
        row["modes"] = list(server.modes)
        rows.append(row)
    return rows


async def run_checks(settings: Settings) -> list[dict[str, Any]]:
    endpoint, docker, searxng, crawl4ai, embedding, *ladder = await asyncio.gather(
        check_endpoint(settings), check_docker(), check_searxng(settings), check_crawl4ai(settings),
        check_embedding(settings),
        *(check_endpoint(settings, rung) for rung in range(1, len(settings.ladder) + 1)))
    # A ladder endpoint that is down does not stop a run from starting: it
    # matters only if a reroute reaches it.
    # The embedding endpoint does not stop a run either: recall falls back to matching words.
    return [endpoint, check_key(settings), docker, await check_image(settings, docker["ok"]), searxng, crawl4ai,
            embedding, *ladder]


# What a mode needs before a run may start. Research runs no command and writes
# no file, so it does not need Docker's sandbox; it needs its two web services.
# Every mode needs the database it was configured with, and the failover proxy
# when the active mix answers through one. Both rows pass when not in use.
NEEDS = {
    "coding": ("endpoint", "api_key", "docker", "sandbox_image", "postgres", "litellm"),
    "research": ("endpoint", "api_key", "searxng", "crawl4ai", "postgres", "litellm"),
    # Writing runs no command either: it writes drafts under its own directory.
    "writing": ("endpoint", "api_key", "postgres", "litellm"),
}


def blocking(rows: list[dict[str, Any]], mode: str = "coding") -> list[dict[str, Any]]:
    """The failing rows a mode cannot start without. An MCP row names its own modes."""
    return [row for row in rows
            if not row["ok"] and (row["id"] in NEEDS.get(mode, ()) or mode in row.get("modes", ()))]
