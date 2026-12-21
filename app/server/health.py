"""Dependency checks for the Health page (`ui.md` U5)."""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urlsplit

from app.config import Settings
from app.llm_factory import guarded_http_client
from app.sandbox import _exec, docker_running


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
NEEDS = {
    "coding": ("endpoint", "api_key", "docker", "sandbox_image"),
    "research": ("endpoint", "api_key", "searxng", "crawl4ai"),
    # Writing runs no command either: it writes drafts under its own directory.
    "writing": ("endpoint", "api_key"),
}


def blocking(rows: list[dict[str, Any]], mode: str = "coding") -> list[dict[str, Any]]:
    return [row for row in rows if row["id"] in NEEDS.get(mode, ()) and not row["ok"]]
