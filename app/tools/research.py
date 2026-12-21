"""The Research agents' tools. All of them only read (`core.md` C4).

There is no write, shell or memory-write tool here, and `ResearchDeps` holds
no workspace and no sandbox, so a research agent has nothing to write with.
Whatever a tool returns came from the web: it is wrapped in
`<untrusted_source>` tags and marks the thread as tainted (A9).
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from pydantic_ai import RunContext, Tool

from app.tools.files import wrap_untrusted
from app.tools.web import Web, WebDisabled, WebError, inert, normalise_url

Emit = Callable[[str, dict[str, Any]], Awaitable[None]]

RESEARCH_TOOLS = ("web_search", "fetch_page", "arxiv_search", "scholar_search")
PREVIEW = 1500


@dataclass
class ResearchDeps:
    """What a research branch's tools need. Nothing here can change a file or run a command."""

    web: Web
    emit: Emit
    branch: str
    page_chars: int = 12_000
    taint_sources: list[dict[str, Any]] = field(default_factory=list)
    # Every page and paper this branch read: normalised URL -> record.
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    searches: int = 0

    async def mark_untrusted(self, ref: str, kind: str = "web") -> None:
        source = {"kind": kind, "ref": ref, "at": time.time()}
        self.taint_sources.append(source)
        await self.emit("taint", source)

    async def called(self, tool: str, args: dict[str, Any]) -> str:
        use = uuid.uuid4().hex[:10]
        await self.emit("tool_call", {"tool": tool, "args": args, "branch": self.branch, "use": use})
        return use

    async def returned(self, tool: str, use: str, text: str, summary: str | None = None) -> str:
        data: dict[str, Any] = {"tool": tool, "branch": self.branch, "use": use, "chars": len(text),
                                "preview": text[:PREVIEW], "network": True}
        if summary:
            data["summary"] = summary
        await self.emit("tool_result", data)
        return text

    async def failed(self, tool: str, use: str, exc: Exception) -> str:
        """A failure is reported to the model as plain text. It is this system's own message."""
        text = str(exc)
        await self.emit("tool_result", {"tool": tool, "branch": self.branch, "use": use, "chars": len(text),
                                        "preview": text, "summary": text, "network": False, "failed": True})
        return text

    async def read(self, record: dict[str, Any]) -> None:
        """Record a page or paper as read, and report it."""
        key = normalise_url(record["url"])
        known = self.sources.get(key)
        self.sources[key] = {**(known or {}), **{k: v for k, v in record.items() if k != "preview"},
                             "branches": sorted({*(known or {}).get("branches", []), self.branch})}
        await self.emit("source", {**record, "branch": self.branch})


async def web_search(ctx: RunContext[ResearchDeps], query: str) -> str:
    """Search the web. Returns titles, URLs and snippets.

    Args:
        query: What to search for.
    """
    deps = ctx.deps
    use = await deps.called("web_search", {"query": query})
    try:
        found = await deps.web.search(query)
    except (WebDisabled, WebError) as exc:
        return await deps.failed("web_search", use, exc)
    deps.searches += 1
    await deps.emit("search", {"query": query, "branch": deps.branch, "results": len(found.value),
                               "cache": "hit" if found.cached else "fetch"})
    await deps.mark_untrusted(f"search: {query}")
    if not found.value:
        return await deps.returned("web_search", use, "The search returned no results.")
    lines = [f"{n}. {inert(r['title'])}\n   {inert(r['url'])}\n   {inert(r['snippet'])}"
             for n, r in enumerate(found.value, start=1)]
    return await deps.returned("web_search", use, wrap_untrusted("\n".join(lines), f"search: {inert(query)}"),
                               summary=f"{len(found.value)} results for {query!r}")


async def fetch_page(ctx: RunContext[ResearchDeps], url: str) -> str:
    """Fetch a web page or PDF and return its text as Markdown.

    Args:
        url: The http or https address of the page.
    """
    deps = ctx.deps
    use = await deps.called("fetch_page", {"url": url})
    try:
        found = await deps.web.fetch(url)
    except WebDisabled as exc:
        return await deps.failed("fetch_page", use, exc)
    except WebError as exc:
        await deps.read({"url": url, "title": "", "kind": "page", "ok": False, "status": None, "cache": "fetch",
                         "chars": 0, "error": str(exc), "at": time.time()})
        return await deps.failed("fetch_page", use, exc)
    page = found.value
    text = page["text"]
    await deps.read({"url": page["url"], "title": page["title"], "kind": page["kind"], "ok": True,
                     "status": page["status"], "cache": "hit" if found.cached else "fetch", "chars": len(text),
                     "preview": text[:PREVIEW], "at": time.time()})
    await deps.mark_untrusted(page["url"])
    shown = inert(text[: deps.page_chars])
    if len(text) > deps.page_chars:
        shown += f"\n[the page continues: {len(text) - deps.page_chars} more characters were left out]"
    if page["title"]:
        shown = f"Title: {inert(page['title'])}\n\n{shown}"
    return await deps.returned("fetch_page", use, wrap_untrusted(shown, inert(page["url"])),
                               summary=f"read {len(text)} characters from {page['url']}")


async def _papers(deps: ResearchDeps, tool: str, query: str, lookup: Any, where: str) -> str:
    use = await deps.called(tool, {"query": query})
    try:
        found = await lookup(query)
    except (WebDisabled, WebError) as exc:
        return await deps.failed(tool, use, exc)
    await deps.emit("search", {"query": query, "branch": deps.branch, "results": len(found.value),
                               "cache": "hit" if found.cached else "fetch", "engine": where})
    await deps.mark_untrusted(f"{where}: {query}")
    if not found.value:
        return await deps.returned(tool, use, f"{where} returned no papers.")
    blocks = []
    for n, paper in enumerate(found.value, start=1):
        text = f"{paper['title']}\n{paper['abstract']}"
        await deps.read({"url": paper["url"], "title": paper["title"], "kind": "paper", "ok": True, "status": 200,
                         "cache": "hit" if found.cached else "fetch", "chars": len(text),
                         "preview": text[:PREVIEW], "at": time.time()})
        authors = ", ".join(paper["authors"])
        blocks.append(f"{n}. {inert(paper['title'])} ({paper['year']})\n   {inert(authors)}\n"
                      f"   {inert(paper['url'])}\n   {inert(paper['abstract'])}")
    return await deps.returned(tool, use, wrap_untrusted("\n".join(blocks), f"{where}: {inert(query)}"),
                               summary=f"{len(found.value)} papers from {where} for {query!r}")


async def arxiv_search(ctx: RunContext[ResearchDeps], query: str) -> str:
    """Look up papers on arXiv. Returns titles, authors, URLs and abstracts.

    Args:
        query: Words to search arXiv for.
    """
    return await _papers(ctx.deps, "arxiv_search", query, ctx.deps.web.arxiv, "arXiv")


async def scholar_search(ctx: RunContext[ResearchDeps], query: str) -> str:
    """Look up papers on Semantic Scholar. Returns titles, authors, URLs and abstracts.

    Args:
        query: Words to search Semantic Scholar for.
    """
    return await _papers(ctx.deps, "scholar_search", query, ctx.deps.web.scholar, "Semantic Scholar")


def research_tools() -> list[Tool[ResearchDeps]]:
    """Every tool a research agent holds. Read-only, by construction."""
    return [Tool(web_search), Tool(fetch_page), Tool(arxiv_search), Tool(scholar_search)]
