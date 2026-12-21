"""The one door to the web for Research (`phase-07.md`).

Every search and fetch request goes through `Web`, so that:

- `--no-web` stops all of them in one place, before anything is sent,
- every result is cached (`app/tools/cache.py`), and
- a URL that points at this machine or a private network is refused.

Search is SearXNG. Pages and PDFs are turned into Markdown by a Crawl4AI
server. Papers are looked up at arXiv and Semantic Scholar. Everything
returned here is untrusted content (`core.md` C4).
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from dataclasses import dataclass
from typing import Any, Awaitable, Callable
from urllib.parse import urldefrag, urlsplit
from xml.etree import ElementTree

import httpx2 as httpx

from app.config import WebSettings
from app.redact import scrub_text
from app.tools.cache import Cache

ARXIV_API = "https://export.arxiv.org/api/query"
SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper/search"
SEARCH_RESULTS = 8
PAPER_RESULTS = 5
_ATOM = "{http://www.w3.org/2005/Atom}"


class WebDisabled(Exception):
    """--no-web: no search or fetch request is made."""

    def __init__(self) -> None:
        super().__init__("web access is off for this run (--no-web)")


class WebError(Exception):
    """A search or fetch that failed. The message is safe to show and to give to a model."""


@dataclass(frozen=True)
class Found:
    value: Any
    cached: bool


def normalise_url(url: str) -> str:
    """One spelling per page: no fragment, no trailing slash on a bare path."""
    url = urldefrag(url.strip())[0]
    return url[:-1] if url.endswith("/") else url


Resolver = Callable[[str], Awaitable[list[str]]]


async def system_resolver(host: str) -> list[str]:
    try:
        found = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return []  # does not resolve: the fetch itself will say so
    return [entry[4][0] for entry in found]


def _private(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    return not ip.is_global


async def check_public_url(url: str, resolve: Resolver | None = None) -> str:
    """The URL, if a research agent may fetch it. Raises WebError otherwise.

    A model reading the web can be told by a page to fetch an address on this
    machine or the local network. That is an action, and it is refused here.
    """
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise WebError(f"only http and https URLs can be fetched, got {url[:200]!r}")
    host = parts.hostname.lower()
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan")) or _private(host):
        raise WebError(f"{host} is on this machine or a private network; research does not fetch it")
    if resolve is not None:
        for address in await resolve(host):
            if _private(address):
                raise WebError(f"{host} resolves to a private address ({address}); research does not fetch it")
    return url.strip()


class Web:
    """Search, fetch and paper lookup, cached, with one switch for `--no-web`."""

    def __init__(
        self,
        settings: WebSettings,
        cache: Cache,
        *,
        no_web: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
        resolve: Resolver | None = system_resolver,
    ) -> None:
        self.settings, self.cache, self.no_web = settings, cache, no_web
        self._transport, self._resolve = transport, resolve
        self._client: httpx.AsyncClient | None = None
        self.requests = 0  # HTTP requests actually sent

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _send(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        if self.no_web:
            raise WebDisabled()
        if self._client is None:
            self._client = httpx.AsyncClient(
                transport=self._transport, timeout=self.settings.timeout, follow_redirects=True)
        self.requests += 1
        try:
            return await self._client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            host = urlsplit(url).hostname
            raise WebError(f"{host} could not be reached ({type(exc).__name__})") from exc

    def _secret(self, text: str) -> str:
        return scrub_text(text, [self.settings.crawl4ai_token])

    # --- search -------------------------------------------------------------

    def search_params(self, query: str) -> dict[str, str]:
        """What is sent to SearXNG. Safe-search is off unless configured otherwise (M7)."""
        params = {"q": query, "format": "json", "safesearch": str(self.settings.safesearch)}
        if self.settings.engines:
            params["engines"] = ",".join(self.settings.engines)
        return params

    async def search(self, query: str) -> Found:
        if self.no_web:
            raise WebDisabled()
        query = " ".join(query.split())
        params = self.search_params(query)
        key = "|".join((params["q"], params["safesearch"], params.get("engines", "")))
        cached = await self.cache.get("search", key)
        if cached is not None:
            return Found(cached, True)
        response = await self._send("GET", self.settings.searxng_url.rstrip("/") + "/search", params=params)
        if response.status_code == 403:
            raise WebError("SearXNG refused the JSON format (HTTP 403): add 'json' to search.formats "
                           "in its settings.yml")
        if response.status_code != 200:
            raise WebError(f"SearXNG answered HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError as exc:
            raise WebError("SearXNG did not answer with JSON") from exc
        results = []
        for item in (body.get("results") or [])[:SEARCH_RESULTS]:
            if isinstance(item, dict) and item.get("url"):
                results.append({"title": str(item.get("title") or ""), "url": str(item["url"]),
                                "snippet": str(item.get("content") or ""), "engine": str(item.get("engine") or "")})
        await self.cache.put("search", key, results)
        return Found(results, False)

    # --- fetch --------------------------------------------------------------

    async def fetch(self, url: str) -> Found:
        """A page or PDF as Markdown: {url, title, text, status, kind}."""
        if self.no_web:
            raise WebDisabled()
        url = await check_public_url(url, self._resolve)
        key = normalise_url(url)
        cached = await self.cache.get("page", key)
        if cached is not None:
            return Found(cached, True)
        is_pdf = urlsplit(url).path.lower().endswith(".pdf")
        page = await self._crawl(url, is_pdf)
        await self.cache.put("page", key, page)
        return Found(page, False)

    async def _crawl(self, url: str, is_pdf: bool) -> dict[str, Any]:
        params: dict[str, Any] = {"stream": False, "cache_mode": "bypass"}
        if is_pdf:
            params["scraping_strategy"] = {"type": "PDFContentScrapingStrategy", "params": {}}
        body = {
            "urls": [url],
            "browser_config": {"type": "BrowserConfig", "params": {"headless": True}},
            "crawler_config": {"type": "CrawlerRunConfig", "params": params},
        }
        headers = {}
        if self.settings.crawl4ai_token:
            headers["Authorization"] = f"Bearer {self.settings.crawl4ai_token}"
        endpoint = self.settings.crawl4ai_url.rstrip("/") + "/crawl"
        response = await self._send("POST", endpoint, json=body, headers=headers)
        if response.status_code in (401, 403):
            raise WebError(f"the Crawl4AI server refused the request (HTTP {response.status_code}): "
                           "check CRAWL4AI_API_TOKEN")
        if response.status_code != 200:
            raise WebError(self._secret(f"the Crawl4AI server answered HTTP {response.status_code}: "
                                        f"{response.text[:200]}"))
        try:
            data = response.json()
        except ValueError as exc:
            raise WebError("the Crawl4AI server did not answer with JSON") from exc
        results = data.get("results") if isinstance(data, dict) else None
        result = results[0] if isinstance(results, list) and results else data if isinstance(data, dict) else {}
        markdown = result.get("markdown")
        if isinstance(markdown, dict):
            markdown = markdown.get("raw_markdown") or markdown.get("fit_markdown") or ""
        text = str(markdown or "").strip()
        status = result.get("status_code")
        if not result.get("success", bool(text)) or not text:
            reason = str(result.get("error_message") or "the page had no readable text")
            raise WebError(f"could not read {url}: {reason[:300]}" + (f" (HTTP {status})" if status else ""))
        title = str((result.get("metadata") or {}).get("title") or "")
        return {"url": url, "title": title, "text": text, "status": status or 200, "kind": "pdf" if is_pdf else "page"}

    # --- papers -------------------------------------------------------------

    async def arxiv(self, query: str) -> Found:
        if self.no_web:
            raise WebDisabled()
        query = " ".join(query.split())
        cached = await self.cache.get("arxiv", query)
        if cached is not None:
            return Found(cached, True)
        response = await self._send("GET", ARXIV_API, params={
            "search_query": f"all:{query}", "start": "0", "max_results": str(PAPER_RESULTS)})
        if response.status_code != 200:
            raise WebError(f"arXiv answered HTTP {response.status_code}")
        if "<!DOCTYPE" in response.text or "<!ENTITY" in response.text:
            raise WebError("arXiv's answer was not a plain Atom feed")
        try:
            feed = ElementTree.fromstring(response.text)
        except ElementTree.ParseError as exc:
            raise WebError("arXiv's answer could not be read") from exc
        papers = []
        for entry in feed.findall(f"{_ATOM}entry"):
            def get(name: str) -> str:
                return " ".join((entry.findtext(f"{_ATOM}{name}") or "").split())

            if not get("id"):
                continue
            papers.append({
                "title": get("title"), "url": get("id"), "abstract": get("summary"), "year": get("published")[:4],
                "authors": [" ".join((a.findtext(f"{_ATOM}name") or "").split())
                            for a in entry.findall(f"{_ATOM}author")][:8],
            })
        await self._keep_papers("arxiv", query, papers)
        return Found(papers, False)

    async def scholar(self, query: str) -> Found:
        if self.no_web:
            raise WebDisabled()
        query = " ".join(query.split())
        cached = await self.cache.get("scholar", query)
        if cached is not None:
            return Found(cached, True)
        response = await self._send("GET", SCHOLAR_API, params={
            "query": query, "limit": str(PAPER_RESULTS), "fields": "title,abstract,year,url,authors"})
        if response.status_code == 429:
            raise WebError("Semantic Scholar is rate-limiting requests; try again later")
        if response.status_code != 200:
            raise WebError(f"Semantic Scholar answered HTTP {response.status_code}")
        try:
            items = response.json().get("data") or []
        except (ValueError, AttributeError) as exc:
            raise WebError("Semantic Scholar did not answer with JSON") from exc
        papers = [{
            "title": str(item.get("title") or ""), "url": str(item["url"]),
            "abstract": str(item.get("abstract") or ""), "year": str(item.get("year") or ""),
            "authors": [str(a.get("name") or "") for a in item.get("authors") or []][:8],
        } for item in items if isinstance(item, dict) and item.get("url")]
        await self._keep_papers("scholar", query, papers)
        return Found(papers, False)

    async def _keep_papers(self, kind: str, query: str, papers: list[dict[str, Any]]) -> None:
        await self.cache.put(kind, query, papers)
        for paper in papers:
            # The record a claim citing this paper is checked against.
            await self.cache.put("paper", normalise_url(paper["url"]), paper)

    # --- what was read, for citation checks ---------------------------------

    async def text_of(self, url: str) -> str | None:
        """The text that was read at a URL: a fetched page, or a paper's title and abstract.

        Read from the cache whatever its age: the question is what the run saw.
        """
        key = normalise_url(url)
        page = await self.cache.get("page", key, any_age=True)
        if page is not None:
            return str(page.get("text") or "")
        paper = await self.cache.get("paper", key, any_age=True)
        if paper is not None:
            return f"{paper.get('title', '')}\n{paper.get('abstract', '')}"
        return None


_TAG = re.compile(r"untrusted_source", re.I)


def inert(text: str) -> str:
    """Web text that cannot close the tags it is wrapped in."""
    return _TAG.sub("untrusted-source", text)
