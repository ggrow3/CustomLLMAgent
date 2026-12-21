"""Helpers for the Phase 13 tests: a remote-mode server on this machine, users, and callers.

The server here is the real one (uvicorn, the real app, the real checks), in
remote mode: users sign in, every request is authenticated, users are
isolated. It listens on 127.0.0.1 over plain http, with SQLite. The three
things remote mode refuses to start without (Postgres, TLS, authentication)
are checked by `app.auth.check_remote`, which has its own tests; nothing in
the request path depends on them.
"""

from __future__ import annotations

import asyncio
import functools
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2 as httpx
import yaml

from app import auth
from app.server import free_port
from tests.conftest import Script, harness, make_settings
from tests.ui.kit import serving

PASSWORDS = {"alice": "alice has a long password", "bob": "bob has another long one", "carol": "carol types slowly"}
ADMINS = ("alice",)


@functools.cache
def _hash(password: str) -> str:
    return auth.hash_password(password)


def write_users(folder: Path, *, admins: tuple[str, ...] = ADMINS, subjects: dict[str, str] | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    users: dict[str, Any] = {}
    for name, password in PASSWORDS.items():
        users[name] = {"admin": name in admins, "password_hash": _hash(password)}
        if subjects and name in subjects:
            users[name]["oidc_subject"] = subjects[name]
    path = folder / "users.yaml"
    path.write_text(yaml.safe_dump({"users": users}), encoding="utf-8")
    return path


class Caller:
    """One program or browser talking to the server: its own cookies, and its key if it has one."""

    def __init__(self, base: str, *, key: str | None = None) -> None:
        self.base, self.key, self.csrf = base, key, None
        self.http = httpx.AsyncClient(base_url=base, timeout=30.0)

    def _headers(self, method: str) -> dict[str, str]:
        if self.key:
            return {"Authorization": f"Bearer {self.key}"}
        headers = {}
        if method != "GET":
            headers["Origin"] = self.base
            if self.csrf:
                headers["X-CSRF-Token"] = self.csrf
        return headers

    async def request(self, method: str, path: str, body: Any = None, **kw: Any) -> httpx.Response:
        url = path if path.startswith(("/auth", "/api/")) else "/api/v1" + path
        return await self.http.request(method, url, json=body, headers=self._headers(method), **kw)

    async def get(self, path: str, **kw: Any) -> httpx.Response:
        return await self.request("GET", path, **kw)

    async def post(self, path: str, body: Any = None) -> httpx.Response:
        return await self.request("POST", path, body if body is not None else {})

    async def login(self, user: str, password: str | None = None) -> httpx.Response:
        answer = await self.request("POST", "/auth/login", {"user": user, "password": password or PASSWORDS[user]})
        if answer.status_code == 200:
            self.csrf = (await self.get("/session")).json()["csrf"]
        return answer

    async def make_key(self, *scopes: str, name: str = "test key") -> dict[str, Any]:
        answer = await self.post("/keys", {"name": name, "scopes": list(scopes)})
        assert answer.status_code == 200, answer.text
        return answer.json()

    async def close(self) -> None:
        await self.http.aclose()


class Remote:
    def __init__(self, h: Any, served: Any, port: int) -> None:
        self.h, self.served, self.port = h, served, port
        self.base = f"http://127.0.0.1:{port}"
        self._callers: list[Caller] = []

    def caller(self, key: str | None = None) -> Caller:
        made = Caller(self.base, key=key)
        self._callers.append(made)
        return made

    async def signed_in(self, user: str) -> Caller:
        made = self.caller()
        assert (await made.login(user)).status_code == 200
        return made

    async def with_key(self, user: str, *scopes: str) -> Caller:
        owner = await self.signed_in(user)
        return self.caller((await owner.make_key(*scopes))["value"])

    async def wait(self, caller: Caller, thread_id: str, *statuses: str, timeout: float = 30.0) -> dict[str, Any]:
        seen = None
        for _ in range(int(timeout / 0.05)):
            seen = (await caller.get(f"/threads/{thread_id}")).json()
            # A thread that waits for an approval is ready once the call to approve is there.
            if seen.get("status") in statuses and (seen["status"] != "awaiting_approval" or seen["pending"]):
                return seen
            await asyncio.sleep(0.05)
        raise AssertionError(f"thread {thread_id} is {seen and seen.get('status')!r}, not one of {statuses}")

    async def close(self) -> None:
        for made in self._callers:
            await made.close()


def remote_settings(tmp_path: Path, port: int, *, safety: str = "safe", auth_mode: str = "password",
                    subjects: dict[str, str] | None = None, **limits: Any) -> Any:
    return replace(
        make_settings(tmp_path, safety=safety, **limits),
        deploy="remote", auth_mode=auth_mode, public_url=f"http://127.0.0.1:{port}",
        users_file=write_users(tmp_path / "config", subjects=subjects),
        oidc_issuer="https://id.example.test", oidc_client_id="agent-client", oidc_client_secret="s3cret-for-tests")


@asynccontextmanager
async def remote(tmp_path: Path, script: Script | None = None, *, runtime_kwargs: dict[str, Any] | None = None,
                 app_kwargs: dict[str, Any] | None = None, **settings_kwargs: Any):
    """A remote-mode server with the users alice (admin), bob and carol."""
    port = free_port()
    settings = remote_settings(tmp_path, port, **settings_kwargs)
    async with harness(settings, script or Script(), **(runtime_kwargs or {})) as h:
        async with serving(h, port=port, **(app_kwargs or {})) as (served, _):
            box = Remote(h, served, port)
            try:
                yield box
            finally:
                await box.close()


@asynccontextmanager
async def local(tmp_path: Path, script: Script | None = None, *, safety: str = "safe", **limits: Any):
    """A local-mode server, as `agent --ui` starts it, and a caller signed in with the start link."""
    async with harness(make_settings(tmp_path, safety=safety, **limits), script or Script()) as h:
        async with serving(h) as (served, port):
            box = Remote(h, served, port)
            browser = box.caller()
            answer = await browser.http.get(served.security.start_url().replace(box.base, ""))
            assert answer.status_code == 303
            browser.csrf = (await browser.get("/session")).json()["csrf"]
            try:
                yield box, browser
            finally:
                await box.close()


def api_routes(app: Any, prefix: str = "/api/v1") -> list[tuple[str, str]]:
    """(method, path) of every route the app serves under a prefix."""
    found = []
    for route in app.state.api.routes:
        for method in sorted(getattr(route, "methods", None) or ()):
            if method not in ("HEAD", "OPTIONS"):
                found.append((method, prefix + route.path))
    return sorted(found)


def fill(path: str, **values: str) -> str:
    """A route path with its parameters filled in."""
    defaults = {"thread_id": "0123456789ab", "checkpoint_id": "none", "call": "c1", "name": "x", "event_id": "1",
                "item_id": "m-1", "mix": "free_local", "role": "planner", "key_id": "nokey", "kind": "workspace",
                "path": "x.txt", **values}
    out = path.replace("{path:path}", defaults["path"])
    for name, value in defaults.items():
        out = out.replace("{" + name + "}", value)
    # The routes with required query parameters.
    return out + "?path=x.txt&a=1&b=2" if out.endswith(("/file", "/draft-diff")) else out
