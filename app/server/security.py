"""Authentication and request checks (`ui.md` U2, `deployment-and-api.md` R1, R2).

Local mode:

- A one-time token in the start URL is exchanged for an HttpOnly,
  SameSite=Strict session cookie; the token then stops working.
- Every request must carry a `Host` of `127.0.0.1:<port>` or
  `localhost:<port>` (defence against DNS rebinding), and any `Origin` it
  carries must be this server.

Remote mode:

- A session starts by signing in, with a password or through the identity
  provider. The cookie is also `Secure`.
- `Host` and `Origin` must be the server's public address.

Both:

- Every state-changing request from a browser needs the session cookie, an
  `Origin` that matches the server, and the session's CSRF token in a header.
- A program authenticates with an API key (`Authorization: Bearer <key>`). A
  key is not something a browser sends by itself, so it needs no CSRF token.
- Every API request is checked against the scope its route needs.
- A request with no session and no valid key gets 401, whatever it asked for.
"""

from __future__ import annotations

import hmac
import secrets
import time
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from app.auth import Identity, KeyStore, User, effective_scopes, public_origin, required_scope, session_identity

COOKIE = "agent_session"
CSRF_HEADER = "x-csrf-token"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
API_PREFIXES = ("/api/v1/", "/api/")
# The only requests outside the API that change anything: signing in and out (remote mode).
SIGN_IN_POSTS = {"/auth/login", "/auth/logout"}
SESSION_SECONDS = 7 * 86400


def api_route(path: str) -> str | None:
    """The route below the API prefix (`/threads/abc`), or None when the path is not an API path."""
    for prefix in API_PREFIXES:
        if path.startswith(prefix):
            return "/" + path[len(prefix):]
    return None


class Security:
    def __init__(self, port: int, token: str | None = None, *, public_url: str | None = None,
                 local_user: str = "local") -> None:
        self.port = port
        self.remote = public_url is not None
        self._public = public_origin(public_url) if public_url else None
        if self.remote and self._public is None:
            raise ValueError(f"not a usable public address: {public_url!r}")
        # Local mode signs in with a one-time link. Remote mode has none: users sign in.
        self.start_token: str | None = None if self.remote else (token or secrets.token_urlsafe(32))
        self.sessions: dict[str, str] = {}  # session id -> CSRF token
        self.session_users: dict[str, tuple[str, float]] = {}  # session id -> (user id, expiry)
        self.local_user = local_user
        self.users: dict[str, User] = {}  # the configured users (remote mode)
        self.keys: KeyStore | None = None

    @property
    def hosts(self) -> set[str]:
        if self._public is not None:
            return {self._public[1]}
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    @property
    def origins(self) -> set[str]:
        if self._public is not None:
            return {self._public[0]}
        return {f"http://{host}" for host in self.hosts}

    @property
    def secure_cookie(self) -> bool:
        return self._public is not None and self._public[0].startswith("https://")

    def start_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/auth?token={self.start_token}"

    def open_session(self, user_id: str) -> str:
        session = secrets.token_urlsafe(32)
        self.sessions[session] = secrets.token_urlsafe(32)
        self.session_users[session] = (user_id, time.time() + SESSION_SECONDS)
        return session

    def close_session(self, session: str | None) -> None:
        if session:
            self.sessions.pop(session, None)
            self.session_users.pop(session, None)

    def exchange(self, token: str) -> str | None:
        """Trade the one-time token for a session id. It works once."""
        expected = self.start_token
        if not expected or not hmac.compare_digest(token.encode(), expected.encode()):
            return None
        self.start_token = None
        return self.open_session(self.local_user)

    def session_of(self, request: Request) -> str | None:
        session = request.cookies.get(COOKIE)
        if session not in self.sessions:
            return None
        user = self.session_users.get(session)
        if user is not None and user[1] < time.time():
            self.close_session(session)
            return None
        return session

    def _session_identity(self, session: str) -> Identity | None:
        user_id = self.session_users.get(session, (self.local_user, 0.0))[0]
        if not self.remote:
            return session_identity(user_id, admin=True)  # the one local user owns the machine
        user = self.users.get(user_id)
        if user is None:  # removed from the users file since signing in
            self.close_session(session)
            return None
        return session_identity(user.user_id, user.admin)

    async def _key_identity(self, request: Request) -> Identity | None | bool:
        """The caller's identity from an API key; None when the key is not accepted; False when none was sent."""
        header = request.headers.get("authorization")
        if header is None:
            return False
        kind, _, value = header.partition(" ")
        if kind.lower() != "bearer" or not value.strip() or self.keys is None:
            return None
        key = await self.keys.find(value.strip())
        if key is None:
            return None
        if self.remote:
            user = self.users.get(key["user_id"])
            if user is None:
                return None
            admin = user.admin
        else:
            if key["user_id"] != self.local_user:
                return None
            admin = True
        scopes = effective_scopes(key["scopes"], admin)
        return Identity(key["user_id"], admin, "key", scopes, key_id=key["id"])

    def check(self, request: Request) -> JSONResponse | None:
        """The checks that need no identity: host, origin, and what may be asked outside the API."""
        if request.headers.get("host") not in self.hosts:
            where = "its public address" if self.remote else "127.0.0.1 or localhost"
            return _refuse(403, "host", f"this server only answers on {where}")
        origin = request.headers.get("origin")
        if origin is not None and origin not in self.origins:
            return _refuse(403, "origin", "requests from another origin are not accepted")
        path = request.url.path
        if api_route(path) is None and request.method not in SAFE_METHODS:
            if not (self.remote and path in SIGN_IN_POSTS):
                return _refuse(405, "method", "not allowed")
            if origin is None:
                return _refuse(403, "origin", "a state-changing request must carry an Origin header")
        return None

    async def identify(self, request: Request) -> tuple[JSONResponse | None, Identity | None]:
        """(refusal, identity). A refusal ends the request; no identity means a path outside the API."""
        refusal = self.check(request)
        if refusal is not None:
            return refusal, None
        route = api_route(request.url.path)
        if route is None:
            return None, None  # sign-in and the static UI files

        by_key = await self._key_identity(request)
        if by_key is None:
            return _refuse(401, "key", "this API key is not valid or has been revoked"), None
        if by_key is not False:
            identity: Identity = by_key  # type: ignore[assignment]
        else:
            session = self.session_of(request)
            found = self._session_identity(session) if session else None
            if found is None:
                how = "sign in, or send an API key" if self.remote else "open the start URL printed in the terminal"
                return _refuse(401, "session", how), None
            identity = found
            if request.method not in SAFE_METHODS:
                if request.headers.get("origin") is None:
                    return _refuse(403, "origin", "a state-changing request must carry an Origin header"), None
                sent = request.headers.get(CSRF_HEADER, "")
                if not hmac.compare_digest(sent.encode(), self.sessions[session].encode()):
                    return _refuse(403, "csrf", "missing or wrong CSRF token"), None

        scope = required_scope(request.method, route)
        if scope == "session":
            if identity.via != "session":
                return _refuse(403, "scope", "API keys are managed by a signed-in user, not by an API key"), None
        elif not identity.allows(scope):
            what = (f"this key has no {scope!r} scope" if identity.via == "key"
                    else "this needs an admin user")
            return _refuse(403, "scope", what, scope=scope), None
        return None, identity


def _refuse(status: int, guard: str, message: str, **extra: Any) -> JSONResponse:
    return JSONResponse({"error": message, "guard": guard, **extra}, status_code=status)
