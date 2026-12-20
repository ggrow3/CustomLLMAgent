"""Local authentication and request checks (`ui.md` U2).

- A one-time token in the start URL is exchanged for an HttpOnly,
  SameSite=Strict session cookie; the token then stops working.
- Every request must carry a `Host` of `127.0.0.1:<port>` or
  `localhost:<port>` (defence against DNS rebinding), and any `Origin` it
  carries must be this server.
- Every state-changing request also needs the session cookie, an `Origin`
  that matches the server, and the session's CSRF token in a header.
"""

from __future__ import annotations

import hmac
import secrets

from fastapi import Request
from fastapi.responses import JSONResponse

COOKIE = "agent_session"
CSRF_HEADER = "x-csrf-token"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class Security:
    def __init__(self, port: int, token: str | None = None) -> None:
        self.port = port
        self.start_token: str | None = token or secrets.token_urlsafe(32)
        self.sessions: dict[str, str] = {}  # session id -> CSRF token

    @property
    def hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    @property
    def origins(self) -> set[str]:
        return {f"http://{host}" for host in self.hosts}

    def start_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/auth?token={self.start_token}"

    def exchange(self, token: str) -> str | None:
        """Trade the one-time token for a session id. It works once."""
        expected = self.start_token
        if not expected or not hmac.compare_digest(token.encode(), expected.encode()):
            return None
        self.start_token = None
        session = secrets.token_urlsafe(32)
        self.sessions[session] = secrets.token_urlsafe(32)
        return session

    def session_of(self, request: Request) -> str | None:
        session = request.cookies.get(COOKIE)
        return session if session in self.sessions else None

    def check(self, request: Request) -> JSONResponse | None:
        """Return a refusal, or None when the request may proceed."""
        if request.headers.get("host") not in self.hosts:
            return _refuse(403, "host", "this server only answers on 127.0.0.1 or localhost")
        origin = request.headers.get("origin")
        if origin is not None and origin not in self.origins:
            return _refuse(403, "origin", "requests from another origin are not accepted")

        path = request.url.path
        if not path.startswith("/api/"):
            if request.method not in SAFE_METHODS:
                return _refuse(405, "method", "not allowed")
            return None  # the start URL and the static UI files

        session = self.session_of(request)
        if session is None:
            return _refuse(401, "session", "open the start URL printed in the terminal")
        if request.method not in SAFE_METHODS:
            if origin is None:
                return _refuse(403, "origin", "a state-changing request must carry an Origin header")
            sent = request.headers.get(CSRF_HEADER, "")
            if not hmac.compare_digest(sent.encode(), self.sessions[session].encode()):
                return _refuse(403, "csrf", "missing or wrong CSRF token")
        return None


def _refuse(status: int, guard: str, message: str) -> JSONResponse:
    return JSONResponse({"error": message, "guard": guard}, status_code=status)
