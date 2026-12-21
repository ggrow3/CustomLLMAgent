"""Who is asking: users, password and OIDC sign-in, and scoped API keys (`deployment-and-api.md` R1, R2).

- **Users** are configured in a file (`config/users.yaml`, or `USERS_FILE`).
  A user has a name, which is the user id everything is kept under, an
  `admin` mark, and what proves who they are: a password hash
  (`AUTH_MODE=password`) or the subject their identity provider gives them
  (`AUTH_MODE=oidc`). No password is ever stored, only its scrypt hash.
- **API keys** belong to one user and carry scopes. A key's value is made
  here, returned once by the call that creates it, and kept only as a
  SHA-256 hash. The value is 256 random bits, so a fast hash is enough: there
  is nothing to guess.
- **Scopes** are `read`, `run`, `approve` and `admin`. `run`, `approve` and
  `admin` each include `read`; none of them includes another. Only an admin
  user can hold `admin`.

To make a password hash for the users file:

    python -m app.auth
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

import aiosqlite
import httpx2 as httpx
import yaml

from app.config import ConfigError, Settings
from app.workspace import validate_id

SCOPES = ("read", "run", "approve", "admin")
AUTH_MODES = ("password", "oidc")
KEY_PREFIX = "agk"

# scrypt cost: about 16 MiB and well under a second per check.
_SCRYPT = {"n": 2**14, "r": 8, "p": 1}


class AuthError(Exception):
    """A sign-in or a key that is not accepted. The message is safe to show."""


# --- identity ----------------------------------------------------------------

@dataclass(frozen=True)
class Identity:
    """The authenticated caller of one request."""

    user_id: str
    admin: bool
    via: str  # "session" (a signed-in browser) or "key" (an API key)
    scopes: frozenset[str]
    key_id: str | None = None

    def allows(self, scope: str) -> bool:
        return scope in self.scopes

    @property
    def how(self) -> str:
        """For the audit log: how this caller proved who they are."""
        return f"key:{self.key_id}" if self.key_id else "session"


def session_identity(user_id: str, admin: bool) -> Identity:
    scopes = {"read", "run", "approve"} | ({"admin"} if admin else set())
    return Identity(user_id, admin, "session", frozenset(scopes))


def effective_scopes(scopes: Any, admin: bool) -> frozenset[str]:
    """What a key may do now: its scopes, `read` with any of them, and `admin` only for an admin user."""
    held = {s for s in scopes if s in SCOPES}
    if not admin:
        held.discard("admin")
    if held:
        held.add("read")
    return frozenset(held)


# The caller of the request being handled. Set by the server for each request.
current: contextvars.ContextVar[Identity | None] = contextvars.ContextVar("identity", default=None)


def required_scope(method: str, path: str) -> str:
    """The scope a request needs. `path` is the route below the API prefix, such as `/threads/abc/approve`.

    `session`: only a signed-in browser may do it, never an API key (managing API keys).
    """
    parts = [p for p in path.split("/") if p]
    head = parts[0] if parts else ""
    if head == "keys":
        return "session"
    reading = method in ("GET", "HEAD", "OPTIONS")
    if (head == "models" and parts[1:2] == ["audit"]) or parts[:2] == ["costs", "users"]:
        return "admin"  # everyone's changes and approvals; every user's totals
    if reading:
        return "read"
    if head in ("models", "settings", "qualify"):
        return "admin"  # model configuration, guards, and calls to a model outside a run
    if head == "threads" and parts[2:3] == ["approve"]:
        return "approve"
    return "run"


# --- passwords -----------------------------------------------------------------

def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    if len(password) < 12:
        raise AuthError("a password needs at least 12 characters")
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, dklen=32, maxmem=64 * 2**20, **_SCRYPT)
    return f"scrypt${_SCRYPT['n']}${_SCRYPT['r']}${_SCRYPT['p']}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        kind, n, r, p, salt, digest = stored.split("$")
        if kind != "scrypt":
            return False
        made = hashlib.scrypt(password.encode(), salt=_unb64(salt), dklen=32, maxmem=64 * 2**20,
                              n=int(n), r=int(r), p=int(p))
        return hmac.compare_digest(made, _unb64(digest))
    except (ValueError, TypeError):
        return False


# A hash to check against when the user does not exist, so that answer takes as long.
_NOBODY = hash_password("no such user, no such user")


# --- users ---------------------------------------------------------------------

@dataclass(frozen=True)
class User:
    user_id: str
    admin: bool = False
    password_hash: str | None = field(default=None, repr=False)
    oidc_subject: str | None = None


def load_users(path: Path) -> dict[str, User]:
    """The configured users. A missing file is no users."""
    if not path.is_file():
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name}: not valid YAML: {exc}") from exc
    entries = raw.get("users") if isinstance(raw, dict) else None
    if entries is None:
        return {}
    if not isinstance(entries, dict):
        raise ConfigError(f"{path.name}: `users` is a mapping of user name to settings")
    users = {}
    for name, value in entries.items():
        name = str(name)
        try:
            validate_id(name, "user name")
        except ValueError as exc:
            raise ConfigError(f"{path.name}: {exc}") from exc
        value = value or {}
        unknown = set(value) - {"admin", "password_hash", "oidc_subject"} if isinstance(value, dict) else {"?"}
        if not isinstance(value, dict) or unknown:
            raise ConfigError(f"{path.name}: user {name!r} takes admin, password_hash and oidc_subject")
        if "password" in value:
            raise ConfigError(f"{path.name}: user {name!r}: store a password_hash, never a password")
        users[name] = User(name, bool(value.get("admin")),
                           str(value["password_hash"]) if value.get("password_hash") else None,
                           str(value["oidc_subject"]) if value.get("oidc_subject") else None)
    return users


def usable_users(users: dict[str, User], mode: str | None) -> dict[str, User]:
    """The users who can sign in with this mode."""
    if mode == "password":
        return {n: u for n, u in users.items() if u.password_hash and u.password_hash.startswith("scrypt$")}
    if mode == "oidc":
        return {n: u for n, u in users.items() if u.oidc_subject}
    return {}


def check_password(users: dict[str, User], name: str, password: str) -> User | None:
    user = users.get(name)
    if user is None or not user.password_hash:
        verify_password(password, _NOBODY)
        return None
    return user if verify_password(password, user.password_hash) else None


class Throttle:
    """After a few wrong passwords for a name, sign-in for that name waits."""

    def __init__(self, attempts: int = 5, window: float = 900.0) -> None:
        self.attempts, self.window = attempts, window
        self._failed: dict[str, list[float]] = {}

    def blocked(self, name: str, now: float | None = None) -> float:
        """Seconds until this name may try again; 0 when it may now."""
        now = time.time() if now is None else now
        recent = [t for t in self._failed.get(name, []) if now - t < self.window]
        self._failed[name] = recent
        return max(0.0, recent[0] + self.window - now) if len(recent) >= self.attempts else 0.0

    def failed(self, name: str, now: float | None = None) -> None:
        if len(self._failed) > 10_000:  # names nobody has: do not let the table grow without end
            self._failed.clear()
        self._failed.setdefault(name, []).append(time.time() if now is None else now)

    def passed(self, name: str) -> None:
        self._failed.pop(name, None)


# --- remote mode: what must be in place before the server starts ------------------

def public_origin(url: str | None) -> tuple[str, str] | None:
    """(origin, host as a browser sends it) of PUBLIC_URL, or None when it is not a usable address."""
    if not url:
        return None
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.path not in ("", "/") or parts.query:
        return None
    return f"{parts.scheme}://{parts.netloc}", parts.netloc


def remote_problems(settings: Settings) -> list[str]:
    """What remote mode still needs. Empty: it may start."""
    missing = []
    if settings.db_backend != "postgres" or not settings.postgres_uri:
        missing.append("Postgres (set DB_BACKEND=postgres and POSTGRES_URI)")
    origin = public_origin(settings.public_url)
    if origin is None or not origin[0].startswith("https://"):
        missing.append("TLS (set PUBLIC_URL to the https:// address the bundled Caddy proxy serves, "
                       "such as https://agent.example.com)")
    if settings.auth_mode not in AUTH_MODES:
        missing.append("authentication (set AUTH_MODE=password or AUTH_MODE=oidc)")
    else:
        if settings.auth_mode == "oidc" and not (settings.oidc_issuer and settings.oidc_client_id
                                                 and settings.oidc_client_secret):
            missing.append("authentication (AUTH_MODE=oidc needs OIDC_ISSUER, OIDC_CLIENT_ID and OIDC_CLIENT_SECRET)")
        if settings.auth_mode == "oidc" and settings.oidc_issuer and not settings.oidc_issuer.startswith("https://"):
            missing.append("authentication (OIDC_ISSUER must be an https:// address)")
        if not usable_users(load_users(settings.users_file), settings.auth_mode):
            what = "a password_hash" if settings.auth_mode == "password" else "an oidc_subject"
            missing.append(f"authentication (no user with {what} in {settings.users_file}; "
                           "a server with no user could not be signed in to)")
    return missing


def check_remote(settings: Settings) -> None:
    """Refuse to start remote mode unless Postgres, TLS and authentication are all in place."""
    if settings.deploy != "remote":
        return
    missing = remote_problems(settings)
    if missing:
        raise ConfigError("--deploy remote cannot start. Missing: " + "; ".join(missing))
    if settings.safety == "autonomous":
        raise ConfigError("--safety autonomous is disabled with --deploy remote: the loosest tier there is sandboxed")


# --- API keys --------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
    id        TEXT PRIMARY KEY,
    user_id   TEXT NOT NULL,
    name      TEXT NOT NULL,
    scopes    TEXT NOT NULL,      -- JSON list
    hash      TEXT NOT NULL UNIQUE, -- SHA-256 of the key's value; the value itself is never stored
    created   REAL NOT NULL,
    revoked   REAL,
    last_used REAL
);
CREATE INDEX IF NOT EXISTS api_keys_user ON api_keys (user_id);
-- Which key started a thread, for cost totals per key. A thread started in the browser has no row.
CREATE TABLE IF NOT EXISTS thread_keys (
    thread_id TEXT PRIMARY KEY,
    key_id    TEXT NOT NULL
);
"""


def hash_key(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _key_row(row: Any) -> dict[str, Any]:
    return {"id": row[0], "user_id": row[1], "name": row[2], "scopes": json.loads(row[3]),
            "created": row[4], "revoked": row[5], "last_used": row[6]}


_KEY_COLUMNS = "id, user_id, name, scopes, created, revoked, last_used"


class KeyStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def _open(self) -> aiosqlite.Connection:
        """The connection, opened at first use."""
        async with self._lock:
            if self._db is None:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
                db = await aiosqlite.connect(self._db_path)
                await db.executescript(_SCHEMA)
                await db.commit()
                self._db = db
        return self._db

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def create(self, user_id: str, name: str, scopes: list[str], *, admin: bool) -> tuple[dict[str, Any], str]:
        """Make a key. Returns its record and its value; the value exists nowhere else afterwards."""
        db = await self._open()
        name = " ".join(str(name or "").split())
        if not name or len(name) > 80:
            raise AuthError("a key needs a name of 1 to 80 characters")
        if not isinstance(scopes, list) or not scopes or any(s not in SCOPES for s in scopes):
            raise AuthError("scopes: one or more of " + ", ".join(SCOPES))
        if "admin" in scopes and not admin:
            raise AuthError("only an admin user can make a key with the admin scope")
        key_id = secrets.token_hex(6)
        value = f"{KEY_PREFIX}_{key_id}_{secrets.token_urlsafe(32)}"
        ordered = [s for s in SCOPES if s in scopes]
        await db.execute(
            "INSERT INTO api_keys (id, user_id, name, scopes, hash, created) VALUES (?, ?, ?, ?, ?, ?)",
            (key_id, user_id, name, json.dumps(ordered), hash_key(value), time.time()))
        await db.commit()
        return (await self.get(user_id, key_id)), value  # type: ignore[return-value]

    async def get(self, user_id: str, key_id: str) -> dict[str, Any] | None:
        db = await self._open()
        cur = await db.execute(
            f"SELECT {_KEY_COLUMNS} FROM api_keys WHERE user_id = ? AND id = ?", (user_id, key_id))
        row = await cur.fetchone()
        return _key_row(row) if row else None

    async def list(self, user_id: str) -> list[dict[str, Any]]:
        db = await self._open()
        cur = await db.execute(
            f"SELECT {_KEY_COLUMNS} FROM api_keys WHERE user_id = ? ORDER BY created DESC, id", (user_id,))
        return [_key_row(row) for row in await cur.fetchall()]

    async def revoke(self, user_id: str, key_id: str) -> bool:
        """Stop a key working, at once and for good. Only its owner's key."""
        db = await self._open()
        cur = await db.execute(
            "UPDATE api_keys SET revoked = ? WHERE user_id = ? AND id = ? AND revoked IS NULL",
            (time.time(), user_id, key_id))
        await db.commit()
        return cur.rowcount > 0

    async def find(self, value: str) -> dict[str, Any] | None:
        """The key with this value, unless it was revoked."""
        db = await self._open()
        if not value.startswith(KEY_PREFIX + "_"):
            return None
        cur = await db.execute(
            f"SELECT {_KEY_COLUMNS} FROM api_keys WHERE hash = ? AND revoked IS NULL", (hash_key(value),))
        row = await cur.fetchone()
        if row is None:
            return None
        await db.execute("UPDATE api_keys SET last_used = ? WHERE id = ?", (time.time(), row[0]))
        await db.commit()
        return _key_row(row)

    async def started(self, thread_id: str, key_id: str) -> None:
        db = await self._open()
        await db.execute(
            "INSERT OR REPLACE INTO thread_keys (thread_id, key_id) VALUES (?, ?)", (thread_id, key_id))
        await db.commit()

    async def key_of(self, thread_id: str) -> str | None:
        db = await self._open()
        cur = await db.execute("SELECT key_id FROM thread_keys WHERE thread_id = ?", (thread_id,))
        row = await cur.fetchone()
        return row[0] if row else None

    async def threads_by_key(self) -> dict[str, str]:
        db = await self._open()
        cur = await db.execute("SELECT thread_id, key_id FROM thread_keys")
        return {thread_id: key_id for thread_id, key_id in await cur.fetchall()}


# --- OIDC: sign in with the organisation's identity provider ----------------------

class Oidc:
    """The authorization-code flow with PKCE (OpenID Connect Core 1.0).

    The browser is sent to the provider, comes back with a code, and the code
    is exchanged here for an ID token. The token's signature, issuer, audience,
    expiry and nonce are checked, and its subject must be a configured user's
    `oidc_subject`. Anyone else the provider knows is turned away.
    """

    PENDING_SECONDS = 600

    def __init__(self, issuer: str, client_id: str, client_secret: str, redirect_uri: str,
                 transport: Any = None) -> None:
        self.issuer = issuer.rstrip("/")
        self.client_id, self._secret, self.redirect_uri = client_id, client_secret, redirect_uri
        self._transport = transport
        self._pending: dict[str, tuple[str, str, float]] = {}  # state -> (nonce, code verifier, made)
        self._config: dict[str, Any] | None = None

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self._transport, timeout=15.0, follow_redirects=False)

    async def _discover(self) -> dict[str, Any]:
        if self._config is None:
            async with self._client() as client:
                response = await client.get(self.issuer + "/.well-known/openid-configuration")
            if response.status_code != 200:
                raise AuthError("the identity provider's configuration could not be read")
            config = response.json()
            if str(config.get("issuer", "")).rstrip("/") != self.issuer:
                raise AuthError("the identity provider's configuration names another issuer")
            for name in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
                if not str(config.get(name, "")).startswith("https://"):
                    raise AuthError(f"the identity provider's configuration has no https {name}")
            self._config = config
        return self._config

    async def start(self) -> str:
        """The provider address to send the browser to."""
        config = await self._discover()
        now = time.time()
        self._pending = {s: v for s, v in self._pending.items() if now - v[2] < self.PENDING_SECONDS}
        if len(self._pending) > 1000:
            raise AuthError("too many sign-ins are under way; try again in a few minutes")
        state, nonce, verifier = (secrets.token_urlsafe(32) for _ in range(3))
        self._pending[state] = (nonce, verifier, now)
        challenge = _b64(hashlib.sha256(verifier.encode()).digest())
        return config["authorization_endpoint"] + "?" + urlencode({
            "response_type": "code", "client_id": self.client_id, "redirect_uri": self.redirect_uri,
            "scope": "openid", "state": state, "nonce": nonce,
            "code_challenge": challenge, "code_challenge_method": "S256"})

    async def finish(self, state: str, code: str, users: dict[str, User]) -> User:
        """Exchange the code and return the configured user it belongs to."""
        import jwt

        pending = self._pending.pop(state, None)
        if pending is None or time.time() - pending[2] > self.PENDING_SECONDS or not code:
            raise AuthError("this sign-in was not started here or has expired; start again")
        nonce, verifier, _ = pending
        config = await self._discover()
        async with self._client() as client:
            answer = await client.post(config["token_endpoint"], data={
                "grant_type": "authorization_code", "code": code, "redirect_uri": self.redirect_uri,
                "client_id": self.client_id, "client_secret": self._secret, "code_verifier": verifier})
            if answer.status_code != 200 or not isinstance(answer.json().get("id_token"), str):
                raise AuthError("the identity provider did not accept the sign-in")
            token = answer.json()["id_token"]
            keys = await client.get(config["jwks_uri"])
        if keys.status_code != 200:
            raise AuthError("the identity provider's signing keys could not be read")
        try:
            header = jwt.get_unverified_header(token)
            signing = jwt.PyJWKSet.from_dict(keys.json())[header.get("kid", "")]
            claims = jwt.decode(token, signing, algorithms=["RS256", "ES256"], audience=self.client_id,
                                issuer=[self.issuer, self.issuer + "/"], leeway=30,
                                options={"require": ["exp", "iat", "sub", "aud", "iss"]})
        except (jwt.PyJWTError, KeyError, ValueError) as exc:
            raise AuthError("the identity provider's token could not be verified") from exc
        if not hmac.compare_digest(str(claims.get("nonce", "")), nonce):
            raise AuthError("the identity provider's token belongs to another sign-in")
        subject = str(claims["sub"])
        for user in users.values():
            if user.oidc_subject and hmac.compare_digest(user.oidc_subject, subject):
                return user
        raise AuthError("you are signed in at the identity provider, but are not a user of this server")


def main() -> None:
    """Print the hash of a password typed at the prompt, for the users file."""
    import getpass

    first = getpass.getpass("Password (at least 12 characters): ")
    if first != getpass.getpass("Again: "):
        raise SystemExit("the two did not match")
    try:
        print(hash_password(first))
    except AuthError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
