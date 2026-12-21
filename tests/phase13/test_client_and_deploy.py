"""The Python client, OIDC sign-in, and the remote compose stack (`phase-13.md`)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx2 as httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from app import auth
from tests.conftest import Script, call, text
from tests.phase13.support import local, remote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "client"))
from agent_client import AgentClient, ApiError  # noqa: E402


# --- P13-D09: the Python client ----------------------------------------------------

async def test_p13_d09_the_client_starts_streams_approves_reads_cost_and_downloads(tmp_path):
    script = Script(call("write_file", path="out/hello.txt", content="hello from the run\n"),
                    text("the file is written"), text("done"))
    async with local(tmp_path, script) as (box, browser):
        key = (await browser.make_key("read", "run", "approve", name="client test"))["value"]
        async with AgentClient(box.base, key) as agent:
            who = await agent.session()
            assert (who["user"], who["via"], who["scopes"]) == ("local", "key", ["read", "run", "approve"])
            # Start a run. In the safe tier its write waits for an approval.
            thread_id = await agent.start_run("write the file", safety="safe")
            # Stream it, approving the write when it is asked for.
            seen, approved = [], []
            async for event in agent.stream(thread_id):
                seen.append(event)
                if event.type == "approval_request" and event.data["tool_call_id"] not in {c["tool_call_id"] for c in approved}:
                    approved += await agent.approve_all(thread_id)
            kinds = [event.type for event in seen]
            assert kinds[0] == "run_start" and kinds[-1] == "run_end" and seen[-1].data["status"] == "done"
            assert [c["tool"] for c in approved] == ["write_file"]
            assert approved[0]["args"] == {"path": "out/hello.txt", "content": "hello from the run\n"}
            assert kinds.index("approval_request") < kinds.index("approval_decision") < kinds.index("tool_result")
            # The stream is the event record: in order, nothing twice, nothing missing.
            ids = [event.id for event in seen]
            assert ids == sorted(set(ids))
            stored = [e for e in await agent.events(thread_id)]
            assert [e.id for e in stored if e.type in set(kinds)] == ids or set(ids) <= {e.id for e in stored}
            # Picking the stream up later repeats nothing that was already seen.
            later = [event async for event in agent.stream(thread_id, after=ids[len(ids) // 2])]
            assert later and later[0].id > ids[len(ids) // 2] and later[-1].type == "run_end"
            assert (await agent.thread(thread_id))["status"] == "done"
            # The run's cost.
            cost = await agent.cost(thread_id)
            assert cost["total"]["tokens_in"] > 0 and cost["total"]["local_calls"] >= 2
            assert cost["total"]["cost_text"] == "local, no charge"
            assert {row["key"] for row in cost["by_role"]} == {"planner", "executor"}
            assert (await agent.costs())["totals"]["all_time"]["tokens_in"] == cost["total"]["tokens_in"]
            # Its artifact: listed, downloaded, and the same bytes as on the server's disk.
            files = await agent.artifacts(thread_id)
            assert {"kind": "workspace", "path": "out/hello.txt", "size": 19} in files
            target = tmp_path / "downloaded.txt"
            content = await agent.download(thread_id, "workspace", "out/hello.txt", to=target)
            on_disk = box.h.settings.data_dir / "local" / "workspaces" / thread_id / "out" / "hello.txt"
            assert content == b"hello from the run\n" == target.read_bytes() == on_disk.read_bytes()
            with pytest.raises(ApiError) as missing:
                await agent.download(thread_id, "workspace", "no/such/file.txt")
            assert missing.value.status == 404
            # The rest of the API through the same client: threads, checkpoints, the schema.
            assert [t["thread_id"] for t in await agent.threads()] == [thread_id]
            assert len(await agent.checkpoints(thread_id)) >= 3
            assert "/api/v1/threads" in (await agent.openapi())["paths"]
            assert "guards" in await agent.models()
        # The server's cost totals per key count this run under the client's key.
        per_key = (await browser.get("/costs/keys")).json()["keys"]
        assert [(row["name"], row["threads"]) for row in per_key] == [("client test", 1), ("Signed in (no key)", 0)]
        assert per_key[0]["tokens_in"] > 0


async def test_p13_d09_the_client_reports_what_a_key_may_not_do(tmp_path):
    script = Script(call("write_file", path="a.txt", content="x"), text("written"), text("done"))
    async with local(tmp_path, script) as (box, browser):
        reader = (await browser.make_key("read", name="reader"))["value"]
        runner = (await browser.make_key("run", name="runner"))["value"]
        async with AgentClient(box.base, reader) as looking, AgentClient(box.base, runner) as running:
            with pytest.raises(ApiError) as refused:
                await looking.start_run("write the file")
            assert (refused.value.status, refused.value.guard, refused.value.detail["scope"]) == (403, "scope", "run")
            thread_id = await running.start_run("write the file")
            assert await running.pending(thread_id, wait=10.0)
            with pytest.raises(ApiError) as refused:
                await running.approve_all(thread_id)
            assert (refused.value.status, refused.value.detail["scope"]) == (403, "approve")
            # No guard is loosened from a client either: the server names the guard.
            with pytest.raises(ApiError) as refused:
                await running.tighten_guards(local_only=True)
            assert (refused.value.status, refused.value.detail["scope"]) == (403, "admin")
            await running.stop(thread_id)
        async with AgentClient(box.base, "agk_000000000000_not-a-key") as nobody:
            with pytest.raises(ApiError) as refused:
                await nobody.threads()
            assert refused.value.status == 401


def test_p13_d09_the_client_is_one_file_with_one_dependency():
    source = (ROOT / "client" / "agent_client.py").read_text(encoding="utf-8")
    imported = {line.split()[1].split(".")[0] for line in source.splitlines()
                if line.startswith(("import ", "from ")) and not line.startswith("from __future__")}
    assert imported - set(sys.stdlib_module_names) == {"httpx2"}
    assert "/api/v1" in source and (ROOT / "client" / "README.md").is_file()


# --- OIDC sign-in (P13-D02: authentication) ----------------------------------------

ISSUER = "https://id.example.test"


class Provider:
    """An identity provider, as far as this server talks to one. Answers from memory; no network."""

    def __init__(self) -> None:
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.subject, self.nonce_override, self.audience, self.sign_with = "sub-alice", None, "agent-client", self.key
        self.expires_in = 300
        self.challenges: dict[str, str] = {}  # code -> PKCE challenge the browser was sent with
        self.nonces: dict[str, str] = {}
        self.token_requests: list[dict[str, str]] = []
        self.transport = httpx.MockTransport(self.handle)

    def authorize(self, location: str) -> tuple[str, str]:
        """What the provider does when the browser arrives: remember the request, hand back a code."""
        query = {k: v[0] for k, v in parse_qs(urlsplit(location).query).items()}
        assert location.startswith(ISSUER + "/authorize?") and query["response_type"] == "code"
        assert query["client_id"] == "agent-client" and query["scope"] == "openid"
        assert query["code_challenge_method"] == "S256" and query["redirect_uri"].endswith("/auth/oidc/callback")
        code = f"code-{len(self.challenges)}"
        self.challenges[code], self.nonces[code] = query["code_challenge"], query["nonce"]
        return query["state"], code

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/.well-known/openid-configuration":
            return httpx.Response(200, json={
                "issuer": ISSUER, "authorization_endpoint": ISSUER + "/authorize",
                "token_endpoint": ISSUER + "/token", "jwks_uri": ISSUER + "/keys"})
        if path == "/keys":
            return httpx.Response(200, json={"keys": [
                {**RSAAlgorithm.to_jwk(self.key.public_key(), as_dict=True), "kid": "k1", "use": "sig", "alg": "RS256"}]})
        if path == "/token":
            form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
            self.token_requests.append(form)
            code = form.get("code", "")
            made = base64.urlsafe_b64encode(hashlib.sha256(form.get("code_verifier", "").encode()).digest())
            if (form.get("client_secret") != "s3cret-for-tests" or code not in self.challenges
                    or made.decode().rstrip("=") != self.challenges[code]):
                return httpx.Response(400, json={"error": "invalid_grant"})
            now = int(time.time())
            claims = {"iss": ISSUER, "aud": self.audience, "sub": self.subject, "iat": now,
                      "exp": now + self.expires_in, "nonce": self.nonce_override or self.nonces[code]}
            token = jwt.encode(claims, self.sign_with, algorithm="RS256", headers={"kid": "k1"})
            return httpx.Response(200, json={"id_token": token, "token_type": "Bearer", "access_token": "unused"})
        return httpx.Response(404)


async def test_p13_d02_oidc_sign_in_accepts_only_a_verified_token_of_a_configured_user(tmp_path):
    provider = Provider()
    subjects = {"alice": "sub-alice", "bob": "sub-bob"}
    oidc = auth.Oidc(ISSUER, "agent-client", "s3cret-for-tests", "http://127.0.0.1/auth/oidc/callback",
                     transport=provider.transport)
    async with remote(tmp_path, auth_mode="oidc", subjects=subjects, app_kwargs={"oidc": oidc}) as r:

        async def sign_in(visitor) -> httpx.Response:
            start = await visitor.http.get("/auth/oidc/start")
            assert start.status_code == 303
            state, code = provider.authorize(start.headers["location"])
            return await visitor.http.get("/auth/oidc/callback", params={"state": state, "code": code})

        # A configured user, a token that verifies: signed in as that user.
        alice = r.caller()
        done = await sign_in(alice)
        assert done.status_code == 303 and done.headers["location"] == "/"
        assert "httponly" in done.headers["set-cookie"].lower()
        session = (await alice.get("/session")).json()
        assert (session["user"], session["admin"], session["auth_mode"]) == ("alice", True, "oidc")
        sent = provider.token_requests[-1]
        assert sent["grant_type"] == "authorization_code" and len(sent["code_verifier"]) >= 43
        # Bob is himself, not an admin.
        provider.subject = "sub-bob"
        bob = r.caller()
        await sign_in(bob)
        assert ((await bob.get("/session")).json()["user"], (await bob.get("/session")).json()["admin"]) == ("bob", False)

        async def refused(visitor) -> bool:
            answer = await sign_in(visitor)
            return (answer.status_code == 303 and answer.headers["location"] == "/login?refused=1"
                    and "set-cookie" not in answer.headers and (await visitor.get("/session")).status_code == 401)

        # Someone the provider knows and this server does not.
        provider.subject = "sub-mallory"
        assert await refused(r.caller())
        provider.subject = "sub-alice"
        # A token for another sign-in (wrong nonce), for another application (wrong audience), expired,
        # or signed with a key that is not the provider's.
        provider.nonce_override = "someone-elses-nonce"
        assert await refused(r.caller())
        provider.nonce_override = None
        provider.audience = "another-app"
        assert await refused(r.caller())
        provider.audience = "agent-client"
        provider.expires_in = -3600
        assert await refused(r.caller())
        provider.expires_in = 300
        provider.sign_with = provider.other
        assert await refused(r.caller())
        provider.sign_with = provider.key
        # A callback nobody started, and a state used twice.
        stranger = r.caller()
        forged = await stranger.http.get("/auth/oidc/callback", params={"state": "made-up", "code": "code-0"})
        assert forged.headers["location"] == "/login?refused=1" and "set-cookie" not in forged.headers
        start = await stranger.http.get("/auth/oidc/start")
        state, code = provider.authorize(start.headers["location"])
        first = await stranger.http.get("/auth/oidc/callback", params={"state": state, "code": code})
        again = await r.caller().http.get("/auth/oidc/callback", params={"state": state, "code": code})
        assert first.headers["location"] == "/" and again.headers["location"] == "/login?refused=1"
        # There is no password sign-in on this server.
        login = await r.caller().http.post("/auth/login", json={"user": "alice", "password": "x" * 20},
                                           headers={"Origin": r.base})
        assert login.status_code == 404
        # The audit log has who signed in and each refusal, without any token.
        log = (r.h.settings.data_dir / "model_audit.jsonl").read_text(encoding="utf-8")
        assert log.count('"signed in"') == 3 and log.count('"sign-in refused"') >= 5 and "eyJ" not in log


async def test_p13_d02_oidc_refuses_a_provider_that_is_not_the_configured_one():
    def other_issuer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"issuer": "https://elsewhere.example", "authorization_endpoint":
                                         ISSUER + "/authorize", "token_endpoint": ISSUER + "/token",
                                         "jwks_uri": ISSUER + "/keys"})

    def plain_http(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"issuer": ISSUER, "authorization_endpoint": ISSUER + "/authorize",
                                         "token_endpoint": "http://id.example.test/token",
                                         "jwks_uri": ISSUER + "/keys"})

    for handler, said in ((other_issuer, "another issuer"), (plain_http, "no https token_endpoint")):
        oidc = auth.Oidc(ISSUER, "a", "b", "https://agent.example.com/auth/oidc/callback",
                         transport=httpx.MockTransport(handler))
        with pytest.raises(auth.AuthError, match=said):
            await oidc.start()


# --- P13-D11: the remote compose stack publishes port 443 and nothing else ----------

def _compose_config() -> dict:
    env = {**os.environ, "PUBLIC_HOST": "agent.example.com", "AUTH_MODE": "password",
           "POSTGRES_PASSWORD": "a-password-for-the-test", "AGENT_DATA_DIR": "/srv/agent/data"}
    result = subprocess.run(
        ["docker", "compose", "-f", str(ROOT / "docker-compose.remote.yml"), "config", "--format", "json"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_p13_d11_the_remote_compose_file_publishes_only_port_443(docker):
    config = _compose_config()
    services = config["services"]
    # What R1 says the stack bundles (crawl4ai is there as well, for Research's page fetch).
    assert {"app", "postgres", "caddy", "searxng", "phoenix", "sandbox"} <= set(services)
    published = {name: [(str(p.get("published")), p.get("target"), p.get("host_ip")) for p in service.get("ports", [])]
                 for name, service in services.items() if service.get("ports")}
    assert published == {"caddy": [("443", 443, None)]}
    # No service reaches the host's network another way.
    assert not [name for name, service in services.items() if service.get("network_mode") == "host"]
    # The services the app must find at localhost share its network and nothing else.
    for name in ("searxng", "phoenix", "crawl4ai"):
        assert services[name]["network_mode"] == "service:app"
    assert services["sandbox"]["network_mode"] == "none"
    # The app is started in remote mode, with what remote mode requires, and from the stack's own settings.
    app_env = services["app"]["environment"]
    assert app_env["DB_BACKEND"] == "postgres" and app_env["POSTGRES_URI"].startswith("postgresql://agent:")
    assert app_env["PUBLIC_URL"] == "https://agent.example.com" and app_env["AUTH_MODE"] == "password"
    assert app_env["PHOENIX_URL"] == "http://localhost:6006"  # never a trace to another host
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert '"--deploy", "remote"' in dockerfile and "autonomous" not in dockerfile
    # The same in the file as written: one `ports:` entry in all of it.
    raw = yaml.safe_load((ROOT / "docker-compose.remote.yml").read_text(encoding="utf-8"))
    assert [(name, s["ports"]) for name, s in raw["services"].items() if "ports" in s] == [("caddy", ["443:443"])]


def test_p13_d11_the_stack_refuses_to_be_configured_without_its_required_settings(docker):
    env = {k: v for k, v in os.environ.items()
           if k not in ("PUBLIC_HOST", "AUTH_MODE", "POSTGRES_PASSWORD", "AGENT_DATA_DIR")}
    result = subprocess.run(
        ["docker", "compose", "--env-file", os.devnull, "-f", str(ROOT / "docker-compose.remote.yml"), "config"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode != 0 and "set " in result.stderr


def test_p13_d11_the_proxy_serves_tls_on_443_and_passes_everything_to_the_app():
    caddy = (ROOT / "Caddyfile").read_text(encoding="utf-8")
    lines = [line.strip() for line in caddy.splitlines() if line.strip() and not line.strip().startswith("#")]
    assert "{$PUBLIC_HOST}:443 {" in lines and "reverse_proxy app:8787 {" in lines
    assert any(line.startswith("tls ") for line in lines)
    assert "auto_https disable_redirects" in lines  # nothing listens on port 80
    assert not any(":80" in line and ":8080" not in line for line in lines)
