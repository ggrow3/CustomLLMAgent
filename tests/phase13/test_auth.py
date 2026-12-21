"""Remote mode: start-up checks, authentication, scopes, isolation, guards, keys, audit (`phase-13.md`)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import replace

import pytest

from app import auth
from app.config import ConfigError, load_settings
from app.main import run_cli
from app.memory import MEMORIES
from tests.conftest import Script, call, text
from tests.phase13.support import PASSWORDS, api_routes, fill, local, remote, write_users

BASE = {"BASE_URL": "http://localhost:1/v1", "MODEL": "m", "CONTEXT_WINDOW": "8000"}
POSTGRES = {"DB_BACKEND": "postgres", "POSTGRES_URI": "postgresql://agent:pw@127.0.0.1:5433/agent"}


def write_file(name: str = "a.txt") -> Script:
    return Script(call("write_file", path=name, content="hello"), text("written"), text("done"))


def approve_all(view: dict) -> dict:
    return {"decisions": {c["tool_call_id"]: {"decision": "approve"} for c in view["pending"]}}


# --- P13-D01: remote mode refuses to start without Postgres, TLS and auth ---------

def test_p13_d01_remote_mode_names_everything_that_is_missing(tmp_path):
    users = write_users(tmp_path / "config")
    complete = {**BASE, **POSTGRES, "PUBLIC_URL": "https://agent.example.com", "AUTH_MODE": "password",
                "USERS_FILE": str(users), "DATA_DIR": str(tmp_path / "data")}
    assert load_settings(complete, deploy="remote").deploy == "remote"

    def refused(**changes: str | None) -> str:
        env = {k: v for k, v in {**complete, **changes}.items() if v is not None}
        with pytest.raises(ConfigError) as caught:
            load_settings(env, deploy="remote")
        return str(caught.value)

    # Each one alone.
    no_db = refused(DB_BACKEND=None, POSTGRES_URI=None)
    assert "Postgres" in no_db and "TLS" not in no_db and "authentication" not in no_db
    for url in (None, "http://agent.example.com", "agent.example.com", "https://agent.example.com/path"):
        no_tls = refused(PUBLIC_URL=url)
        assert "TLS" in no_tls and "PUBLIC_URL" in no_tls and "Postgres" not in no_tls
    no_auth = refused(AUTH_MODE=None)
    assert "authentication" in no_auth and "AUTH_MODE" in no_auth and "TLS" not in no_auth
    # Authentication with nobody who could sign in is no authentication.
    empty = tmp_path / "empty.yaml"
    empty.write_text("users: {}\n", encoding="utf-8")
    assert "no user with a password_hash" in refused(USERS_FILE=str(empty))
    assert "no user with a password_hash" in refused(USERS_FILE=str(tmp_path / "missing.yaml"))
    oidc = refused(AUTH_MODE="oidc")
    assert "OIDC_ISSUER" in oidc and "authentication" in oidc
    assert "no user with an oidc_subject" in refused(
        AUTH_MODE="oidc", OIDC_ISSUER="https://id.example.com", OIDC_CLIENT_ID="a", OIDC_CLIENT_SECRET="b")
    # All three at once: all three are named, in one message.
    nothing = refused(DB_BACKEND=None, POSTGRES_URI=None, PUBLIC_URL=None, AUTH_MODE=None)
    assert nothing.startswith("--deploy remote cannot start. Missing: ")
    assert all(word in nothing for word in ("Postgres", "TLS", "authentication"))
    # A password in the users file is refused: only a hash may be stored.
    plain = tmp_path / "plain.yaml"
    plain.write_text("users:\n  dana:\n    password: hunter2hunter2\n", encoding="utf-8")
    assert "password_hash" in refused(USERS_FILE=str(plain))


async def test_p13_d01_the_command_line_refuses_to_start_remote_mode_and_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("DB_BACKEND", "POSTGRES_URI", "PUBLIC_URL", "AUTH_MODE", "AGENT_MIX", "USERS_FILE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in BASE.items():
        monkeypatch.setenv(name, value)
    out: list[str] = []
    assert await run_cli(["--deploy", "remote"], write=out.append) == 2
    assert len(out) == 1 and out[0].startswith("error: --deploy remote cannot start. Missing: ")
    assert all(word in out[0] for word in ("Postgres", "TLS", "authentication"))
    assert not (tmp_path / "data").exists()
    # AUTH_MODE is never ignored: in local mode it is an error, not a setting without effect.
    monkeypatch.setenv("AUTH_MODE", "password")
    out.clear()
    assert await run_cli(["--ui"], write=out.append) == 2 and "AUTH_MODE applies to --deploy remote" in out[0]
    out.clear()
    assert await run_cli(["--deploy", "sideways", "x"], write=out.append) == 2 and "--deploy" in out[0]


def test_p13_d01_remote_mode_binds_inside_its_container_and_local_mode_only_to_this_machine():
    from app.server import BindRefused, check_bind

    assert check_bind("0.0.0.0", "remote") == "0.0.0.0"
    for host in ("0.0.0.0", "::", "192.168.1.10"):
        with pytest.raises(BindRefused):
            check_bind(host)  # local mode, as before
    with pytest.raises(BindRefused):
        check_bind("192.168.1.10", "remote")


# --- P13-D02: an unauthenticated request to any endpoint returns 401 ---------------

async def test_p13_d02_every_endpoint_answers_401_without_a_session_or_a_key(tmp_path):
    async with remote(tmp_path) as r:
        routes = [*api_routes(r.served.app), *api_routes(r.served.app, "/api")]
        assert len(routes) > 100 and ("GET", "/api/v1/openapi.json") in routes
        anonymous = r.caller()
        for method, path in routes:
            answer = await anonymous.http.request(
                method, fill(path), json={} if method != "GET" else None,
                headers={"Origin": r.base} if method != "GET" else {})
            assert answer.status_code == 401, (method, path, answer.status_code, answer.text[:200])
            assert answer.json()["guard"] == "session"
        # A path that is no route is not told apart from one that is.
        assert (await anonymous.http.get("/api/v1/no-such-thing")).status_code == 401
        # A key that never existed, a malformed header, and a made-up session cookie: 401 as well.
        for headers in ({"Authorization": "Bearer agk_000000000000_notarealkey"}, {"Authorization": "Basic abc"},
                        {"Authorization": "Bearer x"}, {"Cookie": "agent_session=made-up"}):
            answer = await anonymous.http.get("/api/v1/threads", headers=headers)
            assert answer.status_code == 401, headers
        # What is open without signing in: the sign-in page's files and its one question. Nothing else.
        info = await anonymous.http.get("/auth/info")
        assert info.json() == {"deploy": "remote", "auth_mode": "password"}
        # Remote mode has no start link: the one-time token of local mode does not exist.
        assert r.served.security.start_token is None
        assert (await anonymous.http.get("/auth?token=anything")).headers["location"] == "/login"


async def test_p13_d02_password_sign_in_gives_a_session_and_wrong_passwords_are_slowed(tmp_path):
    async with remote(tmp_path) as r:
        visitor = r.caller()
        # Wrong password and unknown user get the same answer.
        wrong = await visitor.login("alice", "not her password!")
        nobody = await visitor.login("mallory", "whatever it may be")
        assert wrong.status_code == nobody.status_code == 401 and wrong.json() == nobody.json()
        assert (await visitor.get("/threads")).status_code == 401
        # A sign-in from another origin is refused before the password is looked at.
        cross = await visitor.http.post("/auth/login", json={"user": "alice", "password": PASSWORDS["alice"]},
                                        headers={"Origin": "https://evil.example"})
        assert cross.status_code == 403 and cross.json()["guard"] == "origin"
        missing = await visitor.http.post("/auth/login", json={"user": "alice", "password": PASSWORDS["alice"]})
        assert missing.status_code == 403
        # The right password: a session cookie that scripts cannot read, and the user's own identity.
        ok = await visitor.login("alice")
        cookie = ok.headers["set-cookie"].lower()
        assert ok.status_code == 200 and "httponly" in cookie and "samesite=strict" in cookie
        session = (await visitor.get("/session")).json()
        assert (session["user"], session["admin"], session["via"]) == ("alice", True, "session")
        bob = await r.signed_in("bob")
        assert (await bob.get("/session")).json()["admin"] is False
        # A state-changing request needs the CSRF token even with the cookie.
        forged = await visitor.http.post("/api/v1/threads", json={"task": "x"}, headers={"Origin": r.base})
        assert forged.status_code == 403 and forged.json()["guard"] == "csrf"
        # Signing out ends the session.
        assert (await visitor.request("POST", "/auth/logout", {})).status_code == 200
        assert (await visitor.get("/threads")).status_code == 401
        # Five wrong passwords for a name: sign-in for that name waits, even with the right one.
        guesser = r.caller()
        for _ in range(5):
            assert (await guesser.login("carol", "guess guess guess")).status_code == 401
        locked = await guesser.login("carol")
        assert locked.status_code == 429 and locked.json()["guard"] == "throttle"
        # The audit log has the sign-ins and the refusals, and no password.
        log = (r.h.settings.data_dir / "model_audit.jsonl").read_text(encoding="utf-8")
        assert '"signed in"' in log and '"sign-in refused"' in log
        assert not any(password in log for password in PASSWORDS.values()) and "guess guess" not in log


def test_p13_d02_the_session_cookie_is_secure_behind_tls():
    from app.server.security import Security

    assert Security(8787, public_url="https://agent.example.com").secure_cookie is True
    assert Security(8787, public_url="https://agent.example.com").hosts == {"agent.example.com"}
    assert Security(8787, public_url="https://agent.example.com").origins == {"https://agent.example.com"}
    assert Security(8787).secure_cookie is False  # local mode: plain http on 127.0.0.1
    with pytest.raises(ValueError):
        Security(8787, public_url="not an address")


def test_p13_d02_passwords_are_kept_as_scrypt_hashes():
    stored = auth.hash_password("a password of some length")
    assert stored.startswith("scrypt$") and "a password of some length" not in stored
    assert auth.verify_password("a password of some length", stored)
    assert not auth.verify_password("a password of some lengtH", stored)
    assert not auth.verify_password("x", "plain") and not auth.verify_password("x", "scrypt$1$2$3$!!$!!")
    assert auth.hash_password("a password of some length") != stored  # a fresh salt each time
    with pytest.raises(auth.AuthError):
        auth.hash_password("short")


# --- P13-D03: scopes ---------------------------------------------------------------

async def test_p13_d03_a_key_does_what_its_scopes_allow_and_nothing_else(tmp_path):
    async with remote(tmp_path, write_file()) as r:
        alice = await r.signed_in("alice")
        read = r.caller((await alice.make_key("read", name="reader"))["value"])
        run = r.caller((await alice.make_key("run", name="runner"))["value"])
        approve = r.caller((await alice.make_key("approve", name="approver"))["value"])
        admin = r.caller((await alice.make_key("admin", name="operator"))["value"])

        def scope_refused(answer, scope: str) -> bool:
            return answer.status_code == 403 and answer.json()["guard"] == "scope" and answer.json()["scope"] == scope

        # read cannot start a run.
        assert scope_refused(await read.post("/threads", {"task": "write the file"}), "run")
        assert (await alice.get("/threads")).json()["threads"] == []
        # run can; run cannot approve.
        started = await run.post("/threads", {"task": "write the file", "safety": "safe"})
        assert started.status_code == 200, started.text
        thread_id = started.json()["thread_id"]
        view = await r.wait(run, thread_id, "awaiting_approval")
        assert scope_refused(await run.post(f"/threads/{thread_id}/approve", approve_all(view)), "approve")
        assert scope_refused(await read.post(f"/threads/{thread_id}/approve", approve_all(view)), "approve")
        assert (await r.wait(run, thread_id, "awaiting_approval"))["pending"]  # still waiting
        # approve can approve, and cannot start a run; every scope can read.
        assert scope_refused(await approve.post("/threads", {"task": "another"}), "run")
        assert (await approve.post(f"/threads/{thread_id}/approve", approve_all(view))).status_code == 200
        assert (await r.wait(read, thread_id, "done"))["status"] == "done"
        for caller in (read, run, approve, admin):
            assert (await caller.get(f"/threads/{thread_id}")).status_code == 200
        # Only admin changes model configuration: guards, settings, role models, endpoints, qualification.
        changes = [("POST", "/models/guards", {"local_only": True}), ("PUT", "/settings", {"model": "other"}),
                   ("PUT", "/models/mixes/free_local/roles/planner", {"model": "local-main"}),
                   ("PUT", "/models/endpoints/new-one", {"base_url": "http://localhost:9/v1", "model": "m"}),
                   ("DELETE", "/models/endpoints/new-one", None), ("POST", "/models/reset", {}),
                   ("POST", "/qualify", {"target": 0}), ("POST", "/models/endpoints/local-main/qualify", {})]
        for method, path, body in changes:
            for caller in (read, run, approve):
                assert scope_refused(await caller.request(method, path, body), "admin"), (method, path)
        tightened = await admin.post("/models/guards", {"local_only": True})
        assert tightened.status_code == 200 and tightened.json()["changed"] == {"local_only": True}
        # admin is not everything: it does not start runs or approve.
        assert scope_refused(await admin.post("/threads", {"task": "x"}), "run")
        # A key cannot manage keys, whatever its scopes.
        for caller in (read, run, approve, admin):
            for method, path in (("GET", "/keys"), ("POST", "/keys"), ("DELETE", "/keys/abc")):
                answer = await caller.request(method, path, {"name": "more", "scopes": ["admin"]})
                assert answer.status_code == 403 and answer.json()["guard"] == "scope"


async def test_p13_d03_only_an_admin_user_changes_model_config_or_holds_an_admin_key(tmp_path):
    async with remote(tmp_path) as r:
        bob = await r.signed_in("bob")
        refused = await bob.post("/models/guards", {"local_only": True})
        assert refused.status_code == 403 and refused.json() == {
            "error": "this needs an admin user", "guard": "scope", "scope": "admin"}
        assert (await bob.get("/models/audit")).status_code == 403
        assert (await bob.get("/models")).status_code == 200  # reading the configuration is not changing it
        made = await bob.post("/keys", {"name": "sneaky", "scopes": ["read", "admin"]})
        assert made.status_code == 403 and "admin" in made.json()["error"]
        assert (await bob.get("/keys")).json()["keys"] == []
        for bad in ({"name": "", "scopes": ["read"]}, {"name": "k", "scopes": []}, {"name": "k", "scopes": ["root"]},
                    {"name": "k", "scopes": "read"}):
            assert (await bob.post("/keys", bad)).status_code == 400, bad
        # If the users file stops marking someone admin, their admin key stops being one.
        alice = await r.signed_in("alice")
        operator = r.caller((await alice.make_key("admin"))["value"])
        assert (await operator.get("/models/audit")).status_code == 200
        r.served.security.users["alice"] = replace(r.served.security.users["alice"], admin=False)
        assert (await operator.get("/models/audit")).status_code == 403
        assert (await operator.post("/models/guards", {"local_only": True})).status_code == 403
        # And a user removed from the file is out, key and session both.
        del r.served.security.users["alice"]
        assert (await operator.get("/threads")).status_code == 401
        assert (await alice.get("/threads")).status_code == 401


# --- P13-D04: no autonomous tier in remote mode -------------------------------------

async def test_p13_d04_autonomous_is_rejected_in_remote_mode(tmp_path):
    users = write_users(tmp_path / "config")
    env = {**BASE, **POSTGRES, "PUBLIC_URL": "https://agent.example.com", "AUTH_MODE": "password",
           "USERS_FILE": str(users), "DATA_DIR": str(tmp_path / "data")}
    with pytest.raises(ConfigError, match="autonomous is disabled with --deploy remote"):
        load_settings(env, deploy="remote", safety="autonomous")
    assert load_settings(env, deploy="remote", safety="sandboxed").safety == "sandboxed"
    # On the command line, with the confirmation that local mode asks for.
    out: list[str] = []
    code = await run_cli(["--deploy", "remote", "--safety", "autonomous", "--confirm-autonomous",
                          "--env-file", str(tmp_path / "none.env")], write=out.append)
    assert code == 2 and "autonomous is disabled with --deploy remote" in out[0]
    assert not (tmp_path / "data" / "agent.sqlite").exists()
    # Through the API, from an admin, with the confirmation word: refused, and nothing started.
    async with remote(tmp_path / "srv", safety="sandboxed") as r:
        alice = await r.signed_in("alice")
        for body in ({"task": "x", "safety": "autonomous"},
                     {"task": "x", "safety": "autonomous", "confirm": "autonomous"}):
            answer = await alice.post("/threads", body)
            assert answer.status_code == 403 and answer.json()["guard"] == "safety", answer.text
        assert (await alice.get("/threads")).json()["threads"] == []
        # The tier is not offered either.
        assert (await alice.get("/models")).json()["guards"]["tiers"] == ["safe", "sandboxed"]
        # sandboxed, the loosest tier there is, starts.
        assert (await alice.post("/threads", {"task": "write the file", "safety": "sandboxed"})).status_code == 200


# --- P13-D05: users are isolated ----------------------------------------------------

async def test_p13_d05_one_user_cannot_read_or_change_anything_of_anothers(tmp_path):
    script = Script(call("write_file", path="secret.txt", content="alice's own text"), text("written"), text("done"),
                    text("nothing to do"), text("done"))
    async with remote(tmp_path, script) as r:
        alice, bob = await r.signed_in("alice"), await r.signed_in("bob")
        bob_key = r.caller((await bob.make_key("read", "run", "approve"))["value"])
        thread_id = (await alice.post("/threads", {"task": "write alice's secret", "safety": "safe"})).json()["thread_id"]
        waiting = await r.wait(alice, thread_id, "awaiting_approval")
        memory = await r.h.runtime.memory.save_memory("alice", "alice keeps her notes in Lisbon", tainted=False)
        data = r.h.settings.data_dir

        # Every route that names a thread, with every method it has: bob gets "no such thread",
        # exactly as for a thread that does not exist. Signed in, and with his key.
        named = [(m, p) for m, p in api_routes(r.served.app) if "{thread_id}" in p]
        assert len(named) >= 25
        for caller in (bob, bob_key):
            for method, path in named:
                body = approve_all(waiting) if path.endswith("/approve") else {"checkpoint_id": "x", "note": "n"}
                body = body if method != "GET" else None
                theirs = await caller.request(method, fill(path, thread_id=thread_id), body)
                nothing = await caller.request(method, fill(path, thread_id="ffffffffffff"), body)
                assert theirs.status_code == 404, (method, path, theirs.status_code, theirs.text[:200])
                assert (theirs.json()["error"].replace(thread_id, "T")
                        == nothing.json()["error"].replace("ffffffffffff", "T")), (method, path)
        # Nothing bob did had an effect: the approval is still alice's to give.
        assert (await r.wait(alice, thread_id, "awaiting_approval"))["pending"]
        assert not (data / "alice" / "workspaces" / thread_id / "secret.txt").exists()

        # Lists and totals: bob's are empty, alice's have her thread.
        assert (await bob.get("/threads")).json()["threads"] == []
        assert [t["thread_id"] for t in (await alice.get("/threads")).json()["threads"]] == [thread_id]
        assert (await bob.get("/inbox")).json()["items"] == []
        assert len((await alice.get("/inbox")).json()["items"]) == 1
        assert (await bob.get("/costs")).json()["threads"] == []
        assert (await bob.get("/costs")).json()["totals"]["all_time"]["tokens_in"] == 0
        assert (await alice.get("/costs")).json()["totals"]["all_time"]["tokens_in"] > 0
        assert all(row["tokens_in"] == 0 for row in (await bob.get("/costs/keys")).json()["keys"])
        assert (await bob.get("/costs/users")).status_code == 403  # every user's totals are for an admin
        assert thread_id not in (await bob.get("/options")).text
        # Memories.
        assert (await bob.get("/memory")).json()["memories"] == []
        assert [m["id"] for m in (await alice.get("/memory")).json()["memories"]] == [memory["id"]]
        assert (await bob.request("DELETE", f"/memory/{memory['id']}")).status_code == 404
        assert await r.h.runtime.memory.get("alice", MEMORIES, memory["id"]) is not None
        # A hand-over from her thread, a comparison with it: "no such thread".
        handed = await bob.post("/threads", {"task": "use hers", "mode": "writing", "from_thread": thread_id})
        assert handed.status_code == 404
        assert (await bob.get("/compare", params={"a": thread_id, "b": thread_id})).status_code == 404
        # Keys: bob cannot see or revoke alice's.
        alice_key = await alice.make_key("read")
        assert (await bob.request("DELETE", f"/keys/{alice_key['key']['id']}")).status_code == 404
        assert alice_key["key"]["id"] not in (await bob.get("/keys")).text
        assert (await r.caller(alice_key["value"]).get("/threads")).status_code == 200

        # Alice finishes her run. Its files are under her directory and nobody else's.
        assert (await alice.post(f"/threads/{thread_id}/approve", approve_all(waiting))).status_code == 200
        await r.wait(alice, thread_id, "done")
        mine = data / "alice" / "workspaces" / thread_id / "secret.txt"
        assert mine.read_text(encoding="utf-8") == "alice's own text"
        # Bob runs something of his own: it lands under his directory, in his list, on his bill.
        his = (await bob.post("/threads", {"task": "bob's own task", "safety": "safe"})).json()["thread_id"]
        await r.wait(bob, his, "done")
        assert (data / "bob" / "workspaces" / his).is_dir() and not (data / "bob" / "workspaces" / thread_id).exists()
        assert not (data / "alice" / "workspaces" / his).exists()
        assert sorted(p.name for p in data.iterdir() if p.is_dir() and p.name != "snapshots.git") == ["alice", "bob"]
        assert [t["thread_id"] for t in (await bob.get("/threads")).json()["threads"]] == [his]
        assert [t["thread_id"] for t in (await alice.get("/threads")).json()["threads"]] == [thread_id]
        assert (await bob.get("/costs")).json()["totals"]["all_time"]["tokens_in"] > 0
        # Artifacts by path: a path that climbs out of bob's thread reaches nothing.
        for path in (f"../../../alice/workspaces/{thread_id}/secret.txt",
                     f"..%2F..%2F..%2Falice%2Fworkspaces%2F{thread_id}%2Fsecret.txt"):
            answer = await bob.http.get(f"/api/v1/threads/{his}/artifacts/workspace/{path}")
            assert answer.status_code in (400, 404) and b"alice's own text" not in answer.content
        got = await alice.get(f"/threads/{thread_id}/artifacts/workspace/secret.txt")
        assert got.content == b"alice's own text" and "attachment" in got.headers["content-disposition"]
        # A fork stays with its owner.
        checkpoint = (await alice.get(f"/threads/{thread_id}/checkpoints")).json()["checkpoints"][0]["checkpoint_id"]
        forked = (await alice.post(f"/threads/{thread_id}/fork", {"checkpoint_id": checkpoint})).json()["thread_id"]
        assert (await bob.get(f"/threads/{forked}")).status_code == 404
        assert (data / "alice" / "workspaces" / forked).is_dir()
        # The admin sees figures per user, and no task text or thread id in them.
        users = (await alice.get("/costs/users")).json()["users"]
        assert [u["user"] for u in users] == ["alice", "bob"] and "secret" not in json.dumps(users)
        assert thread_id not in json.dumps(users)


# --- P13-D06: no guard can be loosened through the API ------------------------------

async def test_p13_d06_no_guard_is_loosened_through_the_api_even_by_an_admin_key(tmp_path):
    async with remote(tmp_path, write_file(), safety="sandboxed", max_cost_usd=5.0, max_steps=30) as r:
        alice = await r.signed_in("alice")
        admin = r.caller((await alice.make_key("admin", "run", "approve", name="everything"))["value"])

        async def guards() -> tuple:
            view = (await admin.get("/models")).json()["guards"]
            return view["local_only"], view["max_cost_usd"], view["safety"]

        assert await guards() == (False, 5.0, "sandboxed")
        # Tighten everything first.
        tight = await admin.post("/models/guards", {"local_only": True, "max_cost_usd": 2.0, "safety": "safe"})
        assert tight.status_code == 200 and set(tight.json()["changed"]) == {"local_only", "max_cost_usd", "safety"}
        # Then try to loosen each, with the most a key can hold and from the signed-in admin.
        for caller in (admin, alice):
            for body, guard in (({"local_only": False}, "LOCAL_ONLY"), ({"max_cost_usd": 100.0}, "MAX_COST_USD"),
                                ({"safety": "sandboxed"}, "safety"), ({"safety": "autonomous"}, "safety")):
                answer = await caller.post("/models/guards", body)
                assert answer.status_code == 403 and answer.json()["guard"] == guard, (body, answer.text)
        assert await guards() == (True, 2.0, "safe")
        # A run cannot be started looser than the ceiling, and a run's own limits can only go down.
        loose = await admin.post("/threads", {"task": "x", "safety": "sandboxed"})
        assert loose.status_code == 403 and loose.json()["guard"] == "safety"
        thread_id = (await admin.post("/threads", {"task": "write the file", "safety": "safe"})).json()["thread_id"]
        await r.wait(admin, thread_id, "awaiting_approval")
        for raised in ({"max_cost_usd": 50.0}, {"max_steps": 10_000}):
            answer = await admin.post(f"/threads/{thread_id}/limits", raised)
            assert answer.status_code in (400, 403, 409), (raised, answer.text)
        limits = (await admin.get(f"/threads/{thread_id}")).json()["limits"]
        assert (limits["max_cost_usd"], limits["max_steps"]) == (2.0, 30)
        # There is no route that sets a guard except the one that only tightens.
        writers = [(m, p) for m, p in api_routes(r.served.app) if m != "GET" and "guard" in p]
        assert writers == [("POST", "/api/v1/models/guards")]


# --- P13-D07: keys are hashed; the value is returned once ---------------------------

async def test_p13_d07_a_key_is_stored_hashed_and_its_value_is_returned_only_when_it_is_made(tmp_path):
    async with remote(tmp_path) as r:
        alice = await r.signed_in("alice")
        made = await alice.post("/keys", {"name": "ci pipeline", "scopes": ["run", "read"]})
        value, record = made.json()["value"], made.json()["key"]
        assert value.startswith("agk_") and len(value) > 50 and record["scopes"] == ["read", "run"]
        assert "value" not in record and "hash" not in record
        secret = value[17:]  # after "agk_", the key's id and "_"
        assert len(secret) >= 40
        # The database has its hash and not its value.
        db = sqlite3.connect(r.h.settings.data_dir / "agent.sqlite")
        rows = db.execute("SELECT id, hash, name FROM api_keys").fetchall()
        db.close()
        assert rows == [(record["id"], auth.hash_key(value), "ci pipeline")]
        for file in r.h.settings.data_dir.rglob("*"):
            if file.is_file():
                assert secret.encode() not in file.read_bytes(), file.name
        # No later answer has it: the list, the audit log, the session, the costs.
        key_caller = r.caller(value)
        for path in ("/keys", "/models/audit", "/session", "/costs/keys"):
            assert secret not in (await alice.get(path)).text, path
        assert secret not in (await key_caller.get("/session")).text
        listed = (await alice.get("/keys")).json()["keys"]
        assert [k["id"] for k in listed] == [record["id"]] and listed[0]["last_used"] is not None
        assert set(listed[0]) == {"id", "user_id", "name", "scopes", "created", "revoked", "last_used"}
        # Two keys never share a value, and making one again does not return the first.
        again = (await alice.post("/keys", {"name": "ci pipeline", "scopes": ["run", "read"]})).json()
        assert again["value"] != value and again["key"]["id"] != record["id"]
        # Revoked: it stops working at once, stays listed as revoked, and cannot be revoked twice.
        assert (await key_caller.get("/threads")).status_code == 200
        assert (await alice.request("DELETE", f"/keys/{record['id']}")).status_code == 200
        assert (await key_caller.get("/threads")).status_code == 401
        assert (await alice.request("DELETE", f"/keys/{record['id']}")).status_code == 404
        by_id = {k["id"]: k for k in (await alice.get("/keys")).json()["keys"]}
        assert by_id[record["id"]]["revoked"] is not None and by_id[again["key"]["id"]]["revoked"] is None


async def test_p13_d07_a_local_server_takes_keys_too_and_never_shows_a_value_again(tmp_path):
    async with local(tmp_path) as (box, browser):
        made = await browser.make_key("read", "run", "approve")
        program = box.caller(made["value"])
        session = (await program.get("/session")).json()
        assert (session["user"], session["via"], session["scopes"], session["csrf"]) == (
            "local", "key", ["read", "run", "approve"], None)
        assert made["value"] not in (await browser.get("/keys")).text
        # The host check of local mode holds for a key as for a browser.
        elsewhere = await program.http.get("/api/v1/threads", headers={
            "Authorization": f"Bearer {made['value']}", "Host": "attacker.example"})
        assert elsewhere.status_code == 403 and elsewhere.json()["guard"] == "host"


# --- P13-D08: every approval records the authenticated user -------------------------

async def test_p13_d08_every_approval_is_in_the_audit_log_with_who_gave_it(tmp_path):
    script = Script(call("write_file", path="a.txt", content="one"), call("write_file", path="b.txt", content="two"),
                    text("written"), text("done"))
    async with remote(tmp_path, script) as r:
        alice, bob = await r.signed_in("alice"), await r.signed_in("bob")
        made = await bob.make_key("run", "approve", name="bob's bot")
        bot = r.caller(made["value"])
        # Bob's program starts a run and approves the first write. Bob rejects the second in the browser.
        thread_id = (await bot.post("/threads", {"task": "write two files", "safety": "safe"})).json()["thread_id"]
        first = await r.wait(bot, thread_id, "awaiting_approval")
        first_id = first["pending"][0]["tool_call_id"]
        assert (await bot.post(f"/threads/{thread_id}/approve", approve_all(first))).status_code == 200
        second: dict = {}
        for _ in range(400):
            second = (await bob.get(f"/threads/{thread_id}")).json()
            if second["status"] == "awaiting_approval" and second["pending"] and \
                    second["pending"][0]["tool_call_id"] != first_id:
                break
            await asyncio.sleep(0.05)
        second_id = second["pending"][0]["tool_call_id"]
        assert second_id != first_id
        # An answer that is refused (it names no pending call) is not recorded as given.
        bad = await bob.post(f"/threads/{thread_id}/approve", {"decisions": {"nope": {"decision": "approve"}}})
        assert bad.status_code in (400, 409)
        reject = {"decisions": {second_id: {"decision": "reject", "message": "not this one"}}}
        assert (await bob.post(f"/threads/{thread_id}/approve", reject)).status_code == 200
        await r.wait(bob, thread_id, "done")

        rows = [row for row in (await alice.get("/models/audit")).json()["rows"] if row["action"] == "approval"]
        assert len(rows) == 2
        newest, oldest = rows
        assert oldest["user"] == "bob" and oldest["detail"] == {
            "thread_id": thread_id, "via": f"key:{made['key']['id']}", "decisions": {first_id: "approve"}}
        assert newest["user"] == "bob" and newest["detail"] == {
            "thread_id": thread_id, "via": "session", "decisions": {second_id: "reject"}}
        assert all(row["ts"] > 0 for row in rows)
        # The log is a file under DATA_DIR and has no key value in it.
        log = (r.h.settings.data_dir / "model_audit.jsonl").read_text(encoding="utf-8")
        assert made["value"] not in log and made["value"][17:] not in log


async def test_p13_d08_in_local_mode_an_approval_is_recorded_under_the_local_user(tmp_path):
    async with local(tmp_path, write_file()) as (box, browser):
        thread_id = (await browser.post("/threads", {"task": "write the file", "safety": "safe"})).json()["thread_id"]
        view = await box.wait(browser, thread_id, "awaiting_approval")
        assert (await browser.post(f"/threads/{thread_id}/approve", approve_all(view))).status_code == 200
        await box.wait(browser, thread_id, "done")
        rows = [row for row in (await browser.get("/models/audit")).json()["rows"] if row["action"] == "approval"]
        assert [(row["user"], row["detail"]["via"]) for row in rows] == [("local", "session")]


# --- P13-D10: the OpenAPI schema ---------------------------------------------------

async def test_p13_d10_the_openapi_schema_is_served_and_matches_the_routes(tmp_path):
    async with remote(tmp_path) as r:
        alice = await r.signed_in("alice")
        answer = await alice.get("/openapi.json")
        assert answer.status_code == 200 and answer.headers["content-type"].startswith("application/json")
        schema = answer.json()
        assert schema["openapi"].startswith("3.") and schema["info"]["title"] == "Custom LLM Agent API"
        assert schema["info"]["version"] == "1.0.0"
        # Every implemented route is in the schema, and the schema has no route that is not implemented.
        documented = sorted((method.upper(), path) for path, item in schema["paths"].items() for method in item)
        implemented = [(m, p.replace("{path:path}", "{path}")) for m, p in api_routes(r.served.app)
                       if (m, p) != ("GET", "/api/v1/openapi.json")]
        assert documented == sorted(implemented) and len(documented) > 55
        assert all(path.startswith("/api/v1/") for _, path in documented)
        # What R2 lists is all there.
        need = [("POST", "/threads"), ("GET", "/threads/{thread_id}/stream"), ("GET", "/threads"),
                ("GET", "/threads/{thread_id}/checkpoints"), ("POST", "/threads/{thread_id}/approve"),
                ("POST", "/threads/{thread_id}/rewind"), ("POST", "/threads/{thread_id}/fork"),
                ("GET", "/threads/{thread_id}/artifacts"), ("GET", "/threads/{thread_id}/artifacts/{kind}/{path}"),
                ("GET", "/threads/{thread_id}/costs"), ("GET", "/costs"),
                ("POST", "/models/endpoints/{name}/qualify"), ("GET", "/models"),
                ("PUT", "/models/mixes/{mix}/roles/{role}")]
        for method, path in need:
            assert (method, "/api/v1" + path) in documented, (method, path)
        # Each operation says how to authenticate and which scope it needs; the scope is the one enforced.
        assert set(schema["components"]["securitySchemes"]) == {"apiKey", "session"}
        reader = r.caller((await alice.make_key("read"))["value"])
        for path, item in schema["paths"].items():
            for method, operation in item.items():
                scope = operation["x-scope"]
                assert scope in (*auth.SCOPES, "session") and "401" in operation["responses"]
                status = (await reader.request(method.upper(), fill(path), {})).status_code
                if scope == "read":
                    assert status not in (401, 403, 405), (method, path, status)
                else:
                    assert status == 403, (method, path, scope, status)
        # The same schema whoever asks, and under the unversioned address too.
        assert (await reader.get("/openapi.json")).json() == schema
        assert (await alice.get("/api/openapi.json")).json() == schema


# --- P13-D12: local mode is as it was ----------------------------------------------

async def test_p13_d12_local_mode_is_unchanged(tmp_path):
    async with local(tmp_path, write_file()) as (box, browser):
        security = box.served.security
        # One user, signed in by the one-time link, which no longer works.
        assert not security.remote and security.start_token is None
        again = await box.caller().http.get("/auth?token=whatever")
        assert again.status_code == 403 and again.json()["guard"] == "token"
        session = (await browser.get("/session")).json()
        assert (session["user"], session["admin"], session["deploy"], session["auth_mode"]) == (
            "local", True, "local", None)
        # There is no password sign-in to attack.
        login = await browser.http.post("/auth/login", json={"user": "local", "password": "x" * 20},
                                        headers={"Origin": box.base})
        assert login.status_code == 405
        assert (await browser.http.get("/auth/oidc/start")).status_code == 404
        assert (await browser.http.get("/auth/info")).json() == {"deploy": "local", "auth_mode": None}
        # The paths of earlier phases answer as before, with the same content as /api/v1.
        started = await browser.post("/api/threads", {"task": "write the file", "safety": "safe"})
        thread_id = started.json()["thread_id"]
        view = await box.wait(browser, thread_id, "awaiting_approval")
        assert (await browser.get(f"/api/threads/{thread_id}")).json()["pending"] == view["pending"]
        assert (await browser.post(f"/api/threads/{thread_id}/approve", approve_all(view))).status_code == 200
        await box.wait(browser, thread_id, "done")
        for _ in range(100):  # the last events are written a moment after the status changes
            old = (await browser.get(f"/api/threads/{thread_id}/events")).json()
            if old["events"] and old["events"][-1]["type"] == "run_end":
                break
            await asyncio.sleep(0.05)
        assert old == (await browser.get(f"/threads/{thread_id}/events")).json() and old["events"]
        # Its files are where they always were: DATA_DIR/local/.
        written = box.h.settings.data_dir / "local" / "workspaces" / thread_id / "a.txt"
        assert written.read_text(encoding="utf-8") == "hello"
        # The local checks hold: another Host, another Origin, no session.
        assert (await browser.http.get("/api/threads", headers={"Host": "evil.example"})).status_code == 403
        cross = await browser.http.post("/api/threads", json={}, headers={"Origin": "http://evil.example"})
        assert cross.status_code == 403
        assert (await box.caller().get("/api/threads")).status_code == 401
        # The tiers of local mode are all still there.
        assert (await browser.get("/models")).json()["guards"]["tiers"] == ["safe", "sandboxed", "autonomous"]
