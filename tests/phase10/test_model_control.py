"""Phase 10: model control on the server. The guards, tighten-only, no key values, the audit log."""

from __future__ import annotations

import json

from app.modelcontrol import AUDIT_FILE
from tests.conftest import Script, call, text
from tests.phase09.support import cloud, local, mix_settings, of, one_mix, same, write_mixes
from tests.phase10.support import PAID_SECRET, api, audit_rows, local_file, read_local

REMOTE_HOSTS = ["127.0.0.1", "localhost", "api.example"]


def writes(name: str = "a.txt", said: str = "done") -> Script:
    return Script(call("write_file", path=name, content="x\n"), text(said))


def models() -> dict:
    return {"a": local("model-a"), "b": local("model-b"), "p": cloud("model-p"),
            "far": cloud("model-far", base_url="https://other.example/v1"),
            "nz": local("model-nz", zdr=False)}


def mixes() -> dict:
    return {"free_local": one_mix(same("a"), ladder=["b"]),
            "paid_cloud": one_mix(same("p"), hosts=["api.example"]),
            "mixed": one_mix(same("a"), hosts=REMOTE_HOSTS)}


async def test_p10_d02_reset_to_defaults_removes_the_override_and_restores_the_shipped_mixes(tmp_path):
    path = write_mixes(tmp_path, models(), mixes())
    shipped = path.read_text(encoding="utf-8")
    settings = mix_settings(tmp_path, path, "free_local")
    a, b = writes("a.txt", "done a"), writes("b.txt", "done b")
    async with api(settings, {"a": a.model, "b": b.model}) as view:
        assert (await view.get("/api/models"))["overridden"] is False
        status, body = await view.put("/api/models/mixes/free_local/roles/executor", {"model": "b"})
        assert status == 200 and body["overridden"] is True
        status, _ = await view.put("/api/models/mixes/free_local/ladder", {"ladder": ["b", "nz"]})
        assert status == 200
        assert local_file(path).is_file()
        assert read_local(path)["mixes"]["free_local"] == {"roles": {"executor": "b"}, "ladder": ["b", "nz"]}
        assert path.read_text(encoding="utf-8") == shipped  # the shipped file is never edited

        status, body = await view.post("/api/models/reset")
        assert status == 200 and body["overridden"] is False
        assert not local_file(path).exists() and path.read_text(encoding="utf-8") == shipped
        free = next(m for m in body["mixes"] if m["name"] == "free_local")
        assert free["roles"] == same("a") and free["ladder"] == ["b"] and free["changed"] is False
        assert [r["name"] for r in free["resolved"]["roles"]] == ["a", "a", "a"]

        # The next run is on the shipped models again.
        status, started = await view.post("/api/threads", {"task": "go", "safety": "sandboxed"})
        assert status == 200
        await view.wait_status(started["thread_id"], "done")
        calls = of(await view.h.events(started["thread_id"]), "model_call")
        assert {c["model"] for c in calls} == {"model-a"}

        assert [row["action"] for row in audit_rows(settings)] == [
            "role model changed", "ladder changed", "reset to defaults"]
        # With nothing to reset, the request changes nothing.
        status, body = await view.post("/api/models/reset")
        assert status == 200 and body["overridden"] is False


async def test_p10_d03_a_change_that_would_violate_a_guard_is_rejected_and_names_the_guard(tmp_path):
    path = write_mixes(tmp_path, models(), mixes())

    async def refused(view, method, url, body, guard, said):
        status, answer = await view.call(method, url, body)
        assert status == 403, (status, answer)
        assert answer["guard"] == guard and said in answer["error"]
        assert not local_file(path).exists()  # nothing was written
        assert audit_rows(view.h.settings) == []

    # The host allowlist, and a paid model in a free mix.
    settings = mix_settings(tmp_path / "one", path, "free_local", PAID_KEY=PAID_SECRET)
    async with api(settings, {}) as view:
        await refused(view, "PUT", "/api/models/mixes/paid_cloud/roles/writer", {"model": "far"},
                      "host allowlist", "'other.example', which is not in the hosts of mix 'paid_cloud'")
        await refused(view, "PUT", "/api/models/mixes/paid_cloud/ladder", {"ladder": ["far"]},
                      "host allowlist", "'other.example'")
        await refused(view, "PUT", "/api/models/mixes/free_local/roles/planner", {"model": "p"},
                      "free mix", "free_local is a free mix and model 'p' is not priced at 0")
        await refused(view, "PUT", "/api/models/mixes/free_local/ladder", {"ladder": ["b", "p"]},
                      "free mix", "a free mix never loads a paid key")
        # Making a free mix's model a paid one is the same change from the other side.
        await refused(view, "PUT", "/api/models/endpoints/a", {"price_in": 2.0, "price_out": 2.0},
                      "free mix", "model 'a' is not priced at 0")
        # Moving a mix's model to a host the mix does not list.
        await refused(view, "PUT", "/api/models/endpoints/p",
                      {"base_url": "https://other.example/v1", "confirm_remote": True},
                      "host allowlist", "'other.example'")
        # A run cannot be started or forked onto a mix a guard refuses either.
        status, answer = await view.post("/api/threads", {"task": "go", "safety": "sandboxed", "mix": "nope"})
        assert status == 400 and "no mix 'nope'" in answer["error"]
        # What is allowed still works.
        status, _ = await view.put("/api/models/mixes/mixed/roles/writer", {"model": "p"})
        assert status == 200

    # LOCAL_ONLY.
    settings = mix_settings(tmp_path / "two", path, "free_local", PAID_KEY=PAID_SECRET, LOCAL_ONLY="true")
    local_file(path).unlink()
    async with api(settings, {}) as view:
        await refused(view, "PUT", "/api/models/mixes/mixed/roles/writer", {"model": "p"},
                      "LOCAL_ONLY", "model 'p' is at 'api.example', which is not this machine")
        await refused(view, "PUT", "/api/models/mixes/mixed/ladder", {"ladder": ["p"]}, "LOCAL_ONLY", "api.example")
        await refused(view, "PUT", "/api/models/endpoints/new",
                      {"base_url": "https://api.example/v1", "model": "m", "context_window": 1000,
                       "confirm_remote": True}, "LOCAL_ONLY", "'api.example' is not this machine")
        await refused(view, "POST", "/api/models/endpoints/p/test", {}, "LOCAL_ONLY", "api.example")
        await refused(view, "POST", "/api/threads", {"task": "go", "safety": "sandboxed", "mix": "paid_cloud"},
                      "LOCAL_ONLY", "api.example")

    # --require-zdr.
    settings = mix_settings(tmp_path / "three", path, "free_local", require_zdr=True)
    async with api(settings, {}) as view:
        await refused(view, "PUT", "/api/models/mixes/free_local/roles/writer", {"model": "nz"},
                      "--require-zdr", "model 'nz' is not marked `zdr: true`")
        await refused(view, "PUT", "/api/models/mixes/free_local/ladder", {"ladder": ["b", "nz"]},
                      "--require-zdr", "model 'nz'")
        await refused(view, "PUT", "/api/models/endpoints/a", {"zdr": False}, "--require-zdr", "model 'a'")
        await refused(view, "POST", "/api/models/endpoints/nz/qualify", {}, "--require-zdr", "model 'nz'")


async def test_p10_d04_local_only_the_cost_cap_and_the_safety_tier_can_be_tightened_and_never_loosened(tmp_path):
    path = write_mixes(tmp_path, models(), mixes())
    settings = mix_settings(tmp_path, path, "free_local", PAID_KEY=PAID_SECRET, MAX_COST_USD="5")
    a = writes()
    async with api(settings, {"a": a.model, "b": a.model, "p": a.model}) as view:
        rt = view.h.runtime
        guards = (await view.get("/api/models"))["guards"]
        assert guards == {"local_only": False, "require_zdr": False, "max_cost_usd": 5.0, "safety": "sandboxed",
                          "tiers": ["safe", "sandboxed", "autonomous"]}

        async def loosen(body, guard):
            status, answer = await view.post("/api/models/guards", body)
            assert status == 403 and answer["guard"] == guard, (status, answer)

        # Looser: refused, and nothing moves.
        await loosen({"max_cost_usd": 5.01}, "MAX_COST_USD")
        await loosen({"max_cost_usd": None}, "MAX_COST_USD")
        await loosen({"safety": "autonomous"}, "safety")
        assert (await view.get("/api/models"))["guards"] == guards and audit_rows(settings) == []
        assert rt.settings.limits.max_cost_usd == 5.0 and rt.settings.local_only is False

        # Stricter: accepted, and it holds for what follows.
        status, answer = await view.post("/api/models/guards", {"max_cost_usd": 2})
        assert status == 200 and answer["guards"]["max_cost_usd"] == 2.0
        assert rt.limits_for("any-thread").max_cost_usd == 2.0
        await loosen({"max_cost_usd": 3}, "MAX_COST_USD")  # not back up, either

        status, answer = await view.post("/api/models/guards", {"safety": "safe"})
        assert status == 200 and answer["guards"]["safety"] == "safe"
        await loosen({"safety": "sandboxed"}, "safety")
        status, answer = await view.post("/api/threads", {"task": "go", "safety": "sandboxed"})
        assert status == 403 and answer["guard"] == "safety"
        options = await view.get("/api/options")
        assert options["ceiling"] == "safe"
        assert [t["value"] for t in options["safety"] if t["allowed"]] == ["safe"]

        # A paid mix can be picked until LOCAL_ONLY is on.
        assert next(m for m in options["mixes"] if m["value"] == "paid_cloud")["available"] is True
        status, answer = await view.post("/api/models/guards", {"local_only": True})
        assert status == 200 and answer["guards"]["local_only"] is True and rt.settings.local_only is True
        await loosen({"local_only": False}, "LOCAL_ONLY")
        assert rt.settings.local_only is True
        options = await view.get("/api/options")
        paid = next(m for m in options["mixes"] if m["value"] == "paid_cloud")
        assert paid["available"] is False and "LOCAL_ONLY" in paid["error"]
        status, answer = await view.post("/api/threads", {"task": "go", "safety": "safe", "mix": "paid_cloud"})
        assert status == 403 and answer["guard"] == "LOCAL_ONLY"
        status, answer = await view.put("/api/models/mixes/mixed/roles/writer", {"model": "p"})
        assert status == 403 and answer["guard"] == "LOCAL_ONLY"

        # The other routes that touch these three do not loosen them either.
        status, answer = await view.post("/api/models/guards", {"require_zdr": False})
        assert status == 400
        status, started = await view.post("/api/threads", {"task": "go", "safety": "safe"})
        assert status == 200
        await view.wait_status(started["thread_id"], "awaiting_approval")
        status, answer = await view.post(f"/api/threads/{started['thread_id']}/limits", {"max_cost_usd": 4})
        assert status == 403 and answer["guard"] == "limits"
        await view.post(f"/api/threads/{started['thread_id']}/stop")

        assert [(r["action"], r["detail"]) for r in audit_rows(settings)] == [
            ("guard tightened", {"max_cost_usd": {"from": 5.0, "to": 2.0}}),
            ("guard tightened", {"safety": {"from": "sandboxed", "to": "safe"}}),
            ("guard tightened", {"local_only": True}),
        ]

    # LOCAL_ONLY is not turned on under a default mix that needs another machine.
    remote = mix_settings(tmp_path / "remote", path, "paid_cloud", PAID_KEY=PAID_SECRET)
    async with api(remote, {"p": a.model}) as view:
        status, answer = await view.post("/api/models/guards", {"local_only": True})
        assert status == 409 and answer["guard"] == "LOCAL_ONLY" and "paid_cloud" in answer["error"]
        assert view.h.runtime.settings.local_only is False


async def test_p10_d05_no_model_control_response_holds_a_key_value_and_no_request_takes_one(tmp_path):
    path = write_mixes(tmp_path, models(), mixes())
    settings = mix_settings(tmp_path, path, "paid_cloud", PAID_KEY=PAID_SECRET)
    typed = "sk-typed-into-the-page-0123456789"
    p = writes()
    seen: list[str] = []
    async with api(settings, {"p": p.model, "a": p.model, "b": p.model}) as view:
        async def ask(method, url, body=None):
            status, answer = await view.call(method, url, body)
            seen.append(view.last_text)
            return status, answer

        # The key is in the environment and the mix is in use: its state is shown, its value never.
        status, body = await ask("GET", "/api/models")
        by_name = {m["name"]: m for m in body["models"]}
        assert by_name["p"]["key"] == "present" and by_name["p"]["api_key_env"] == "PAID_KEY"
        assert by_name["a"]["key"] == "none"
        for url in ("/api/models/audit", "/api/options", "/api/settings", "/api/costs",
                    "/api/costs/estimate?mode=coding&mix=paid_cloud", "/api/session"):
            assert (await ask("GET", url))[0] == 200
        status, started = await ask("POST", "/api/threads", {"task": "go", "safety": "sandboxed"})
        thread_id = started["thread_id"]
        await view.wait_status(thread_id, "done")
        for url in (f"/api/threads/{thread_id}", f"/api/threads/{thread_id}/costs",
                    f"/api/compare?a={thread_id}&b={thread_id}"):
            assert (await ask("GET", url))[0] == 200
        assert (await ask("POST", "/api/models/endpoints/p/test", {}))[0] == 200
        assert (await ask("PUT", "/api/models/mixes/mixed/roles/writer", {"model": "p"}))[0] == 200
        assert (await ask("PUT", "/api/models/endpoints/p", {"price_in": 4.0}))[0] == 200

        # A variable that is not set: "missing", and still no value anywhere.
        status, body = await ask("PUT", "/api/models/endpoints/later", {
            "base_url": "https://api.example/v1", "model": "m", "context_window": 1000, "price_in": 1, "price_out": 1,
            "api_key_env": "NOT_SET_KEY", "confirm_remote": True})
        assert status == 200
        assert next(m for m in body["models"] if m["name"] == "later")["key"] == "missing"

        # No request takes a key value, under any name, on any model-control route.
        entry = {"base_url": "http://localhost:9/v1", "model": "m", "context_window": 1000}
        for field in ("api_key", "key", "apiKey", "token", "secret", "authorization", "password"):
            status, answer = await ask("PUT", "/api/models/endpoints/sneaky", {**entry, field: typed})
            assert status == 400 and answer["guard"] == "key", (field, status, answer)
        # The variable's name is a name: a pasted key is refused, and not repeated back.
        for value in (typed, "sk-proj-AbCdEf0123456789", "Bearer abc.def", "lower_case"):
            status, answer = await ask("PUT", "/api/models/endpoints/sneaky", {**entry, "api_key_env": value})
            assert status == 400 and answer["guard"] == "key" and value not in view.last_text
        for method, url, body in (
            ("PUT", "/api/models/mixes/mixed/roles/planner", {"model": "a", "api_key": typed}),
            ("PUT", "/api/models/mixes/mixed/ladder", {"ladder": ["b"], "api_key": typed}),
            ("PUT", "/api/models/endpoints/a/profile", {"profile": {"sampling": {"temperature": 0.1}}, "key": typed}),
            ("PUT", "/api/models/endpoints/a/profile", {"profile": {"api_key": typed}}),
            ("POST", "/api/models/reset", {"api_key": typed}),
            ("POST", "/api/models/guards", {"max_cost_usd": 1, "api_key": typed}),
            ("POST", "/api/models/endpoints/a/test", {"api_key": typed}),
            ("POST", "/api/models/endpoints/a/qualify", {"api_key": typed}),
        ):
            status, answer = await ask(method, url, body)
            assert status == 400, (url, status, answer)
        assert "sneaky" not in read_local(path).get("models", {})

        everything = "\n".join(seen) + local_file(path).read_text(encoding="utf-8")
        everything += (settings.data_dir / AUDIT_FILE).read_text(encoding="utf-8")
        assert PAID_SECRET not in everything and typed not in everything
        assert "PAID_KEY" in everything  # the variable's name is what is shown
        # And nothing was written about the refused requests.
        assert all("sneaky" not in json.dumps(row) for row in audit_rows(settings))


async def test_p10_d13_a_profile_is_refused_by_the_server_for_an_endpoint_that_is_not_self_hosted(tmp_path):
    entries = {**models(), "w": local("model-w", supports_prefill=True)}
    path = write_mixes(tmp_path, entries, {**mixes(), "free_local": one_mix(same("w"))})
    settings = mix_settings(tmp_path, path, "free_local", PAID_KEY=PAID_SECRET)
    w = writes()
    profile = {"system_variant": "You are a careful assistant.", "sampling": {"temperature": 0.2}, "prefill": {}}
    async with api(settings, {"w": w.model}) as view:
        # Whatever the page shows, the server refuses a profile for a model on another machine.
        for name in ("p", "far"):
            status, answer = await view.put(f"/api/models/endpoints/{name}/profile", {"profile": profile})
            assert status == 403 and answer["guard"] == "profile", (status, answer)
            assert "self-hosted models only" in answer["error"]
        # Not through the endpoint route either, and not by moving a model that has one.
        status, answer = await view.put("/api/models/endpoints/p", {"profile": profile})
        assert status == 400 and "self-hosted" in answer["error"]
        assert not local_file(path).exists() and audit_rows(settings) == []

        status, body = await view.put("/api/models/endpoints/w/profile", {"profile": profile})
        assert status == 200
        shown = {m["name"]: m for m in body["models"]}
        assert shown["w"]["profile"] == profile and shown["w"]["is_local"] is True
        assert shown["p"]["profile"] is None and shown["p"]["is_local"] is False
        status, answer = await view.put("/api/models/endpoints/w",
                                        {"base_url": "https://api.example/v1", "confirm_remote": True})
        assert status == 403 and answer["guard"] == "profile"

        # The next run sends the profile: the variant leads the system prompt.
        status, started = await view.post("/api/threads", {"task": "go", "safety": "sandboxed"})
        await view.wait_status(started["thread_id"], "done")
        said = " ".join(str(part.content) for _, messages in w.requests for part in messages[0].parts)
        assert "You are a careful assistant." in said

        status, body = await view.put("/api/models/endpoints/w/profile", {"profile": None})
        assert status == 200 and next(m for m in body["models"] if m["name"] == "w")["profile"] is None
        assert [r["action"] for r in audit_rows(settings)] == ["profile changed", "profile changed"]
