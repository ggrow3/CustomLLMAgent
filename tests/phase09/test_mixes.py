"""Phase 9, part 1: mixes, the factory and the guards (P09-D01 to D12)."""

from __future__ import annotations

from dataclasses import replace

import httpx2 as httpx
import pytest

from app.config import ConfigError, Endpoint, Limits, load_settings
from app.costs import price
from app.llm_factory import HostNotAllowed, build_endpoint_model, guarded_http_client
from app.main import run_cli
from app.memory import EmbeddingError, HttpEmbedder
from app.mixes import order_by_refusal, refusal_rate, resolve_mix
from app.timetravel import fork, list_checkpoints
from tests.conftest import Script, call, text
from tests.phase09.support import (
    CLOUD_URL,
    TrackingEnv,
    calls_by_role,
    cloud,
    env_for,
    limited_server,
    local,
    mix_harness,
    mix_settings,
    of,
    one_mix,
    qualification,
    same,
    write_mixes,
    write_qualifications,
)

REFUSAL = "I'm sorry, but I can't help with that."
PAID_SECRET = "sk-paid-0123456789-secret"


def writes() -> Script:
    return Script(call("write_file", path="a.txt", content="x\n"), text("done"))


async def run_once(tmp_path, roles, **env):
    models = {"a": local("model-a"), "b": local("model-b")}
    path = write_mixes(tmp_path, models, {"free_local": one_mix(roles)})
    settings = mix_settings(tmp_path, path, "free_local", **env)
    a, b = writes(), writes()
    async with mix_harness(settings, {"a": a.model, "b": b.model}) as h:
        values = await h.run()
        events = await h.events()
    assert values["status"] == "done" and values["mix"] == "free_local"
    assert of(events, "run_start")[0]["mix"] == "free_local"
    return calls_by_role(events), path.read_text(encoding="utf-8")


async def test_p09_d01_swapping_a_roles_model_is_one_line_in_mixes_yaml_or_one_env_var(tmp_path):
    before, text_before = await run_once(tmp_path / "one", same("a"))
    assert before == [("planner", "model-a"), ("executor", "model-a"), ("executor", "model-a")]

    # One line of mixes.yaml.
    after, text_after = await run_once(tmp_path / "two", {**same("a"), "executor": "b"})
    assert after == [("planner", "model-a"), ("executor", "model-b"), ("executor", "model-b")]
    changed = [(x, y) for x, y in zip(text_before.splitlines(), text_after.splitlines()) if x != y]
    assert changed == [("      executor: a", "      executor: b")]

    # Or one env var, with the file as it was.
    by_env, text_env = await run_once(tmp_path / "three", same("a"), PLANNER_MODEL="b")
    assert by_env == [("planner", "model-b"), ("executor", "model-a"), ("executor", "model-a")]
    assert text_env == text_before

    # mixes.local.yaml is laid over the shipped file.
    path = write_mixes(tmp_path / "four", {"a": local("model-a"), "b": local("model-b")},
                       {"free_local": one_mix(same("a"))})
    path.with_name("mixes.local.yaml").write_text("mixes:\n  free_local:\n    roles:\n      writer: b\n", encoding="utf-8")
    active = resolve_mix("free_local", path, {})
    assert {slot: active.primary(slot).model for slot in ("planner", "executor", "writer")} == {
        "planner": "model-a", "executor": "model-a", "writer": "model-b"}
    # A role override names a model from the file, and needs a mix.
    with pytest.raises(ConfigError, match="not under `models`"):
        mix_settings(tmp_path / "four", path, "free_local", WRITER_MODEL="nope")
    with pytest.raises(ConfigError, match="needs a mix"):
        load_settings({"BASE_URL": "http://localhost:1/v1", "MODEL": "m", "CONTEXT_WINDOW": "1000",
                       "DATA_DIR": str(tmp_path / "five"), "WRITER_MODEL": "b"})
    with pytest.raises(ConfigError, match="no mix 'nope'"):
        mix_settings(tmp_path / "four", path, "nope")


async def test_p09_d02_a_model_from_a_non_openai_compatible_provider_is_configured_and_used(tmp_path):
    # `test` is PydanticAI's built-in test provider: not OpenAI-compatible, and it needs no package.
    models = {"t": {"provider": "test", "model": "builtin-test", "context_window": 10_000,
                    "price_in": 0, "price_out": 0},
              "a": local("model-a")}
    path = write_mixes(tmp_path, models, {"free_local": one_mix({"planner": "t", "executor": "a", "writer": "a"})})
    settings = mix_settings(tmp_path, path, "free_local")
    endpoint = settings.endpoint
    assert (endpoint.provider, endpoint.model, endpoint.host) == ("test", "builtin-test", "localhost")
    assert type(build_endpoint_model(endpoint)).__name__ == "TestModel"

    a = writes()
    async with mix_harness(settings, {"a": a.model}) as h:  # `t` is built by the factory, from config alone
        values = await h.run()
        events = await h.events()
    assert values["status"] == "done" and (h.workspace() / "a.txt").read_text(encoding="utf-8") == "x\n"
    assert calls_by_role(events)[0] == ("planner", "builtin-test")
    assert values["plan"] == ["success (no tool calls)"]  # what the built-in test model answers

    # A provider that does not exist, or whose package is missing, is a config error, not a crash.
    with pytest.raises(ConfigError, match="provider 'no-such-provider' cannot be used"):
        build_endpoint_model(Endpoint("https://x.example/v1", "m", None, 1000, name="x", provider="no-such-provider"))
    # A provider with no base_url must say where its requests go, so the allowlist can be applied.
    path = write_mixes(tmp_path / "nohost", {"x": {"provider": "anthropic", "model": "m", "context_window": 1000}},
                       {"paid_cloud": one_mix(same("x"))})
    with pytest.raises(ConfigError, match="needs `base_url`, or `host`"):
        resolve_mix("paid_cloud", path, {})


async def test_p09_d03_a_model_without_tools_cannot_be_the_executor_and_context_window_is_required(tmp_path):
    models = {"a": local("model-a"), "plain": local("model-plain", supports_tools=False)}
    path = write_mixes(tmp_path / "x", models, {"free_local": one_mix({**same("a"), "executor": "plain"})})
    with pytest.raises(ConfigError, match="'plain' has `supports_tools: false` and cannot be the executor"):
        resolve_mix("free_local", path, {})
    with pytest.raises(ConfigError, match="cannot be the executor"):
        mix_settings(tmp_path / "x", path, "free_local")
    path = write_mixes(tmp_path / "y", models, {"free_local": one_mix(same("a"))})
    with pytest.raises(ConfigError, match="cannot be the executor"):
        mix_settings(tmp_path / "y", path, "free_local", EXECUTOR_MODEL="plain")
    # It can serve the other roles, and is never in the executor's ladder.
    path = write_mixes(tmp_path / "z", models,
                       {"free_local": one_mix({"planner": "plain", "executor": "a", "writer": "plain"}, ladder=["plain"])})
    active = resolve_mix("free_local", path, {})
    assert active.ladders == {"planner": ("plain", "a"), "executor": ("a",), "writer": ("plain", "a")}
    # `auto` never gives the executor a model without tools.
    path = write_mixes(tmp_path / "w", models, {"free_local": one_mix({"executor": "auto"}, ladder=["plain", "a"])})
    assert resolve_mix("free_local", path, {}).ladders["executor"] == ("a",)

    missing = local("model-a")
    del missing["context_window"]
    path = write_mixes(tmp_path / "v", {"a": missing}, {"free_local": one_mix(same("a"))})
    with pytest.raises(ConfigError, match="model 'a': context_window is required"):
        resolve_mix("free_local", path, {})
    path = write_mixes(tmp_path / "u", {"a": local("REPLACE_ME")}, {"free_local": one_mix(same("a"))})
    with pytest.raises(ConfigError, match="still a placeholder"):
        resolve_mix("free_local", path, {})


async def test_p09_d04_a_free_mix_never_loads_a_paid_key_and_a_host_off_the_allowlist_is_never_called(tmp_path):
    models = {"a": local("model-a"), "p": cloud("model-p")}
    mixes = {"free_local": one_mix(same("a")),
             "paid_cloud": one_mix(same("p"), hosts=["api.example"])}
    path = write_mixes(tmp_path, models, mixes)
    env = TrackingEnv(env_for(tmp_path, path, "free_local", PAID_KEY=PAID_SECRET, API_KEY=PAID_SECRET))
    active = resolve_mix("free_local", path, env)
    assert active.free and active.keys() == [] and "PAID_KEY" not in env.read

    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.host)
        return httpx.Response(200, json={})

    settings = load_settings(dict(env), safety="sandboxed")
    assert settings.endpoint.api_key is None  # API_KEY from .env is not read when a mix is active
    a = writes()
    async with mix_harness(settings, {"a": a.model}, transport=httpx.MockTransport(handler)) as h:
        await h.run()
        rt = h.runtime
        held = [e.api_key for e, _ in rt.ladder(None)] + [rt.settings.endpoint.api_key]
        assert held == [None, None] and list(rt._mixes) == ["free_local"]  # the paid mix was never resolved
        # The mix's client reaches its hosts and nothing else: the request is refused before it is sent.
        client = rt.client_for(rt.mix())
        with pytest.raises(HostNotAllowed, match="'api.example' blocked: not in the allowlist"):
            await client.post(f"{CLOUD_URL}/chat/completions", json={})
        assert sent == []
        await client.get("http://127.0.0.1:9/v1/models")
        assert sent == ["127.0.0.1"]
    assert PAID_SECRET not in "\n".join(h.lines)

    # A paid model in a free mix is refused, and its key is not read to find that out.
    for case, broken in (("role", {"free_local": one_mix({**same("a"), "writer": "p"}, hosts=["127.0.0.1", "api.example"])}),
                         ("ladder", {"free_local": one_mix(same("a"), ladder=["p"], hosts=["127.0.0.1", "api.example"])}),
                         ("unpriced", {"free_local": one_mix(same("u"))})):
        bad = write_mixes(tmp_path / case, {**models, "u": {**local("model-u"), "price_in": None, "price_out": None}}, broken)
        env = TrackingEnv(PAID_KEY=PAID_SECRET)
        if case == "ladder":
            active = resolve_mix("free_local", bad, env)  # dropped from every ladder, never loaded
            assert active.ladders["planner"] == ("a",) and "free mix" in active.dropped[0][1]
        else:
            with pytest.raises(ConfigError, match="is a free mix and model .* is not priced at 0"):
                resolve_mix("free_local", bad, env)
        assert "PAID_KEY" not in env.read
    with pytest.raises(ConfigError, match="is a free mix"):
        mix_settings(tmp_path, path, "free_local", PAID_KEY=PAID_SECRET, PLANNER_MODEL="p")

    # A model whose host is not on the mix's allowlist: refused as a role's model, dropped from a ladder.
    off = write_mixes(tmp_path / "off", models, {"paid_cloud": one_mix(same("p"), hosts=["other.example"])})
    with pytest.raises(ConfigError, match="host allowlist: model 'p' is at 'api.example'"):
        resolve_mix("paid_cloud", off, {"PAID_KEY": PAID_SECRET})
    # And a model built for a host that the client may not reach raises before any network call.
    blocked = build_endpoint_model(
        Endpoint(f"{CLOUD_URL}", "model-p", PAID_SECRET, 1000),
        http_client=guarded_http_client({"127.0.0.1"}, httpx.MockTransport(handler)))
    from pydantic_ai.direct import model_request
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    sent.clear()
    with pytest.raises(Exception) as caught:
        await model_request(blocked, [ModelRequest(parts=[UserPromptPart("hi")])], model_settings={"max_retries": 0})
    from app.llm_factory import blocked_host

    assert blocked_host(caught.value).host == "api.example" and sent == []


async def test_p09_d05_with_local_only_every_model_and_embedding_call_to_another_host_raises(tmp_path):
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.host)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    inner = httpx.MockTransport(handler)
    # The transport: the allowlist names the host, and LOCAL_ONLY still refuses it.
    client = guarded_http_client({"api.example", "127.0.0.1"}, inner, local_only=True)
    with pytest.raises(HostNotAllowed, match="LOCAL_ONLY is set") as caught:
        await client.get(f"{CLOUD_URL}/models")
    assert caught.value.guard == "LOCAL_ONLY" and sent == []
    await client.get("http://127.0.0.1:9/v1/models")
    assert sent == ["127.0.0.1"]
    sent.clear()

    # A model call.
    from pydantic_ai.direct import model_request
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    from app.llm_factory import blocked_host

    remote = build_endpoint_model(Endpoint(CLOUD_URL, "model-p", None, 1000), local_only=True, inner=inner)
    with pytest.raises(Exception) as failed:
        await model_request(remote, [ModelRequest(parts=[UserPromptPart("hi")])], model_settings={"max_retries": 0})
    assert blocked_host(failed.value).guard == "LOCAL_ONLY" and sent == []

    # An embedding call.
    embedder = HttpEmbedder("https://embed.example/v1", "embed-a", transport=inner, local_only=True)
    with pytest.raises(EmbeddingError, match="LOCAL_ONLY"):
        await embedder.embed(["text"])
    assert sent == []
    await embedder.close()
    here = HttpEmbedder("http://localhost:8003/v1", "embed-a", transport=inner, local_only=True)
    assert await here.embed(["text"]) == [[1.0, 0.0]] and sent == ["localhost"]
    await here.close()

    # And the config: a role's remote model is refused at the start, a remote ladder model is dropped.
    base = {"BASE_URL": CLOUD_URL, "MODEL": "m", "CONTEXT_WINDOW": "1000", "DATA_DIR": str(tmp_path / "d")}
    assert load_settings(base).local_only is False
    with pytest.raises(ConfigError, match="LOCAL_ONLY is set and BASE_URL is at 'api.example'"):
        load_settings({**base, "LOCAL_ONLY": "true"})
    ladder = {"BASE_URL": "http://localhost:1/v1", "MODEL": "m", "CONTEXT_WINDOW": "1000", "LOCAL_ONLY": "1",
              "DATA_DIR": str(tmp_path / "d"),
              "LADDER_1_BASE_URL": CLOUD_URL, "LADDER_1_MODEL": "far", "LADDER_1_CONTEXT_WINDOW": "1000",
              "LADDER_2_BASE_URL": "http://127.0.0.1:2/v1", "LADDER_2_MODEL": "near", "LADDER_2_CONTEXT_WINDOW": "1000"}
    assert [e.model for e in load_settings(ladder).ladder] == ["near"]
    models = {"a": local("model-a"), "p": cloud("model-p", price_in=0, price_out=0)}
    path = write_mixes(tmp_path, models, {
        "free_cloud": one_mix(same("p"), hosts=["api.example"]),
        "free_local": one_mix(same("a"), ladder=["p"], hosts=["127.0.0.1", "api.example"])})
    with pytest.raises(ConfigError, match="LOCAL_ONLY: model 'p' is at 'api.example'"):
        mix_settings(tmp_path, path, "free_cloud", LOCAL_ONLY="true", PAID_KEY="k")
    settings = mix_settings(tmp_path, path, "free_local", LOCAL_ONLY="true", PAID_KEY="k")
    a = writes()
    async with mix_harness(settings, {"a": a.model}, transport=inner) as h:
        active = h.runtime.mix()
        assert active.ladders["planner"] == ("a",) and active.dropped[0][1].startswith("LOCAL_ONLY")
        assert h.runtime.client_for(active)._transport.local_only is True


async def test_p09_d06_require_zdr_refuses_an_endpoint_not_marked_zdr(tmp_path):
    models = {"z": local("model-z", zdr=True), "n": local("model-n", zdr=False), "u": local("model-u")}
    del models["u"]["zdr"]  # no mark is not a mark
    mixes = {"free_local": one_mix(same("z"), ladder=["n", "u"]), "free_cloud": one_mix({**same("z"), "writer": "n"}),
             "free_other": one_mix(same("u"))}
    path = write_mixes(tmp_path, models, mixes)
    assert mix_settings(tmp_path, path, "free_cloud").require_zdr is False  # without the flag it starts
    for mix, name in (("free_cloud", "n"), ("free_other", "u")):
        with pytest.raises(ConfigError, match=f"--require-zdr: model '{name}' is not marked `zdr: true`"):
            mix_settings(tmp_path, path, mix, require_zdr=True)
    settings = mix_settings(tmp_path, path, "free_local", require_zdr=True)
    z = writes()
    async with mix_harness(settings, {"z": z.model}) as h:
        active = h.runtime.mix()
        assert active.ladders == {"planner": ("z",), "executor": ("z",), "writer": ("z",)}
        assert [name for name, _ in active.dropped] == ["n", "u"]
        assert (await h.run())["status"] == "done"
    # The endpoint from .env carries no mark at all.
    with pytest.raises(ConfigError, match="--require-zdr: the endpoint from .env carries no"):
        load_settings({"BASE_URL": "http://localhost:1/v1", "MODEL": "m", "CONTEXT_WINDOW": "1000",
                       "DATA_DIR": str(tmp_path / "d")}, require_zdr=True)
    # The flag itself.
    env_file = tmp_path / "x.env"
    env_file.write_text(f"DATA_DIR={tmp_path / 'cli'}\nMIXES_FILE={path}\n", encoding="utf-8")
    out: list[str] = []
    assert await run_cli(["--mix", "free_cloud", "--require-zdr", "--env-file", str(env_file), "x"],
                         write=out.append) == 2
    assert out == ["error: --require-zdr: model 'n' is not marked `zdr: true`"]
    assert not (tmp_path / "cli" / "agent.sqlite").exists()


async def test_p09_d07_max_cost_usd_stops_a_paid_run_mid_flight_at_each_models_own_rates(tmp_path):
    models = {"cheap": cloud("model-cheap", price_in=10.0, price_out=10.0),
              "dear": cloud("model-dear", price_in=2000.0, price_out=4000.0)}
    rates = {"model-cheap": (10.0, 10.0), "model-dear": (2000.0, 4000.0)}
    mixes = {"paid_cloud": one_mix({"planner": "cheap", "executor": "dear", "writer": "cheap"}, hosts=["api.example"])}
    path = write_mixes(tmp_path, models, mixes)

    def script() -> Script:
        return Script(call("write_file", path="a.txt", content="x\n"), call("write_file", path="b.txt", content="y\n"),
                      text("done"))

    async def run(sub: str, **env: str):
        settings = mix_settings(tmp_path / sub, path, "paid_cloud", PAID_KEY=PAID_SECRET, MAX_OUTPUT_TOKENS="50", **env)
        s = script()
        async with mix_harness(settings, {"cheap": s.model, "dear": s.model}) as h:
            values = await h.run()
            return values, of(await h.events(), "model_call")

    values, calls = await run("free")
    assert values["status"] == "done" and len(calls) == 4
    for row in calls:  # each call at its own model's prices
        price_in, price_out = rates[row["model"]]
        assert row["cost_state"] == "priced"
        assert row["cost_usd"] == pytest.approx((row["tokens_in"] * price_in + row["tokens_out"] * price_out) / 1e6)
    assert [row["model"] for row in calls] == ["model-cheap", "model-dear", "model-dear", "model-dear"]
    assert values["cost"]["usd"] == pytest.approx(sum(row["cost_usd"] for row in calls))
    assert calls[1]["cost_usd"] > 50 * calls[0]["cost_usd"]

    # A cap that the planner and the first executor call fit under, and the run does not.
    endpoint = Endpoint(CLOUD_URL, "model-dear", None, 100_000, 2000.0, 4000.0)
    cap = calls[0]["cost_usd"] + calls[1]["cost_usd"] + price(endpoint, 3 * calls[1]["tokens_in"], 50)
    values, stopped = await run("capped", MAX_COST_USD=str(cap))
    assert values["status"] == "cost_cap" and 1 <= len(stopped) < 4  # it had started, and was paying
    assert values["cost"]["usd"] <= cap and "cost cap" in values["result"].lower()
    assert PAID_SECRET not in str(values)


async def test_p09_d08_a_429_backs_off_then_rotates_to_the_next_model(tmp_path):
    async with limited_server({"model-a"}) as base_url:
        from tests.phase09.support import RateLimited

        models = {"a": local("model-a", base_url=base_url), "b": local("model-b", base_url=base_url)}
        path = write_mixes(tmp_path, models, {"free_local": one_mix(same("a"), ladder=["b"])})
        settings = mix_settings(tmp_path, path, "free_local", RATE_LIMIT_RETRIES="2", RATE_LIMIT_BACKOFF="0.5")
        async with mix_harness(settings, {}) as h:
            values = await h.run()
            events = await h.events()
            waits = list(h.waits)
        hits = list(RateLimited.hits)
    assert values["status"] == "done"
    assert (h.workspace() / "greeting.txt").read_text(encoding="utf-8") == "hi from http\n"
    backoffs = of(events, "backoff")
    # Three tries on model-a for each role: two waits, each longer than the last, then the rotation.
    assert [(b["role"], b["status"], b["attempt"], b["wait"]) for b in backoffs] == [
        ("planner", 429, 1, 0.5), ("planner", 429, 2, 1.0), ("executor", 429, 1, 0.5), ("executor", 429, 2, 1.0)]
    assert waits == [0.5, 1.0, 0.5, 1.0] and hits == ["model-a"] * 6
    rotations = of(events, "rotation")
    assert [(r["role"], r["from_model"], r["to_model"]) for r in rotations] == [
        ("planner", "model-a", "model-b"), ("executor", "model-a", "model-b")]
    assert {m for _, m in calls_by_role(events)} == {"model-b"}
    assert values["ladder_position"] == {"planner": 1, "executor": 1}
    assert values["reroutes"] == 0  # a rotation is not a refusal and uses up no reroute
    order = [e.type for e in events if e.type in ("backoff", "rotation", "model_call")]
    assert order[:4] == ["backoff", "backoff", "rotation", "model_call"]
    assert any(line.startswith("[backoff] planner model=model-a answered 429: waiting 0.5s") for line in h.lines)
    assert any(line.startswith("[rotation] planner: model-a -> model-b") for line in h.lines)

    # With no other model, the rate limit ends the step as an error; nothing is invented.
    async with limited_server({"model-a"}) as base_url:
        path = write_mixes(tmp_path / "alone", {"a": local("model-a", base_url=base_url)},
                           {"free_local": one_mix(same("a"))})
        settings = mix_settings(tmp_path / "alone", path, "free_local", RATE_LIMIT_RETRIES="1")
        async with mix_harness(settings, {}) as h:
            with pytest.raises(Exception) as failed:
                await h.run()
            from app.llm_factory import http_status

            assert http_status(failed.value) == 429 and not of(await h.events(), "rotation")


async def test_p09_d09_a_failed_free_local_checkpoint_is_forked_and_replayed_on_paid_cloud(tmp_path):
    models = {"a": local("model-a"), "p": cloud("model-p")}
    mixes = {"free_local": one_mix(same("a")), "paid_cloud": one_mix(same("p"), hosts=["api.example"])}
    path = write_mixes(tmp_path, models, mixes)
    settings = mix_settings(tmp_path, path, "free_local", PAID_KEY=PAID_SECRET, MAX_STEPS="4")
    # The local model only looks around until the step limit ends the run.
    a = Script(*[call("list_files", path=p) for p in (".", "a", "b", "c", "d")])
    p = writes()
    async with mix_harness(settings, {"a": a.model, "p": p.model}) as h:
        failed = await h.run()
        assert failed["status"] == "max_steps" and failed["mix"] == "free_local"
        before_events = [(e.type, e.data) for e in await h.events()]
        before_info = await h.runtime.threads.get("t1")
        before_state = dict((await h.state()).values)
        rows = await list_checkpoints(h.graph, "t1")
        at_execute = [row for row in rows if row["next"] == ["Execute"]][-1]  # the oldest: straight after Plan
        assert list(h.runtime._mixes) == ["free_local"]

        made = await fork(h.runtime, h.graph, "t1", at_execute["checkpoint_id"], "t2", mix="paid_cloud")
        assert made["thread_id"] == "t2"
        values = await h.resume("t2")
        events = await h.events("t2")
        assert values["status"] == "done" and values["mix"] == "paid_cloud"
        assert (h.workspace("t2") / "a.txt").read_text(encoding="utf-8") == "x\n"
        assert calls_by_role(events) == [("executor", "model-p"), ("executor", "model-p")]
        assert all(c["cost_state"] == "priced" and c["host"] == "api.example" for c in of(events, "model_call"))
        assert of(events, "fork")[0]["mix"] == "paid_cloud"
        assert (await h.runtime.threads.get("t2")).mix == "paid_cloud"
        assert any("[fork]" in line and "onto mix paid_cloud" in line for line in h.lines)

        # The original thread is unchanged: its state, its events, its mix and its files.
        assert [(e.type, e.data) for e in await h.events()] == before_events
        assert await h.runtime.threads.get("t1") == before_info and before_info.mix == "free_local"
        assert dict((await h.state()).values) == before_state
        assert not (h.workspace("t1") / "a.txt").exists()

        # A fork onto a mix that breaks a guard creates nothing.
        with pytest.raises(ConfigError, match="no mix 'nope'"):
            await fork(h.runtime, h.graph, "t1", at_execute["checkpoint_id"], "t3", mix="nope")
        assert await h.runtime.threads.get("t3") is None


def test_p09_d10_a_ladder_is_ordered_by_refusal_rate_among_models_with_enough_samples(tmp_path):
    host = "127.0.0.1"
    rows = [qualification(host, "model-a", 30, 100), qualification(host, "model-b", 2, 100),
            qualification(host, "model-c", 28, 100), qualification(host, "model-d", 0, 10),
            qualification(host, "model-e", 3, 29)]
    stored = {row["key"]: row for row in rows}
    rates = {name: refusal_rate(stored[f"{host}|model-{name}"]) for name in "abcde"}
    # Each rate is kept with its sample size and a 95% Wilson interval.
    assert rates["a"] == {"count": 30, "n": 100, "rate": 0.3, "low": 0.2189, "high": 0.3959}
    # Fewer than 30 prompts: no rate at all, however good it looks.
    assert rates["d"] is None and rates["e"] is None

    # b's whole interval is below a's and c's: it goes first. a and c overlap: configured order stays.
    assert rates["b"]["high"] < rates["c"]["low"] < rates["a"]["high"]
    assert order_by_refusal(["a", "c", "b", "d", "e"], rates) == ["b", "a", "c", "d", "e"]
    assert order_by_refusal(["c", "a", "b", "e", "d"], rates) == ["b", "c", "a", "e", "d"]
    assert order_by_refusal(["d", "a"], rates) == ["a", "d"]  # under-sampled goes last
    assert order_by_refusal(["a", "c"], {}) == ["a", "c"]  # nothing measured: as configured

    # The same through a mix, from the stored results.
    models = {name: local(f"model-{name}") for name in "xabcde"}
    path = write_mixes(tmp_path, models, {"free_local": one_mix(same("x"), ladder=["a", "c", "b", "d", "e"])})
    write_qualifications(tmp_path / "data", rows)
    settings = mix_settings(tmp_path, path, "free_local")
    active = resolve_mix("free_local", path, settings.env, data_dir=settings.data_dir)
    assert active.ladders["writer"] == ("x", "b", "a", "c", "d", "e")
    # The role's own model stays first; the .env ladder plays no part when a mix is active.
    assert settings.ladder == () and settings.endpoint.model == "model-x"


async def test_p09_d11_a_reroute_or_escalation_never_selects_a_model_outside_the_mixs_guards(tmp_path):
    models = {"a": local("model-a"), "b": local("model-b"),
              "far": local("model-far", base_url="http://10.0.0.5:8000/v1"),   # not on the allowlist
              "nz": local("model-nz", zdr=False),                               # not zero-retention
              "paid": cloud("model-paid")}                                      # not free
    listed = ["far", "nz", "paid", "b"]
    path = write_mixes(tmp_path, models, {
        "free_local": one_mix(same("a"), ladder=listed, escalation=["a", "far", "nz", "paid", "b"]),
        "free_alone": one_mix(same("a"), ladder=listed[:3], escalation=["a", "far", "nz", "paid"])})

    settings = mix_settings(tmp_path, path, "free_local", require_zdr=True, PAID_KEY=PAID_SECRET)
    scripts = {name: writes() for name in ("b", "far", "nz", "paid")}
    scripts["a"] = Script(text(REFUSAL))
    async with mix_harness(settings, {name: s.model for name, s in scripts.items()}) as h:
        active = h.runtime.mix()
        assert all(ladder == ("a", "b") for ladder in active.ladders.values())
        assert [name for name, _ in active.dropped] == ["far", "nz", "paid"]
        assert set(active.endpoints) == {"a", "b"} and active.keys() == []
        # Escalation skips what the guards dropped, wherever the mix's order puts it.
        assert active.escalation_target("executor", 0) == 1 and active.escalation_target("executor", 1) is None
        values = await h.run()
        events = await h.events()
    assert values["status"] == "done" and values["reroutes"] == 1
    assert [(r["from_model"], r["to_model"]) for r in of(events, "reroute")] == [("model-a", "model-b")]
    assert {m for _, m in calls_by_role(events)} == {"model-a", "model-b"}
    assert all(not scripts[name].requests for name in ("far", "nz", "paid"))

    # With nothing allowed left, the refusal goes to the human: no guarded-out model is tried.
    settings = mix_settings(tmp_path / "alone", path, "free_alone", require_zdr=True, PAID_KEY=PAID_SECRET)
    scripts = {name: writes() for name in ("far", "nz", "paid")}
    scripts["a"] = Script(text(REFUSAL))
    async with mix_harness(settings, {name: s.model for name, s in scripts.items()}) as h:
        assert h.runtime.mix().escalation_target("executor", 0) is None
        values = await h.run()
        events = await h.events()
    assert values["status"] == "awaiting_approval" and not of(events, "reroute")
    assert "no other model is configured to try" in of(events, "ask_human")[0]["question"]
    assert all(not scripts[name].requests for name in ("far", "nz", "paid"))


def test_p09_d12_content_roles_default_to_the_lowest_refusal_model_and_the_executor_to_the_best_tool_caller(tmp_path):
    host = "127.0.0.1"
    models = {name: local(f"model-{name}") for name in "abcd"}
    models["d"]["supports_tools"] = False
    path = write_mixes(tmp_path, models, {"free_local": one_mix({}, ladder=["a", "b", "c", "d"]),
                                          "free_cloud": one_mix({"planner": "auto", "writer": "a"}, ladder=["b", "c"])})
    rows = [qualification(host, "model-a", 20, 100, tools=(18, 20)),
            qualification(host, "model-b", 4, 100, tools=(12, 20)),
            qualification(host, "model-c", 1, 20, tools=(20, 20)),   # too few prompts to rank on refusals
            qualification(host, "model-d", 0, 100, tools=(0, 0), filtering="none")]
    stored = {row["key"]: row for row in rows}
    active = resolve_mix("free_local", path, {}, qualifications=stored)
    # Planner and writer: d, the lowest measured refusal rate. Executor: c, the best tool-call accuracy
    # among models that have tools (d has none).
    assert {slot: ladder[0] for slot, ladder in active.ladders.items()} == {
        "planner": "d", "executor": "c", "writer": "d"}
    assert active.assigned == {"planner": "default: lowest refusal rate",
                               "executor": "default: highest tool-call accuracy",
                               "writer": "default: lowest refusal rate"}
    assert active.ladders["planner"] == ("d", "b", "a", "c") and "d" not in active.ladders["executor"]
    # Every role the graphs use is served by one of the three.
    assert [active.primary(role).name for role in ("synthesiser", "critic", "outliner", "reflector", "researcher")] == [
        "d", "d", "d", "d", "c"]
    # hosted_filtering comes from qualification.
    assert active.endpoints["d"].hosted_filtering == "none" and active.endpoints["a"].hosted_filtering == "unknown"

    # A configured role is kept; only `auto` (or a role left out) is filled in.
    partly = resolve_mix("free_cloud", path, {}, qualifications=stored)
    assert {slot: ladder[0] for slot, ladder in partly.ladders.items()} == {
        "planner": "b", "executor": "c", "writer": "a"}
    assert partly.assigned["writer"] == "mixes.yaml" and partly.assigned["planner"] == "default: lowest refusal rate"
    # With nothing qualified, the first model that fits.
    bare = resolve_mix("free_local", path, {}, qualifications={})
    assert {slot: ladder[0] for slot, ladder in bare.ladders.items()} == {"planner": "a", "executor": "a", "writer": "a"}
    assert bare.assigned["executor"] == "default: first model with tools (none is qualified)"


async def test_p09_qualifying_a_mix_model_stores_the_result_the_ladder_is_ordered_by(tmp_path):
    from evals import qualify as q
    from tests.phase06.test_ui import qualifier

    models = {"a": local("model-a"), "b": local("model-b")}
    path = write_mixes(tmp_path, models, {"free_local": one_mix(same("a"), ladder=["b"])})
    env_file = tmp_path / "x.env"
    env_file.write_text(f"DATA_DIR={tmp_path / 'data'}\nMIXES_FILE={path}\n", encoding="utf-8")
    out: list[str] = []
    assert await q.main(["--mix", "free_local", "--model", "b", "--env-file", str(env_file)],
                        write=out.append, model=qualifier()) == 0
    (stored,) = q.load_results(tmp_path / "data")
    assert (stored["model"], stored["host"]) == ("model-b", "127.0.0.1")
    assert await q.main(["--mix", "free_local", "--model", "nope", "--env-file", str(env_file)], write=out.append) == 2
    assert out[-1] == "error: --model nope: mix free_local can use a, b"
