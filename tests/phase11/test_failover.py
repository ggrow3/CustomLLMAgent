"""P11-D02, D03, D04: the `hybrid_failover` mix and the LiteLLM proxy's configuration.

The proxy is a recorded one (`support.Proxy`): it answers as LiteLLM does,
with the `x-litellm-model-id` header naming the deployment that answered.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from app import modelcontrol
from app.config import ConfigError, Endpoint, load_settings
from app.costs import answering_backend, cost_state, worst_case
from app.main import run_cli
from app.mixes import load_mix_file, resolve_mix
from app.server.health import check_litellm, failover_proxy
from tests.conftest import approve_all
from tests.phase09.support import TrackingEnv, env_for, mix_harness, mix_settings, of
from tests.phase11.support import CLOUD_CALL_USD, CLOUD_HOST, PROXY_URL, Proxy, failover_file

ROOT = Path(__file__).resolve().parents[2]
KEYS = {"PAID_KEY": "sk-paid-test"}


def failover_settings(tmp_path: Path, **env: str):
    return mix_settings(tmp_path, failover_file(tmp_path), "hybrid_failover", **KEYS, **env)


# --- P11-D02 ------------------------------------------------------------------


async def test_p11_d02_the_answering_backend_is_read_from_the_response_and_priced_at_its_rates(tmp_path):
    # The planner's call is answered locally; the local model then fails and
    # the cloud model answers the executor's first call; the local one is back for the last.
    proxy = Proxy("local-main", "cloud-paid", "local-main")
    async with mix_harness(failover_settings(tmp_path), {}, transport=proxy.transport) as h:
        values = await h.run(approver=approve_all([]))
        calls = of(await h.events(), "model_call")

    assert values["status"] == "done" and len(proxy.requests) == 3
    # Every request went to the proxy, asking for its model group.
    assert {r["url"] for r in proxy.requests} == {PROXY_URL + "/chat/completions"}
    assert {r["body"]["model"] for r in proxy.requests} == {"failover"}
    assert all(c["model"] == "failover" and c["host"] == "127.0.0.1" for c in calls)

    assert [(c["backend"], c["backend_model"], c["backend_host"], c["failover"]) for c in calls] == [
        ("local-main", "local-a", "127.0.0.1", False),
        ("cloud-paid", "cloud-b", CLOUD_HOST, True),
        ("local-main", "local-a", "127.0.0.1", False),
    ]
    assert [c["cost_state"] for c in calls] == ["local", "priced", "local"]
    assert all(c["expected_backend"] == "local-main" for c in calls)
    # The cloud call is priced at the cloud model's rates, from the tokens the reply reported.
    assert (calls[1]["tokens_in"], calls[1]["tokens_out"]) == (1000, 200)
    assert calls[1]["cost_usd"] == pytest.approx(CLOUD_CALL_USD) == pytest.approx(0.006)
    assert not calls[0]["cost_usd"] and not calls[2]["cost_usd"]
    # The thread's total is the one cloud call.
    assert values["cost"]["usd"] == pytest.approx(CLOUD_CALL_USD)
    assert values["cost"]["priced_calls"] == 1 and values["cost"]["local_calls"] == 2


def test_p11_d02_the_backend_is_identified_from_the_response_headers_only():
    local = Endpoint(base_url="http://127.0.0.1:9/v1", model="local-a", api_key=None, context_window=1000,
                     name="local-main")
    cloud = Endpoint(base_url="https://api.example/v1", model="cloud-b", api_key=None, context_window=1000,
                     price_in=3.0, price_out=15.0, name="cloud-paid")
    proxy = Endpoint(base_url=PROXY_URL, model="failover", api_key=None, context_window=1000, name="failover",
                     backends=(local, cloud))
    assert answering_backend(proxy, {"model_id": "cloud-paid"}) is cloud
    assert answering_backend(proxy, {"model_id": "local-main", "api_base": "https://api.example/v1"}) is local
    # An id that mixes.yaml does not know is not guessed at, whatever else the reply says.
    assert answering_backend(proxy, {"model_id": "3f9a", "api_base": "https://api.example/v1"}) is None
    # Without an id, the backend's address identifies it when one backend is at that host.
    assert answering_backend(proxy, {"api_base": "https://api.example/v1"}) is cloud
    assert answering_backend(proxy, {"api_base": "https://other.example/v1"}) is None
    assert answering_backend(proxy, {}) is None and answering_backend(proxy, None) is None
    # The proxy itself costs what its dearest backend costs, until a reply says who answered.
    assert worst_case(proxy) is cloud and cost_state(proxy) == "priced"
    unpriced = Endpoint(base_url="https://api.example/v1", model="x", api_key=None, context_window=1000, name="u")
    assert cost_state(Endpoint(base_url=PROXY_URL, model="f", api_key=None, context_window=1000,
                               backends=(local, unpriced))) == "unknown"


async def test_p11_d02_the_cost_cap_applies_to_the_answering_backend(tmp_path):
    # Every call is answered by the cloud model, at $0.006 a call. The cap has room for two.
    proxy = Proxy("cloud-paid")
    settings = failover_settings(tmp_path, MAX_COST_USD="0.0135", MAX_OUTPUT_TOKENS="100")
    async with mix_harness(settings, {}, transport=proxy.transport) as h:
        values = await h.run(approver=approve_all([]))
        calls = of(await h.events(), "model_call")
    assert values["status"] == "cost_cap"
    assert len(proxy.requests) == len(calls) == 2  # the third call was not sent
    assert [c["backend"] for c in calls] == ["cloud-paid", "cloud-paid"]
    assert values["cost"]["usd"] == pytest.approx(2 * CLOUD_CALL_USD) and values["cost"]["usd"] <= 0.0135
    assert "cap is $0.0135" in values["result"]


async def test_p11_d02_the_cap_is_checked_against_the_dearest_backend_before_a_call_is_sent(tmp_path):
    # The local model would answer for nothing. But a failover could send the
    # call to the cloud model, and one such call does not fit under this cap.
    proxy = Proxy("local-main")
    settings = failover_settings(tmp_path, MAX_COST_USD="0.001", MAX_OUTPUT_TOKENS="100")
    async with mix_harness(settings, {}, transport=proxy.transport) as h:
        values = await h.run(approver=approve_all([]))
    assert values["status"] == "cost_cap" and proxy.requests == []

    # A cloud backend without prices cannot be capped at all: nothing is sent.
    other = tmp_path / "unpriced"
    other.mkdir()
    path = failover_file(other)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    del data["models"]["cloud-paid"]["price_in"], data["models"]["cloud-paid"]["price_out"]
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    proxy = Proxy("local-main")
    settings = mix_settings(other, path, "hybrid_failover", **KEYS, MAX_COST_USD="5")
    async with mix_harness(settings, {}, transport=proxy.transport) as h:
        values = await h.run(approver=approve_all([]))
    assert values["status"] == "cost_unknown" and proxy.requests == []


async def test_p11_d02_a_reply_that_does_not_name_its_backend_is_never_priced_as_free(tmp_path):
    # No cap: the call is recorded with unknown cost, not as a free local call.
    proxy = Proxy(None)
    async with mix_harness(failover_settings(tmp_path / "a"), {}, transport=proxy.transport) as h:
        values = await h.run(approver=approve_all([]))
        calls = of(await h.events(), "model_call")
    assert values["status"] == "done"
    assert all(c["backend"] is None and c["cost_state"] == "unknown" and c["cost_usd"] is None for c in calls)
    assert values["cost"]["unknown_calls"] == 3 and not values["cost"]["usd"]

    # With a cap: the run stops at the first call whose price cannot be known.
    proxy = Proxy(None)
    settings = failover_settings(tmp_path / "b", MAX_COST_USD="5")
    async with mix_harness(settings, {}, transport=proxy.transport) as h:
        values = await h.run(approver=approve_all([]))
        calls = of(await h.events(), "model_call")
    assert values["status"] == "cost_unknown" and len(proxy.requests) == 1
    assert [c["cost_state"] for c in calls] == ["unknown"]
    assert "x-litellm-model-id" in values["result"]

    # A proxy that sends only the backend's address is still understood.
    proxy = Proxy("cloud-paid", send_id=False)
    async with mix_harness(failover_settings(tmp_path / "c"), {}, transport=proxy.transport) as h:
        values = await h.run(approver=approve_all([]))
        calls = of(await h.events(), "model_call")
    assert {c["backend"] for c in calls} == {"cloud-paid"}
    assert values["cost"]["usd"] == pytest.approx(3 * CLOUD_CALL_USD)


async def test_p11_d02_the_health_row_asks_the_proxy_only_when_the_mix_uses_it(tmp_path):
    proxy = Proxy()
    settings = failover_settings(tmp_path)
    async with mix_harness(settings, {}, transport=proxy.transport) as h:
        endpoint = failover_proxy(h.runtime.mix())
        assert endpoint is not None and [b.name for b in endpoint.backends] == ["local-main", "cloud-paid"]
        row = await check_litellm(endpoint, proxy.transport)
        assert row["ok"] and "local-main, then cloud-paid" in row["detail"]
        assert failover_proxy(h.runtime.mix("free_local")) is None
    assert (await check_litellm(None))["ok"]
    down = await check_litellm(endpoint)  # nothing listens on the proxy's port in the tests
    assert not down["ok"] and "docker compose up -d litellm" in down["fix"]


# --- P11-D03 ------------------------------------------------------------------


async def test_p11_d03_hybrid_failover_is_refused_when_local_only_is_true(tmp_path):
    path = failover_file(tmp_path)
    # Without LOCAL_ONLY the mix is accepted.
    assert mix_settings(tmp_path, path, "hybrid_failover", **KEYS).mix == "hybrid_failover"

    # With it, the mix is refused before anything is created or sent.
    with pytest.raises(ConfigError, match="^LOCAL_ONLY: the hybrid_failover mix is refused"):
        mix_settings(tmp_path / "x", path, "hybrid_failover", LOCAL_ONLY="true", **KEYS)
    assert not (tmp_path / "x" / "data").exists()

    # The same through the command line, with the flag or the environment variable.
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"DATA_DIR={(tmp_path / 'cli').as_posix()}\nMIXES_FILE={path.as_posix()}\nLOCAL_ONLY=true\n"
        "PAID_KEY=sk-paid-test\n", encoding="utf-8")
    out: list[str] = []
    code = await run_cli(["--env-file", str(env_file), "--mix", "hybrid_failover", "write a file"], write=out.append)
    assert code != 0 and len(out) == 1 and out[0].startswith("error: LOCAL_ONLY: the hybrid_failover mix is refused")
    assert not (tmp_path / "cli").exists()

    # A run on another mix cannot be moved onto it either, and the UI's list says why.
    proxy = Proxy()
    settings = mix_settings(tmp_path / "y", path, "free_local", LOCAL_ONLY="true", **KEYS)
    async with mix_harness(settings, {}, transport=proxy.transport) as h:
        with pytest.raises(ConfigError, match="^LOCAL_ONLY: the hybrid_failover mix is refused"):
            h.runtime.mix("hybrid_failover")
        with pytest.raises(ConfigError, match="^LOCAL_ONLY"):
            await h.run(mix="hybrid_failover")
        rows = {row["value"]: row for row in modelcontrol.mix_options(settings)}
        assert rows["hybrid_failover"]["available"] is False
        assert rows["hybrid_failover"]["error"].startswith("LOCAL_ONLY: the hybrid_failover mix is refused")
        assert rows["free_local"]["available"] is True
    assert proxy.requests == []


def test_p11_d03_the_refusal_comes_before_any_key_is_read_and_covers_the_shipped_file(tmp_path):
    shipped = ROOT / "config" / "mixes.yaml"
    data = load_mix_file(shipped)
    assert data["models"]["failover"]["backends"] == ["local-main", "cloud-paid"]
    env = TrackingEnv({"PAID_CLOUD_API_KEY": "sk-never-read", "LITELLM_MASTER_KEY": "sk-never-read-either"})
    with pytest.raises(ConfigError, match="^LOCAL_ONLY: the hybrid_failover mix is refused"):
        resolve_mix("hybrid_failover", shipped, env, local_only=True)
    assert "PAID_CLOUD_API_KEY" not in env.read and "LITELLM_MASTER_KEY" not in env.read

    # A failover model that reaches a hosted backend under another mix name is refused too.
    path = failover_file(tmp_path)
    renamed = yaml.safe_load(path.read_text(encoding="utf-8"))
    renamed["mixes"]["sneaky"] = renamed["mixes"].pop("hybrid_failover")
    path.write_text(yaml.safe_dump(renamed, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError, match="^LOCAL_ONLY: "):
        resolve_mix("sneaky", path, {**KEYS}, local_only=True)
    assert resolve_mix("sneaky", path, {**KEYS}).name == "sneaky"


def test_p11_d03_a_failover_model_must_sit_on_this_machine_and_name_known_backends(tmp_path):
    path = failover_file(tmp_path, base_url="https://proxy.example/v1")
    with pytest.raises(ConfigError, match="proxy"):
        load_settings(env_for(tmp_path, path, "hybrid_failover", **KEYS))
    path = failover_file(tmp_path, backends=["local-main", "nobody"])
    with pytest.raises(ConfigError, match="nobody"):
        load_settings(env_for(tmp_path, path, "hybrid_failover", **KEYS))
    # A backend's host must be on the mix's allowlist, like any other model's.
    path = failover_file(tmp_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["mixes"]["hybrid_failover"]["hosts"] = ["127.0.0.1", "localhost"]
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError, match="^host allowlist: "):
        load_settings(env_for(tmp_path, path, "hybrid_failover", **KEYS))


# --- P11-D04 ------------------------------------------------------------------

HOOK_KEYS = ("callbacks", "success_callback", "failure_callback", "service_callback", "input_callback",
             "guardrails", "moderation", "content_policy_fallbacks")


def hooks_enabled(config: dict) -> list[str]:
    """Every place a LiteLLM configuration turns on a guardrail or a moderation hook."""
    found = []
    if config.get("guardrails"):
        found.append("guardrails")
    for section in ("litellm_settings", "router_settings", "general_settings"):
        for key, value in (config.get(section) or {}).items():
            if value and (key in HOOK_KEYS or "guardrail" in key or "moderation" in key):
                found.append(f"{section}.{key}")
    for entry in config.get("model_list") or []:
        params = entry.get("litellm_params") or {}
        for key, value in params.items():
            if value and (key in HOOK_KEYS or "guardrail" in key or "moderation" in key):
                found.append(f"model_list.{entry.get('model_name')}.{key}")
    return found


def test_p11_d04_litellm_config_enables_no_guardrail_or_moderation_hook():
    config = yaml.safe_load((ROOT / "litellm_config.yaml").read_text(encoding="utf-8"))
    assert hooks_enabled(config) == []
    assert "guardrails" not in config and "litellm_settings" not in config
    text = (ROOT / "litellm_config.yaml").read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    for word in ("guardrail", "moderation", "callbacks", "presidio", "lakera", "llm_guard", "aporia"):
        assert word not in code.lower(), word

    # The check itself sees each way of turning one on.
    assert hooks_enabled({"guardrails": [{"guardrail_name": "g", "litellm_params": {"mode": "pre_call"}}]})
    assert hooks_enabled({"litellm_settings": {"callbacks": ["openai_moderations"]}})
    assert hooks_enabled({"model_list": [{"model_name": "m", "litellm_params": {"guardrails": ["g"]}}]})
    assert hooks_enabled({"general_settings": {"enable_moderation_hook": True}})


def test_p11_d04_the_proxy_configuration_matches_the_shipped_mix_and_compose_file():
    config = yaml.safe_load((ROOT / "litellm_config.yaml").read_text(encoding="utf-8"))
    models = load_mix_file(ROOT / "config" / "mixes.yaml")["models"]
    proxy = models["failover"]
    by_group = {entry["model_name"]: entry for entry in config["model_list"]}
    # The agent asks for the group that holds the preferred backend ...
    assert proxy["model"] in by_group
    ids = [entry["model_info"]["id"] for entry in config["model_list"]]
    # ... and each deployment's id is the name of a backend in mixes.yaml, preferred first.
    assert ids == proxy["backends"] and all(name in models for name in ids)
    assert by_group[proxy["model"]]["model_info"]["id"] == proxy["backends"][0]
    fallbacks = config["router_settings"]["fallbacks"]
    assert fallbacks == [{proxy["model"]: [config["model_list"][1]["model_name"]]}]
    # The cloud key comes from the environment; no secret is written in the file.
    assert config["model_list"][1]["litellm_params"]["api_key"] == "os.environ/PAID_CLOUD_API_KEY"

    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    service = compose["services"]["litellm"]
    assert "./litellm_config.yaml:/app/config.yaml:ro" in service["volumes"]
    assert service["ports"] == ["127.0.0.1:4000:4000"]  # this machine only
    assert compose["services"]["postgres"]["ports"] == ["127.0.0.1:5433:5432"]
    assert proxy["base_url"] == "http://localhost:4000/v1"
