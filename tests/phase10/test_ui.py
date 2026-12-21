"""Phase 10 in the browser: the Models page, fork onto a mix, the compare view, the Costs page."""

from __future__ import annotations

import re

import httpx
import pytest
from playwright.async_api import expect

from app.config import Endpoint
from app.llm_factory import build_endpoint_model, guarded_http_client
from app.timetravel import list_checkpoints
from tests.conftest import Script, call, text
from tests.phase04.test_checkpoints import approve_until_done
from tests.phase09.support import (
    CLOUD_URL,
    cloud,
    local,
    mix_settings,
    of,
    one_mix,
    qualification,
    same,
    write_mixes,
    write_qualifications,
)
from tests.phase10.support import PAID_SECRET, audit_rows, local_file, mix_ui, read_local
from tests.ui.kit import SHOTS

REFUSAL = "I'm sorry, but I can't help with that."
EVENT = '[data-testid="event"]'


def writes(name: str = "a.txt", said: str = "done") -> Script:
    return Script(call("write_file", path=name, content="x\n"), text(said))


def card(page, mix: str):
    return page.locator(f'[data-testid="mix-card"][data-mix="{mix}"]')


def role(page, mix: str, name: str):
    return card(page, mix).locator(f'[data-testid="role-row"][data-role="{name}"]')


def endpoint_row(page, name: str):
    return page.locator(f'[data-testid="endpoint-row"][data-name="{name}"]')


def radio(page, kind: str, value: str):
    return page.locator(f'[data-testid="{kind}-option"][data-value="{value}"]').get_by_role("radio")


async def start_from_form(view, task: str, mix: str | None = None) -> str:
    page = view.page
    await page.goto(view.base + "/new")
    await page.get_by_test_id("task-input").fill(task)
    await radio(page, "safety", "sandboxed").click()
    if mix:
        await page.get_by_test_id("mix-select").select_option(mix)
    await page.get_by_test_id("start-run").click()
    await expect(page).to_have_url(re.compile(r"/threads/[0-9a-f]{12}$"))
    return page.url.rsplit("/", 1)[1]


def two_mixes(tmp_path, **more):
    models = {"a": local("model-a"), "b": local("model-b"), "p": cloud("model-p"), **more}
    mixes = {"free_local": one_mix(same("a"), ladder=["b"]),
             "paid_cloud": one_mix(same("p"), hosts=["api.example"])}
    return write_mixes(tmp_path, models, mixes)


async def test_p10_d01_swapping_a_roles_model_in_the_ui_persists_to_mixes_local_yaml_and_the_next_run_uses_it(tmp_path):
    path = two_mixes(tmp_path)
    settings = mix_settings(tmp_path, path, "free_local", PAID_KEY=PAID_SECRET)
    a, b, p = writes("a.txt", "done a"), writes("b.txt", "done b"), writes("p.txt", "done p")
    async with mix_ui(settings, {"a": a.model, "b": b.model, "p": p.model}) as view:
        page = view.page
        # The status bar names the mix a new run gets, and leads to the Models page.
        await expect(page.get_by_test_id("active-mix")).to_contain_text("free_local")
        await page.get_by_test_id("nav-models").click()
        await expect(page).to_have_url(view.base + "/models")
        await expect(page.get_by_test_id("models-overridden")).to_have_text("not present: defaults apply")
        picker = role(page, "free_local", "executor").get_by_test_id("role-select")
        await expect(picker).to_have_value("a")
        # The picker shows where each model runs, its price and its qualification.
        await expect(picker.locator('option[value="p"]')).to_contain_text("model-p @ api.example · $3 in / $15 out")
        await expect(picker.locator('option[value="b"]')).to_contain_text("free · not qualified")

        await picker.select_option("b")
        await expect(page.get_by_test_id("models-notice")).to_contain_text("the executor role now uses b")
        await expect(role(page, "free_local", "executor").get_by_test_id("role-resolved")).to_contain_text("model-b")
        await expect(card(page, "free_local").get_by_test_id("mix-changed")).to_be_visible()
        await expect(page.get_by_test_id("models-overridden")).to_have_text("in use")
        # It is in mixes.local.yaml, and nowhere else: the shipped file is as it was.
        assert read_local(path) == {"mixes": {"free_local": {"roles": {"executor": "b"}}}}
        assert "executor: a" in path.read_text(encoding="utf-8")
        await expect(page.locator('[data-testid="audit-row"][data-action="role model changed"]')
                     ).to_contain_text("from: a · to: b")
        await page.reload()
        await expect(role(page, "free_local", "executor").get_by_test_id("role-select")).to_have_value("b")
        await expect(role(page, "free_local", "planner").get_by_test_id("role-select")).to_have_value("a")

        # The next run uses it. The form offers the mix, with the default chosen.
        await page.goto(view.base + "/new")
        await expect(page.get_by_test_id("mix-select")).to_have_value("free_local")
        await expect(page.get_by_test_id("later-option")).to_have_count(0)
        await expect(page.get_by_test_id("run-estimate")).to_contain_text("No charge")
        thread_id = await start_from_form(view, "make the file")
        await view.wait_status(thread_id, "done")
        calls = [(c["role"], c["model"]) for c in of(await view.h.events(thread_id), "model_call")]
        assert calls == [("planner", "model-a"), ("executor", "model-b"), ("executor", "model-b")]
        assert (view.h.workspace(thread_id) / "b.txt").exists()
        await expect(page.get_by_test_id("active-mix")).to_contain_text("free_local")

        # A paid mix can be chosen for one run. Its projected cost is shown first, as an estimate.
        await page.goto(view.base + "/new")
        await page.get_by_test_id("mix-select").select_option("paid_cloud")
        estimate = page.get_by_test_id("run-estimate")
        await expect(estimate).to_contain_text("Estimate: about $")
        await expect(estimate).to_contain_text("from the token counts of your last 1 coding run")
        await expect(estimate).to_contain_text("No cost cap is set")
        paid = await start_from_form(view, "make it on the paid mix", mix="paid_cloud")
        await view.wait_status(paid, "done")
        assert {c["model"] for c in of(await view.h.events(paid), "model_call")} == {"model-p"}
        await expect(page.get_by_test_id("active-mix")).to_contain_text("paid_cloud")
        assert (await view.h.runtime.threads.get(paid)).mix == "paid_cloud"
        assert (await view.h.runtime.threads.get(thread_id)).mix in (None, "free_local")


async def test_p10_d03_a_change_made_in_the_page_that_breaks_a_guard_is_refused_and_the_page_names_the_guard(tmp_path):
    path = two_mixes(tmp_path)
    settings = mix_settings(tmp_path, path, "free_local", PAID_KEY=PAID_SECRET)
    async with mix_ui(settings, {}) as view:
        page = view.page
        await page.goto(view.base + "/models")
        picker = role(page, "free_local", "planner").get_by_test_id("role-select")
        await picker.select_option("p")  # a paid model into a free mix
        await expect(page.get_by_test_id("models-refused")).to_contain_text("Not changed.")
        await expect(page.get_by_test_id("models-refused-text")).to_contain_text(
            "free_local is a free mix and model 'p' is not priced at 0")
        await expect(page.get_by_test_id("models-guard")).to_have_text("free mix")
        await expect(picker).to_have_value("a")  # the picker is back at what the server holds
        assert not local_file(path).exists() and audit_rows(settings) == []

        # The ladder editor: the same guard, by its own route.
        ladder = card(page, "free_local").get_by_test_id("ladder-list")
        await ladder.get_by_test_id("name-add").select_option("p")
        await ladder.get_by_test_id("name-add-go").click()
        await card(page, "free_local").get_by_test_id("ladder-save").click()
        await expect(page.get_by_test_id("models-guard")).to_have_text("free mix")
        await expect(ladder.get_by_test_id("name-item")).to_have_count(1)
        assert not local_file(path).exists()

        # A model at a host the mix does not list.
        await page.get_by_test_id("endpoint-add").click()
        await page.get_by_test_id("ep-name").fill("elsewhere")
        await page.get_by_test_id("ep-base-url").fill("https://other.example/v1")
        await page.get_by_test_id("ep-model").fill("model-x")
        await page.get_by_test_id("ep-window").fill("1000")
        await page.get_by_test_id("ep-save").click()
        await page.get_by_test_id("remote-accept").click()
        await expect(endpoint_row(page, "elsewhere")).to_be_visible()
        await role(page, "paid_cloud", "writer").get_by_test_id("role-select").select_option("elsewhere")
        await expect(page.get_by_test_id("models-guard")).to_have_text("host allowlist")
        await expect(page.get_by_test_id("models-refused-text")).to_contain_text("'other.example'")
        assert "paid_cloud" not in read_local(path).get("mixes", {})


async def test_p10_d06_adding_a_non_localhost_endpoint_needs_the_confirm_step_and_is_in_the_audit_log(tmp_path):
    path = two_mixes(tmp_path)
    settings = mix_settings(tmp_path, path, "free_local", PAID_KEY=PAID_SECRET)
    async with mix_ui(settings, {}) as view:
        page = view.page
        await page.goto(view.base + "/models")
        await expect(page.get_by_test_id("audit-empty")).to_be_visible()
        entry = {"base_url": "https://api.example/v1", "model": "model-r", "context_window": 1000,
                 "price_in": 1.0, "price_out": 2.0, "api_key_env": "PAID_KEY"}
        # The server asks for the confirmation whatever the page does.
        refused = await view.post("/api/models/endpoints/remote1", entry, method="PUT")
        assert refused["status"] == 409 and refused["body"]["guard"] == "confirm"
        assert refused["body"]["needs_confirm"] is True and refused["body"]["host"] == "api.example"
        for wrong in ("yes", 1, "true"):  # only an explicit true confirms
            again = await view.post("/api/models/endpoints/remote1", {**entry, "confirm_remote": wrong}, method="PUT")
            assert again["status"] == 409 and again["body"]["guard"] == "confirm"
        assert not local_file(path).exists() and audit_rows(settings) == []

        await page.get_by_test_id("endpoint-add").click()
        await page.get_by_test_id("ep-name").fill("remote1")
        await page.get_by_test_id("ep-base-url").fill("https://api.example/v1")
        await page.get_by_test_id("ep-model").fill("model-r")
        await page.get_by_test_id("ep-window").fill("1000")
        await page.get_by_test_id("ep-price-in").fill("1")
        await page.get_by_test_id("ep-price-out").fill("2")
        await page.get_by_test_id("ep-key-env").fill("PAID_KEY")
        await page.get_by_test_id("ep-save").click()
        dialog = page.get_by_test_id("remote-confirm")
        await expect(dialog).to_be_visible()
        await expect(page.get_by_test_id("remote-confirm-text")).to_contain_text("api.example is not this machine")
        assert not local_file(path).exists()  # nothing is saved while the question is open
        await page.get_by_test_id("remote-cancel").click()
        await expect(dialog).to_be_hidden()
        assert not local_file(path).exists() and audit_rows(settings) == []
        await expect(endpoint_row(page, "remote1")).to_have_count(0)

        await page.get_by_test_id("ep-save").click()
        await page.get_by_test_id("remote-accept").click()
        row = endpoint_row(page, "remote1")
        await expect(row).to_be_visible()
        await expect(row.get_by_test_id("endpoint-badge")).to_have_text("cloud")
        await expect(row.get_by_test_id("endpoint-key")).to_contain_text("key present")
        await expect(row.get_by_test_id("endpoint-key")).to_contain_text("PAID_KEY")
        await expect(row.get_by_test_id("endpoint-zdr")).to_have_text("zdr: no")
        await expect(row.get_by_test_id("endpoint-filtering")).to_have_text("hosted filtering: unknown")
        await expect(row.get_by_test_id("endpoint-source")).to_have_text("added here")
        assert read_local(path)["models"]["remote1"]["base_url"] == "https://api.example/v1"

        logged = page.locator('[data-testid="audit-row"][data-action="endpoint added"]')
        await expect(logged).to_have_count(1)
        await expect(logged.get_by_test_id("audit-detail")).to_contain_text("host: api.example")
        await expect(logged.get_by_test_id("audit-detail")).to_contain_text("confirmed: true")
        rows = audit_rows(settings)
        assert len(rows) == 1 and rows[0]["action"] == "endpoint added" and rows[0]["user"] == settings.user_id
        assert rows[0]["detail"] | {"fields": []} == {
            "endpoint": "remote1", "host": "api.example", "model": "model-r", "remote": True, "confirmed": True,
            "api_key_env": "PAID_KEY", "fields": []}
        assert PAID_SECRET not in await page.content() and PAID_SECRET not in local_file(path).read_text("utf-8")

        # An endpoint on this machine needs no confirmation. A key that is not set shows as missing.
        await page.get_by_test_id("endpoint-add").click()
        await page.get_by_test_id("ep-name").fill("near")
        await page.get_by_test_id("ep-base-url").fill("http://localhost:9/v1")
        await page.get_by_test_id("ep-model").fill("model-n")
        await page.get_by_test_id("ep-window").fill("2000")
        await page.get_by_test_id("ep-key-env").fill("UNSET_KEY")
        await page.get_by_test_id("ep-save").click()
        await expect(endpoint_row(page, "near").get_by_test_id("endpoint-badge")).to_have_text("local")
        await expect(endpoint_row(page, "near").get_by_test_id("endpoint-key")).to_contain_text("key missing")
        await expect(dialog).to_be_hidden()
        assert [r["detail"]["remote"] for r in audit_rows(settings)] == [True, False]
        # Moving an existing endpoint to another machine is asked about too.
        moved = await view.post("/api/models/endpoints/near", {"base_url": "https://api.example/v1"}, method="PUT")
        assert moved["status"] == 409 and moved["body"]["guard"] == "confirm"
        # It can be removed again; a shipped one cannot.
        await endpoint_row(page, "near").get_by_test_id("endpoint-remove").click()
        await expect(endpoint_row(page, "near")).to_have_count(0)
        await expect(endpoint_row(page, "a").get_by_test_id("endpoint-remove")).to_have_count(0)


async def test_p10_d07_forking_a_paused_run_onto_a_new_mix_from_the_ui_leaves_the_original_thread_unchanged(tmp_path):
    path = two_mixes(tmp_path)
    settings = mix_settings(tmp_path, path, "free_local", safety="safe", PAID_KEY=PAID_SECRET)
    a, p = writes("a.txt", "done a"), writes("p.txt", "done p")
    async with mix_ui(settings, {"a": a.model, "b": a.model, "p": p.model}) as view:
        page, rt = view.page, view.h.runtime
        original = await view.start_run("write the file", safety="safe")
        await view.wait_status(original, "awaiting_approval")  # paused at the approval gate

        async def picture():
            return {"events": [(e.id, e.type, e.data) for e in await view.h.events(original)],
                    "info": await rt.threads.get(original),
                    "state": dict((await view.h.state(original)).values),
                    "checkpoints": [r["checkpoint_id"] for r in await list_checkpoints(view.h.graph, original)],
                    "files": sorted(f.name for f in view.h.workspace(original).iterdir())}

        before = await picture()
        assert before["state"]["status"] == "awaiting_approval" and before["info"].mix in (None, "free_local")

        await page.goto(f"{view.base}/threads/{original}?tab=checkpoints")
        await page.locator('[data-testid="checkpoint"]').filter(has_text="before Execute").last.click()
        await expect(page.get_by_test_id("fork-mix")).to_have_value("")
        await page.get_by_test_id("fork-mix").select_option("paid_cloud")
        await page.get_by_test_id("fork").click()
        notice = page.get_by_test_id("checkpoint-notice")
        await expect(notice).to_contain_text("on the mix paid_cloud")
        await expect(notice).to_contain_text("The original thread is unchanged.")
        forks = [t for t in await rt.threads.all(settings.user_id) if t.parent == original]
        assert len(forks) == 1 and forks[0].mix == "paid_cloud"
        fork_id = forks[0].thread_id
        assert of(await view.h.events(fork_id), "fork")[0]["mix"] == "paid_cloud"
        assert await picture() == before

        # The fork runs on from the checkpoint on the paid mix; the original still waits, untouched.
        assert (await view.post(f"/api/threads/{fork_id}/resume", {}))["status"] == 200
        await approve_until_done(view, fork_id)
        calls = of(await view.h.events(fork_id), "model_call")
        assert calls and {c["model"] for c in calls} == {"model-p"} and all(c["cost_state"] == "priced" for c in calls)
        assert (view.h.workspace(fork_id) / "p.txt").exists()
        assert await picture() == before
        assert not (view.h.workspace(original) / "p.txt").exists()
        await page.goto(f"{view.base}/threads/{original}")
        await expect(page.get_by_test_id("run-status")).to_have_text("waiting on you")
        await expect(page.get_by_test_id("active-mix")).to_contain_text("free_local")

        # A fork onto a mix that does not resolve creates nothing.
        target = (await list_checkpoints(view.h.graph, original))[0]["checkpoint_id"]
        refused = await view.post(f"/api/threads/{original}/fork", {"checkpoint_id": target, "mix": "nope"})
        assert refused["status"] == 400
        assert len([t for t in await rt.threads.all(settings.user_id) if t.parent == original]) == 1
        assert await picture() == before


async def forked_pair(view) -> tuple[str, str]:
    """A finished run on the free mix, where one model refused, and its fork on the paid mix."""
    started = await view.post("/api/threads", {"task": "write the file", "safety": "sandboxed"})
    original = started["body"]["thread_id"]
    await view.wait_status(original, "done")
    rows = await list_checkpoints(view.h.graph, original)
    at_execute = [row for row in rows if row["next"] == ["Execute"]][-1]
    made = await view.post(f"/api/threads/{original}/fork",
                           {"checkpoint_id": at_execute["checkpoint_id"], "mix": "paid_cloud"})
    assert made["status"] == 200, made
    fork_id = made["body"]["thread_id"]
    assert (await view.post(f"/api/threads/{fork_id}/resume", {}))["status"] == 200
    await view.wait_status(fork_id, "done")
    return original, fork_id


def pair_models():
    # `a` plans, then refuses the work; `b` does it. On the paid mix `p` does it.
    return {"a": Script(text(REFUSAL), repeat_last=True).model,
            "b": writes("b.txt", "The local model wrote b.txt.").model,
            "p": writes("p.txt", "The paid model wrote p.txt.").model}


async def test_p10_d08_the_compare_view_shows_both_forks_outputs_costs_and_refusal_counts(tmp_path):
    path = two_mixes(tmp_path)
    settings = mix_settings(tmp_path, path, "free_local", PAID_KEY=PAID_SECRET)
    async with mix_ui(settings, pair_models()) as view:
        page = view.page
        original, fork_id = await forked_pair(view)
        spent = {t: await view.h.runtime.threads.spent(t) for t in (original, fork_id)}
        assert spent[fork_id]["usd"] > 0 and spent[original]["priced_calls"] == 0

        # From the thread's Checkpoints tab to the comparison.
        await page.goto(f"{view.base}/threads/{original}?tab=checkpoints")
        link = page.get_by_test_id("compare-link")
        await expect(link).to_have_count(1)
        await expect(link).to_contain_text("paid_cloud")
        await link.click()
        await expect(page).to_have_url(f"{view.base}/compare?a={original}&b={fork_id}")
        sides = page.get_by_test_id("compare-side")
        await expect(sides).to_have_count(2)
        left = page.locator(f'[data-testid="compare-side"][data-thread="{original}"]')
        right = page.locator(f'[data-testid="compare-side"][data-thread="{fork_id}"]')

        # Outputs.
        await expect(left.get_by_test_id("compare-output")).to_have_text("The local model wrote b.txt.")
        await expect(right.get_by_test_id("compare-output")).to_have_text("The paid model wrote p.txt.")
        # Costs: each thread's own, and the three states are not mixed up.
        await expect(left.get_by_test_id("compare-cost")).to_have_text("local, no charge")
        await expect(right.get_by_test_id("compare-cost")).to_have_text(f"${spent[fork_id]['usd']:.4f}")
        # Refusal counts.
        await expect(left.get_by_test_id("compare-refusals")).to_contain_text("1 hard, 0 soft")
        await expect(left.get_by_test_id("compare-refusals")).to_contain_text("1 reply(ies) set aside")
        await expect(right.get_by_test_id("compare-refusals")).to_contain_text("0 hard, 0 soft")
        await expect(left.get_by_test_id("compare-mix")).to_have_text("free_local")
        await expect(right.get_by_test_id("compare-mix")).to_have_text("paid_cloud")
        await expect(right.get_by_test_id("compare-models")).to_have_text("model-p @ api.example")
        await expect(right.get_by_test_id("compare-relation")).to_have_text(f"forked from {original}")
        await expect(left.get_by_test_id("compare-status")).to_have_text("finished")

        # The URL is the view: it survives a reload, and a thread that does not exist is an error.
        await page.reload()
        await expect(right.get_by_test_id("compare-output")).to_have_text("The paid model wrote p.txt.")
        await page.goto(f"{view.base}/compare?a={original}&b=000000000000")
        await expect(page.get_by_test_id("compare-error")).to_contain_text("no thread")
        # The Models page counts the same refusal, per model and role.
        await page.goto(view.base + "/models")
        counted = page.locator('[data-testid="refusal-row"][data-model="model-a"][data-role="executor"]')
        await expect(counted.get_by_test_id("refusal-hard")).to_have_text("1")


async def test_p10_d10_the_cost_meter_reaches_the_cap_at_the_moment_the_run_stops(tmp_path):
    path = two_mixes(tmp_path)
    settings = mix_settings(tmp_path, path, "paid_cloud", safety="safe", PAID_KEY=PAID_SECRET)
    p = Script(call("write_file", path="a.txt", content="x\n"), call("write_file", path="b.txt", content="y\n"),
               text("done"))
    async with mix_ui(settings, {"p": p.model}) as view:
        page = view.page
        thread_id = await view.start_run("write two files", safety="safe")
        await view.wait_status(thread_id, "awaiting_approval")
        spent = (await view.h.runtime.threads.spent(thread_id))["usd"]
        assert spent > 0
        # A cap the run is under now, and that its next model call could pass.
        cap = round(spent + 0.01, 6)
        lowered = await view.post(f"/api/threads/{thread_id}/limits", {"max_cost_usd": cap})
        assert lowered["status"] == 200, lowered

        await page.get_by_test_id("nav-costs").click()
        await expect(page).to_have_url(view.base + "/costs")
        meter = page.get_by_test_id("cost-meter")
        await expect(meter).to_have_attribute("data-state", "under")  # running, and under the cap
        assert float(await meter.get_attribute("aria-valuemax")) == pytest.approx(cap)
        assert float(await meter.get_attribute("aria-valuenow")) == pytest.approx(spent)
        assert 0 < float(await meter.get_attribute("data-fraction")) < 1
        await expect(page.get_by_test_id("cost-meter-text")).to_contain_text(f"${spent:.4f} of ${cap:.4f}")
        await expect(page.get_by_test_id("run-cost-status")).to_have_text("waiting on you")

        # The run goes on, and the cap stops it before the next call. The meter is full at that moment.
        detail = await page.evaluate("async (p) => (await fetch(p)).json()", f"/api/threads/{thread_id}")
        decisions = {c["tool_call_id"]: {"decision": "approve"} for c in detail["pending"]}
        assert (await view.post(f"/api/threads/{thread_id}/approve", {"decisions": decisions}))["status"] == 200
        values = await view.wait_status(thread_id, "cost_cap")
        await expect(meter).to_have_attribute("data-state", "at-cap")
        await expect(meter).to_have_attribute("data-fraction", "1")
        assert float(await meter.get_attribute("aria-valuenow")) == pytest.approx(cap)
        await expect(page.get_by_test_id("cost-meter-text")).to_contain_text("Cap reached.")
        await expect(page.get_by_test_id("cost-meter-text")).to_contain_text(f"of ${cap:.4f}")
        await expect(page.get_by_test_id("run-cost-status")).to_have_text("ended: cost cap")
        # Nothing was spent past the cap: the call that could have passed it was not sent.
        after = (await view.h.runtime.threads.spent(thread_id))["usd"]
        assert after == pytest.approx(spent) and after <= cap and values["status"] == "cost_cap"
        costs = await page.evaluate("async (p) => (await fetch(p)).json()", f"/api/threads/{thread_id}/costs")
        assert costs["meter"] == {"cap": cap, "spent": pytest.approx(spent), "fraction": 1.0, "at_cap": True}
        # The breakdowns on the page end in the same total.
        for part in ("cost-by-role", "cost-by-model", "cost-by-node"):
            rows = page.get_by_test_id(part).get_by_test_id("breakdown-row")
            usd = [float(await rows.nth(i).get_attribute("data-usd")) for i in range(await rows.count())]
            total = float(await page.get_by_test_id(part).get_by_test_id("breakdown-total").get_attribute("data-usd"))
            assert usd and sum(usd) == pytest.approx(total) and total == pytest.approx(after)

        # A run with no cap has no meter reading, and says so.
        other = await view.start_run("another", safety="safe")
        await view.wait_status(other, "awaiting_approval")
        await page.goto(f"{view.base}/costs?thread={other}")
        await expect(page.get_by_test_id("cost-meter")).to_have_attribute("data-state", "no-cap")
        await expect(page.get_by_test_id("cost-meter-text")).to_contain_text("No cost cap is set")
        await view.post(f"/api/threads/{other}/stop", {})


async def test_p10_d12_a_blocked_call_appears_as_a_distinct_event_naming_the_host(tmp_path):
    path = two_mixes(tmp_path)
    settings = mix_settings(tmp_path, path, "paid_cloud", PAID_KEY=PAID_SECRET)
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.host)
        return httpx.Response(500)

    # A model whose requests go to api.example through a client that may only reach this machine.
    client = guarded_http_client({"127.0.0.1"}, httpx.MockTransport(handler))
    stray = build_endpoint_model(Endpoint(CLOUD_URL, "model-p", PAID_SECRET, 100_000, 3.0, 15.0), http_client=client)
    async with mix_ui(settings, {"p": stray}) as view:
        page = view.page
        thread_id = await view.start_run("write the file")
        await view.wait_status(thread_id, "failed", "done", "stopped")
        assert sent == []  # the request never left
        events = await view.h.events(thread_id)
        blocked = of(events, "blocked")
        assert blocked and blocked[0]["host"] == "api.example" and blocked[0]["model"] == "model-p"
        assert of(events, "model_call") == []  # it is not a model call: no tokens, no cost

        await view.open_thread(thread_id)
        row = page.locator(f'{EVENT}[data-type="blocked"]').first
        await expect(row).to_contain_text("request to api.example")
        await expect(row).to_contain_text("Blocked by")
        await expect(row).to_contain_text("the request was not sent")
        await expect(page.locator(f'{EVENT}[data-type="model_call"]')).to_have_count(0)

        await page.goto(f"{view.base}/costs?thread={thread_id}")
        item = page.get_by_test_id("blocked-call").first
        await expect(item.get_by_test_id("blocked-host")).to_have_text("api.example")
        await expect(item).to_contain_text("not sent, no tokens, no cost")
        await expect(page.get_by_test_id("run-total")).to_have_text("no charge")
        assert PAID_SECRET not in await page.content()
    await client.aclose()


async def test_p10_d13_the_profile_editor_is_offered_only_for_self_hosted_endpoints(tmp_path):
    path = two_mixes(tmp_path, w=local("model-w", supports_prefill=True))
    settings = mix_settings(tmp_path, path, "free_local", PAID_KEY=PAID_SECRET)
    async with mix_ui(settings, {}) as view:
        page = view.page
        await page.goto(view.base + "/models")
        # A model on another machine: no editor, and the reason.
        cloud_row = endpoint_row(page, "p")
        await expect(cloud_row.get_by_test_id("endpoint-profile")).to_have_count(0)
        await expect(cloud_row.get_by_test_id("profile-unavailable")).to_have_text("no profile: not self-hosted")
        # And the server refuses it, whatever a page sends.
        refused = await view.post("/api/models/endpoints/p/profile",
                                  {"profile": {"sampling": {"temperature": 0.2}}}, method="PUT")
        assert refused["status"] == 403 and refused["body"]["guard"] == "profile"
        assert not local_file(path).exists()

        row = endpoint_row(page, "w")
        await expect(row.get_by_test_id("profile-unavailable")).to_have_count(0)
        await row.get_by_test_id("endpoint-profile").click()
        await page.get_by_test_id("profile-variant").fill("You are a careful assistant.")
        await page.get_by_test_id("sampling-add").click()
        await page.get_by_test_id("sampling-key").fill("temperature")
        await page.get_by_test_id("sampling-value").fill("0.2")
        await page.locator('[data-testid="profile-prefill"][data-role="writer"]').fill("Here is the text:")
        await page.get_by_test_id("profile-save").click()
        await expect(page.get_by_test_id("models-notice")).to_have_text("Profile of w saved.")
        await expect(row.get_by_test_id("endpoint-profile")).to_have_text("Profile (set)")
        assert read_local(path)["models"]["w"]["profile"] == {
            "system_variant": "You are a careful assistant.", "sampling": {"temperature": 0.2},
            "prefill": {"writer": "Here is the text:"}}
        # A local model that is not marked for prefill gets none.
        await endpoint_row(page, "a").get_by_test_id("endpoint-profile").click()
        await expect(page.get_by_test_id("prefill-unsupported")).to_be_visible()
        await expect(page.get_by_test_id("profile-prefill")).to_have_count(0)


async def test_p10_d14_screenshots_of_the_models_page_the_compare_view_and_the_costs_page_are_saved(tmp_path):
    path = two_mixes(tmp_path)
    settings = mix_settings(tmp_path, path, "free_local", PAID_KEY=PAID_SECRET, MAX_COST_USD="0.5")
    write_qualifications(settings.data_dir, [
        qualification("127.0.0.1", "model-a", refusals=4, n=40, tools=(4, 5)),
        qualification("127.0.0.1", "model-b", refusals=1, n=40, tools=(5, 5)),
        qualification("api.example", "model-p", refusals=0, n=40, tools=(5, 5), filtering="yes"),
    ])
    names = ("01-models", "02-compare", "03-costs", "04-new-run-mix")
    for name in names:
        (SHOTS / "phase10" / f"{name}.png").unlink(missing_ok=True)
    async with mix_ui(settings, pair_models()) as view:
        page = view.page
        original, fork_id = await forked_pair(view)
        changed = await view.post("/api/models/mixes/paid_cloud/ladder", {"ladder": []}, method="PUT")
        assert changed["status"] == 200, changed

        await page.goto(view.base + "/models")
        await expect(card(page, "free_local").get_by_test_id("role-row")).to_have_count(3)
        await expect(page.get_by_test_id("audit-row")).to_have_count(1)
        await expect(endpoint_row(page, "p").get_by_test_id("endpoint-qualification")).to_contain_text("refusals 0.0%")
        await view.shot("phase10", "01-models")

        await page.goto(f"{view.base}/compare?a={original}&b={fork_id}")
        await expect(page.get_by_test_id("compare-output")).to_have_count(2)
        await view.shot("phase10", "02-compare")

        await page.goto(f"{view.base}/costs?thread={fork_id}")
        await expect(page.get_by_test_id("cost-meter")).to_have_attribute("data-state", "under")
        await expect(page.get_by_test_id("estimate-text")).to_be_visible()
        await expect(page.get_by_test_id("cost-total-tile")).to_have_count(3)
        await view.shot("phase10", "03-costs")

        await page.goto(view.base + "/new")
        await page.get_by_test_id("mix-select").select_option("paid_cloud")
        await expect(page.get_by_test_id("run-estimate")).to_contain_text("Estimate: about $")
        await page.get_by_test_id("mix-field").scroll_into_view_if_needed()
        await view.shot("phase10", "04-new-run-mix")
    for name in names:
        shot = SHOTS / "phase10" / f"{name}.png"
        assert shot.is_file() and shot.stat().st_size > 10_000, name
