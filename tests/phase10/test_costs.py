"""Phase 10: the figures behind the Costs page."""

from __future__ import annotations

import sqlite3
from datetime import datetime

import pytest

from app import costview
from app.timetravel import list_checkpoints
from tests.conftest import Script, call, text
from tests.phase09.support import cloud, local, mix_settings, of, one_mix, same, write_mixes
from tests.phase10.support import PAID_SECRET, api

REFUSAL = "I'm sorry, but I can't help with that."
SUMMED = ("usd", "tokens_in", "tokens_out", "priced_calls", "local_calls", "unknown_calls", "calls")


def writes(said: str = "done") -> Script:
    return Script(call("write_file", path="a.txt", content="x\n"), call("write_file", path="b.txt", content="y\n"),
                  text(said))


async def test_p10_d09_breakdowns_by_role_by_model_and_by_node_each_sum_to_the_run_total(tmp_path):
    models = {"cheap": cloud("model-cheap", price_in=10.0, price_out=10.0),
              "dear": cloud("model-dear", price_in=2000.0, price_out=4000.0),
              "a": local("model-a"), "b": local("model-b")}
    mixes = {"paid_cloud": one_mix({"planner": "cheap", "executor": "a", "writer": "cheap"}, ladder=["dear"],
                                   hosts=["api.example", "127.0.0.1"])}
    path = write_mixes(tmp_path, models, mixes)
    settings = mix_settings(tmp_path, path, "paid_cloud", PAID_KEY=PAID_SECRET)
    # The local executor refuses; the step moves to the paid model, which does the work.
    a, rest = Script(text(REFUSAL)), writes()
    async with api(settings, {"cheap": rest.model, "dear": rest.model, "a": a.model}) as view:
        status, started = await view.post("/api/threads", {"task": "go", "safety": "sandboxed"})
        thread_id = started["thread_id"]
        await view.wait_status(thread_id, "done")
        costs = await view.get(f"/api/threads/{thread_id}/costs")
        spent = await view.h.runtime.threads.spent(thread_id)
        calls = of(await view.h.events(thread_id), "model_call")

        total = costs["total"]
        assert total["usd"] == pytest.approx(spent["usd"]) and total["usd"] > 0
        assert total["priced_calls"] + total["local_calls"] == len(calls) and total["local_calls"] >= 1
        assert total["tokens_in"] == sum(c["tokens_in"] for c in calls)
        whole = {**total, "calls": len(calls)}
        for part in ("by_role", "by_model", "by_node"):
            rows = costs[part]
            assert len(rows) >= 2, part  # more than one role, model and node took part
            assert len({row["key"] for row in rows}) == len(rows)
            for field in SUMMED:
                assert sum(row[field] for row in rows) == pytest.approx(whole[field]), (part, field)
        assert {row["key"] for row in costs["by_role"]} == {c["role"] for c in calls}
        assert {row["key"] for row in costs["by_model"]} == {f"{c['model']} @ {c['host']}" for c in calls}
        assert {"model-cheap @ api.example", "model-a @ 127.0.0.1"} <= {row["key"] for row in costs["by_model"]}
        nodes = {e.data["name"] for e in await view.h.events(thread_id) if e.type == "node"}
        assert {row["key"] for row in costs["by_node"]} <= nodes and "Execute" in nodes
        # Three cost states stay apart: the local model's row is not a $0 priced row.
        local_row = next(r for r in costs["by_model"] if r["key"].startswith("model-a"))
        assert local_row["cost_text"] == "local, no charge" and local_row["priced_calls"] == 0
        assert costs["refused"]["calls"] == 1  # the refused reply is inside the total


async def test_p10_d11_daily_weekly_and_all_time_totals_include_rewound_and_refused_work(tmp_path):
    models = {"a": cloud("model-a"), "b": cloud("model-b", price_in=6.0, price_out=30.0)}
    path = write_mixes(tmp_path, models, {"paid_cloud": one_mix(same("a"), ladder=["b"], hosts=["api.example"])})
    settings = mix_settings(tmp_path, path, "paid_cloud", PAID_KEY=PAID_SECRET)
    # `a` plans, then refuses the work; `b` does it. After the rewind, `b` does it again.
    a = Script(text(REFUSAL), repeat_last=True)
    b = Script(text("done"), repeat_last=True)
    async with api(settings, {"a": a.model, "b": b.model}) as view:
        rt, user = view.h.runtime, settings.user_id
        ids = []
        for _ in range(3):
            status, started = await view.post("/api/threads", {"task": "go", "safety": "sandboxed"})
            ids.append(started["thread_id"])
            await view.wait_status(ids[-1], "done", "awaiting_approval", "monitor_stop", "max_steps")
            if len(ids) == 1:
                first_state = (await view.h.state(ids[0])).values["cost"]
                # Rewind the first thread to just after the plan, and run it on from there.
                rows = await list_checkpoints(view.h.graph, ids[0])
                target = [row for row in rows if row["next"] == ["Execute"]][-1]
                status, _ = await view.post(f"/api/threads/{ids[0]}/rewind", {"checkpoint_id": target["checkpoint_id"]})
                assert status == 200
                assert (await view.post(f"/api/threads/{ids[0]}/resume"))[0] == 200
                await view.wait_status(ids[0], "done", "awaiting_approval", "monitor_stop", "max_steps")
        events = {t: await view.h.events(t) for t in ids}
        calls = [c for t in ids for c in of(events[t], "model_call")]
        refused = [r for t in ids for r in of(events[t], "refusal") if r.get("discarded")]
        state_cost = (await view.h.state(ids[0])).values["cost"]
        first_calls = of(events[ids[0]], "model_call")
        assert len(refused) >= 1 and all(r["cost_usd"] > 0 for r in refused)
        # The rewind took calls out of the run's state; they were still paid for.
        assert len(first_calls) > state_cost["priced_calls"] and first_state["priced_calls"] >= 2
        assert any(e.type == "rewind" for e in events[ids[0]])

        in_states = sum([(await view.h.state(t)).values["cost"]["usd"] for t in ids])
        body = await view.get("/api/costs")
        for period in ("today", "week", "all_time"):
            row = body["totals"][period]
            assert row["priced_calls"] == len(calls), period
            assert row["usd"] == pytest.approx(sum(c["cost_usd"] for c in calls))
            assert row["usd"] > in_states  # more than the run states say
            assert row["tokens_in"] == sum(c["tokens_in"] for c in calls)
            assert row["refused"]["calls"] == len(refused) and row["threads"] == 3
            assert row["refused"]["usd"] == pytest.approx(sum(r["cost_usd"] for r in refused))

        # The periods: one thread today, one earlier this week, one last month. A week starts on Monday.
        now = datetime(2026, 3, 4, 12, 0).timestamp()  # a Wednesday, noon
        when = {ids[0]: datetime(2026, 3, 4, 9, 0), ids[1]: datetime(2026, 3, 2, 0, 30), ids[2]: datetime(2026, 2, 27, 23, 0)}
        db = sqlite3.connect(settings.data_dir / "agent.sqlite")
        with db:
            for thread_id, moment in when.items():
                db.execute("UPDATE events SET ts = ? WHERE thread_id = ?", (moment.timestamp(), thread_id))
        db.close()
        totals = await costview.totals(rt.threads.db, user, now)

        def usd(*threads):
            return pytest.approx(sum(c["cost_usd"] for t in threads for c in of(events[t], "model_call")))

        assert totals["today"]["usd"] == usd(ids[0]) and totals["today"]["threads"] == 1
        assert totals["week"]["usd"] == usd(ids[0], ids[1]) and totals["week"]["threads"] == 2
        assert totals["all_time"]["usd"] == usd(*ids) and totals["all_time"]["threads"] == 3
        # The rewound and the refused work of the first thread is in today's figure.
        assert totals["today"]["priced_calls"] == len(first_calls)
        assert totals["today"]["refused"]["calls"] == len([r for r in of(events[ids[0]], "refusal") if r.get("discarded")])
        assert totals["today"]["refused"]["calls"] >= 1
        # Another user's threads are not in this user's totals.
        assert (await costview.totals(rt.threads.db, "someone-else", now))["all_time"]["priced_calls"] == 0
