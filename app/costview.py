"""Cost figures for the Costs page (`architecture.md` A5, `ui.md` U12).

Everything here is read from the event log. Events are never rewound, and a
reply set aside as a refusal is a model call like any other, so rewound and
refused work is in every figure. The three cost states stay apart: a sum of
dollars never counts a local or an unknown call as $0.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping

from app.costs import cost_state, price, worst_case
from app.events import Event, format_cost
from app.config import Endpoint
from app.mixes import slot_of
from app.state import empty_cost

BEFORE_FIRST_NODE = "(before the first node)"
# How many past runs of a mode an estimate is drawn from.
ESTIMATE_RUNS = 20


def _add(total: dict[str, Any], data: Mapping[str, Any]) -> None:
    total["tokens_in"] += data.get("tokens_in") or 0
    total["tokens_out"] += data.get("tokens_out") or 0
    total["usd"] += data.get("cost_usd") or 0.0
    state = data.get("cost_state")
    if f"{state}_calls" in total:
        total[f"{state}_calls"] += 1


def _rows(groups: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [{"key": key, **cost, "calls": cost["priced_calls"] + cost["local_calls"] + cost["unknown_calls"],
             "cost_text": format_cost(cost)} for key, cost in groups.items()]
    return sorted(rows, key=lambda r: (-r["usd"], -r["tokens_in"] - r["tokens_out"], r["key"]))


def breakdown(events: Iterable[Event]) -> dict[str, Any]:
    """One thread's spend by role, by model and by node.

    Each model call is counted once in each breakdown, so each one adds up to
    the thread's total. A call belongs to the node that was running when it
    was made: the last `node` event before it.
    """
    total = empty_cost()
    by: dict[str, dict[str, dict[str, Any]]] = {"role": {}, "model": {}, "node": {}}
    refused = {"calls": 0, "usd": 0.0}
    blocked: list[dict[str, Any]] = []
    node = BEFORE_FIRST_NODE
    for event in events:
        data = event.data
        if event.type == "node":
            node = str(data.get("name") or node)
        elif event.type == "model_call":
            _add(total, data)
            keys = {"role": str(data.get("role") or "?"),
                    # In failover mode the model that answered, not the proxy it came through.
                    "model": (f"{data['backend_model']} @ {data.get('backend_host')}" if data.get("backend_model")
                              else f"{data.get('model')} @ {data.get('host')}"),
                    "node": node}
            for kind, key in keys.items():
                _add(by[kind].setdefault(key, empty_cost()), data)
        elif event.type == "refusal" and data.get("discarded"):
            refused["calls"] += 1
            refused["usd"] += data.get("cost_usd") or 0.0
        elif event.type == "blocked":
            # A request a guard stopped before it was sent: no tokens, no cost.
            blocked.append({"id": event.id, "ts": event.ts, "host": data.get("host"), "guard": data.get("guard"),
                            "role": data.get("role"), "model": data.get("model"), "reason": data.get("reason")})
    return {"total": {**total, "cost_text": format_cost(total)},
            "by_role": _rows(by["role"]), "by_model": _rows(by["model"]), "by_node": _rows(by["node"]),
            "refused": refused, "blocked": blocked}


def meter(spent_usd: float, cap: float | None, status: str | None) -> dict[str, Any]:
    """The run's cost against its cap.

    The cap stops a run before the call that could pass it (A5), so the spend
    at that moment is at or under the cap. The meter is full from then on: the
    cap is what stopped the run.
    """
    at_cap = status == "cost_cap"
    if cap is None:
        return {"cap": None, "spent": spent_usd, "fraction": None, "at_cap": False}
    fraction = 1.0 if at_cap or cap <= 0 else min(1.0, spent_usd / cap)
    return {"cap": cap, "spent": spent_usd, "fraction": fraction, "at_cap": at_cap}


def periods(now: float | None = None) -> dict[str, float]:
    """Where today and this week begin, in the machine's own time zone. A week starts on Monday."""
    moment = datetime.fromtimestamp(time.time() if now is None else now)
    midnight = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    monday = midnight - timedelta(days=midnight.weekday())
    return {"today": midnight.timestamp(), "week": monday.timestamp(), "all_time": 0.0}


async def totals(db: Any, user_id: str, now: float | None = None) -> dict[str, Any]:
    """What this user's threads spent today, this week and in all.

    Counted from the model-call events of every thread, forks included (a fork
    has its own events from the fork onward). Work that was rewound, and
    replies that were set aside as refusals, are in the figures.
    """
    starts = periods(now)
    sums = {name: empty_cost() for name in starts}
    refused = {name: {"calls": 0, "usd": 0.0} for name in starts}
    threads: dict[str, set[str]] = {name: set() for name in starts}
    cur = await db.execute(
        "SELECT e.thread_id, e.ts, e.type, e.data FROM events e JOIN threads t ON t.thread_id = e.thread_id "
        "WHERE t.user_id = ? AND e.type IN ('model_call', 'refusal')", (user_id,))
    for thread_id, ts, kind, raw in await cur.fetchall():
        data = json.loads(raw)
        for name, start in starts.items():
            if ts < start:
                continue
            if kind == "model_call":
                _add(sums[name], data)
                threads[name].add(thread_id)
            elif data.get("discarded"):
                refused[name]["calls"] += 1
                refused[name]["usd"] += data.get("cost_usd") or 0.0
    return {name: {**sums[name], "cost_text": format_cost(sums[name]), "refused": refused[name],
                   "threads": len(threads[name]), "since": starts[name] or None}
            for name in starts}


async def cache_stats(db: Any, user_id: str) -> list[dict[str, Any]]:
    """Prompt-cache use per model, over this user's threads: the hit rate and what it saved.

    Only models whose provider reported cached tokens on at least one call
    are listed: without that report nothing is known, and nothing is shown.
    `saved_usd` is None when the model has no cached-token price
    (`price_cache_read` in mixes.yaml): a saving is never estimated.
    """
    cur = await db.execute(
        "SELECT e.data FROM events e JOIN threads t ON t.thread_id = e.thread_id "
        "WHERE t.user_id = ? AND e.type = 'model_call'", (user_id,))
    by_model: dict[tuple[str, str], dict[str, Any]] = {}
    for (raw,) in await cur.fetchall():
        data = json.loads(raw)
        key = (str(data.get("backend_model") or data.get("model")), str(data.get("backend_host") or data.get("host")))
        row = by_model.setdefault(key, {"model": key[0], "host": key[1], "calls": 0, "hits": 0, "tokens_in": 0,
                                        "cached_tokens": 0, "saved_usd": 0.0, "unpriced_hits": 0})
        cached = int(data.get("cached_tokens") or 0)
        row["calls"] += 1
        row["tokens_in"] += data.get("tokens_in") or 0
        if cached:
            row["hits"] += 1
            row["cached_tokens"] += cached
            if data.get("cache_saved_usd") is None:
                row["unpriced_hits"] += 1
            else:
                row["saved_usd"] += data["cache_saved_usd"]
    rows = []
    for row in by_model.values():
        if not row["hits"]:
            continue
        known = row["unpriced_hits"] < row["hits"]
        rows.append({**row, "hit_rate": row["hits"] / row["calls"],
                     "token_share": row["cached_tokens"] / row["tokens_in"] if row["tokens_in"] else 0.0,
                     "saved_usd": round(row["saved_usd"], 6) if known else None})
    return sorted(rows, key=lambda r: (-(r["saved_usd"] or 0.0), -r["cached_tokens"], r["model"]))


async def estimate(db: Any, user_id: str, mode: str, name: str | None, slots: Mapping[str, Endpoint],
                   cap: float | None, exclude: str | None = None) -> dict[str, Any]:
    """What a run of this mode on this mix is likely to cost. An estimate, never a quote.

    It is drawn from this user's earlier runs of the same mode: each of their
    model calls is priced again at the rates of the model the mix gives that
    role (`slots`: planner, executor and writer). Nothing is guessed: with no
    earlier run there is no figure.
    """
    # A failover model is estimated at its dearest backend: the figure errs high.
    slots = {slot: (worst_case(e) or e.backends[0]) if e.backends else e for slot, e in slots.items()}
    states = {slot: cost_state(endpoint) for slot, endpoint in slots.items()}
    out: dict[str, Any] = {
        "estimate": True, "mix": name, "mode": mode, "cap": cap,
        "paid": any(state != "local" for state in states.values()),
        "unknown": sorted(slot for slot, state in states.items() if state == "unknown"),
        "runs": 0, "usd": None, "low": None, "high": None, "tokens_in": None, "tokens_out": None,
        "roles": [{"role": slot, "model": e.model, "host": e.host, "state": states[slot],
                   "price_in": e.price_in, "price_out": e.price_out} for slot, e in slots.items()],
    }
    cur = await db.execute(
        "SELECT thread_id FROM threads WHERE user_id = ? AND mode = ? ORDER BY created DESC", (user_id, mode))
    costs, tokens = [], []
    for (thread_id,) in await cur.fetchall():
        if thread_id == exclude:
            continue
        calls = await db.execute(
            "SELECT data FROM events WHERE thread_id = ? AND type = 'model_call'", (thread_id,))
        usd, t_in, t_out, seen = 0.0, 0, 0, 0
        for (raw,) in await calls.fetchall():
            data = json.loads(raw)
            slot = slot_of(data.get("role"))
            seen += 1
            t_in += data.get("tokens_in") or 0
            t_out += data.get("tokens_out") or 0
            if states[slot] == "priced":
                usd += price(slots[slot], data.get("tokens_in") or 0, data.get("tokens_out") or 0)
        if seen:
            costs.append(usd)
            tokens.append((t_in, t_out))
        if len(costs) >= ESTIMATE_RUNS:
            break
    if costs:
        out |= {"runs": len(costs), "usd": sum(costs) / len(costs), "low": min(costs), "high": max(costs),
                "tokens_in": round(sum(t[0] for t in tokens) / len(tokens)),
                "tokens_out": round(sum(t[1] for t in tokens) / len(tokens))}
    out["text"] = estimate_text(out)
    return out


def estimate_text(row: Mapping[str, Any]) -> str:
    if not row["paid"]:
        return "No charge: every role of this mix runs on this machine."
    if row["unknown"]:
        return ("Estimate not possible: " + ", ".join(row["unknown"]) +
                " would run on a remote model with no prices configured.")
    if not row["runs"]:
        return f"No estimate yet: there is no earlier {row['mode']} run to draw one from."
    spread = "" if row["low"] == row["high"] else f" (between ${row['low']:.4f} and ${row['high']:.4f})"
    runs = "run" if row["runs"] == 1 else "runs"
    return (f"Estimate: about ${row['usd']:.4f}{spread}, from the token counts of your last "
            f"{row['runs']} {row['mode']} {runs} at this mix's prices.")


# --- per user and per API key (`phase-13.md`) --------------------------------

async def _spend_by_thread(db: Any, user_id: str | None = None) -> dict[str, tuple[str, dict[str, Any]]]:
    """thread id -> (its user, what its model calls cost), from the event record."""
    where, args = ("WHERE t.user_id = ? AND", (user_id,)) if user_id is not None else ("WHERE", ())
    cur = await db.execute(
        "SELECT e.thread_id, t.user_id, e.data FROM events e JOIN threads t ON t.thread_id = e.thread_id "
        f"{where} e.type = 'model_call'", args)
    spent: dict[str, tuple[str, dict[str, Any]]] = {}
    for thread_id, owner, raw in await cur.fetchall():
        _add(spent.setdefault(thread_id, (owner, empty_cost()))[1], json.loads(raw))
    return spent


def _sum(costs: list[dict[str, Any]]) -> dict[str, Any]:
    total = empty_cost()
    for cost in costs:
        for name, value in cost.items():
            if isinstance(value, (int, float)):
                total[name] = total.get(name, 0) + value
    return {**total, "cost_text": format_cost(total), "threads": len(costs)}


async def by_key(db: Any, user_id: str, keys: list[dict[str, Any]], started: dict[str, str]) -> list[dict[str, Any]]:
    """One user's spend, by the API key that started each thread.

    `started`: thread id -> key id. A fork counts with its own events, under
    the key that made the fork if a key did. Threads started in the browser
    are the last row, with no key.
    """
    spent = await _spend_by_thread(db, user_id)
    rows = []
    for key in keys:
        mine = [cost for thread_id, (_, cost) in spent.items() if started.get(thread_id) == key["id"]]
        rows.append({"key": key["id"], "name": key["name"], "scopes": key["scopes"],
                     "revoked": key["revoked"], **_sum(mine)})
    known = {key["id"] for key in keys}
    rest = [cost for thread_id, (_, cost) in spent.items() if started.get(thread_id) not in known]
    rows.append({"key": None, "name": "Signed in (no key)", "scopes": [], "revoked": None, **_sum(rest)})
    return rows


async def by_user(db: Any) -> list[dict[str, Any]]:
    """Every user's spend, for an admin. Figures only: no task text, no thread ids."""
    cur = await db.execute("SELECT thread_id, user_id FROM threads")
    owners = {thread_id: owner for thread_id, owner in await cur.fetchall()}
    spent = await _spend_by_thread(db)
    rows = []
    for user in sorted(set(owners.values())):
        costs = [cost for _, (owner, cost) in spent.items() if owner == user]
        rows.append({"user": user, **_sum(costs),
                     "threads": sum(1 for owner in owners.values() if owner == user)})
    return rows
