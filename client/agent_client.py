"""A small client for the agent's API (`/api/v1`).

    from agent_client import AgentClient

    async with AgentClient("https://agent.example.com", api_key) as agent:
        thread_id = await agent.start_run("add a function that reverses a string, with a test")
        approved = set()
        async for event in agent.stream(thread_id):
            if event.type == "approval_request" and event.data["tool_call_id"] not in approved:
                approved |= {call["tool_call_id"] for call in await agent.approve_all(thread_id)}
        print(await agent.cost(thread_id))

Make the key on the server's "API keys" page. What a call may do depends on
the key's scopes: `read` to look, `run` to start and steer runs, `approve` to
answer approvals, `admin` to change models. A call the key may not make
raises `ApiError` with status 403 and the scope it needed.

One file, one dependency (`httpx2`, the HTTP library the agent itself uses).
Every guard of the server applies to this client as it does to the browser.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import httpx2 as httpx

__all__ = ["AgentClient", "ApiError", "Event", "END_EVENTS"]

# After one of these the server sends nothing more for this drive of the run.
END_EVENTS = ("run_end",)


class ApiError(Exception):
    """The server refused a call. `status` is the HTTP status; `detail` is its JSON answer."""

    def __init__(self, status: int, detail: dict[str, Any]) -> None:
        super().__init__(f"{status}: {detail.get('error') or detail}")
        self.status, self.detail = status, detail

    @property
    def guard(self) -> str | None:
        """The guard that refused, when one did (`scope`, `safety`, `LOCAL_ONLY`, ...)."""
        return self.detail.get("guard")


@dataclass(frozen=True)
class Event:
    id: int
    type: str
    data: dict[str, Any]


class AgentClient:
    def __init__(self, base_url: str, api_key: str, *, timeout: float = 30.0, transport: Any = None) -> None:
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/api/v1", timeout=timeout, transport=transport,
            headers={"Authorization": f"Bearer {api_key}"})

    async def __aenter__(self) -> "AgentClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self._http.aclose()

    async def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        response = await self._http.request(method, path, **kwargs)
        if response.status_code >= 400:
            raise ApiError(response.status_code, _detail(response))
        return response.json()

    # --- who am I, and what does the server offer ---------------------------------

    async def session(self) -> dict[str, Any]:
        """The user this key belongs to and the scopes it has."""
        return await self._call("GET", "/session")

    async def openapi(self) -> dict[str, Any]:
        return await self._call("GET", "/openapi.json")

    # --- runs ---------------------------------------------------------------------

    async def start_run(self, task: str, *, mode: str = "coding", safety: str = "safe",
                        mix: str | None = None, metacognition: dict[str, bool] | None = None,
                        **options: Any) -> str:
        """Start a run and return its thread id. Needs `run`.

        `metacognition`: the features to switch for this run, over the server's
        defaults, for example `{"critic": True}`. See `metacognition()`.
        `options`: content_policy, style, from_thread, as the new-run form has them.
        """
        body = {"task": task, "mode": mode, "safety": safety, **options}
        if mix is not None:
            body["mix"] = mix
        if metacognition is not None:
            body["metacognition"] = metacognition
        return (await self._call("POST", "/threads", json=body))["thread_id"]

    async def metacognition(self) -> dict[str, Any]:
        """The server's level and the features a run can switch: id, default, available."""
        return await self._call("GET", "/metacognition")

    async def threads(self) -> list[dict[str, Any]]:
        return (await self._call("GET", "/threads"))["threads"]

    async def thread(self, thread_id: str) -> dict[str, Any]:
        """A thread as it is now: status, pending approvals, plan, models."""
        return await self._call("GET", f"/threads/{thread_id}")

    async def events(self, thread_id: str, after: int = 0) -> list[Event]:
        rows = (await self._call("GET", f"/threads/{thread_id}/events", params={"after": after}))["events"]
        return [Event(row["id"], row["type"], row["data"]) for row in rows]

    async def stream(self, thread_id: str, after: int = 0, *, until_end: bool = True) -> AsyncIterator[Event]:
        """The run's events as they happen (server-sent events), starting after event `after`.

        Ends after `run_end`. A run that waits for an approval sends
        `approval_request` and stays open: answer it and the events go on.
        With `until_end=False` the stream goes on until the caller stops.
        """
        headers = {"Accept": "text/event-stream"}
        if after:
            headers["Last-Event-ID"] = str(after)
        async with self._http.stream("GET", f"/threads/{thread_id}/stream", headers=headers,
                                     timeout=httpx.Timeout(30.0, read=None)) as response:
            if response.status_code >= 400:
                await response.aread()
                raise ApiError(response.status_code, _detail(response))
            fields: dict[str, str] = {}
            async for line in response.aiter_lines():
                if line == "":
                    if "data" in fields and fields.get("id", "").isdigit():
                        event = Event(int(fields["id"]), fields.get("event", "message"), json.loads(fields["data"]))
                        yield event
                        if until_end and event.type in END_EVENTS:
                            return
                    fields = {}
                elif not line.startswith(":"):
                    name, _, value = line.partition(":")
                    fields[name] = fields[name] + "\n" + value.lstrip(" ") if name in fields else value.lstrip(" ")

    async def stop(self, thread_id: str) -> None:
        await self._call("POST", f"/threads/{thread_id}/stop")

    async def pause(self, thread_id: str) -> None:
        await self._call("POST", f"/threads/{thread_id}/pause")

    async def resume(self, thread_id: str) -> None:
        await self._call("POST", f"/threads/{thread_id}/resume")

    # --- approvals: approve, edit, reject. Needs `approve`. --------------------------

    async def pending(self, thread_id: str, wait: float = 0.0) -> list[dict[str, Any]]:
        """The calls waiting for an answer: each has `tool_call_id`, `tool`, `args` and `reason`.

        An `approval_request` event arrives a moment before the run has parked
        at its gate. With `wait`, this looks again for up to that many seconds
        while the run is still on its way there.
        """
        waited = 0.0
        while True:
            view = await self.thread(thread_id)
            if view["pending"] or waited >= wait or view["status"] not in ("starting", "running", "awaiting_approval"):
                return view["pending"]
            await asyncio.sleep(0.05)
            waited += 0.05

    async def decide(self, thread_id: str, decisions: dict[str, dict[str, Any]]) -> None:
        """Answer every pending call at once: `{tool_call_id: {"decision": "approve"}}`,
        `{"decision": "edit", "args": {...}}` or `{"decision": "reject", "message": "..."}`."""
        await self._call("POST", f"/threads/{thread_id}/approve", json={"decisions": decisions})

    async def approve_all(self, thread_id: str, wait: float = 5.0) -> list[dict[str, Any]]:
        """Approve what is pending, as it stands, and return what was approved."""
        calls = [call for call in await self.pending(thread_id, wait) if call.get("kind") != "question"]
        if calls:
            await self.decide(thread_id, {call["tool_call_id"]: {"decision": "approve"} for call in calls})
        return calls

    async def reject_all(self, thread_id: str, message: str = "Rejected through the API.") -> None:
        calls = [call for call in await self.pending(thread_id) if call.get("kind") != "question"]
        await self.decide(thread_id, {c["tool_call_id"]: {"decision": "reject", "message": message} for c in calls})

    # --- time travel -----------------------------------------------------------------

    async def checkpoints(self, thread_id: str) -> list[dict[str, Any]]:
        return (await self._call("GET", f"/threads/{thread_id}/checkpoints"))["checkpoints"]

    async def rewind(self, thread_id: str, checkpoint_id: str) -> dict[str, Any]:
        return await self._call("POST", f"/threads/{thread_id}/rewind", json={"checkpoint_id": checkpoint_id})

    async def fork(self, thread_id: str, checkpoint_id: str, *, mix: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"checkpoint_id": checkpoint_id}
        if mix is not None:
            body["mix"] = mix
        return await self._call("POST", f"/threads/{thread_id}/fork", json=body)

    # --- results, artifacts, costs -----------------------------------------------------

    async def result(self, thread_id: str) -> dict[str, Any]:
        return await self._call("GET", f"/threads/{thread_id}/result")

    async def follow_up(self, thread_id: str, task: str) -> None:
        """Send a new prompt to a thread that has ended. Needs `run`.

        It runs in the same thread, with the files, conversation, tier and switches it has.
        Wait for it with `wait()`; the thread's `turn` goes up by one."""
        await self._call("POST", f"/threads/{thread_id}/follow-up", json={"task": task})

    async def files_used(self, thread_id: str) -> list[dict[str, Any]]:
        """The workspace files the run read, searched or changed: `path`, `reads`, `searches`,
        `writes` and `first_event`. Empty unless the run switched `sources` on."""
        return (await self._call("GET", f"/threads/{thread_id}/files-used"))["files"]

    async def artifacts(self, thread_id: str) -> list[dict[str, Any]]:
        """The thread's files: `kind` (artifacts, drafts or workspace), `path` and `size`."""
        return (await self._call("GET", f"/threads/{thread_id}/artifacts"))["artifacts"]

    async def download(self, thread_id: str, kind: str, path: str, to: Path | str | None = None) -> bytes:
        """One file's bytes. With `to`, they are also written there."""
        response = await self._http.get(f"/threads/{thread_id}/artifacts/{kind}/{path}")
        if response.status_code >= 400:
            raise ApiError(response.status_code, _detail(response))
        if to is not None:
            Path(to).write_bytes(response.content)
        return response.content

    async def cost(self, thread_id: str) -> dict[str, Any]:
        """What the run cost: `total`, and the breakdown by role, model and node."""
        return await self._call("GET", f"/threads/{thread_id}/costs")

    async def costs(self) -> dict[str, Any]:
        """This user's totals: today, this week, all time, and per thread."""
        return await self._call("GET", "/costs")

    # --- models. Reading needs `read`; changing and qualifying need `admin`. -----------

    async def models(self) -> dict[str, Any]:
        return await self._call("GET", "/models")

    async def set_role_model(self, mix: str, role: str, model: str | None) -> dict[str, Any]:
        """Put a model from the models list in a role of a mix. None: chosen from the qualification results."""
        return await self._call("PUT", f"/models/mixes/{mix}/roles/{role}", json={"model": model})

    async def tighten_guards(self, **guards: Any) -> dict[str, Any]:
        """Make a guard stricter: local_only=True, a lower max_cost_usd, a stricter safety tier.
        A guard cannot be loosened through the API; the server answers 403 with the guard's name."""
        return await self._call("POST", "/models/guards", json=guards)

    async def qualify(self, model: str) -> dict[str, Any]:
        """Start qualifying a model of the models list. Progress is in `qualifications()`."""
        return await self._call("POST", f"/models/endpoints/{model}/qualify")

    async def qualifications(self) -> dict[str, Any]:
        return await self._call("GET", "/qualifications")


def _detail(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {"error": response.text[:500]}
    return body if isinstance(body, dict) else {"error": str(body)[:500]}
