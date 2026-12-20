"""Shared test helpers. Tests are offline: models are PydanticAI FunctionModels."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

import pytest
from pydantic_ai import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.config import Endpoint, Limits, Settings
from app.main import open_runtime, run_thread

LOCAL = Endpoint(base_url="http://127.0.0.1:9/v1", model="test-model", api_key=None, context_window=100_000)


def make_settings(tmp_path: Path, endpoint: Endpoint = LOCAL, **limits: Any) -> Settings:
    return Settings(data_dir=tmp_path / "data", endpoint=endpoint, limits=Limits(**limits))


def call(tool: str, **args: Any) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool, args)])


def text(content: str) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content)])


class Script:
    """A scripted model.

    The planner (the agent with an output tool) always gets a two-step plan.
    The executor gets the scripted responses in order; an entry may be a
    function of the messages so far. `requests` records every request made.
    """

    def __init__(self, *executor: Any, repeat_last: bool = False) -> None:
        self.executor = list(executor)
        self.repeat_last = repeat_last
        self.requests: list[tuple[str, list[Any]]] = []
        self.infos: list[AgentInfo] = []
        self.model = FunctionModel(self._respond)

    def _respond(self, messages: list[Any], info: AgentInfo) -> ModelResponse:
        self.infos.append(info)
        if info.output_tools:
            self.requests.append(("planner", list(messages)))
            return call(info.output_tools[0].name, steps=["do the work", "report"])
        self.requests.append(("executor", list(messages)))
        if self.repeat_last and len(self.executor) == 1:
            entry = self.executor[0]
        else:
            entry = self.executor.pop(0)
        return entry(messages) if callable(entry) else entry

    @property
    def calls(self) -> int:
        return len(self.requests)


def approve_all(calls: list[dict[str, Any]]):
    async def _approve(pending):
        calls.extend(pending)
        return {c["tool_call_id"]: {"decision": "approve"} for c in pending}

    return _approve


class Harness:
    def __init__(self, settings: Settings, runtime, graph, lines: list[str]) -> None:
        self.settings, self.runtime, self.graph, self.lines = settings, runtime, graph, lines

    async def run(self, thread_id: str = "t1", task: str | None = "write the file", **kw: Any):
        return await run_thread(self.runtime, self.graph, thread_id, task=task, **kw)

    async def resume(self, thread_id: str = "t1", **kw: Any):
        return await run_thread(self.runtime, self.graph, thread_id, resume=True, **kw)

    async def state(self, thread_id: str = "t1"):
        return await self.graph.aget_state({"configurable": {"thread_id": thread_id}})

    async def events(self, thread_id: str = "t1"):
        return await self.runtime.bus.history(thread_id)

    def workspace(self, thread_id: str = "t1") -> Path:
        return self.runtime.paths(thread_id).workspace


@asynccontextmanager
async def harness(settings: Settings, script: Script, **runtime_kwargs: Any):
    lines: list[str] = []
    async with open_runtime(settings, model=script.model, printer=lines.append, **runtime_kwargs) as (rt, graph):
        yield Harness(settings, rt, graph, lines)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


def tool_returns(messages: list[Any], tool: str) -> list[str]:
    return [
        str(part.content)
        for message in messages
        for part in message.parts
        if part.part_kind == "tool-return" and part.tool_name == tool
    ]
