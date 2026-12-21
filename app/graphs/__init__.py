"""The graphs, one per mode, behind one object.

A thread's mode is fixed when it starts. Everything that takes "the graph"
(the run loop, rewind and fork, the server) is given a `Graphs`, which sends
each call to the compiled graph for that thread's mode.
"""

from __future__ import annotations

from typing import Any, AsyncIterator

MODES = ("coding", "research", "writing")


class Graphs:
    def __init__(self, runtime: Any, compiled: dict[str, Any]) -> None:
        self.runtime, self.compiled = runtime, compiled

    async def _for(self, config: dict[str, Any]) -> Any:
        thread_id = config["configurable"]["thread_id"]
        mode = self.runtime.thread_modes.get(thread_id)
        if mode is None and self.runtime.threads is not None:
            info = await self.runtime.threads.get(thread_id)
            if info is not None:
                mode = self.runtime.thread_modes[thread_id] = info.mode
        return self.compiled.get(mode or "coding", self.compiled["coding"])

    async def ainvoke(self, graph_input: Any, config: dict[str, Any], **kwargs: Any) -> Any:
        return await (await self._for(config)).ainvoke(graph_input, config, **kwargs)

    async def aget_state(self, config: dict[str, Any], **kwargs: Any) -> Any:
        return await (await self._for(config)).aget_state(config, **kwargs)

    async def aget_state_history(self, config: dict[str, Any], **kwargs: Any) -> AsyncIterator[Any]:
        async for snapshot in (await self._for(config)).aget_state_history(config, **kwargs):
            yield snapshot

    async def aupdate_state(self, config: dict[str, Any], values: Any, **kwargs: Any) -> Any:
        return await (await self._for(config)).aupdate_state(config, values, **kwargs)

    def get_graph(self, mode: str = "coding") -> Any:
        """The drawing of one mode's graph."""
        return self.compiled.get(mode, self.compiled["coding"]).get_graph()
