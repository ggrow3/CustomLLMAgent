"""External tools through MCP (`phase-11.md`, `core.md` C4, `architecture.md` A9).

`config/mcp.json` lists MCP servers in the usual `mcpServers` shape, with two
more keys per server:

    {
      "mcpServers": {
        "notes": {
          "command": "python", "args": ["server.py"],
          "modes": ["coding", "research"],
          "tools": {"lookup": "read", "add_note": "write"}
        }
      }
    }

- `modes`: the modes the server's tools are offered in. Without it, none.
- `tools`: each tool's classification, `read` or `write`. A tool that is not
  listed is treated as `write`.

Nothing here weakens a gate:

- A `write` tool goes through the same approval decision as `write_file`.
- Research is offered `read` tools only.
- Whatever a server returns is untrusted: it sets the thread's taint flag
  and reaches the model inside `<untrusted_source>` tags. That includes a
  server's error messages.

The servers are reached through PydanticAI's MCP client (`MCPToolset`).
"""

from __future__ import annotations

import json
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic_ai import RunContext, Tool

from app.config import ConfigError
from app.tools.files import ToolDeps, finish_output, wrap_untrusted
from app.tools.web import inert

Kind = Literal["read", "write"]
KINDS: tuple[str, ...] = ("read", "write")
# Writing is not among them: the writer's tools only read its references and drafts.
MODES: tuple[str, ...] = ("coding", "research")
_SERVER_NAME = re.compile(r"^[a-z0-9][a-z0-9_]{0,23}$")
_SERVER_FIELDS = {"command", "args", "env", "cwd", "url", "headers", "transport", "modes", "tools"}
_UNSAFE = re.compile(r"[^A-Za-z0-9_]")
MAX_NAME = 64  # what model APIs accept for a function name


@dataclass(frozen=True)
class McpTool:
    """One tool of one server, as the agents see it."""

    server: str
    name: str  # the server's own name for it
    exposed: str  # the name the model calls it by
    description: str
    schema: dict[str, Any]
    kind: Kind
    classified: bool  # False: mcp.json does not classify it, so it is held to `write`

    def row(self) -> dict[str, Any]:
        return {"server": self.server, "name": self.name, "exposed": self.exposed, "kind": self.kind,
                "classified": self.classified, "description": self.description}


@dataclass
class McpServer:
    name: str
    entry: dict[str, Any]  # what the MCP client is given: the entry without `modes` and `tools`
    modes: tuple[str, ...]
    kinds: dict[str, Kind]
    tools: list[McpTool] = field(default_factory=list)
    error: str | None = None
    toolset: Any = None

    @property
    def where(self) -> str:
        if self.entry.get("command"):
            return "command: " + " ".join([str(self.entry["command"]), *map(str, self.entry.get("args") or [])])
        return "url: " + str(self.entry.get("url"))


def exposed_name(server: str, tool: str) -> str:
    return f"mcp_{server}_{_UNSAFE.sub('_', tool)}"[:MAX_NAME]


def load_config(path: Path) -> list[McpServer]:
    """Read `config/mcp.json`. A missing file means no MCP servers."""
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ConfigError(f"{path}: not valid JSON: {exc}") from exc
    servers = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        raise ConfigError(f"{path}: needs a top-level `mcpServers` mapping (it may be empty)")
    found: list[McpServer] = []
    for name, raw in servers.items():
        if not _SERVER_NAME.match(str(name)):
            raise ConfigError(f"{path}: server name {name!r}: use lower-case letters, digits and _ (at most 24)")
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: server {name!r} must be a mapping")
        unknown = sorted(set(raw) - _SERVER_FIELDS)
        if unknown:
            raise ConfigError(f"{path}: server {name!r}: unknown field(s) {', '.join(unknown)}")
        if not raw.get("command") and not raw.get("url"):
            raise ConfigError(f"{path}: server {name!r} needs `command` or `url`")
        modes = raw.get("modes", [])
        if not isinstance(modes, list) or any(mode not in MODES for mode in modes):
            raise ConfigError(
                f"{path}: server {name!r}: `modes` is a list from {', '.join(MODES)} "
                "(MCP tools are not offered in writing mode)")
        kinds = raw.get("tools", {})
        if not isinstance(kinds, dict) or any(kind not in KINDS for kind in kinds.values()):
            raise ConfigError(
                f"{path}: server {name!r}: `tools` maps a tool name to `read` or `write` "
                "(a tool that is not listed is treated as `write`)")
        entry = {key: value for key, value in raw.items() if key not in ("modes", "tools")}
        found.append(McpServer(str(name), entry, tuple(dict.fromkeys(modes)), dict(kinds)))
    return found


def result_text(result: Any) -> str:
    """What a tool returned, as text for the model."""
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(result)


class McpHub:
    """The configured MCP servers, connected for the life of the runtime."""

    def __init__(self, servers: list[McpServer]) -> None:
        self.servers = servers
        self._stack = AsyncExitStack()
        self._by_exposed: dict[str, McpTool] = {}

    @classmethod
    def from_file(cls, path: Path) -> "McpHub":
        return cls(load_config(path))

    async def __aenter__(self) -> "McpHub":
        from pydantic_ai.mcp import MCPToolset

        for server in self.servers:
            if not server.modes:
                continue  # enabled for no mode: it is not started
            try:
                # A server's errors come back as they are, so they can be
                # handed to the model as untrusted text like any other result.
                toolset = MCPToolset({"mcpServers": {server.name: server.entry}}, id=f"mcp-{server.name}",
                                     tool_error_behavior="error")
                await self._stack.enter_async_context(toolset)
                listed = await toolset.list_tools()
            except Exception as exc:  # noqa: BLE001 - any failure to start or list is reported, not raised
                server.error = f"{type(exc).__name__}: {exc}".strip().splitlines()[0][:300]
                continue
            server.toolset = toolset
            for tool in listed:
                kind = server.kinds.get(tool.name)
                made = McpTool(
                    server=server.name, name=tool.name, exposed=exposed_name(server.name, tool.name),
                    description=(tool.description or "").strip(), schema=dict(tool.input_schema or {}),
                    kind=kind or "write", classified=kind is not None)
                if made.exposed in self._by_exposed:
                    server.error = f"two tools of {server.name!r} share the name {made.exposed!r}"
                    continue
                server.tools.append(made)
                self._by_exposed[made.exposed] = made
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._stack.aclose()

    # --- what a mode is offered ------------------------------------------------

    def for_mode(self, mode: str) -> list[McpTool]:
        """The tools a mode's agents hold. Research never holds a `write` tool (C4)."""
        tools = [tool for server in self.servers if mode in server.modes for tool in server.tools]
        if mode == "research":
            tools = [tool for tool in tools if tool.kind == "read"]
        return tools

    def kind_of(self, exposed: str) -> Kind | None:
        tool = self._by_exposed.get(exposed)
        return tool.kind if tool is not None else None

    def find(self, exposed: str) -> McpTool | None:
        return self._by_exposed.get(exposed)

    def failing(self, mode: str) -> list[McpServer]:
        """Servers enabled for the mode that could not be started."""
        return [server for server in self.servers if mode in server.modes and server.error]

    def require(self, mode: str) -> None:
        """A run does not start in a mode whose MCP server is failing."""
        for server in self.failing(mode):
            raise ConfigError(
                f"MCP server {server.name!r} is enabled for {mode} in mcp.json but could not be started "
                f"({server.error}). Fix it, or take {mode} out of its `modes`.")

    def catalog(self) -> list[dict[str, Any]]:
        """Every server and tool with its classification, for the UI."""
        rows = []
        for server in self.servers:
            offered = {tool.name for tool in server.tools}
            rows.append({
                "name": server.name, "modes": list(server.modes), "where": server.where,
                "status": "off" if not server.modes else "failed" if server.error else "connected",
                "error": server.error,
                "tools": [tool.row() | {"research": tool.kind == "read" and "research" in server.modes}
                          for tool in server.tools],
                # Classified in mcp.json, but the server offers no such tool.
                "unknown_tools": sorted(set(server.kinds) - offered) if server.toolset is not None else [],
            })
        return rows

    # --- calling ---------------------------------------------------------------

    async def call(self, tool: McpTool, args: dict[str, Any]) -> tuple[str, bool]:
        """Call the tool. Returns (text, failed). A server's error is its result, not ours."""
        server = next(s for s in self.servers if s.name == tool.server)
        try:
            return result_text(await server.toolset.direct_call_tool(tool.name, args)), False
        except Exception as exc:  # noqa: BLE001 - the server's words, handed on as untrusted text
            return f"the MCP tool failed: {type(exc).__name__}: {exc}", True

    def shown(self, tool: McpTool, text: str) -> str:
        """A result as it is placed in a prompt: untrusted, and unable to close its own tags."""
        return wrap_untrusted(inert(text), f"mcp: {tool.server}/{inert(tool.name)}")

    # --- as agent tools ----------------------------------------------------------

    def _tool(self, tool: McpTool, function: Any, gated: bool) -> Tool[Any]:
        described = tool.description or f"The {tool.name} tool of the MCP server {tool.server}."
        made: Tool[Any] = Tool.from_schema(
            function, name=tool.exposed, description=f"[MCP server {tool.server}] {described}",
            json_schema=tool.schema or {"type": "object", "properties": {}}, takes_ctx=True)
        # A `write` tool is returned as a pending call, and runs only after the
        # approval decision, exactly as write_file does.
        made.requires_approval = gated
        return made

    def coding_tools(self) -> list[Tool[ToolDeps]]:
        """The Coding executor's MCP tools."""
        def build(tool: McpTool) -> Tool[ToolDeps]:
            async def run(ctx: RunContext[ToolDeps], **args: Any) -> str:
                deps = ctx.deps
                await deps.emit("tool_call", {"tool": tool.exposed, "args": args, "mcp": tool.row()})
                text, failed = await self.call(tool, args)
                await deps.mark_untrusted("mcp", tool.server)
                return await finish_output(deps, tool.exposed, self.shown(tool, text),
                                           extra={"mcp": tool.row(), "failed": failed, "untrusted": True})

            return self._tool(tool, run, gated=tool.kind == "write")

        return [build(tool) for tool in self.for_mode("coding")]

    def research_tools(self) -> list[Tool[Any]]:
        """A research branch's MCP tools: `read` ones only, and none of them is gated."""
        def build(tool: McpTool) -> Tool[Any]:
            async def run(ctx: RunContext[Any], **args: Any) -> str:
                deps = ctx.deps
                use = await deps.called(tool.exposed, args)
                text, _ = await self.call(tool, args)
                await deps.mark_untrusted(tool.server, kind="mcp")
                return await deps.returned(tool.exposed, use, self.shown(tool, text),
                                           summary=f"{len(text)} characters from MCP server {tool.server}")

            return self._tool(tool, run, gated=False)

        tools = self.for_mode("research")
        assert all(tool.kind == "read" for tool in tools)
        return [build(tool) for tool in tools]
