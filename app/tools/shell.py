"""The shell tool. It always runs in the sandbox container (A7)."""

from __future__ import annotations

from pydantic_ai import RunContext, Tool

from app.tools.files import ToolDeps, finish_output, wrap_untrusted


async def run_shell(ctx: RunContext[ToolDeps], command: str, network: bool = False) -> str:
    """Run a bash command in the sandbox container, in the workspace directory.

    The container has no network and only the workspace is writable. Set
    `network` to true for a command that must download something (for
    example installing a dependency into the workspace).

    Args:
        command: The bash command line.
        network: Whether the command needs network access.
    """
    deps = ctx.deps
    await deps.emit("tool_call", {"tool": "run_shell", "args": {"command": command, "network": network}})
    assert deps.sandbox is not None, "no sandbox configured"
    on_output = None
    if deps.emit_live is not None:
        await deps.emit_live("shell_start", {"tool": "run_shell", "command": command, "network": network})

        async def on_output(text: str) -> None:
            await deps.emit_live("shell_output", {"text": text})

    result = await deps.sandbox.run(command, deps.workspace, network=network, on_output=on_output)
    deps.changed = True
    output = f"exit code: {result.exit_code}\n{result.output}"
    if network:
        # What a command with network access prints is untrusted (C4).
        await deps.mark_untrusted("shell_network", command)
        output = wrap_untrusted(output, "network-enabled command")
    return await finish_output(deps, "run_shell", output, extra={"exit_code": result.exit_code, "network": network})


def shell_tools() -> list[Tool[ToolDeps]]:
    return [Tool(run_shell, requires_approval=True)]
