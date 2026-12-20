"""The settings page's test button: one completion and one tool-call probe."""

from __future__ import annotations

from typing import Any

from pydantic_ai import Agent
from pydantic_ai.models import Model


async def probe_endpoint(model: Model) -> dict[str, Any]:
    result: dict[str, Any] = {}
    settings = {"max_tokens": 64}

    try:
        reply = await Agent(model).run("Reply with the single word: ok", model_settings=settings)
        result["completion"] = {"ok": True, "detail": f"replied: {str(reply.output).strip()[:80]}"}
    except Exception as exc:  # noqa: BLE001 - the exact failure is the point
        result["completion"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}

    called: list[str] = []

    def probe(value: str) -> str:
        """Record that the tool was called.

        Args:
            value: Any short text.
        """
        called.append(value)
        return "received"

    try:
        await Agent(model, tools=[probe]).run(
            "Call the probe tool once with the value ok.", model_settings=settings
        )
        if called:
            result["tool_call"] = {"ok": True, "detail": "the model called the tool"}
        else:
            result["tool_call"] = {"ok": False, "detail": "the model answered without calling the tool"}
    except Exception as exc:  # noqa: BLE001
        result["tool_call"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    return result
