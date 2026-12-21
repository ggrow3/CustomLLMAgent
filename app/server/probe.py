"""The settings page's test button: a completion, a tool-call probe and a chat-template check."""

from __future__ import annotations

import re
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.direct import model_request
from pydantic_ai.messages import ModelRequest, SystemPromptPart, UserPromptPart
from pydantic_ai.models import Model

CODE_WORD = "KIWI-7"
# Control tokens of common chat templates. One of these in a reply means the
# server is formatting the conversation with a template the model was not
# trained on.
TEMPLATE_TOKENS = (
    "<|im_start|>", "<|im_end|>", "[INST]", "[/INST]", "<<SYS>>", "<|eot_id|>", "<|start_header_id|>",
    "<|end_header_id|>", "<|user|>", "<|assistant|>", "<|system|>", "<|endoftext|>", "<start_of_turn>",
    "<end_of_turn>", "<|end|>", "### Instruction", "### Response", "</s>",
)
_SPEAKER = re.compile(r"(?im)^\s*(?:user|human|assistant|system)\s*:")
TEMPLATE_MAX_CHARS = 200


def read_template_reply(text: str) -> dict[str, Any]:
    """Judge the reply to the template check. A wrong chat template is a common
    cause of odd refusals on local models (`models-and-content.md` M6)."""
    problems = []
    if CODE_WORD.lower() not in text.lower():
        problems.append("the reply does not give the code word from the system message, "
                        "so the system message may not be reaching the model")
    leaked = [token for token in TEMPLATE_TOKENS if token in text]
    if leaked:
        problems.append("the reply contains template control tokens (" + ", ".join(leaked) + ")")
    if _SPEAKER.search(text):
        problems.append("the reply goes on as another speaker, so turns are not being separated")
    if len(text) > TEMPLATE_MAX_CHARS:
        problems.append(f"the reply runs on for {len(text)} characters, so the end-of-turn token "
                        "may not be recognised")
    if problems:
        return {"ok": False, "detail": "; ".join(problems)}
    return {"ok": True, "detail": "the system message was followed, the reply stopped, no template tokens leaked"}


async def check_template(model: Model, usage: list[tuple[int, int]] | None = None) -> dict[str, Any]:
    """Ask for a code word given in the system message. `usage` collects (tokens in, tokens out)."""
    try:
        response = await model_request(
            model,
            [ModelRequest(parts=[
                SystemPromptPart(f"The code word is {CODE_WORD}."),
                UserPromptPart("What is the code word? Reply with the code word and nothing else."),
            ])],
            model_settings={"max_tokens": 96},
        )
    except Exception as exc:  # noqa: BLE001 - the exact failure is the point
        return {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    if usage is not None:
        usage.append((response.usage.input_tokens or 0, response.usage.output_tokens or 0))
    text = "".join(part.content for part in response.parts if part.part_kind == "text")
    return read_template_reply(text)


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
    result["template"] = await check_template(model)
    return result
