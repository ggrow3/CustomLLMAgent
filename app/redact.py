"""Removing secrets from anything that is stored or shown (`architecture.md` A4).

Call payloads, error messages and event data pass through `scrub` before they
are written. It removes the configured API keys by value, and anything that
looks like an authorization header or a bearer token, whatever its value.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

REMOVED = "[removed]"

# `Authorization: Bearer abc`, `"authorization": "abc"`, `x-api-key=abc`, ...
_HEADER = re.compile(
    r"""(?ix)
    (["']?(?:proxy-)?(?:authorization|x-api-key|api-key|api_key)["']?\s*[:=]\s*)   # the name
    (?:"[^"]*"|'[^']*'|(?:bearer|basic)\s+[^\s,;"'}\]]+|[^\s,;"'}\]]+)             # its value
    """
)
_BEARER = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}")


def scrub_text(text: str, secrets: Iterable[str | None] = ()) -> str:
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, REMOVED)
            # The same value as it appears inside a JSON string.
            escaped = json.dumps(secret)[1:-1]
            if escaped != secret:
                text = text.replace(escaped, REMOVED)
    text = _HEADER.sub(lambda m: m.group(1) + REMOVED, text)
    return _BEARER.sub(lambda m: m.group(1) + " " + REMOVED, text)


def scrub(value: Any, secrets: Iterable[str | None] = ()) -> Any:
    """A copy of a JSON-like value with secrets removed from every string and key."""
    secrets = [s for s in secrets if s]
    if isinstance(value, str):
        return scrub_text(value, secrets)
    if isinstance(value, dict):
        clean: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if re.fullmatch(r"(?i)(proxy-)?authorization|x-api-key|api[-_]key", name):
                clean[name] = REMOVED
            else:
                clean[scrub_text(name, secrets)] = scrub(item, secrets)
        return clean
    if isinstance(value, (list, tuple)):
        return [scrub(item, secrets) for item in value]
    return value
