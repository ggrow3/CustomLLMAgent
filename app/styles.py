"""Writing styles from `config/styles.yaml`, and the checks made in code."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import ConfigError
from app.drafts import word_count


@dataclass(frozen=True)
class Style:
    name: str
    description: str = ""
    tone: str = ""
    min_words: int | None = None
    max_words: int | None = None
    required_sections: tuple[str, ...] = ()
    rules: tuple[str, ...] = field(default_factory=tuple)

    def spec(self) -> str:
        """The style as text, for the writer and the critic."""
        lines = [f"Style: {self.name}"]
        if self.description:
            lines.append(f"Purpose: {self.description}")
        if self.tone:
            lines.append(f"Tone: {self.tone}")
        if self.min_words:
            lines.append(f"Length: at least {self.min_words} words")
        if self.max_words:
            lines.append(f"Length: at most {self.max_words} words")
        if self.required_sections:
            lines.append("Required section headings: " + ", ".join(self.required_sections))
        lines += [f"- {rule}" for rule in self.rules]
        return "\n".join(lines)


def load_styles(path: Path) -> tuple[dict[str, Style], str]:
    """Every style in the file, and the name of the default one."""
    import yaml

    if not path.is_file():
        raise ConfigError(f"the styles file {path} does not exist")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    raw = data.get("styles") if isinstance(data, dict) else None
    if not isinstance(raw, dict) or not raw:
        raise ConfigError(f"{path}: 'styles' must name at least one style")
    styles: dict[str, Style] = {}
    for name, body in raw.items():
        body = body or {}
        if not isinstance(body, dict):
            raise ConfigError(f"{path}: style {name!r} must be a mapping")
        try:
            styles[str(name)] = Style(
                name=str(name),
                description=str(body.get("description") or ""),
                tone=str(body.get("tone") or ""),
                min_words=_count(body.get("min_words")),
                max_words=_count(body.get("max_words")),
                required_sections=tuple(str(s) for s in body.get("required_sections") or ()),
                rules=tuple(str(r) for r in body.get("rules") or ()),
            )
        except ValueError as exc:
            raise ConfigError(f"{path}: style {name!r}: {exc}") from exc
    default = str(data.get("default") or next(iter(styles)))
    if default not in styles:
        raise ConfigError(f"{path}: the default style {default!r} is not defined")
    return styles, default


def _count(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"word counts are whole numbers, got {value!r}")
    return value or None


def pick_style(path: Path, name: str | None) -> Style:
    styles, default = load_styles(path)
    if name and name not in styles:
        raise ConfigError(f"--style: no style {name!r} in {path} (there: {', '.join(styles)})")
    return styles[name or default]


def check_style(style: Style, text: str) -> list[dict[str, Any]]:
    """The checks made in code: length and required headings. Each {name, ok, detail}."""
    words = word_count(text)
    checks: list[dict[str, Any]] = []
    if style.min_words:
        checks.append({"name": "min_words", "ok": words >= style.min_words,
                       "detail": f"{words} words; the style asks for at least {style.min_words}"})
    if style.max_words:
        checks.append({"name": "max_words", "ok": words <= style.max_words,
                       "detail": f"{words} words; the style allows at most {style.max_words}"})
    headings = {m.group(1).strip().lower() for m in re.finditer(r"^#{1,6}\s+(.+?)\s*#*$", text, re.M)}
    for section in style.required_sections:
        checks.append({"name": f"section:{section}", "ok": section.lower() in headings,
                       "detail": f"the heading '{section}' is " + ("there" if section.lower() in headings else "missing")})
    return checks
