"""Normalize arbitrary SDK payloads and redact common credentials before persistence."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import Any

from pydantic import BaseModel

_MASK = "[REDACTED]"
_TOKEN_METRICS = {
    "total_tokens",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "reasoning_tokens",
    "max_tokens",
    "input_tokens_details",
    "output_tokens_details",
}
_KEY_STEM = (
    r"(?:api[_-]?keys?|tokens?|secrets?|passwords?|passwd|authorization|cookies?"
    r"|private[_-]?keys?|access[_-]?keys?(?:[_-]?id)?|credentials?)"
)
_KEY = re.compile(rf"{_KEY_STEM}(?:$|[_-])", re.I)
_SECRET = re.compile(
    r"\b(?:sk-[\w-]+|gh[pousr]_[\w-]+|github_pat_[\w-]+|(?:AKIA|ASIA)[A-Z0-9]{16}"
    r"|(?:Bearer|Basic)\s+[^\s,;\"']+|eyJ[\w-]+\.[\w-]+\.[\w-]+)"
    r"""|(?<=://)[^\s/?#"'<>]+(?=@)"""
    r"|-----BEGIN ((?:[A-Z0-9]+ ){0,4}PRIVATE KEY)-----(?:(?!-----BEGIN )[\s\S])*?-----END \1-----",
    re.I,
)
_ASSIGNMENT = re.compile(r"""(?<![\w-])(?:(?P<key>[\w-]+)["']?\s*[:=]\s*|--(?P<flag>[\w-]+)\s+)""")
_ASSIGNMENT_VALUE = re.compile(r"""\[REDACTED\]|"(?:[^"\\]|\\.)*"|'[^']*'|[^\s,;&}\]]+""", re.I)


def _sensitive_key(key: str) -> bool:
    normalized = key.lstrip("-").lower().replace("-", "_")
    return normalized not in _TOKEN_METRICS and bool(_KEY.search(key))


def _mask_assignments(text: str) -> str:
    parts: list[str] = []
    start = 0
    # A non-sensitive prefix such as "https:" may itself precede a sensitive assignment.
    for match in _ASSIGNMENT.finditer(text):
        if match.start() < start or not _sensitive_key(match["key"] or match["flag"]):
            continue
        value = _ASSIGNMENT_VALUE.match(text, match.end())
        if value:
            parts.extend((text[start : match.end()], _MASK))
            start = value.end()
    parts.append(text[start:])
    return "".join(parts)


def _text(value: str) -> str:
    # SDK tool arguments and results may themselves be encoded JSON.
    if value.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            pass
        else:
            clean = redact(parsed)
            if clean != parsed:
                return json.dumps(clean, ensure_ascii=False)
            return value
    return _mask_assignments(_SECRET.sub(_MASK, value))


def redact(value: Any) -> Any:
    """Return a sanitized copy of a JSON value, including command-line argument lists."""
    if isinstance(value, str):
        return _text(value)
    if isinstance(value, dict):
        return {
            _text(key): _MASK if _sensitive_key(key) else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        result = []
        mask_next = False
        for item in value:
            result.append(_MASK if mask_next else redact(item))
            mask_next = isinstance(item, str) and item.startswith("--") and _sensitive_key(item[2:])
        return result
    return value


def redact_record(data: dict[str, Any]) -> dict[str, Any]:
    """Keep the validated storage identifier stable for lookups and replay."""
    return {**redact(data), "run_id": data["run_id"]}


def json_safe(value: Any, ancestors: frozenset[int] = frozenset()) -> Any:
    """Produce a detached JSON snapshot, bounding cycles and handling custom tool outputs."""
    if id(value) in ancestors or len(ancestors) > 48:
        return "[depth limit]"
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    ancestors = ancestors | {id(value)}
    try:
        if isinstance(value, BaseModel):
            value = value.model_dump(mode="python")
        elif is_dataclass(value) and not isinstance(value, type):
            value = {f.name: getattr(value, f.name) for f in fields(value)}
        if isinstance(value, Mapping):
            return {str(k): json_safe(v, ancestors) for k, v in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [json_safe(v, ancestors) for v in value]
        return str(value)
    except Exception:
        return f"<{type(value).__name__}>"
