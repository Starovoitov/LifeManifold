"""Offline request specification and bounded candidate decoding for Study 3."""

import hashlib
import json
from typing import Any

from . import prompt

MODEL = "deepseek-v4-pro"
EXPECTED_RELEASE = "deepseek-v4-pro-0813"
MAX_TOKENS = 350
MAX_HTTP_ATTEMPTS = 3
MAX_CONTENT_CHARS = 8192


def build_payload(user_prompt: str) -> dict[str, Any]:
    """Build the same envelope for all arms, varying only the user text."""
    return {
        "model": MODEL,
        "thinking": {"type": "disabled"},
        "temperature": 0.2,
        "max_tokens": MAX_TOKENS,
        "stream": False,
        "messages": [
            {"role": "system", "content": prompt.SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
    }


def encode_payload(user_prompt: str) -> bytes:
    return json.dumps(build_payload(user_prompt), ensure_ascii=False).encode("utf-8")


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _invalid_constant(_: str) -> None:
    raise ValueError("non-JSON constant")


def decode(content: object) -> tuple[str, dict[str, list[str]] | None, str | None]:
    """Return status, valid proposal if any, and optional invalid-list signature.

    Only an object containing exactly an ``ops`` array of strings is comparable
    as a candidate. Never return arbitrary invalid response text.
    """
    if not isinstance(content, str) or not content:
        return "missing_content", None, None
    if len(content) > MAX_CONTENT_CHARS:
        return "content_too_large", None, None
    try:
        obj = json.loads(
            content, object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant
        )
    except (ValueError, RecursionError):
        return "invalid_json", None, None
    if not isinstance(obj, dict) or set(obj) != {"ops"}:
        return "invalid_genotype", None, None
    ops = obj["ops"]
    if not isinstance(ops, list) or not all(isinstance(op, str) for op in ops):
        return "invalid_genotype", None, None
    try:
        prompt.canonical_id(tuple(ops))
    except ValueError:
        normalized = json.dumps(ops, separators=(",", ":"), ensure_ascii=True)
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return "invalid_genotype", None, digest
    return "valid", {"ops": ops}, None
