"""Bounded, auditable DeepSeek transport for the v4 selector follow-up."""

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from threading import Lock, local
from typing import Callable
from urllib import error, request

from scripts import probe_deepseek_selector as probe

ENDPOINT = probe.ENDPOINT
MODEL = probe.MODEL
EXPECTED_RELEASE = probe.EXPECTED_RELEASE
# The documented slashless URL redirects to this canonical first-party URL.
PRICING_URL = "https://api-docs.deepseek.com/quick_start/pricing/"

_ATTEMPTS = 3
_TIMEOUT = 20
_MAX_REPLY_BYTES = 1024 * 1024
_MAX_CONTENT_CHARS = 8192
_AUTH_STATUSES = {401, 402, 403}
_USAGE_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
)
_FINISH_REASONS = (
    "stop", "length", "content_filter", "tool_calls", "function_call",
    "insufficient_system_resource",
)


class CollectionPause(RuntimeError):
    """Collection-wide failure: do not replace the current seed."""


@dataclass(frozen=True)
class Proposal:
    candidate: dict | None
    parsed: dict | None
    attempts: int
    model_responses: int


def build_payload(task: str, parent: dict) -> dict:
    """Build the frozen request using the probe's task-specific prompt files."""
    prefix, _ = probe.TASKS[task]
    parent_json = json.dumps(parent, separators=(",", ":"), sort_keys=True)
    if not probe.schema_valid(task, parent_json):
        raise ValueError("Invalid parent genotype")
    system = (probe.PROMPTS / f"{prefix}_llm_emitter_system.txt").read_bytes()
    user = (probe.PROMPTS / f"{prefix}_llm_emitter_user.txt").read_bytes()
    return {
        "model": MODEL,
        "thinking": {"type": "disabled"},
        "temperature": 0.2,
        "max_tokens": 350,
        "stream": False,
        "messages": [
            {"role": "system", "content": system.decode("utf-8")},
            {
                "role": "user",
                "content": user.decode("utf-8").format(parent_json=parent_json),
            },
        ],
    }


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _reject_constant(_value):
    raise ValueError("Non-JSON constant")


def _inspect_candidate(task, content):
    """Keep only the bounded genotype field, even when other fields invalidate it."""
    if not isinstance(content, str) or not content:
        return "missing_content", None
    if len(content) > _MAX_CONTENT_CHARS:
        return "content_too_large", None
    try:
        obj = probe._object(json.loads(
            content,
            object_pairs_hook=probe._unique_object,
            parse_constant=_reject_constant,
        ))
    except (ValueError, RecursionError):
        return "invalid_json", None
    if task == "nas":
        field = "ops"
        values = obj.get(field)
        safe = (isinstance(values, list) and len(values) <= 12
                and all(op in probe.NAS_OPS for op in values))
    else:
        field = "rows"
        values = obj.get(field)
        safe = (isinstance(values, list) and len(values) <= 28
                and all(isinstance(row, str) and len(row) <= 28
                        and set(row) <= {"0", "1"} for row in values))
    parsed = {field: values} if safe else None
    if parsed is not None and probe.schema_valid(task, content):
        return "valid", parsed
    return "invalid_genotype", parsed


def _safe_identifier(value, pattern, key):
    if isinstance(value, str) and re.fullmatch(pattern, value) and key not in value:
        return value
    return None


class DeepSeekClient:
    """Share one client across workers so backend changes latch a global pause."""

    def __init__(self, key: str | None = None):
        self._key = (os.environ.get("DEEPSEEK_API_KEY", "") if key is None else key).strip()
        self._lock = Lock()
        self._workers = local()
        self._fingerprint = None
        self._pause_reason = None

    def _opener(self):
        if not hasattr(self._workers, "opener"):
            self._workers.opener = request.build_opener(probe._NoRedirect())
        return self._workers.opener

    def _observe_backend(
        self, model, fingerprint, fingerprint_supplied, reasoning, status, completion,
    ):
        """Check/update lifecycle state atomically without serializing network calls."""
        with self._lock:
            local_reason = None
            fingerprint_check = "missing"
            if status in _AUTH_STATUSES:
                local_reason = f"DeepSeek HTTP {status}; collection paused."
            elif reasoning:
                local_reason = "DeepSeek response contradicts non-thinking mode."
            elif model == "unexpected" or (completion and model == "missing"):
                local_reason = "DeepSeek serving release is conflicting or missing."

            if fingerprint_supplied and fingerprint is None:
                fingerprint_check = "unusable"
                if local_reason is None:
                    local_reason = "DeepSeek backend fingerprint is unverifiable."
            elif fingerprint is not None:
                if self._fingerprint is not None and fingerprint != self._fingerprint:
                    fingerprint_check = "changed"
                    if local_reason is None:
                        local_reason = "DeepSeek backend fingerprint changed."
                elif self._fingerprint is None:
                    fingerprint_check = "first_observed"
                    if local_reason is None and self._pause_reason is None:
                        self._fingerprint = fingerprint
                else:
                    fingerprint_check = "unchanged"
            if self._pause_reason is None:
                self._pause_reason = local_reason
            return self._pause_reason, fingerprint_check

    def propose(self, task: str, parent: dict, log: Callable[[dict], None]) -> Proposal:
        """Make at most three HTTP attempts; distinguish no model from invalid output."""
        if not self._key or any(not 33 <= ord(char) <= 126 for char in self._key):
            raise CollectionPause("A usable DEEPSEEK_API_KEY is required.")
        payload = json.dumps(build_payload(task, parent)).encode("utf-8")
        http_request = request.Request(
            ENDPOINT,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._key}",
            },
        )
        responses = 0
        last_parsed = None
        for attempt in range(1, _ATTEMPTS + 1):
            with self._lock:
                if self._pause_reason is not None:
                    raise CollectionPause(self._pause_reason)
            started_at = _utc_now()
            started = time.monotonic()
            http_status = None
            exception_class = None
            schema_status = "no_model_response"
            body = {}
            try:
                with self._opener().open(http_request, timeout=_TIMEOUT) as reply:
                    http_status = reply.getcode()
                    if http_status is not None and 200 <= http_status < 300:
                        raw = reply.read(_MAX_REPLY_BYTES + 1)
                        if len(raw) > _MAX_REPLY_BYTES:
                            raise ValueError("Oversized response envelope")
                        body = probe._object(json.loads(
                            raw, object_pairs_hook=probe._unique_object,
                            parse_constant=_reject_constant,
                        ))
            except error.HTTPError as exc:
                http_status = exc.code
                exception_class = type(exc).__name__
                exc.close()
            except (OSError, HTTPException, ValueError, RecursionError) as exc:
                exception_class = type(exc).__name__

            # HTTP error envelopes and payloads without a choice/refusal do not count.
            if "error" in body:
                body = {}
            choices = body.get("choices")
            choices = [choice for choice in choices if isinstance(choice, dict)] if isinstance(
                choices, list
            ) else []
            choice = choices[0] if choices else {}
            messages = [probe._object(entry.get("message")) for entry in choices]
            message = messages[0] if messages else {}
            refusal = bool(message.get("refusal") or choice.get("refusal") or body.get("refusal"))
            completion = bool(choices) or refusal
            raw_finish = choice.get("finish_reason")
            finish = raw_finish if raw_finish in _FINISH_REASONS else None

            usage = probe._object(body.get("usage"))
            details = probe._object(usage.get("completion_tokens_details"))
            reasoning_content = any(message.get("reasoning_content") for message in messages)
            tokens = {
                **{name: probe._token_count(usage, name) for name in _USAGE_FIELDS},
                "reasoning_tokens": probe._token_count(details, "reasoning_tokens"),
            }
            raw_reasoning_tokens = details.get("reasoning_tokens")
            has_reasoning_tokens = (
                type(raw_reasoning_tokens) in (int, float) and raw_reasoning_tokens > 0
            )
            raw_model = body.get("model")
            model_id = _safe_identifier(
                raw_model, r"(?i:deepseek)[A-Za-z0-9._:-]{1,120}", self._key,
            )
            model_check = {
                MODEL: "alias_only", EXPECTED_RELEASE: "expected_release",
            }.get(model_id.casefold() if model_id else None,
                  "missing" if raw_model is None or raw_model == "" else "unexpected")
            raw_fingerprint = body.get("system_fingerprint")
            fingerprint = _safe_identifier(
                raw_fingerprint, r"[A-Za-z0-9._:-]{1,128}", self._key,
            )

            parsed = None
            if completion:
                responses += 1
                if refusal:
                    schema_status = "refusal"
                else:
                    schema_status, parsed = _inspect_candidate(task, message.get("content"))
                    if finish != "stop":
                        schema_status = "non_stop_finish"
                if parsed is not None:
                    last_parsed = parsed
            pause_reason, fingerprint_check = self._observe_backend(
                model_check, fingerprint, raw_fingerprint not in (None, ""),
                reasoning_content or has_reasoning_tokens, http_status, completion,
            )
            log({
                "task": task,
                "attempt": attempt,
                "started_at_utc": started_at.isoformat(),
                "ended_at_utc": _utc_now().isoformat(),
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "http_status": http_status,
                "exception_class": exception_class,
                "model_response": completion,
                "finish_reason": finish,
                "schema_status": schema_status,
                "schema_valid": schema_status == "valid",
                "model": model_id,
                "model_check": model_check,
                "system_fingerprint": fingerprint,
                "fingerprint_check": fingerprint_check,
                "reasoning_content_present": reasoning_content,
                "usage_available": isinstance(body.get("usage"), dict),
                "reasoning_details_available": isinstance(usage.get("completion_tokens_details"), dict),
                "token_availability": {name: value is not None for name, value in tokens.items()},
                "pause_reason": pause_reason,
                **tokens,
            })
            with self._lock:
                if self._pause_reason is not None:
                    raise CollectionPause(self._pause_reason)
            if schema_status == "valid":
                assert parsed is not None
                candidate = {key: value.copy() for key, value in parsed.items()}
                return Proposal(candidate, parsed, attempt, responses)
        return Proposal(None, last_parsed, _ATTEMPTS, responses)


class _PricingTables(HTMLParser):
    """Extract rows and column spans, ignoring footnote superscripts."""

    def __init__(self):
        super().__init__()
        self.tables = []
        self._table = None
        self._row = None
        self._cell = None
        self._span = None
        self._sup = 0

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            if self._table is not None:
                raise ValueError("Unexpected nested pricing table")
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
            attributes = dict(attrs)
            self._span = (
                int(attributes.get("colspan", "1")),
                int(attributes.get("rowspan", "1")),
            )
            if not all(1 <= span <= 64 for span in self._span):
                raise ValueError("Invalid pricing table span")
        elif tag == "sup" and self._cell is not None:
            self._sup += 1

    def handle_endtag(self, tag):
        if tag == "sup" and self._sup:
            self._sup -= 1
        elif tag in ("td", "th") and self._cell is not None:
            self._row.append((" ".join("".join(self._cell).split()), *self._span))
            self._cell = None
            self._sup = 0
        elif tag == "tr" and self._row is not None:
            self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None

    def handle_data(self, data):
        if self._cell is not None and not self._sup:
            self._cell.append(data)


def _column_layout(table):
    """Track physical columns even when cells span multiple columns or rows."""
    occupied_until = {}
    for row_index, row in enumerate(table):
        layout = []
        start = 0
        for text, colspan, rowspan in row:
            while occupied_until.get(start, 0) > row_index:
                start += 1
            stop = start + colspan
            for column in range(start, stop):
                if occupied_until.get(column, 0) > row_index:
                    raise ValueError("Overlapping pricing table cells")
                occupied_until[column] = row_index + rowspan
            layout.append((text, start, stop))
            start = stop
        if layout:
            yield layout


def _documented_release(raw: bytes) -> str:
    parser = _PricingTables()
    parser.feed(raw.decode("utf-8"))
    parser.close()
    releases = []
    for table in parser.tables:
        rows = list(_column_layout(table))
        models = [row for row in rows if row[0][0].casefold() == "model"]
        aliases = [(row, cell) for row in models for cell in row[1:] if cell[0].casefold() == MODEL]
        if not aliases:
            continue
        versions = [row for row in rows if row[0][0].casefold() == "model version"]
        if len(aliases) != 1 or len(models) != 1 or len(versions) != 1:
            raise ValueError("Ambiguous pricing table")
        model_row, alias = aliases[0]
        version_row = versions[0]
        if (model_row[0][1:] != version_row[0][1:] or model_row[-1][2] != version_row[-1][2]):
            raise ValueError("Unverifiable pricing table alignment")
        counterparts = [cell[0] for cell in version_row[1:] if cell[1:] == alias[1:]]
        if len(counterparts) != 1:
            raise ValueError("Unverifiable pricing table model column")
        releases.extend(counterparts)
    if len(releases) != 1:
        raise ValueError("Unverifiable pricing table model/release association")
    return releases[0]


def fetch_mapping(output: Path) -> dict:
    """Archive the first-party pricing HTML and verify the release in its model column.

    `output` is a directory. Even an unexpected or unparseable mapping is archived
    before the collection pause so the discrepancy can be investigated.
    """
    try:
        opener = request.build_opener(probe._NoRedirect())
        req = request.Request(PRICING_URL, headers={"Accept": "text/html"})
        with opener.open(req, timeout=_TIMEOUT) as reply:
            if reply.getcode() != 200:
                raise ValueError("Unsuccessful pricing request")
            raw = reply.read()
    except error.HTTPError as exc:
        exc.close()
        raise CollectionPause(f"DeepSeek pricing request failed (HTTP {exc.code}).") from None
    except (OSError, HTTPException, ValueError) as exc:
        raise CollectionPause(
            f"DeepSeek pricing request failed ({type(exc).__name__})."
        ) from None

    fetched_at = _utc_now()
    output.mkdir(parents=True, exist_ok=True)
    stem = f"deepseek-pricing-{fetched_at.strftime('%Y%m%dT%H%M%S.%fZ')}"
    html_file = output / f"{stem}.html"
    with html_file.open("xb") as file:
        file.write(raw)
    try:
        release = _safe_identifier(
            _documented_release(raw), r"(?i:deepseek)[A-Za-z0-9._:-]{1,120}", "\0",
        )
    except (ValueError, TypeError):
        release = None
    verified = release is not None and release.casefold() == EXPECTED_RELEASE
    mapping = {
        "url": PRICING_URL,
        "fetched_at_utc": fetched_at.isoformat(),
        "html_file": html_file.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "alias": MODEL,
        "release": release,
        "verified": verified,
    }
    with (output / f"{stem}.json").open("x", encoding="utf-8") as file:
        json.dump(mapping, file, indent=2, sort_keys=True)
        file.write("\n")
    if not verified:
        raise CollectionPause("Official DeepSeek model mapping changed or is unverifiable.")
    return mapping
