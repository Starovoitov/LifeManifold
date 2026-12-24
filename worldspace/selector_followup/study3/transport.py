"""HTTPS proposal adapter for the Study 3 NAS context ablation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import HTTPException
from threading import Lock, local
from typing import Any, Protocol
from urllib import error, request as http

from scripts.deepseek_selector_api import CollectionPause, Proposal
from scripts.probe_deepseek_selector import ENDPOINT, _NoRedirect

from . import request

TIMEOUT_SECONDS = 20
MAX_REPLY_BYTES = 1024 * 1024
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


class _Budget(Protocol):
    def reserve(self) -> Any: ...

    def settle(self, ticket: Any, tokens: Mapping[str, object] | None) -> dict: ...

    def snapshot(self) -> dict: ...


class _Opener(Protocol):
    def open(self, request: http.Request, *, timeout: float) -> Any: ...


def _object(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite JSON number")
    return number


def _token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _usage_scalar(value: object) -> object:
    # Preserve malformed scalars for the budget's fail-closed accounting,
    # but never forward a provider-controlled object/array as a token count.
    return value if value is None or type(value) in (str, int, float, bool) else False


def _valid_fingerprint(value: object, key: str) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", value) is not None
        and (not key or key not in value)
    )


@dataclass(frozen=True)
class _Response:
    status: int | None
    body: dict
    schema_status: str = "no_model_response"
    exception_class: str | None = None
    uncertain: bool = False


def _exchange(opener: _Opener, outbound: http.Request) -> _Response:
    """Read only successful replies, with a byte limit and socket timeout."""
    status = None
    try:
        with opener.open(outbound, timeout=TIMEOUT_SECONDS) as reply:
            code = reply.getcode()
            if not isinstance(code, int) or not 100 <= code <= 599:
                return _Response(None, {}, uncertain=True)
            status = int(code)
            if not 200 <= status < 300:
                return _Response(status, {})
            headers = getattr(reply, "headers", None)
            length = None if headers is None else headers.get("Content-Length")
            raw = reply.read(MAX_REPLY_BYTES + 1)
            # HTTPResponse.read(size) can return a short fixed-length body
            # on EOF without raising IncompleteRead.
            if isinstance(length, str) and len(raw) <= MAX_REPLY_BYTES and (
                not re.fullmatch(r"[0-9]{1,20}", length.strip())
                or int(length) != len(raw)
            ):
                return _Response(status, {}, exception_class="IncompleteRead", uncertain=True)
    except error.HTTPError as exc:
        code = exc.code
        exc.close()
        if isinstance(code, int) and 100 <= code <= 599:
            return _Response(int(code), {}, exception_class="HTTPError")
        return _Response(None, {}, exception_class="HTTPError", uncertain=True)
    except (OSError, HTTPException, ValueError) as exc:
        # A connection or read failure cannot establish whether the provider
        # performed/billed the request. Do not retry even within this process.
        return _Response(status, {}, exception_class=type(exc).__name__, uncertain=True)

    if len(raw) > MAX_REPLY_BYTES:
        return _Response(status, {}, "envelope_too_large")
    try:
        body = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=request._unique_pairs,
            parse_constant=request._invalid_constant,
            parse_float=_finite_float,
        )
        if not isinstance(body, dict):
            raise ValueError("Expected an object envelope")
    except (ValueError, RecursionError) as exc:
        return _Response(status, {}, "invalid_envelope", type(exc).__name__)
    return _Response(status, body)


class DeepSeekClient:
    """Share one client and budget across all arms and seeds in a live run.

    ``verified_mapping_sha256`` opts in to alias responses. The caller must
    first verify first-party pricing HTML pins the requested alias to
    ``request.EXPECTED_RELEASE`` and archive those exact bytes under this
    digest. A mapping attests the documented alias, not an observed release.
    By default only the exact release identifier is accepted, ignoring ASCII
    case; arbitrary aliases, prefixes and suffixes are not accepted.

    Pause state is process-local. A separately audited continuation may
    provide its prior fingerprint as a baseline for new work. Never use a
    fresh client to retry uncertain paid work. Attempts already admitted by
    the shared guard may finish and settle.
    """

    def __init__(
        self,
        key: str | None = None,
        *,
        budget: _Budget | None = None,
        verified_mapping_sha256: str | None = None,
        opener: _Opener | None = None,
        previously_observed_fingerprint: str | None = None,
    ) -> None:
        if budget is None and opener is None:
            raise ValueError("A shared Study 3 budget is required for the default HTTPS opener")
        if verified_mapping_sha256 is not None and (
            not isinstance(verified_mapping_sha256, str)
            or not re.fullmatch(r"[a-f0-9]{64}", verified_mapping_sha256)
        ):
            raise ValueError("Expected a verified pricing snapshot SHA-256 digest")
        self._key = (os.environ.get("DEEPSEEK_API_KEY", "") if key is None else key).strip()
        if previously_observed_fingerprint is not None and not _valid_fingerprint(
            previously_observed_fingerprint, self._key,
        ):
            raise ValueError("Invalid previously observed DeepSeek backend fingerprint")
        self._budget = budget
        self._mapping_sha256 = verified_mapping_sha256
        self._injected_opener = opener
        self._workers = local()
        self._lock = Lock()
        self._fingerprint = previously_observed_fingerprint
        self._pause_reason: str | None = None
        if not self._key or any(not 33 <= ord(char) <= 126 for char in self._key):
            self._pause_reason = "A usable DEEPSEEK_API_KEY is required."

    def _opener(self) -> _Opener:
        if self._injected_opener is not None:
            return self._injected_opener
        if not hasattr(self._workers, "opener"):
            self._workers.opener = http.build_opener(http.ProxyHandler({}), _NoRedirect())
        return self._workers.opener

    def _latch(self, reason: str | None) -> None:
        if self._pause_reason is None:
            self._pause_reason = reason

    def _check_pause(self) -> None:
        if self._pause_reason is not None:
            raise CollectionPause(self._pause_reason)

    def _reserve(self) -> Any:
        self._check_pause()
        if self._budget is not None:
            try:
                return self._budget.reserve()
            except CollectionPause:
                self._latch("Study 3 budget denied another HTTP attempt.")
                self._check_pause()
        return None

    def _settle(self, ticket: Any, tokens: Mapping[str, object] | None) -> dict | None:
        if self._budget is None:
            return None
        try:
            result = self._budget.settle(ticket, tokens)
            receipt: dict[str, int | str | None] = {
                name: _token_count(result.get(name))
                for name in ("reservation_id", "reserved_picodollars", "charged_picodollars")
            }
            status = result.get("status")
            receipt["status"] = (
                status if status in ("reservation_retained", "exact", "upper_bound") else None
            )
            reason = result.get("pause_reason")
            if reason is not None:
                if reason not in ("contradictory_usage", "usage_exceeds_bounds"):
                    reason = "budget_pause"
                self._latch(f"Study 3 budget paused: {reason}.")
            receipt["pause_reason"] = reason
            return receipt
        except Exception:
            # An unsettled reservation must never lead to more sends.
            self._latch("Study 3 budget settlement failed.")
            return None

    def _observe_fingerprint(self, raw: object) -> tuple[str | None, str]:
        if raw is None:
            return None, "missing"
        if not isinstance(raw, str) or not _valid_fingerprint(raw, self._key):
            self._latch("DeepSeek backend fingerprint is malformed.")
            return None, "unusable"
        if self._fingerprint is None:
            if self._pause_reason is None:
                self._fingerprint = raw
            return raw, "first_observed"
        if raw != self._fingerprint:
            self._latch("DeepSeek backend fingerprint changed.")
            return raw, "changed"
        return raw, "unchanged"

    def propose(
        self, task_name: str, parent: dict, user_prompt: str, attempt_emit: Callable[[dict], None]
    ) -> Proposal:
        """Return the first valid result from at most three identical requests."""
        if task_name not in {"nas", "nas201"}:
            raise ValueError("Study 3 transport requires NAS")
        # The trajectory has already rendered the parent into the prompt.
        # Do not rebuild it (or vary anything else) across attempts.
        payload = request.encode_payload(user_prompt)
        digest = hashlib.sha256(payload).hexdigest()
        responses = 0
        for attempt in range(1, request.MAX_HTTP_ATTEMPTS + 1):
            outbound = http.Request(
                ENDPOINT,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "Accept-Encoding": "identity",
                    "Authorization": f"Bearer {self._key}",
                },
                method="POST",
            )
            with self._lock:
                self._check_pause()
                opener = self._opener()
                ticket = self._reserve()
            started_at = datetime.now(timezone.utc)
            started = time.monotonic()
            reply = _exchange(opener, outbound)
            ended_at = datetime.now(timezone.utc)
            elapsed_ms = round((time.monotonic() - started) * 1000)

            body = reply.body
            raw_choices = body.get("choices")
            choices = raw_choices if isinstance(raw_choices, list) else []
            choice = _object(choices[0]) if choices else {}
            message = _object(choice.get("message"))
            refusal = bool(message.get("refusal") or choice.get("refusal") or body.get("refusal"))
            completion = "error" not in body and (
                any(isinstance(item, dict) for item in choices) or refusal
            )
            responses += completion
            raw_finish = choice.get("finish_reason")
            finish = raw_finish if raw_finish in _FINISH_REASONS else None
            usage = _object(body.get("usage"))
            details = _object(usage.get("completion_tokens_details"))
            reasoning_content = any(
                _object(_object(item).get("message")).get("reasoning_content") not in (None, "")
                for item in choices
            )
            raw_tokens = {
                **{name: _usage_scalar(usage.get(name)) for name in _USAGE_FIELDS},
                "reasoning_tokens": _usage_scalar(details.get("reasoning_tokens")),
            }
            tokens = {name: _token_count(value) for name, value in raw_tokens.items()}

            raw_model = body.get("model")
            model_id = raw_model.casefold() if isinstance(raw_model, str) and raw_model.isascii() else None
            model = None
            if model_id == request.EXPECTED_RELEASE:
                model, model_check = request.EXPECTED_RELEASE, "expected_release"
            elif model_id == request.MODEL and self._mapping_sha256 is not None:
                model, model_check = request.MODEL, "verified_alias"
            else:
                model_check = "missing" if raw_model in (None, "") else "unexpected"

            candidate = invalid_digest = None
            schema_status = reply.schema_status
            if completion:
                if refusal:
                    schema_status = "refusal"
                else:
                    schema_status, candidate, invalid_digest = request.decode(message.get("content"))
                    if finish != "stop":
                        schema_status, candidate = "non_stop_finish", None

            with self._lock:
                if reply.status in _AUTH_STATUSES:
                    self._latch(f"DeepSeek HTTP {reply.status}; collection paused.")
                elif reply.uncertain:
                    self._latch("DeepSeek HTTP outcome is uncertain; do not retry.")
                elif reasoning_content or (
                    raw_tokens["reasoning_tokens"] is not None and tokens["reasoning_tokens"] != 0
                ):
                    self._latch("DeepSeek response contradicts non-thinking mode.")
                elif model_check == "unexpected" or (completion and model_check == "missing"):
                    self._latch("DeepSeek serving release is conflicting or missing.")
                fingerprint, fingerprint_check = self._observe_fingerprint(body.get("system_fingerprint"))
                receipt = self._settle(
                    ticket, raw_tokens if model is not None and "error" not in body else None
                )
                pause_reason = self._pause_reason

            try:
                attempt_emit({
                    "attempt": attempt,
                    "transport": "https",
                    "request_sha256": digest,
                    "started_at_utc": started_at.isoformat(),
                    "ended_at_utc": ended_at.isoformat(),
                    "elapsed_ms": elapsed_ms,
                    "http_status": reply.status,
                    "exception_class": reply.exception_class,
                    "uncertain": reply.uncertain,
                    "model_response": completion,
                    "finish_reason": finish,
                    "schema_status": schema_status,
                    "schema_valid": candidate is not None,
                    "invalid_ops_sha256": invalid_digest,
                    "model": model,
                    "model_check": model_check,
                    "verified_mapping_sha256": (
                        self._mapping_sha256 if model_check == "verified_alias" else None
                    ),
                    "system_fingerprint": fingerprint,
                    "fingerprint_check": fingerprint_check,
                    "reasoning_content_present": reasoning_content,
                    "usage_available": isinstance(body.get("usage"), dict),
                    "reasoning_details_available": isinstance(usage.get("completion_tokens_details"), dict),
                    "token_availability": {name: value is not None for name, value in tokens.items()},
                    "budget": receipt,
                    "pause_reason": pause_reason,
                    **tokens,
                })
            except BaseException:
                with self._lock:
                    self._latch("Study 3 HTTP attempt evidence could not be written.")
                raise
            with self._lock:
                self._check_pause()
                if candidate is not None:
                    return Proposal(
                        {"ops": candidate["ops"].copy()}, candidate, attempt, responses
                    )
                if attempt == request.MAX_HTTP_ATTEMPTS:
                    return Proposal(None, None, attempt, responses)
        raise AssertionError("Study 3 requires a positive HTTP attempt limit")
