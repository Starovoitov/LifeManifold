"""Re-verify the separate Study 3 technical check without making requests."""

import hashlib
import re
import stat
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

from scripts.deepseek_selector_api import CollectionPause

from . import pricing, request, technical
from .analysis import ARMS
from .budget import Budget
from .collection import _json, _object

_MANIFEST = "technical_manifest.json"
_LEDGER = "technical_attempts.jsonl"
_SUMMARY = "technical_summary.json"
_PRICING = "official_pricing.html"
_VERIFIED_PRICING = "verified_pricing.json"
_FILES = {_MANIFEST, _LEDGER, _SUMMARY, _PRICING, _VERIFIED_PRICING}
_MODE = {"mode": "live_technical_check", "not_confirmatory_data": True}
_SLOTS = [(arm, n) for arm in ARMS for n in (20, 48, 119, 219)]
_TOKENS = (
    "prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens", "reasoning_tokens",
)
_TAG = {"slot", "arm", "scripted_prior_ids", "event"}
_ATTEMPT_FIELDS = _TAG | set(_TOKENS) | {
    "attempt", "transport", "request_sha256", "started_at_utc", "ended_at_utc", "elapsed_ms",
    "http_status", "exception_class", "uncertain", "model_response", "finish_reason",
    "schema_status", "schema_valid", "invalid_ops_sha256", "model", "model_check",
    "verified_mapping_sha256", "system_fingerprint", "fingerprint_check",
    "reasoning_content_present", "usage_available", "reasoning_details_available",
    "token_availability", "budget", "pause_reason",
}
_DECODED = {"valid", "missing_content", "content_too_large", "invalid_json", "invalid_genotype"}
_NO_RESPONSE = {"no_model_response", "envelope_too_large", "invalid_envelope"}
_FINISH_REASONS = (
    None, "stop", "length", "content_filter", "tool_calls", "function_call",
    "insufficient_system_resource",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Technical evidence: {message}")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _same(actual: object, expected: object) -> bool:
    # Python equality treats True, 1 and 1.0 as interchangeable; the journal does not.
    return _json(actual) == _json(expected)


def _read(directory: Path, name: str) -> bytes:
    path = directory / name
    limit = pricing.MAX_PAGE_BYTES if name == _PRICING else 1024 * 1024
    try:
        _require(stat.S_ISREG(path.lstat().st_mode), f"{name} must be a regular file")
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
    except OSError:
        raise ValueError(f"Technical evidence: cannot read {name}") from None
    _require(0 < len(data) <= limit, f"invalid size of {name}")
    return data


def _canonical(data: bytes, name: str) -> dict:
    try:
        # Re-encoding rejects duplicate keys, non-JSON constants and noncanonical bytes.
        return _object(data)
    except (ValueError, RecursionError):
        raise ValueError(f"Technical evidence: invalid canonical JSON in {name}") from None


def _timestamp(value: object) -> datetime:
    try:
        stamp = technical._utc(value)
    except ValueError:
        raise ValueError("Technical evidence: invalid UTC timestamp") from None
    _require(stamp.isoformat() == value, "invalid UTC timestamp format")
    return stamp


def _manifest(row: dict) -> str:
    source, cap = row.get("source"), row.get("cap_usd")
    _require(
        _same(row, {
            **_MODE, "source": source, "cap_usd": cap, "scheduled_slots": len(_SLOTS),
            "max_http_attempts": len(_SLOTS) * request.MAX_HTTP_ATTEMPTS,
        })
        and isinstance(source, dict)
        and source.get("expected_provider_release") == request.EXPECTED_RELEASE
        and _same(source.get("request"), request.build_payload("")),
        "manifest does not match the live technical check and frozen request",
    )
    if (
        not isinstance(cap, str) or re.fullmatch(r"[0-9]{1,9}(?:\.[0-9]{1,6})?", cap) is None
        or not cap.replace(".", "").strip("0")
    ):
        raise ValueError("Technical evidence: invalid spend cap")
    return cap


def _archived_pricing(page: bytes, receipt: dict, cap: str) -> tuple[str, datetime, Budget]:
    sha = _sha(page)
    stamp = _timestamp(receipt.get("verified_at_utc"))
    try:
        tariff = pricing.verify_pricing(page)
        budget = Budget(
            cap, tariff.hit_usd_per_million, tariff.miss_usd_per_million,
            tariff.output_usd_per_million, tariff.max_input_tokens,
        )
    except ValueError:
        raise ValueError("Technical evidence: archived pricing does not verify") from None
    _require(_same(receipt, {
        "sha256": sha, "verified_at_utc": stamp.isoformat(), "url": pricing.PRICING_URL,
        "documented_alias": request.MODEL, "documented_release": request.EXPECTED_RELEASE,
        "worst_rate_policy": "maximum published rate for each token category",
        **asdict(tariff),
    }), "pricing receipt disagrees with independently parsed archive")
    return sha, stamp, budget


@dataclass
class _Audit:
    previous_end: datetime
    pricing_sha: str
    budget: Budget
    fingerprint: str | None = None
    used_alias: bool = False
    attempts: int = 0
    attempts_with_token_counts: int = 0

    def attempt(self, row: dict, tag: dict, ordinal: int, digest: str) -> None:
        _require(
            set(row) == _ATTEMPT_FIELDS
            and _same({key: row[key] for key in tag}, tag)
            and type(row["attempt"]) is int and row["attempt"] == ordinal
            and row["request_sha256"] == digest and row["transport"] == "https"
            and row["uncertain"] is False and row["pause_reason"] is None
            and row["reasoning_content_present"] is False,
            "invalid, paused or ambiguous attempt",
        )
        start, end = _timestamp(row["started_at_utc"]), _timestamp(row["ended_at_utc"])
        elapsed = row["elapsed_ms"]
        wall_micros = (end - start) // timedelta(microseconds=1)
        _require(
            self.previous_end <= start <= end and type(elapsed) is int and elapsed >= 0
            # Wall and monotonic clocks are sampled separately and elapsed is rounded.
            and abs(wall_micros - elapsed * 1000) <= 5000,
            "attempt timing does not reconcile",
        )
        self.previous_end = end
        self._response(row)
        tokens = self._usage(row)
        self._fingerprint(row)

        # Replay every admission and settlement; never derive configured rates,
        # reservations or remaining funds from the journal's claimed amounts.
        try:
            receipt = self.budget.settle(self.budget.reserve(), tokens if row["model"] else None)
        except CollectionPause:
            raise ValueError("Technical evidence: spend cap would have denied an attempt") from None
        _require(receipt["pause_reason"] is None and _same(row["budget"], receipt),
                 "attempt settlement disagrees with archived pricing and usage")
        self.attempts += 1
        self.attempts_with_token_counts += (
            tokens["prompt_tokens"] is not None and tokens["completion_tokens"] is not None
        )

    def _response(self, row: dict) -> None:
        status, response, valid = row["http_status"], row["model_response"], row["schema_valid"]
        schema, finish, exception = row["schema_status"], row["finish_reason"], row["exception_class"]
        _require(
            type(status) is int and 100 <= status <= 599 and status not in (401, 402, 403)
            and type(response) is bool and type(valid) is bool and isinstance(schema, str)
            and finish in _FINISH_REASONS and valid is (schema == "valid"),
            "invalid HTTP or schema receipt",
        )
        if response:
            _require(200 <= status < 300 and exception is None and (
                (schema in _DECODED and finish == "stop") or schema == "refusal"
                or (schema == "non_stop_finish" and finish != "stop")
            ), "invalid completion receipt")
        elif not 200 <= status < 300:
            _require(
                schema == "no_model_response" and exception in (None, "HTTPError")
                and finish is None and row["model"] is None and row["system_fingerprint"] is None
                and row["usage_available"] is False,
                "non-success HTTP receipt contains completion metadata",
            )
        else:
            _require(schema in _NO_RESPONSE, "invalid no-response receipt")
            if schema == "no_model_response":
                _require(exception is None, "invalid no-response exception")
            else:
                _require(
                    exception in (
                        ("JSONDecodeError", "UnicodeDecodeError", "ValueError", "RecursionError")
                        if schema == "invalid_envelope" else (None,)
                    )
                    and finish is None and row["model"] is None and row["system_fingerprint"] is None
                    and row["usage_available"] is False,
                    "invalid response envelope receipt",
                )
        signature = row["invalid_ops_sha256"]
        _require(signature is None or (
            response and schema in {"invalid_genotype", "non_stop_finish"}
            and isinstance(signature, str) and re.fullmatch(r"[0-9a-f]{64}", signature) is not None
        ), "invalid rejected-candidate digest")

        model = (row["model"], row["model_check"], row["verified_mapping_sha256"])
        if model == (request.MODEL, "verified_alias", self.pricing_sha):
            self.used_alias = True
        else:
            _require(model == (request.EXPECTED_RELEASE, "expected_release", None)
                     or (not response and model == (None, "missing", None)),
                     "serving release is not verified")

    def _usage(self, row: dict) -> dict[str, int | None]:
        usage, details = row["usage_available"], row["reasoning_details_available"]
        tokens = {key: row[key] for key in _TOKENS}
        _require(
            type(usage) is bool and type(details) is bool
            and all(value is None or (type(value) is int and value >= 0) for value in tokens.values())
            and _same(row["token_availability"], {key: val is not None for key, val in tokens.items()})
            and (usage or (not details and all(val is None for val in tokens.values())))
            and (tokens["reasoning_tokens"] is None or (details and tokens["reasoning_tokens"] == 0))
            and (row["model"] is not None or all(val is None for val in tokens.values())),
            "invalid or contradictory token usage receipt",
        )
        return tokens

    def _fingerprint(self, row: dict) -> None:
        observed, check = row["system_fingerprint"], row["fingerprint_check"]
        if observed is None:
            _require(check == "missing", "invalid missing fingerprint marker")
        elif self.fingerprint is None:
            _require(
                check == "first_observed" and isinstance(observed, str)
                and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", observed) is not None,
                "invalid first fingerprint observation",
            )
            self.fingerprint = observed
        else:
            _require(observed == self.fingerprint and check == "unchanged",
                     "backend fingerprint changed or its marker did not reconcile")


def _ledger(raw: bytes, fixtures: list[technical.Fixture], audit: _Audit) -> int:
    _require(len(fixtures) == len(_SLOTS), "expected 32 fixed fixtures")
    lines = raw.splitlines(keepends=True)
    _require(
        len(_SLOTS) * 3 <= len(lines) <= len(_SLOTS) * (2 + request.MAX_HTTP_ATTEMPTS),
        "ledger has an invalid number of events",
    )
    rows = (_canonical(line, _LEDGER) for line in lines)
    usable_slots = 0
    for slot, (fixture, (arm, prior_ids)) in enumerate(zip(fixtures, _SLOTS, strict=True), 1):
        _require(_same([fixture.arm, fixture.prior_ids], [arm, prior_ids]),
                 "fixture list does not match the fixed slot order")
        digest = _sha(request.encode_payload(fixture.user_prompt))
        _require(digest == fixture.request_sha256, "fixture payload digest does not match")
        tag = {"slot": slot, "arm": list(arm), "scripted_prior_ids": prior_ids}
        _require(_same(next(rows, None), {**tag, "event": "proposal_started", "request_sha256": digest}),
                 "ledger does not start the expected slot and payload")

        for ordinal in range(1, request.MAX_HTTP_ATTEMPTS + 1):
            row = next(rows, None)
            if row is None:
                raise ValueError("Technical evidence: missing attempt row")
            audit.attempt(row, {**tag, "event": "attempt"}, ordinal, digest)
            if row["schema_valid"]:
                break
        usable = row["schema_valid"]
        _require(_same(next(rows, None), {**tag, "event": "proposal_finished", "usable": usable}),
                 "slot did not finish at its first valid result or exhaust its attempts")
        usable_slots += usable
    _require(next(rows, None) is None and usable_slots >= 31,
             "ledger has extra events or fewer than 31 usable slots")
    return usable_slots


def verify_technical(directory: Path, fixtures: list[technical.Fixture]) -> dict:
    """Return safe provenance and counts, or raise ValueError if not verified.

    Uses only the sealed technical output and the launcher's fixed fixtures.
    Historical pricing is parsed again from its archived bytes, not fetched.
    The returned hashes identify the evidence; they do not authenticate its origin.
    """
    try:
        _require(stat.S_ISDIR(directory.lstat().st_mode), "expected a real evidence directory")
        _require({path.name for path in directory.iterdir()} == _FILES,
                 "expected only the five sealed technical evidence files")
    except OSError:
        raise ValueError("Technical evidence: cannot read evidence directory") from None

    manifest = _read(directory, _MANIFEST)
    cap = _manifest(_canonical(manifest, _MANIFEST))
    verified = _read(directory, _VERIFIED_PRICING)
    sha, stamp, budget = _archived_pricing(
        _read(directory, _PRICING), _canonical(verified, _VERIFIED_PRICING), cap,
    )
    raw_ledger, raw_summary = _read(directory, _LEDGER), _read(directory, _SUMMARY)
    audit = _Audit(stamp, sha, budget)
    usable_slots = _ledger(raw_ledger, fixtures, audit)
    totals = budget.snapshot()
    counts = {
        "scheduled_slots": len(_SLOTS), "finished_slots": len(_SLOTS), "usable_slots": usable_slots,
        "attempts": audit.attempts, "attempts_with_token_counts": audit.attempts_with_token_counts,
    }
    ledger_sha = _sha(raw_ledger)
    _require(_same(_canonical(raw_summary, _SUMMARY), {
        **_MODE, **counts, "status": "passed", "ledger_sha256": ledger_sha, "budget": totals,
        "modeled_charge_picodollars": totals["charged_picodollars"],
    }), "passed summary, totals or ledger digest did not reconcile")
    return {
        **counts,
        "manifest_sha256": _sha(manifest), "ledger_sha256": ledger_sha,
        "summary_sha256": _sha(raw_summary), "pricing_sha256": sha,
        "verified_pricing_sha256": _sha(verified),
        "system_fingerprint_sha256": _sha(audit.fingerprint.encode("ascii")) if audit.fingerprint else None,
        "verified_mapping_sha256": sha if audit.used_alias else None,
    }
