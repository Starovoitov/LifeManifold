"""Recompute live Study 3 provenance and modeled spend from sealed evidence."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import pricing, replay, request

_RATE_FIELDS = ("hit_usd_per_million", "miss_usd_per_million", "output_usd_per_million")
_TOKEN_FIELDS = (
    "prompt_tokens", "completion_tokens", "total_tokens",
    "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "reasoning_tokens",
)
_CHARGE_MODES = ("exact", "upper_bound", "reservation_retained")
_MODEL_CHECKS = ("expected_release", "verified_alias", "missing", "unexpected")
_FINGERPRINT_CHECKS = ("missing", "unusable", "first_observed", "unchanged", "changed")
_BOUND = "usage_exceeds_bounds"
_CONTRADICTION = "contradictory_usage"
_UNCERTAIN_PAUSE = "DeepSeek HTTP outcome is uncertain; do not retry."
_AUTH_STATUSES = (401, 402, 403)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise replay.AuditError(message)


def _units(value: object, places: int, field: str) -> int:
    pattern = rf"([0-9]+)(?:\.([0-9]{{1,{places}}}))?"
    match = re.fullmatch(pattern, value) if isinstance(value, str) else None
    if match is None:
        raise replay.AuditError(f"invalid live budget decimal: {field}")
    try:
        return int(match[1]) * 10**places + int((match[2] or "").ljust(places, "0"))
    except ValueError as exc:
        raise replay.AuditError(f"invalid live budget decimal: {field}") from exc


@dataclass(frozen=True)
class ReconciledPause:
    """A named cut and the archived pricing evidence for advancing past it."""

    receipt_sha256: str
    pricing_archive: Path
    pricing_sha256: str


@dataclass(frozen=True)
class _Terms:
    cap: int
    hit: int
    miss: int
    output: int
    max_input: int

    @property
    def max_input_rate(self) -> int:
        return max(self.hit, self.miss)

    @property
    def reservation(self) -> int:
        return self.max_input * self.max_input_rate + request.MAX_TOKENS * self.output


def _read_pricing(archive: Path, expected_digest: object) -> pricing.Pricing:
    try:
        _require(archive.is_file() and not archive.is_symlink(),
                 f"{archive.name}: expected a regular archived pricing file")
        with archive.open("rb") as stream:
            data = stream.read(pricing.MAX_PAGE_BYTES + 1)
    except OSError as exc:
        raise replay.AuditError(f"{archive.name}: missing or unreadable archive") from exc
    _require(hashlib.sha256(data).hexdigest() == expected_digest,
             f"{archive.name}: archived pricing SHA-256 mismatch")
    try:
        return pricing.verify_pricing(data)
    except (ValueError, RecursionError, OverflowError) as exc:
        raise replay.AuditError(f"{archive.name}: cannot verify archived release and pricing") from exc


def _rates(terms: pricing.Pricing) -> tuple[int, ...]:
    return tuple(_units(getattr(terms, field), 6, field) for field in _RATE_FIELDS)


def _read_terms(output: Path, manifest: dict) -> tuple[str, _Terms]:
    provenance = manifest.get("manifest")
    _require(isinstance(provenance, dict) and provenance.get("mode") == "live"
             and provenance.get("not_confirmatory_data") is False,
             "expected confirmatory live collection provenance")
    _require(provenance.get("expected_provider_release", request.EXPECTED_RELEASE)
             == request.EXPECTED_RELEASE, "live manifest names an unexpected serving release")
    payload = provenance.get("request", {"model": request.MODEL})
    _require(provenance.get("model_alias", request.MODEL) == request.MODEL
             and isinstance(payload, dict) and payload.get("model") == request.MODEL,
             "live manifest names an unexpected request model")
    digest = provenance.get("pricing_sha256")
    terms = _read_pricing(output.parent / "official_pricing.html", digest)

    config = provenance.get("budget")
    _require(isinstance(config, dict), "missing live budget configuration")
    max_input = config.get("max_input_tokens")
    _require(type(max_input) is int and max_input == terms.max_input_tokens,
             "live budget context bound disagrees with archived pricing")
    rates = tuple(_units(config.get(field), 6, field) for field in _RATE_FIELDS)
    _require(rates == _rates(terms) and min(rates) > 0, "live budget rates disagree with archived pricing")
    return digest, _Terms(_units(config.get("cap_usd"), 12, "cap_usd"), *rates, max_input)


def _model_check(row: dict, digest: str) -> str:
    check, model, mapping = (row.get(k) for k in ("model_check", "model", "verified_mapping_sha256"))
    _require(
        (check == "expected_release" and model == request.EXPECTED_RELEASE and mapping is None)
        or (check == "verified_alias" and model == request.MODEL and mapping == digest)
        or (check in ("missing", "unexpected") and model is None and mapping is None),
        "HTTPS attempt release classification contradicts verified pricing provenance",
    )
    return check


def _usage(row: dict, terms: _Terms) -> tuple[int, str, str | None]:
    values = tuple(row.get(field) for field in _TOKEN_FIELDS)
    _require(all(n is None or (type(n) is int and n >= 0) for n in values),
             "invalid sanitized token count")
    if "usage_available" in row:
        available = row["usage_available"]
        _require(type(available) is bool and (available or all(n is None for n in values)),
                 "sanitized token counts contradict usage availability")
    prompt, output, total, hits, misses, reasoning = values
    retained = terms.reservation, "reservation_retained"
    cache_sum = (hits or 0) + (misses or 0)
    complete_cache = hits is not None and misses is not None
    min_prompt = cache_sum if prompt is None else prompt
    known_prompt = prompt if prompt is not None else cache_sum if complete_cache else None
    if (
        (prompt is not None and (cache_sum > prompt or (complete_cache and cache_sum != prompt)))
        or reasoning
        or (total is not None and (
            total < min_prompt + (output or 0)
            or (known_prompt is not None and output is not None and total != known_prompt + output)
        ))
    ):
        return *retained, _CONTRADICTION

    max_total = ((terms.max_input if known_prompt is None else known_prompt)
                 + (request.MAX_TOKENS if output is None else output))
    out_of_bounds = (
        min_prompt > terms.max_input
        or (output is not None and output > request.MAX_TOKENS)
        or (total is not None and total > max_total)
    )
    reason = _BOUND if out_of_bounds else None
    if prompt is None or output is None:
        return *retained, reason
    if complete_cache:
        return hits * terms.hit + misses * terms.miss + output * terms.output, "exact", reason
    return prompt * terms.max_input_rate + output * terms.output, "upper_bound", reason


def _charge(row: dict, terms: _Terms, known_release: bool) -> tuple[int, int, str, str | None, str | None]:
    evidence = row.get("budget")
    _require(isinstance(evidence, dict) and evidence.keys() == {
        "reservation_id", "reserved_picodollars", "charged_picodollars", "status", "pause_reason",
    }, "HTTPS attempt has no settled budget receipt")
    reservation = replay._integer(evidence["reserved_picodollars"], "invalid reserved picodollars")
    _require(reservation == terms.reservation, "attempt reservation differs from archived budget terms")
    id_ = replay._integer(evidence["reservation_id"], "invalid budget reservation ID", minimum=1)
    charge = replay._integer(evidence["charged_picodollars"], "invalid charged picodollars")
    mode, marker = evidence["status"], evidence["pause_reason"]
    _require(mode in _CHARGE_MODES and marker in (None, _BOUND, _CONTRADICTION),
             "invalid budget settlement mode or pause marker")
    computed, computed_mode, issue = _usage(row, terms)
    if not known_release:
        # Usage attributed to an unverified response never reduces its reservation.
        computed, computed_mode, issue = reservation, "reservation_retained", None
    elif mode == "reservation_retained":
        # Null sanitized counts cannot distinguish missing from malformed raw values.
        # A non-completion envelope may also have an unretained provider error.
        _require(computed_mode == mode or not row["model_response"]
                 or any(row.get(field) is None for field in _TOKEN_FIELDS),
                 "full reservation retained despite complete, consistent usage")
        computed, computed_mode = reservation, mode
        if not row["model_response"] and marker is None:
            issue = None  # The underlying envelope may have made this usage ineligible.
    _require(mode == computed_mode and charge == computed,
             "attempt charge or mode disagrees with independently recomputed usage")
    _require(issue is None or marker is not None, "usage violation lacks a budget pause marker")
    return id_, computed, mode, marker, issue


def _fingerprint(row: dict) -> tuple[str, str | None]:
    check, value = row.get("fingerprint_check"), row.get("system_fingerprint")
    if check in ("missing", "unusable"):
        _require(value is None, "unexpected fingerprint value for a missing or unusable fingerprint")
    else:
        _require(check in _FINGERPRINT_CHECKS and isinstance(value, str)
                 and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", value) is not None,
                 "invalid retained fingerprint observation")
    return check, value


def reconcile_timeout(output: Path, receipt: dict, spend: dict) -> None:
    """Require a genuine transport timeout in an independently audited paused prefix.

    The caller must first verify the receipt chain, trajectory and ordinary
    spend audit. Concurrent peers can carry the latched timeout message, but
    their own evidence must not show a different reason to stop.
    """
    initial = receipt.get("initialization")
    _require(receipt.get("status") == "paused" and receipt.get("reason") == "collection_pause"
             and isinstance(initial, dict) and initial.get("status") == "matched",
             "continuation requires a sealed search pause")
    _require(spend.get("pause_reason") is None and spend.get("cap_exceeded") is False
             and spend.get("usage_bound_violation_attempts") == 0
             and spend.get("distinct_fingerprints", 2) <= 1,
             "timeout pause has a budget or fingerprint discrepancy")
    genuine_timeout = False
    for label in receipt["arms"]:
        path = output / str(receipt["seed"]) / f"{label}.attempts.jsonl"
        for line, row in replay._read_rows(path):
            if row["event"] != "attempt":
                continue
            http_status = row.get("http_status")
            exception = row.get("exception_class")
            pause = row.get("pause_reason")
            uncertain = row.get("uncertain")
            model_check = row.get("model_check")
            message = f"seed {receipt['seed']} {path.name}:{line}: ineligible timeout pause evidence"
            _require(
                pause in (None, _UNCERTAIN_PAUSE)
                and (http_status is None or (
                    type(http_status) is int and 100 <= http_status <= 599
                    and http_status not in _AUTH_STATUSES
                ))
                and model_check in ("expected_release", "verified_alias", "missing")
                and not (model_check == "missing" and row["model_response"])
                and row.get("fingerprint_check") in ("missing", "first_observed", "unchanged")
                and row.get("reasoning_content_present") is False
                and row.get("reasoning_tokens") in (None, 0)
                and row["budget"]["pause_reason"] is None,
                message,
            )
            if uncertain is False:
                _require(http_status is not None and exception != "TimeoutError", message)
                continue
            # URLError and other ambiguous exception classes do not attest a
            # timeout, even when the latched pause message is identical.
            _require(
                uncertain is True and exception == "TimeoutError" and pause == _UNCERTAIN_PAUSE
                and (http_status is None or 200 <= http_status < 300)
                and row["model_response"] is False and row.get("schema_valid") is False
                and row.get("schema_status") == "no_model_response"
                and model_check == row.get("fingerprint_check") == "missing"
                and row.get("finish_reason") is None and row.get("invalid_ops_sha256") is None
                and row.get("usage_available") is False
                and row.get("reasoning_details_available") is False
                and all(row.get(field) is None for field in _TOKEN_FIELDS)
                and row["budget"]["status"] == "reservation_retained"
                and row["budget"]["charged_picodollars"] == row["budget"]["reserved_picodollars"],
                message,
            )
            genuine_timeout = True
    _require(genuine_timeout, "named pause has no independently evidenced HTTP timeout")


def audit_live(
    output: Path, manifest: dict, receipts: list[dict], *,
    reconciled_pause_receipt_sha256: str | None = None,
    refreshed_pricing_sha256: str | None = None,
    reconciled_pauses: tuple[ReconciledPause, ...] = (),
) -> dict:
    """Audit the budget after replay verifies the receipt chain and request hashes.

    The archive commits to pricing bytes, not their retrieval time or authenticity.
    Reservation IDs give admission order, not the order of settlements across
    workers. The admission check is only a necessary lower bound. Report modeled
    charges, not the provider invoice; zero outstanding describes the sealed
    evidence, not a separately observed runtime snapshot.

    Pass reconciled pauses in schedule order with their archived pricing. The
    older single-pause arguments remain supported for existing callers.
    """
    digest, terms = _read_terms(output, manifest)
    _require(reconciled_pause_receipt_sha256 is None
             or replay._sha256(reconciled_pause_receipt_sha256),
             "expected an exact reconciled pause receipt SHA-256")
    _require(not reconciled_pauses or (reconciled_pause_receipt_sha256 is None
                                     and refreshed_pricing_sha256 is None),
             "cannot mix single and ordered reconciled pause arguments")
    if refreshed_pricing_sha256 is not None:
        _require(reconciled_pause_receipt_sha256 is not None
                 and replay._sha256(refreshed_pricing_sha256),
                 "refreshed pricing requires a named reconciled pause")
        reconciled_pauses = (ReconciledPause(
            reconciled_pause_receipt_sha256,
            output.parent / "continuation_pricing.html",
            refreshed_pricing_sha256,
        ),)
    cuts = tuple(pause.receipt_sha256 for pause in reconciled_pauses)
    if reconciled_pause_receipt_sha256 is not None and not cuts:
        cuts = (reconciled_pause_receipt_sha256,)
    _require(len(cuts) <= 2 and all(replay._sha256(cut) for cut in cuts)
             and len(set(cuts)) == len(cuts), "expected at most two distinct reconciled pause SHA-256s")
    for pause in reconciled_pauses:
        _require(replay._sha256(pause.pricing_sha256),
                 "refreshed pricing requires an exact SHA-256 digest")
        fresh = _read_pricing(pause.pricing_archive, pause.pricing_sha256)
        _require(fresh.max_input_tokens == terms.max_input
                 and _rates(fresh) == (terms.hit, terms.miss, terms.output),
                 "refreshed pricing terms differ from the original collection")
    model_checks: Counter[str] = Counter()
    fingerprint_checks: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    fingerprints: set[str] = set()
    first: list[tuple[str, bool]] = []
    unchanged: set[str] = set()
    changed: set[str] = set()
    budget_pause = None
    attempts = charged = violations = 0
    crossed_pauses = 0

    for index, receipt in enumerate(receipts):
        seed, block_status = receipt["seed"], receipt["status"]
        receipt_sha = receipt.get("receipt_sha256")
        reconciled = receipt_sha in cuts
        if reconciled:
            _require(crossed_pauses < len(cuts) and receipt_sha == cuts[crossed_pauses]
                     and block_status == "paused" and index < len(receipts) - 1,
                     "named live pauses must occur once in schedule order, before subsequent sealed evidence")
        settled: dict[int, int] = {}
        markers: set[str] = set()
        issues: set[str] = set()
        for label, outcome in receipt["arms"].items():
            path = output / str(seed) / f"{label}.attempts.jsonl"
            previous_id = 0
            paused = False
            for line, row in replay._read_rows(path):
                if row["event"] != "attempt":
                    continue
                try:
                    _require(not paused, "attempt follows a recorded pause in the same arm")
                    _require(row.get("transport") == "https", "confirmatory attempt is not HTTPS")
                    model = _model_check(row, digest)
                    fp_check, fp = _fingerprint(row)
                    id_, charge, mode, marker, issue = _charge(
                        row, terms, model in ("expected_release", "verified_alias"),
                    )
                    _require(id_ not in settled and id_ > previous_id,
                             "duplicate or out-of-order budget reservation ID")
                    settled[id_] = charge
                    previous_id = id_

                    pause = row.get("pause_reason")
                    paused = pause is not None
                    if marker or fp_check in ("changed", "unusable") or model == "unexpected" or (
                        model == "missing" and row["model_response"]
                    ):
                        _require(paused, "release, fingerprint or budget violation lacks an attempt pause")
                    if paused:
                        _require(isinstance(pause, str) and bool(pause)
                                 and outcome.get("status") == "paused"
                                 and outcome.get("step") == row["step"] and block_status == "paused",
                                 "paused attempt was not excluded by the arm and block receipts")
                    model_checks[model] += 1
                    fingerprint_checks[fp_check] += 1
                    modes[mode] += 1
                    if fp is not None:
                        fingerprints.add(fp)
                        if fp_check == "first_observed":
                            first.append((fp, paused))
                        elif fp_check == "unchanged":
                            unchanged.add(fp)
                        elif fp_check == "changed":
                            changed.add(fp)
                    if marker:
                        markers.add(marker)
                    if issue:
                        issues.add(issue)
                    violations += issue == _BOUND
                except replay.AuditError as exc:
                    raise replay.AuditError(f"seed {seed} {path.name}:{line}: {exc}") from exc

        _require(block_status != "paused" or reconciled or index == len(receipts) - 1,
                 "seed evidence after a terminal live pause")
        _require(len(markers) <= 1 and markers <= issues,
                 "latched budget pause has no matching usage evidence or inconsistent markers")
        if markers:
            budget_pause = next(iter(markers))

        # Every earlier ticket in this block either still cost its reservation
        # at admission or had already settled for its final charge. Across seed
        # barriers all earlier tickets had settled.
        admission_floor = charged
        for id_, charge in sorted(settled.items()):
            attempts += 1
            _require(id_ == attempts, "budget reservation IDs are not globally contiguous")
            _require(admission_floor + terms.reservation <= terms.cap,
                     "budget admission was impossible even at the minimum evidenced spend")
            admission_floor += min(charge, terms.reservation)
            charged += charge
        if charged > terms.cap:
            _require(_BOUND in markers and block_status == "paused",
                     "modeled spend exceeded the cap without a marked, excluded usage bound violation")
        if reconciled:
            reconcile_timeout(output, receipt, {
                "pause_reason": budget_pause, "cap_exceeded": charged > terms.cap,
                "usage_bound_violation_attempts": violations,
                "distinct_fingerprints": len(fingerprints),
            })
            crossed_pauses += 1

    _require(crossed_pauses == len(cuts), "named live pause receipt was not found")
    # A pause can prevent establishing a baseline; already-admitted replies can
    # then all say first_observed. Otherwise exactly one baseline was witnessed.
    if unchanged or changed or any(not paused for _, paused in first):
        _require(len(first) == 1, "fingerprint checks do not establish one run-wide baseline")
        baseline = first[0][0]
        _require(unchanged <= {baseline} and baseline not in changed,
                 "fingerprint checks contradict the run-wide baseline")
    return {
        "pricing_sha256": digest,
        "attempts": attempts,
        "cap_picodollars": terms.cap,
        "charged_picodollars": charged,
        "reserved_picodollars": 0,
        "remaining_picodollars": terms.cap - charged,
        "pause_reason": budget_pause,
        "cap_exceeded": charged > terms.cap,
        "usage_bound_violation_attempts": violations,
        "charge_status_counts": {mode: modes[mode] for mode in _CHARGE_MODES},
        "model_check_counts": {check: model_checks[check] for check in _MODEL_CHECKS},
        "fingerprint_check_counts": {check: fingerprint_checks[check] for check in _FINGERPRINT_CHECKS},
        "distinct_fingerprints": len(fingerprints),
    }
