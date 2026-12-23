"""Run the separately authorized 32-slot integration check without search."""

import hashlib
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from scripts.deepseek_selector_api import CollectionPause

from . import pricing
from .analysis import ARMS, Arm
from .budget import Budget
from .collection import _atomic, _claim, _json, _persist, _seal
from .request import EXPECTED_RELEASE, MAX_HTTP_ATTEMPTS, MODEL
from .transport import DeepSeekClient


@dataclass(frozen=True)
class Fixture:
    arm: Arm
    prior_ids: int
    parent_ops: tuple[str, ...]
    user_prompt: str
    request_sha256: str


def _utc(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Missing attempt time")
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("Attempt time must be UTC")
    return stamp


def run(output: Path, fixtures: list[Fixture], cap_usd: str, api_key: str, source: dict) -> dict:
    """Use one fresh public pricing snapshot and a single non-resumable ledger."""
    if [(x.arm, x.prior_ids) for x in fixtures] != [
        (arm, n) for arm in ARMS for n in (20, 48, 119, 219)
    ]:
        raise ValueError("The live check requires exactly the 32 fixed fixtures")
    if not isinstance(api_key, str) or not re.fullmatch(r"[!-~]{1,512}", api_key):
        raise ValueError("A usable DEEPSEEK_API_KEY is required.")
    if (
        re.fullmatch(r"[0-9]{1,9}(?:\.[0-9]{1,6})?", cap_usd) is None
        or not cap_usd.replace(".", "").strip("0")
    ):
        raise ValueError("An explicit positive USD cap with at most six fractional digits is required")

    report = {
        "mode": "live_technical_check", "not_confirmatory_data": True,
        "status": "paused", "scheduled_slots": len(fixtures), "finished_slots": 0,
        "usable_slots": 0, "attempts": 0, "attempts_with_token_counts": 0,
        "modeled_charge_picodollars": 0,
    }
    with _claim(output, resume=False):
        manifest_path = output / "technical_manifest.json"
        _atomic(manifest_path, {
            "mode": report["mode"], "not_confirmatory_data": True, "cap_usd": cap_usd,
            "source": source, "scheduled_slots": len(fixtures),
            "max_http_attempts": len(fixtures) * MAX_HTTP_ATTEMPTS,
        })
        try:
            raw = pricing.fetch_pricing()
            sha = hashlib.sha256(raw).hexdigest()
            if len(raw) > pricing.MAX_PAGE_BYTES:
                raise ValueError("Oversized DeepSeek pricing response")
            _persist(output / "official_pricing.html", raw)
            verified = pricing.verify_pricing(raw)
            budget = Budget(
                cap_usd, verified.hit_usd_per_million, verified.miss_usd_per_million,
                verified.output_usd_per_million, verified.max_input_tokens,
            )
        except (ValueError, CollectionPause):
            report["pause_reason"] = "Could not verify the official release, context limit and USD rates."
            _atomic(output / "technical_summary.json", report)
            return report

        _atomic(output / "verified_pricing.json", {
            "url": pricing.PRICING_URL, "sha256": sha,
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "documented_alias": MODEL, "documented_release": EXPECTED_RELEASE,
            "worst_rate_policy": "maximum published rate for each token category",
            **asdict(verified),
        })
        client = DeepSeekClient(key=api_key, budget=budget, verified_mapping_sha256=sha)
        staging = output / "technical_attempts.jsonl.partial"
        _persist(staging)

        def append(row: dict) -> None:
            _persist(staging, _json(row), append=True)

        try:
            for slot, fixture in enumerate(fixtures, start=1):
                tag = {"slot": slot, "arm": list(fixture.arm), "scripted_prior_ids": fixture.prior_ids}
                append({**tag, "event": "proposal_started", "request_sha256": fixture.request_sha256})
                receipts: list[dict] = []
                last_end = None

                def emit(row: dict) -> None:
                    nonlocal last_end
                    append({**row, **tag, "event": "attempt"})
                    start, end = _utc(row.get("started_at_utc")), _utc(row.get("ended_at_utc"))
                    charge = row.get("budget")
                    if (
                        row.get("request_sha256") != fixture.request_sha256
                        or row.get("attempt") != len(receipts) + 1
                        or len(receipts) >= MAX_HTTP_ATTEMPTS
                        or type(row.get("model_response")) is not bool
                        or type(row.get("schema_valid")) is not bool
                        or type(row.get("usage_available")) is not bool
                        or not isinstance(charge, dict)
                        or charge.get("reservation_id") != report["attempts"] + 1
                        or type(charge.get("charged_picodollars")) is not int
                        or charge["charged_picodollars"] < 0
                        or end < start or (last_end is not None and start < last_end)
                    ):
                        raise ValueError("Technical attempt receipt failed verification")
                    last_end = end
                    receipts.append(row)
                    report["attempts"] += 1
                    report["modeled_charge_picodollars"] += charge["charged_picodollars"]
                    if all(type(row.get(key)) is int for key in ("prompt_tokens", "completion_tokens")):
                        report["attempts_with_token_counts"] += 1

                result = client.propose("nas", {"ops": list(fixture.parent_ops)}, fixture.user_prompt, emit)
                accepted = result.candidate is not None
                if (
                    not receipts or result.attempts != len(receipts)
                    or result.model_responses != sum(row["model_response"] for row in receipts)
                    or any(row["schema_valid"] for row in receipts[:-1])
                    or accepted != receipts[-1]["schema_valid"]
                    or (not accepted and len(receipts) != MAX_HTTP_ATTEMPTS)
                ):
                    raise ValueError("Technical slot did not reconcile with attempt receipts")
                append({**tag, "event": "proposal_finished", "usable": accepted})
                report["finished_slots"] += 1
                report["usable_slots"] += accepted
        except CollectionPause as exc:
            report["pause_reason"] = str(exc)
        except ValueError:
            report["pause_reason"] = "Technical evidence did not reconcile."
        else:
            report["status"] = "passed" if report["usable_slots"] >= 31 else "failed"

        totals = budget.snapshot()
        if totals["reserved_picodollars"] or totals["charged_picodollars"] != report["modeled_charge_picodollars"]:
            report.update(status="paused", pause_reason="Attempt charges did not reconcile with the spend guard.")
        report["budget"] = totals
        sealed = output / "technical_attempts.jsonl"
        _seal(staging, sealed)
        report["ledger_sha256"] = hashlib.sha256(sealed.read_bytes()).hexdigest()
        _atomic(output / "technical_summary.json", report)
    return report
