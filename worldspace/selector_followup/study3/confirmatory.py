"""Prepare and run the fixed, separately authorized Study 3 collection."""

import hashlib
import json
import re
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from scripts.deepseek_selector_api import CollectionPause

from . import collection, pricing, readiness
from .analysis import ARMS
from .budget import Budget
from .collection import _atomic, _claim, _persist
from .request import EXPECTED_RELEASE, MODEL, _unique_pairs, build_payload
from .technical import Fixture
from .transport import DeepSeekClient

PLANNED = tuple(range(306001, 306021))
RESERVES = tuple(range(306021, 306026))
STEPS = 200
TARGET = 20
_CAP = re.compile(r"[0-9]{1,9}(?:\.[0-9]{1,6})?")


def _revision(root: Path, expected: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{40}", expected):
        raise ValueError("An exact 40-character expected Git commit is required")
    try:
        def git(*args: str) -> str:
            return subprocess.run(
                ["git", *args], cwd=root, check=True, timeout=15, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            ).stdout.strip()

        if Path(git("rev-parse", "--show-toplevel")).resolve() != root.resolve():
            raise ValueError("Unexpected Git checkout for confirmatory collection")
        observed = git("rev-parse", "HEAD")
        if observed != expected or git("status", "--porcelain=v1", "--untracked-files=normal"):
            raise ValueError("Confirmatory collection requires the expected clean Git revision")
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Could not verify the confirmatory Git revision") from exc
    return observed


def _registration(receipt: Path, protocol: Path) -> dict:
    """Bind the attested OSF record to exact local PDF bytes, without claiming an OSF lookup."""
    with receipt.open("rb") as stream:
        data = stream.read(4097)
    if len(data) > 4096:
        raise ValueError("Registration attestation is too large")
    row = json.loads(data, object_pairs_hook=_unique_pairs)
    if not isinstance(row, dict) or row.keys() != {"osf_id", "registered_display", "protocol_sha256"}:
        raise ValueError("Registration attestation needs osf_id, registered_display and protocol_sha256")
    osf_id, date, expected = (row[key] for key in ("osf_id", "registered_display", "protocol_sha256"))
    if (
        not isinstance(osf_id, str) or not re.fullmatch(r"[a-z0-9]{5}", osf_id)
        or not isinstance(date, str) or not re.fullmatch(r"[A-Za-z0-9, :+\-/]{6,80}", date)
        or not any(c.isdigit() for c in date)
        or not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected)
    ):
        raise ValueError("Registration attestation has invalid OSF metadata or digest")
    with protocol.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise ValueError("Expected the Study 3 protocol PDF")
        stream.seek(0)
        observed = hashlib.file_digest(stream, "sha256").hexdigest()
    if observed != expected:
        raise ValueError("Protocol PDF does not match the registration attestation")
    return {
        **row, "metadata_verification": "operator_attested",
        "attestation_sha256": hashlib.sha256(data).hexdigest(),
    }


def prepare(
    *, root: Path, expected_commit: str, registration: Path, protocol: Path,
    technical: Path, fixtures: list[Fixture], source: dict,
) -> dict:
    """Perform all local checks without reading the API credential or making requests."""
    return {
        "git_commit": _revision(root, expected_commit),
        "registration": _registration(registration, protocol),
        "technical_check": readiness.verify_technical(technical, fixtures),
        "source": source,
        "schedule": {
            "task": "nas", "planned": PLANNED, "reserves": RESERVES, "arms": ARMS,
            "steps": STEPS, "target": TARGET,
        },
    }


def _valid_cap(value: str) -> bool:
    return isinstance(value, str) and _CAP.fullmatch(value) is not None and bool(
        value.replace(".", "").strip("0")
    )


def run(task, output: Path, *, preflight: dict, cap_usd: str, api_key: str) -> dict:
    """Use a fresh output claim; never resume a paid run on an in-memory budget."""
    if not isinstance(api_key, str) or not re.fullmatch(r"[!-~]{1,512}", api_key):
        raise ValueError("A usable DEEPSEEK_API_KEY is required.")
    if not _valid_cap(cap_usd):
        raise ValueError("An explicit positive USD cap with at most six fractional digits is required")

    with _claim(output, resume=False):
        _atomic(output / "confirmatory_preflight.json", {"preflight": preflight, "cap_usd": cap_usd})
        try:
            raw = pricing.fetch_pricing()
            if len(raw) > pricing.MAX_PAGE_BYTES:
                raise ValueError("Oversized pricing response")
            _persist(output / "official_pricing.html", raw)
            verified = pricing.verify_pricing(raw)
            mapping_sha = hashlib.sha256(raw).hexdigest()
            config = {"cap_usd": cap_usd, **asdict(verified)}
            budget = Budget(
                cap_usd, verified.hit_usd_per_million, verified.miss_usd_per_million,
                verified.output_usd_per_million, verified.max_input_tokens,
            )
        except (CollectionPause, ValueError):
            report = {"status": "preflight_blocked", "reason": "unverified_official_pricing"}
            _atomic(output / "confirmatory_summary.json", report)
            return report

        provenance = {
            "mode": "live", "not_confirmatory_data": False, "preflight": preflight,
            "model_alias": MODEL, "expected_provider_release": EXPECTED_RELEASE,
            "request": build_payload(""),
            "pricing_sha256": mapping_sha, "budget": config,
            "pricing_verified_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic(output / "verified_pricing.json", {
            "url": pricing.PRICING_URL, "sha256": mapping_sha, "documented_alias": MODEL,
            "documented_release": EXPECTED_RELEASE, "budget": config,
            "verified_at_utc": provenance["pricing_verified_at_utc"],
        })
        minimum = len(ARMS) * budget.reservation_picodollars
        if budget.snapshot()["cap_picodollars"] < minimum:
            report = {
                "status": "preflight_blocked", "reason": "cap_cannot_cover_eight_opening_reservations",
                "required_picodollars": minimum, "budget": budget.snapshot(),
            }
        else:
            client = DeepSeekClient(key=api_key, budget=budget, verified_mapping_sha256=mapping_sha)
            result = collection.collect(
                task, output / "collection", lambda _seed, _arm: client.propose,
                planned=PLANNED, reserves=RESERVES, steps=STEPS, target=TARGET, manifest=provenance,
            )
            report = {
                "status": result["status"], "complete_sets": len(result["complete_seeds"]),
                "reserves_used": len(result["used_reserves"]), "reconciliation": result["reconciliation"],
                "budget": budget.snapshot(),
            }
        _atomic(output / "confirmatory_summary.json", report)
    return report
