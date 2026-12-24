"""Reconcile up to two sealed transport timeouts without reissuing old requests."""

import hashlib
import json
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from scripts.deepseek_selector_api import CollectionPause

from . import collection, live_audit, pricing, replay
from .analysis import ARMS
from .budget import Budget
from .transport import DeepSeekClient

MARKER = "continuation.json"
REFRESHED_PRICING = "continuation_pricing.html"
SCHEMA = "nas-study3-continuation-v1"
SECOND_SCHEMA = "nas-study3-continuation-v2"
PREVIOUS_ARCHIVE = "previous_continuation"
_TERMINAL = "confirmatory_summary.json"
_PRICE = "official_pricing.html"
_ROOT_FILES = ("confirmatory_preflight.json", _PRICE, "verified_pricing.json", _TERMINAL)
_COLLECTION_FILES = ("collection_manifest.json", "collection_summary.json")
_PRIOR_COLLECTION = "prior_collection_summary.json"
_PRIOR_CONFIRMATORY = "prior_confirmatory_summary.json"
_RECOVERY_FILES = (MARKER, REFRESHED_PRICING, _PRIOR_COLLECTION, _PRIOR_CONFIRMATORY)
_LAUNCHER = "scripts/run_nas_context_ablation.py"
_BASE = "worldspace/selector_followup/study3/"
_NEW_SOURCE = _BASE + "continuation.py"
_CHANGING_SOURCE = {_LAUNCHER, _NEW_SOURCE, *(_BASE + x for x in (
    "collection.py", "replay.py", "live_audit.py", "transport.py", "budget.py",
))}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"[0-9a-f]{40}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit_sha256(report: dict) -> str:
    """Hash the exact JSON emitted by the original --audit-only CLI."""
    data = (json.dumps(report, sort_keys=True, allow_nan=False) + "\n").encode()
    return hashlib.sha256(data).hexdigest()


def check_preflight(original: dict, current: dict) -> None:
    """Allow a new operational revision, but no uncontrolled science changes."""
    _require(isinstance(original, dict) and isinstance(current, dict)
             and original.keys() == current.keys()
             and {"git_commit", "source", "schedule", "registration", "technical_check"} <= original.keys(),
             "Unexpected continuation preflight structure")
    _require(all(isinstance(row["git_commit"], str) and _REVISION.fullmatch(row["git_commit"])
                 for row in (original, current)),
             "Expected two exact Git revisions for continuation")
    _require(
        all(collection._json(current[k]) == collection._json(original[k])
            for k in original if k not in {"git_commit", "source"}),
        "Registration, technical evidence, or schedule changed since the original run",
    )
    a, b = original["source"], current["source"]
    _require(isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys()
             and {"inputs", "source_sha256"} <= a.keys(),
             "Continuation source provenance is incomplete")
    _require(
        all(collection._json(a[k]) == collection._json(b[k]) for k in a if k != "source_sha256"),
        "Frozen benchmark inputs, dependencies, or model settings changed",
    )
    old, new = a["source_sha256"], b["source_sha256"]
    _require(isinstance(old, dict) and isinstance(new, dict)
             and bool(old) and old.keys() <= new.keys() and new.keys() - old.keys() <= {_NEW_SOURCE}
             and all(isinstance(digest, str) and _SHA256.fullmatch(digest)
                     for group in (old, new) for digest in group.values())
             and all(new[path] == old[path] for path in old if path not in _CHANGING_SOURCE),
             "Source outside the checkpoint/recovery implementation changed")


@dataclass(frozen=True)
class Prepared:
    source: Path
    preflight: dict
    audit: dict
    manifest: dict
    fingerprint: str
    earlier_pause: str | None = None
    earlier_marker: str | None = None

    def report(self) -> dict:
        spend = self.audit["spend_audit"]
        report = {
            "status": "ready_offline",
            "prior_audit_sha256": audit_sha256(self.audit),
            "collection_manifest_sha256": self.audit["collection_manifest_sha256"],
            "pause_receipt_sha256": self.audit["terminal_receipt_sha256"],
            "complete_sets": len(self.audit["complete_seeds"]),
            "remaining_complete_sets": self.manifest["target"] - len(self.audit["complete_seeds"]),
            "prior_attempts": spend["attempts"],
            "budget": {k: spend[k] for k in (
                "cap_picodollars", "charged_picodollars", "reserved_picodollars", "remaining_picodollars",
            )},
            "cap_usd": self.manifest["manifest"]["budget"]["cap_usd"],
            "continuation_git_commit": self.preflight["git_commit"],
        }
        if self.earlier_pause is not None:
            report.update(
                recovery_number=2,
                earlier_pause_receipt_sha256=self.earlier_pause,
                earlier_marker_sha256=self.earlier_marker,
            )
        return report


def _claim_path(source: Path) -> Path:
    return source.with_name(f".{source.name}.continuation-claim.json")


def _unclaimed(path: Path) -> bool:
    return not path.exists() and not path.is_symlink()


def _prior_fingerprint(journal: Path, blocks: list[dict]) -> str:
    first = [
        row["system_fingerprint"]
        for block in blocks
        for label in block["arms"]
        for _, row in replay._read_rows(journal / str(block["seed"]) / f"{label}.attempts.jsonl")
        if row.get("fingerprint_check") == "first_observed"
    ]
    _require(len(first) == 1, "The original audit did not establish a single backend fingerprint")
    return first[0]


def prepare(source: Path, *, preflight: dict, expected_audit_sha256: str) -> Prepared:
    """Audit the original sealed pause offline; never read credentials or write files."""
    _require(isinstance(expected_audit_sha256, str) and _SHA256.fullmatch(expected_audit_sha256),
             "An exact SHA-256 of the reviewed original audit is required")
    _require(source.is_dir() and not source.is_symlink(), "Expected an original private run directory")
    source = source.resolve(strict=True)
    _require(_unclaimed(_claim_path(source)), "This source has already authorized a continuation")
    marker = marker_sha256 = None
    if not _unclaimed(source / MARKER):
        marker, marker_sha256 = replay._read_object(source / MARKER)
        _require(marker.get("schema") == SCHEMA, "At most two timeout continuations are supported")
    journal = source / "collection"
    _require(journal.is_dir() and not journal.is_symlink(), "Expected the original collection journal")
    audit = replay.replay(journal, audit_only=True)
    _require(audit_sha256(audit) == expected_audit_sha256 and audit["mode"] == "live"
             and audit["collection_status"] == "paused" and audit["audit_status"] == "passed",
             "The historical evidence does not match the reviewed live pause audit")
    manifest, _ = replay._read_object(journal / _COLLECTION_FILES[0])
    check_preflight(manifest["manifest"]["preflight"], preflight)
    if marker is not None:
        check_preflight(marker["continuation_preflight"], preflight)
        _require(audit["continuation"]["marker_sha256"] == marker_sha256,
                 "The earlier continuation marker is not linked to the audited prefix")
    summary, _ = replay._read_object(journal / _COLLECTION_FILES[1])
    _require(bool(summary["blocks"]), "The audited pause has no sealed block")
    live_audit.reconcile_timeout(journal, summary["blocks"][-1], audit["spend_audit"])
    fingerprint = _prior_fingerprint(journal, summary["blocks"])
    spend = audit["spend_audit"]
    terms = pricing.verify_pricing((source / _PRICE).read_bytes())
    reserve = Budget(_cap(manifest), terms.hit_usd_per_million, terms.miss_usd_per_million,
                     terms.output_usd_per_million, terms.max_input_tokens).reservation_picodollars
    _require(spend["remaining_picodollars"] >= len(ARMS) * reserve,
             "The original cap cannot fund the next eight concurrent reservations")
    return Prepared(
        source, preflight, audit, manifest, fingerprint,
        earlier_pause=marker["pause_receipt_sha256"] if marker is not None else None,
        earlier_marker=marker_sha256,
    )


def _cap(manifest: dict) -> str:
    return manifest["manifest"]["budget"]["cap_usd"]


def _copy_file(src: Path, dst: Path) -> None:
    _require(not src.is_symlink() and stat.S_ISREG(src.stat().st_mode),
             "Unexpected nonregular archived evidence file")
    collection._persist(dst, src.read_bytes())


def _stage(prepared: Prepared, output: Path, refreshed: bytes) -> None:
    """Copy, reverify, and link old receipts before enabling new work."""
    for member in _ROOT_FILES:
        _copy_file(prepared.source / member, output / member)
    second = prepared.earlier_marker is not None
    if second:
        for member in _RECOVERY_FILES:
            _copy_file(prepared.source / member, output / member)
    journal = output / "collection"
    journal.mkdir(mode=0o700)
    collection._sync_dir(output)
    old_journal = prepared.source / "collection"
    for name in _COLLECTION_FILES:
        _copy_file(old_journal / name, journal / name)
    summary, _ = replay._read_object(journal / _COLLECTION_FILES[1])
    for receipt in summary["blocks"]:
        seed = str(receipt["seed"])
        claim = f"seed-{seed}.json"
        _copy_file(old_journal / claim, journal / claim)
        path = journal / seed
        path.mkdir(mode=0o700)
        collection._sync_dir(journal)
        _copy_file(old_journal / seed / "receipt.json", path / "receipt.json")
        for name in receipt["files"]:
            _require(Path(name).name == name, "Unexpected archived member name")
            _copy_file(old_journal / seed / name, path / name)
    _require(replay.replay(journal, audit_only=True) == prepared.audit,
             "Copied historical evidence does not reproduce the original pause")
    if second:
        archive = output / PREVIOUS_ARCHIVE
        archive.mkdir(mode=0o700)
        for member in _RECOVERY_FILES:
            (output / member).rename(archive / member)
        collection._sync_dir(archive)
    (journal / _COLLECTION_FILES[1]).rename(output / _PRIOR_COLLECTION)
    (output / _TERMINAL).rename(output / _PRIOR_CONFIRMATORY)
    collection._sync_dir(journal)
    collection._sync_dir(output)
    collection._persist(output / REFRESHED_PRICING, refreshed)
    marker = {
        "schema": SECOND_SCHEMA if second else SCHEMA,
        "collection_manifest_sha256": prepared.audit["collection_manifest_sha256"],
        "pause_receipt_sha256": prepared.audit["terminal_receipt_sha256"],
        "prior_audit_sha256": audit_sha256(prepared.audit),
        "prior_audit": prepared.audit,
        "continuation_preflight": prepared.preflight,
        "refreshed_pricing_sha256": hashlib.sha256(refreshed).hexdigest(),
    }
    if second:
        marker["previous_marker_sha256"] = prepared.earlier_marker
    collection._atomic(output / MARKER, marker)


def run(task, output: Path, *, prepared: Prepared, api_key: str) -> dict:
    """Start one explicitly authorized continuation under the original cumulative cap."""
    _require(isinstance(api_key, str) and re.fullmatch(r"[!-~]{1,512}", api_key),
             "A usable DEEPSEEK_API_KEY is required.")
    _require(_unclaimed(output), "Continuation output must be fresh")
    output = output.resolve()
    _require(output != prepared.source and prepared.source not in output.parents,
             "Continuation output must be outside the original evidence")
    with collection._claim(prepared.source, resume=True):
        prepared = prepare(prepared.source, preflight=prepared.preflight,
                           expected_audit_sha256=audit_sha256(prepared.audit))
        manifest = prepared.manifest
        _require(task.name == manifest["task"] and task.resolution == manifest["resolution"],
                 "Continuation task does not match the original collection")
        try:
            refreshed = pricing.fetch_pricing()
            terms = pricing.verify_pricing((prepared.source / _PRICE).read_bytes())
            _require(pricing.verify_pricing(refreshed) == terms,
                     "Official context limit or peak pricing changed since the original run")
        except CollectionPause as exc:
            raise ValueError("Current official pricing and release could not be verified") from exc
        spend = prepared.audit["spend_audit"]
        budget = Budget(
            _cap(manifest), terms.hit_usd_per_million, terms.miss_usd_per_million,
            terms.output_usd_per_million, terms.max_input_tokens,
            initial_charged_picodollars=spend["charged_picodollars"], initial_admissions=spend["attempts"],
        )
        with collection._claim(output, resume=False):
            _stage(prepared, output, refreshed)
            client = DeepSeekClient(
                key=api_key, budget=budget, verified_mapping_sha256=manifest["manifest"]["pricing_sha256"],
                previously_observed_fingerprint=prepared.fingerprint,
            )
            # Exclusive, durable one-use authorization. A crash after this point
            # cannot silently rerun paid work even via a different new directory.
            with (output / MARKER).open("rb") as stream:
                marker_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            collection._persist(_claim_path(prepared.source), collection._json({
                "prior_audit_sha256": audit_sha256(prepared.audit),
                "continuation_marker_sha256": marker_sha256,
                "output": str(output),
            }))
            result = collection.collect(
                task, output / "collection", lambda _seed, _arm: client.propose,
                planned=manifest["planned"], reserves=manifest["reserves"], steps=manifest["steps"],
                target=manifest["target"], manifest=manifest["manifest"], resume=True,
                reconciled_pause_receipt_sha256=prepared.audit["terminal_receipt_sha256"],
                earlier_reconciled_pause_receipt_sha256=prepared.earlier_pause,
            )
            report = {
                "status": result["status"], "complete_sets": len(result["complete_seeds"]),
                "reserves_used": len(result["used_reserves"]), "reconciliation": result["reconciliation"],
                "budget": budget.snapshot(),
            }
            collection._atomic(output / _TERMINAL, report)
    return report
