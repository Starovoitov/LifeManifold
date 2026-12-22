#!/usr/bin/env python3
"""Reconstruct selector v4 endpoints offline from an explicitly supplied sealed ZIP."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import stat
import sys
from collections import Counter, deque
from datetime import datetime, timedelta
from pathlib import Path
from zipfile import BadZipFile, ZipFile

if not __package__:  # Also support direct invocation from outside the repository.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


PROTOCOL = "qd-deepseek-selector-v4"
ARMS = {
    "nas": ("D-U", "D-M", "G-U", "G-M", "R-U"),
    "binary": ("D-U", "D-M", "G-U", "G-M"),
}
LLM = ("D-U", "D-M")
PLANNED = list(range(305001, 305021))
RESERVES = list(range(305021, 305026))
TARGET, INIT_STEPS, SEARCH_STEPS = 20, 20, 200
MANIFEST = "batch/batch-manifest.json"
RESULT = "batch/batch-result.json"
COLLECTION = "batch/collection/"
SUMMARY = COLLECTION + "collection_summary.json"
JOURNAL = COLLECTION + "collection.jsonl"
AUDIT = "freeze-audit.json"
INVENTORY = "FILES.sha256"
PROTOCOL_FILE = "provenance/deepseek_selector_preregistration_protocol_v4.md"
EVIDENCE_FILE = "provenance/LifeManifold-deepseek-v4-technical-check.zip"
FREEZER_FILE = "provenance/freeze_deepseek_p74qs.py"
ALIAS = "deepseek-v4-pro"
RELEASE = "DeepSeek-V4-Pro-0813"
PRICING_URL = "https://api-docs.deepseek.com/quick_start/pricing/"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _same(left, right):
    # Distinguish JSON numbers and booleans in ledger comparisons.
    return _canonical(left) == _canonical(right)


def _object(raw):
    def unique(pairs):
        result = dict(pairs)
        _require(len(result) == len(pairs), "Duplicate JSON object key.")
        return result

    def finite(number):
        result = float(number)
        _require(math.isfinite(result), "Nonfinite JSON number.")
        return result

    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                     parse_float=finite, parse_constant=finite)
    _require(isinstance(obj, dict), "Expected a JSON record object.")
    return obj


def _rows(raw):
    if raw:
        _require(raw.endswith(b"\n"), "Unsealed JSONL record (missing newline).")
        for line in raw[:-1].split(b"\n"):
            yield _object(line)


def _take(rows, event):
    row = next(rows, None)
    _require(row is not None and row.get("event") == event, f"Missing or misplaced {event}.")
    return row


def _without(row, *keys):
    return {key: value for key, value in row.items() if key not in keys}


def _utc(value):
    _require(isinstance(value, str) and "T" in value, "Invalid ledger timestamp.")
    stamp = datetime.fromisoformat(value)
    _require(stamp.utcoffset() == timedelta(0), "Ledger timestamp is not UTC.")
    return stamp


def _checksums(raw):
    result = {}
    for line in raw.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([-A-Za-z0-9_./]+)", line)
        _require(match is not None, "Malformed SHA-256 inventory.")
        digest, member = match.groups()
        _require(member not in result, "Duplicate entry in SHA-256 inventory.")
        result[member] = digest
    _require(result, "Empty SHA-256 inventory.")
    return result


class _Bundle:
    def __init__(self, archive):
        self.archive = archive
        names = set()
        for info in archive.infolist():
            name = info.filename
            _require(name == info.orig_filename and name not in names
                     and all(part not in ("", ".", "..") for part in name.split("/"))
                     and "\\" not in name
                     and stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG),
                     "Duplicate, unsafe, or non-file ZIP member.")
            names.add(name)
        _require({INVENTORY, AUDIT} <= names, "ZIP lacks its sealed inventory or freeze audit.")
        self.inventory_raw = archive.read(INVENTORY)
        self.digests = _checksums(self.inventory_raw)
        _require(names - {INVENTORY, AUDIT} == self.digests.keys(),
                 "ZIP members do not match FILES.sha256.")
        self.audit_raw = archive.read(AUDIT)  # Only the outer seal covers this member.
        self.audit = _object(self.audit_raw)

    def read(self, name):
        raw = self.archive.read(name)
        _require(_sha(raw) == self.digests[name], "ZIP member SHA-256 mismatch.")
        return raw

    def verify(self, name):
        with self.archive.open(name) as stream:
            _require(hashlib.file_digest(stream, "sha256").hexdigest() == self.digests[name],
                     "ZIP member SHA-256 mismatch.")


def _settle_collection(result, rows, sequences):
    """Derive membership from the terminal journal and reconcile every receipt."""
    begin = _take(rows, "collection_started")
    expected_sequences = {
        task: {"planned": PLANNED, "reserves": RESERVES, "complete_sets_target": TARGET}
        for task in ARMS
    }
    _require(begin["protocol"] == PROTOCOL and _same(begin["target"], TARGET)
             and _same(begin["search_steps"], SEARCH_STEPS)
             and _same(begin["planned"], dict.fromkeys(ARMS, PLANNED))
             and _same(begin["reserves"], dict.fromkeys(ARMS, RESERVES))
             and _same(sequences, expected_sequences), "Non-preregistered collection schedule.")
    _require(result["status"] in ("complete", "incomplete") and set(result["tasks"]) == set(ARMS),
             "Collection is paused, unsealed, or has unexpected tasks.")
    row = next(rows, None)
    for task, arms in ARMS.items():
        planned, reserves, excluded = deque(PLANNED), deque(RESERVES), deque()
        seed_sets, complete, consumed = [], [], []
        while len(complete) < TARGET and (planned or (excluded and reserves)):
            if planned:
                seed, source, replaces = planned.popleft(), "planned", None
            else:
                seed, source, replaces = reserves.popleft(), "reserve", excluded.popleft()
                consumed.append(seed)
            tags = {"task": task, "seed": seed}
            paths = {arm: f"{task}/{seed}/{arm}.jsonl" for arm in arms}
            _require(row is not None and row.get("event") == "set_started"
                     and _same({k: row[k] for k in tags}, tags)
                     and row["source"] == source and _same(row["replaces_seed"], replaces)
                     and row["arms"] == paths, "Missing or out-of-schedule set start.")
            check = _take(rows, "initial_check")
            matched = check["status"] == "matched"
            _require(check["status"] in ("matched", "mismatch", "technical_abort"),
                     "Collection journal has a paused or invalid initial check.")
            digests = check["digests"]
            _require(isinstance(digests, dict) and digests.keys() <= set(arms)
                     and all(re.fullmatch(r"[a-f0-9]{64}", digest) for digest in digests.values()),
                     "Invalid initial archive digest inventory.")
            if check["status"] in ("matched", "mismatch"):
                _require(set(digests) == set(arms) and matched == (len(set(digests.values())) == 1),
                         "Initial archive pairing disagrees with its recorded digests.")
            order = LLM if seed % 2 else LLM[::-1]
            row = next(rows, None)
            if matched:
                _require(row is not None and row.get("event") == "pair_dispatched"
                         and _same({k: row[k] for k in tags}, tags)
                         and row["expected_order"] == list(order) and _same(row["workers"], 2),
                         "Missing or invalid pair dispatch.")
                row = next(rows, None)
            starts = {}
            while row is not None and row.get("event") == "arm_started":
                arm = row["arm"]
                _require(_same({k: row[k] for k in tags}, tags) and arm in arms and arm not in starts,
                         "Duplicate or misassigned arm start.")
                starts[arm] = row["started_at_utc"]
                row = next(rows, None)
            _require(row is not None and row.get("event") == "set_finished"
                     and all(_same({k: event[k] for k in tags}, tags) for event in (check, row)),
                     "Missing or misassigned set closure.")
            receipt = _without(row, "event", "task", "at_utc")
            _require(receipt["source"] == source and _same(receipt["replaces_seed"], replaces)
                     and _same(receipt["initial_check"], _without(check, "event", "task", "seed", "at_utc"))
                     and set(receipt["arms"]) == set(arms) and receipt["paused_arms"] == [],
                     "Set closure conflicts with the journal.")
            _check_dispositions(receipt, arms, paths, starts, order)
            seed_sets.append(receipt)
            if receipt["status"] == "complete":
                complete.append(seed)
            else:
                excluded.append(seed)
            row = next(rows, None)
        settled = {
            "status": "complete" if len(complete) == TARGET else "incomplete",
            "complete_seeds": complete, "consumed_reserves": consumed, "sets": seed_sets,
            "descriptive_only": len(complete) != TARGET,
        }
        _require(_same(result["tasks"][task], settled),
                 "Collection summary disagrees with journal seed sets or arm dispositions.")
    status = "complete" if all(not task["descriptive_only"] for task in result["tasks"].values()) else "incomplete"
    _require(row is not None and row.get("event") == "collection_finished"
             and row["status"] == result["status"] == status
             and row["summary"] == "collection_summary.json" and next(rows, None) is None,
             "Collection has no matching terminal journal seal.")
    _utc(row["at_utc"])
    return begin, row


def _check_dispositions(receipt, arms, paths, starts, order):
    matched = receipt["initial_check"]["status"] == "matched"
    complete = receipt["status"] == "complete"
    triggering = []
    for arm in arms:
        info = receipt["arms"][arm]
        status = info["status"]
        _require(status in ("complete", "technical_abort", "not_started", "interrupted")
                 and info["log"] == paths[arm] and info["started_at_utc"] == starts.get(arm)
                 and (status != "not_started" or arm not in starts)
                 and (status != "complete" or arm in starts),
                 "Invalid terminal arm disposition or arm log path.")
        expected = "retained" if complete else (
            "discarded_for_pairing" if status in ("complete", "interrupted") else status
        )
        _require(info["pairing"] == expected and (not complete or status == "complete"),
                 "Invalid whole-set arm pairing.")
        if status == "technical_abort":
            triggering.append(arm)
    _require(receipt["triggering_arms"] == triggering, "Technical-abort arms disagree with the receipt.")
    if complete:
        _require(matched and not triggering and receipt["reason"] is None, "Invalid retained set.")
    else:
        mismatch = receipt["initial_check"]["status"] == "mismatch"
        _require(receipt["status"] == "technical_abort" and (triggering or mismatch)
                 and receipt["reason"] == ("initial_archive_mismatch" if mismatch else "arm_technical_abort"),
                 "Excluded set lacks a protocol technical-abort reason.")
    llm_starts = [{"arm": arm, "started_at_utc": started} for arm, started in starts.items() if arm in LLM]
    actual_order = [start["arm"] for start in llm_starts]
    dispatch = receipt["dispatch"]
    _require(_same(dispatch, {
        "expected_order": list(order), "actual_order": actual_order, "starts": llm_starts,
        "dispatched": matched,
        "departure": None if actual_order == list(order) else
        ("initial_check_failed" if not matched else "incomplete_pair_launch"),
    }) and (matched or not starts)
        and (not complete or list(starts) == [*order, *[arm for arm in arms if arm not in LLM]]),
        "Pair launch disagrees with the journal.")


def _arm_records(raw, task, seed, arm, receipt, expected_digest):
    """Load one arm; outcome arithmetic is deliberately not done here."""
    def tagged():
        for row in _rows(raw):
            _require(row["task"] == task and _same(row["seed"], seed) and row["arm"] == arm,
                     "Misassigned arm JSONL record.")
            yield row

    rows = tagged()
    initialization, search, attempts = [], [], []
    row = next(rows, None)
    if expected_digest is not None:
        cells = {}
        for step in range(1, INIT_STEPS + 1):
            _require(row is not None and (row["event"], row["phase"], row["status"])
                     == ("proposal", "initialization", "evaluated") and _same(row["step"], step),
                     "Incomplete or out-of-order initialization.")
            initialization.append(row)
            cell, fitness = row["destination_cell"], row["fitness"]
            if cell not in cells or fitness > cells[cell]["fitness"]:
                cells[cell] = {"cell": cell, "fitness": fitness, "genotype": row["candidate_after_repair"]}
            row = next(rows, None)
        _require(row is not None and row["event"] == "initial_archive", "Missing initial archive snapshot.")
        elites = [{key: entry[key] for key in ("cell", "genotype", "fitness")} for entry in row["elites"]]
        _require(cells and _same(elites, [cells[cell] for cell in sorted(cells)])
                 and _sha(_canonical(elites).encode()) == row["digest"] == expected_digest,
                 "Initial archive disagrees with its proposals or the paired digest.")
        row = next(rows, None)

    started = receipt["started_at_utc"]
    ended = _utc(receipt["ended_at_utc"])
    latest = _utc(started) if started is not None else None
    slot_attempts = []
    counts = Counter()
    abort_slot = False
    while row is not None and row["event"] in ("attempt", "proposal"):
        step = len(search) + 1
        _require(expected_digest is not None and latest is not None and not abort_slot
                 and step <= SEARCH_STEPS and _same(row["step"], step), "Out-of-order search record.")
        if row["event"] == "attempt":
            _require(arm in LLM and len(slot_attempts) < 3
                     and (not slot_attempts or not slot_attempts[-1]["schema_valid"])
                     and _same(row["attempt"], len(slot_attempts) + 1), "Invalid recorded retry sequence.")
            latest = _check_attempt(row, latest)
            slot_attempts.append(row)
            attempts.append(row)
        else:
            responses = sum(attempt["model_response"] for attempt in slot_attempts)
            valid = bool(slot_attempts and slot_attempts[-1]["schema_valid"])
            _require(row["phase"] == "search" and _same(row["attempts"], len(slot_attempts))
                     and _same(row["model_responses"], responses), "Search slot disagrees with attempts.")
            if row["status"] == "technical_abort":
                _require(arm in LLM and len(slot_attempts) == 3 and not responses
                         and receipt["status"] == "technical_abort"
                         and receipt["reason"] == row["abort_reason"] == "no_model_response"
                         and _same(receipt["step"], step), "Invalid no-response technical abort.")
                abort_slot = True
            else:
                fallback = arm in LLM and not valid
                generator = "deepseek" if valid else ("random" if arm == "R-U" else "mutation")
                _require(row["status"] == "evaluated" and row["fallback"] is fallback
                         and row["generator_used"] == generator
                         and (arm not in LLM or (responses and (valid or len(slot_attempts) == 3))),
                         "Invalid evaluated search slot.")
            counts.update({"model_responses": responses, "model_accepts": valid,
                           "fallbacks": row["fallback"] is True})
            search.append(row)
            slot_attempts.clear()
        row = next(rows, None)
    if receipt["status"] == "complete":
        _require(len(search) == SEARCH_STEPS and not slot_attempts
                 and row is not None and row["event"] == "arm_summary"
                 and row["completed"] is True and _same(row["steps"], SEARCH_STEPS)
                 and _same(row["attempts"], len(attempts))
                 and all(_same(row[k], counts[k]) for k in ("model_responses", "model_accepts", "fallbacks")),
                 "Completed arm lacks 200 evaluated slots or a matching arm summary.")
        row = next(rows, None)
    if row is not None and row["event"] == "arm_execution_finished":
        _require(receipt["status"] != "not_started"
                 and _same(_without(row, "event", "task", "arm", "seed"), _without(receipt, "pairing")),
                 "Arm execution closure disagrees with its disposition.")
        row = next(rows, None)
    else:
        _require(started is None, "Started arm lacks its execution closure.")
    _require(row is not None and row["event"] == "arm_finished"
             and _same(_without(row, "event", "task", "arm", "seed"), receipt)
             and _same(receipt["http_attempts_logged"], len(attempts))
             and _same(receipt["search_records_logged"], len(search))
             and (latest is None or latest <= ended) and next(rows, None) is None,
             "Arm lacks a terminal receipt matching its records and the collection journal.")
    elapsed = (ended - _utc(started)).total_seconds() if started is not None else None
    return initialization, search, attempts, elapsed


def _check_attempt(row, latest):
    started, ended = _utc(row["started_at_utc"]), _utc(row["ended_at_utc"])
    responded, valid = row["model_response"], row["schema_valid"]
    _require("transport" not in row and not str(row["schema_status"]).startswith("stub_"),
             "Stub attempts are not permitted in a live seal.")
    _require(latest <= started <= ended and row["pause_reason"] is None
             and row["reasoning_content_present"] is False
             and (row["reasoning_tokens"] is None or _same(row["reasoning_tokens"], 0))
             and type(responded) is bool and type(valid) is bool
             and type(row["usage_available"]) is bool
             and row["fingerprint_check"] in ("missing", "first_observed", "unchanged")
             and (row["system_fingerprint"] is None) == (row["fingerprint_check"] == "missing"),
             "Paused, malformed, or non-protocol API attempt.")
    if responded:
        model = {ALIAS: "alias_only", RELEASE.casefold(): "expected_release"}
        _require(model.get(row["model"].casefold()) == row["model_check"]
                 and row["model_check"] in model.values() and type(row["http_status"]) is int
                 and 200 <= row["http_status"] < 300, "Unexpected live model or HTTP status.")
    _require(valid == (responded and row["schema_status"] == "valid" and row["finish_reason"] == "stop"),
             "Invalid recorded schema acceptance.")
    return ended


def _settle_bundle(bundle, archive_name, archive_digest):
    manifest = _object(bundle.read(MANIFEST))
    _require(manifest["protocol"] == PROTOCOL and manifest["status"] == "frozen"
             and manifest["mode"] == "collect" and manifest["stub_scenario"] is None,
             "Only a frozen, non-stub v4 collection is supported.")
    result = _object(bundle.read(RESULT))
    _require(_same(result, _object(bundle.read(SUMMARY))), "Batch result and collection summary disagree.")
    begin, end = _settle_collection(result, _rows(bundle.read(JOURNAL)), manifest["sequences"])
    audit = bundle.audit
    _require(audit["status"] == "passed" and audit["collection_revision"] == manifest["revision"]
             and audit["registration_url"] == manifest["registration_url"]
             and audit["collection_finished_utc"] == end["at_utc"]
             and _utc(audit["frozen_at_utc"]) >= _utc(end["at_utc"])
             and audit["protocol_sha256"] == manifest["protocol_sha256"] == bundle.digests[PROTOCOL_FILE]
             and audit["technical_evidence_sha256"] == manifest["technical_evidence"]["archive_sha256"]
             == bundle.digests[EVIDENCE_FILE], "Freeze audit provenance disagrees with the collection.")

    mapping_files = [name for name in bundle.digests if re.fullmatch(
        r"batch/deepseek-pricing-\d{8}T\d{6}\.\d{6}Z\.json", name
    )]
    _require(len(mapping_files) == 1, "Expected exactly one dated pricing snapshot.")
    mapping_file = mapping_files[0]
    html_file = mapping_file.removesuffix(".json") + ".html"
    mapping = _object(bundle.read(mapping_file))
    fetched = _utc(mapping["fetched_at_utc"])
    _require(mapping["verified"] is True and mapping["alias"] == ALIAS and mapping["release"] == RELEASE
             and mapping["url"] == PRICING_URL and mapping["html_file"] == Path(html_file).name
             and mapping["sha256"] == bundle.digests[html_file]
             and mapping_file == f"batch/deepseek-pricing-{fetched.strftime('%Y%m%dT%H%M%S.%fZ')}.json"
             and _utc(manifest["batch_started_utc"]) <= fetched <= _utc(begin["at_utc"]),
             "Pricing evidence does not match the live release, schedule, or seal.")
    html = bundle.read(html_file)

    base = {MANIFEST, RESULT, SUMMARY, JOURNAL, PROTOCOL_FILE, EVIDENCE_FILE, FREEZER_FILE,
            mapping_file, html_file}
    arm_files = {
        COLLECTION + info["log"] for entry in result["tasks"].values()
        for receipt in entry["sets"] for info in receipt["arms"].values()
    }
    _require(bundle.digests.keys() == base | arm_files, "ZIP inventory disagrees with the settled run ledger.")
    for name in (PROTOCOL_FILE, EVIDENCE_FILE, FREEZER_FILE):
        bundle.verify(name)
    # Finish verifying every receipt and arm member before calculating any endpoint.
    fingerprints = set()
    for task, entry in result["tasks"].items():
        for receipt in entry["sets"]:
            for arm, info in receipt["arms"].items():
                _, _, attempts, _ = _arm_records(
                    bundle.read(COLLECTION + info["log"]), task, receipt["seed"], arm, info,
                    receipt["initial_check"]["digests"].get(arm),
                )
                fingerprints.update(row["system_fingerprint"] for row in attempts
                                    if row["system_fingerprint"] is not None)
    _require(len(fingerprints) <= 1
             and ("distinct_backend_fingerprints" not in audit
                  or _same(audit["distinct_backend_fingerprints"], len(fingerprints))),
             "Backend fingerprints changed or disagree with the freeze audit.")
    provenance = {
        "archive": archive_name,
        "archive_sha256": archive_digest,
        "freeze_audit_sha256": _sha(bundle.audit_raw),
        "inventory_sha256": _sha(bundle.inventory_raw),
        "collection_manifest_sha256": bundle.digests[MANIFEST],
        "collection_summary_sha256": bundle.digests[SUMMARY],
        "collection_journal_sha256": bundle.digests[JOURNAL],
        "protocol_sha256": bundle.digests[PROTOCOL_FILE],
        "technical_evidence_sha256": bundle.digests[EVIDENCE_FILE],
        "freezer_sha256": bundle.digests[FREEZER_FILE],
        "collection_revision": manifest["revision"],
        "collection_environment": manifest["environment"],
        "registration_url": manifest["registration_url"],
        "collection_finished_utc": end["at_utc"],
        "frozen_at_utc": audit["frozen_at_utc"],
        "pricing": mapping,
    }
    return result, html, provenance


def analyze_archive(archive_path, sidecar_path):
    """Verify both seals, settle pairs, then replay only retained runs."""
    from scripts import deepseek_selector_v4_stats as stats

    stats.check_versions()
    expected = _checksums(sidecar_path.read_bytes())
    _require(expected.keys() == {archive_path.name}, "Sidecar must name exactly the supplied ZIP.")
    with archive_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        _require(digest == expected[archive_path.name], "Archive SHA-256 does not match the sidecar.")
        stream.seek(0)
        with ZipFile(stream) as archive:
            bundle = _Bundle(archive)
            result, pricing_html, provenance = _settle_bundle(bundle, archive_path.name, digest)

            from scripts import deepseek_selector_v4_behavior as behavior_analysis

            source_paths = [Path(name) for name in (__file__, stats.__file__, behavior_analysis.__file__)]
            provenance["analysis_source_sha256"] = {
                f"scripts/{path.name}": _sha(path.read_bytes()) for path in source_paths
            }
            tariff = behavior_analysis.parse_tariff(pricing_html)
            runs = {task: {} for task in ARMS}
            behavior = {task: {} for task in ARMS}
            excluded_resources = {task: {} for task in ARMS}
            for task, entry in result["tasks"].items():
                for receipt in entry["sets"]:
                    seed = receipt["seed"]
                    retained = receipt["status"] == "complete"
                    if retained:
                        runs[task][seed], behavior[task][seed] = {}, {}
                    else:
                        excluded_resources[task][seed] = {}
                    for arm, info in receipt["arms"].items():
                        initial, search, attempts, elapsed = _arm_records(
                            bundle.read(COLLECTION + info["log"]), task, seed, arm, info,
                            receipt["initial_check"]["digests"].get(arm),
                        )
                        if retained:
                            runs[task][seed][arm] = stats.reconstruct_run(initial, search, task)
                            behavior[task][seed][arm] = behavior_analysis.describe_run(
                                initial, search, attempts, task=task, arm=arm,
                                elapsed_seconds=elapsed, tariff=tariff,
                            )
                        else:
                            excluded_resources[task][seed][arm] = {
                                "wall_seconds": elapsed,
                                "resources": behavior_analysis.summarize_resources(attempts, tariff),
                            }
    return {
        **stats.analyze_tasks(runs),
        "provenance": provenance,
        "collection": result,
        "behavior": behavior,
        "excluded_resources": excluded_resources,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--archive", required=True, type=Path, help="sealed collection ZIP")
    parser.add_argument("--sidecar", required=True, type=Path, help="outer SHA256SUMS naming the ZIP")
    parser.add_argument("--output", required=True, type=Path, help="new report JSON file")
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        parser.exit(2, "Analysis output already exists; refusing to overwrite.\n")
    try:
        report = analyze_archive(args.archive, args.sidecar)
        raw = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as file:
            file.write(raw)
    except (OSError, ValueError, BadZipFile, RuntimeError, TypeError, KeyError, AttributeError) as exc:
        parser.exit(2, f"Sealed analysis failed: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
