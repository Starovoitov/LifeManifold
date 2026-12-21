#!/usr/bin/env python3
"""Run the v4 collection driver with offline stubs or explicitly approved live inputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.deepseek_selector_api import CollectionPause, DeepSeekClient, Proposal, fetch_mapping
from scripts.deepseek_selector_manifest import build_manifest, registration_url, validate_evidence
from scripts.run_deepseek_selector_check import NAS_DIR, TASK_NAMES, canonical, dump, need, utc_now
from worldspace.selector_followup.collection import run_collection
from worldspace.selector_followup.tasks import load_tasks

TARGET = 20
PLANNED = tuple(range(305001, 305021))
RESERVES = tuple(range(305021, 305026))
STUB_PLANNED = tuple(range(305951, 305971))
STUB_RESERVES = tuple(range(305971, 305976))
SCENARIOS = ("baseline", "recovery", "pause")


def stub_factory(scenario):
    """Return fake model outcomes; never instantiate an HTTP client."""
    need(scenario in SCENARIOS, "unknown stub scenario")

    def proposal_for(task, seed, arm):
        step = 0

        def propose(name, parent, log):
            nonlocal step
            need(name == task, "stub received the wrong task")
            step += 1
            abort = scenario == "recovery" and (
                (task, seed, arm, step) == ("nas", STUB_PLANNED[0], "D-U", 3)
                or (task == "binary" and seed in STUB_PLANNED[:6] and arm == "D-M" and step == 2)
            )
            fallback = (scenario == "recovery" and (task, seed, arm, step) ==
                        ("nas", STUB_PLANNED[1], "D-M", 2))
            pause = (scenario == "pause" and (task, seed, arm, step) ==
                     ("nas", STUB_PLANNED[0], "D-U", 2))
            count = 3 if abort or fallback else 1
            status = ("stub_no_model_response" if abort else
                      "stub_invalid_genotype" if fallback else
                      "stub_collection_pause" if pause else "stub_valid")
            pause_reason = "stub release discrepancy" if pause else None
            for attempt in range(1, count + 1):
                moment = utc_now()
                log({
                    "attempt": attempt, "transport": "stub", "schema_status": status,
                    "model_response": not abort, "schema_valid": not (abort or fallback or pause),
                    "started_at_utc": moment, "ended_at_utc": moment, "http_status": None,
                    "usage_available": False, "pause_reason": pause_reason,
                })
            if pause:
                raise CollectionPause(pause_reason)
            if abort:
                return Proposal(None, None, count, 0)
            if fallback:
                return Proposal(None, None, count, count)
            return Proposal(parent, parent, 1, 1)

        return propose

    return proposal_for


def sequences(planned, reserves):
    return {name: {"planned": list(planned), "reserves": list(reserves),
                   "complete_sets_target": TARGET} for name in TASK_NAMES}


def execute(args):
    stub = args.mode == "stub"
    planned, reserves = (STUB_PLANNED, STUB_RESERVES) if stub else (PLANNED, RESERVES)
    target_url = None
    evidence = None
    key = ""
    if not stub:
        target_url = registration_url(args.registration_url)
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        need(bool(key) and all(33 <= ord(char) <= 126 for char in key),
             "a usable DEEPSEEK_API_KEY is required for live collection")
    manifest = build_manifest(args.nas_table, args.nas_grid, mode=args.mode,
                              sequences=sequences(planned, reserves))
    tasks = load_tasks(args.nas_table, args.nas_grid)
    if not stub:
        evidence = validate_evidence(args.technical_evidence, manifest)
    args.output.mkdir()
    dump(args.output / "batch-manifest.json", {
        **manifest,
        "registration_url": target_url,
        "technical_evidence": evidence,
        "stub_scenario": args.scenario if stub else None,
        "batch_started_utc": utc_now(),
    })
    if stub:
        proposal_for = stub_factory(args.scenario)
    else:
        try:
            fetch_mapping(args.output)
        except CollectionPause as exc:
            report = {"status": "paused", "reason": str(exc), "tasks": {}}
            dump(args.output / "batch-result.json", report)
            return report
        client = DeepSeekClient(key)

        def proposal_for(_task, _seed, _arm):
            return client.propose

    report = run_collection(tasks, args.output / "collection", proposal_for,
                            planned=planned, reserves=reserves, target=TARGET)
    dump(args.output / "batch-result.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    stub = commands.add_parser("stub", help="Offline diagnostic; never contacts DeepSeek or OSF.")
    collect = commands.add_parser("collect", help="Live collection after effective registration.")
    for mode in (stub, collect):
        mode.add_argument("--nas-table", type=Path,
                          default=NAS_DIR / "nas201_compact_cifar10_valid.jsonl")
        mode.add_argument("--nas-grid", type=Path, default=NAS_DIR / "nas201_bin_edges.json")
        mode.add_argument("--output", type=Path, required=True, help="new directory, never overwritten")
    stub.add_argument("--scenario", choices=SCENARIOS, default="baseline")
    collect.add_argument("--registration-url", required=True,
                         help="operator-attested effective OSF registration URL (not a draft)")
    collect.add_argument("--technical-evidence", type=Path, required=True,
                         help="verified offline/live technical-check ZIP")
    args = parser.parse_args(argv)
    try:
        report = execute(args)
    except (ValueError, FileExistsError) as exc:
        parser.exit(2, f"{exc}\n")
    print(canonical(report))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
