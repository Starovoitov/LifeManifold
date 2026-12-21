#!/usr/bin/env python3
"""Prepare offline v4 evidence or run only the sealed 40-slot technical check."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from threading import Event

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.probe_deepseek_selector import TASKS as PROBE_TASKS

PROTOCOL = "qd-deepseek-selector-v4"
SEED = 305901
SLOTS = 20
MIN_VALID = 19
PCG_COMMIT = "cd0f55b26c412a26e8797193e5417f5e651cf6cd"
NAS_TABLE_DIGEST = "6a0d9d1acd6aa939991af757082fdf188156b065fb96c267bbe70ca7f1b5f411"
NAS_DIR = ROOT / "artifacts/controlled_attribution/nas201"
TASK_NAMES = ("nas", "binary")
PORTABLE_SOURCES = (
    "scripts/run_deepseek_selector_check.py",
    "scripts/deepseek_selector_api.py",
    "scripts/probe_deepseek_selector.py",
    "prompts/nas201_llm_emitter_system.txt",
    "prompts/nas201_llm_emitter_user.txt",
    "prompts/pcg_binary_llm_emitter_system.txt",
    "prompts/pcg_binary_llm_emitter_user.txt",
)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    with path.open("x", encoding="utf-8") as file:
        file.write(canonical(obj) + "\n")


@contextmanager
def ledger(path):
    with path.open("x", encoding="utf-8") as file:
        def append(record):
            file.write(canonical(record) + "\n")
            file.flush()
        yield append


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def request_config():
    from scripts.deepseek_selector_api import ENDPOINT, EXPECTED_RELEASE, build_payload

    configurations = []
    for name in TASK_NAMES:
        payload = build_payload(name, PROBE_TASKS[name][1])
        del payload["messages"]
        configurations.append(payload)
    need(configurations[0] == configurations[1], "the two task request settings differ")
    return {"endpoint": ENDPOINT, "expected_release": EXPECTED_RELEASE, **configurations[0]}


def environments():
    from importlib.metadata import distribution, version

    installed = {"python": platform.python_version()}
    for package in ("numpy", "scipy", "pcg-benchmark", "pydantic"):
        installed[package] = version(package)
    pcg = distribution("pcg-benchmark")
    installed["pcg_revision"] = json.loads(pcg.read_text("direct_url.json") or "{}").get(
        "vcs_info", {}
    ).get("commit_id")
    expected = {"python": "3.12.3", "numpy": "2.5.5", "scipy": "1.18.1",
                "pcg-benchmark": "0.1.0", "pcg_revision": PCG_COMMIT}
    for name, value in expected.items():
        need(installed[name] == value, f"pinned {name} is required ({value})")
    return installed


def geometry(task, fixtures, binary_bin):
    report = {}
    for name, genotype in fixtures.items():
        cell, fitness, (log_path, fraction) = task.evaluate(genotype)
        open_tiles = sum(row.count("1") for row in genotype["rows"])
        length = round(math.expm1(log_path))
        need(math.isfinite(fitness) and 0 <= fitness <= 1, "invalid Binary fitness")
        need(math.isclose(fraction, open_tiles / 196, abs_tol=1e-12),
             "Binary evaluator did not preserve open tile count")
        need(math.isclose(log_path, math.log1p(length), abs_tol=1e-12)
             and 0 <= length <= max(0, open_tiles - 1), "invalid Binary path length")
        if open_tiles <= 1:
            need(length == 0, "wall-only and lone tile must have zero path length")
        i, j = binary_bin((log_path, fraction))
        need(cell == 10 * i + j, "wrong Binary row-major indexing")
        report[name] = dict(open_tiles=open_tiles, path_length=length, fitness=fitness,
                            cell=cell)
    need(len(report) == 6, "six Binary geometry fixtures required")
    need(binary_bin((-1.0, -0.5)) == (0, 0), "Binary lower clamp failed")
    need(binary_bin((math.log1p(196), 1.0)) == (9, 9), "Binary upper endpoint failed")
    need(binary_bin((math.log1p(196) + 1, 1.5)) == (9, 9), "Binary upper clamp failed")
    return report


def dispatch_pair(arms, launch, log):
    """Reserve two worker slots before submitting the ordered pair."""
    need(set(arms) == {"D-U", "D-M"} and len(arms) == 2, "wrong DeepSeek pair")
    gate = Event()
    entered = Event()

    def run(arm, rank):
        gate.wait()
        if rank:
            entered.wait()
        try:
            log({"event": "arm_started", "arm": arm, "rank": rank, "utc": utc_now()})
        finally:
            if not rank:
                entered.set()
        return launch(arm)

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            futures = [pool.submit(run, arm, rank) for rank, arm in enumerate(arms)]
        finally:
            gate.set()
        return [future.result() for future in futures]


def check_auc_trace(initial_qd, proposals):
    """Verify the logged increments reconstruct the normalized primary AUC."""
    need(len(proposals) == 200 and [row["step"] for row in proposals] == list(range(1, 201)),
         "search trace must contain the 200 post-proposal points in order")
    scores = [row["qd_score"] for row in proposals]
    new = [row["gain_new"] for row in proposals]
    replace = [row["gain_replacement"] for row in proposals]
    for index, observed in enumerate(scores, 1):
        need(math.isclose(observed, math.fsum([initial_qd, *new[:index], *replace[:index]]),
                          rel_tol=0, abs_tol=1e-9), "QD trace does not match logged gains")
    auc = math.fsum([0.5 * scores[0], *scores[1:-1], 0.5 * scores[-1]]) / 199
    weights = [1.0, *((200.5 - step) / 199 for step in range(2, 201))]
    contributions = tuple(math.fsum(weight * gain for weight, gain in
                                    zip(weights, component, strict=True))
                          for component in (new, replace))
    need(math.isclose(auc, math.fsum((initial_qd, *contributions)), rel_tol=0, abs_tol=1e-9),
         "run-level AUC failed decomposition check")
    return auc, *contributions


def interaction(components):
    return (components["D-U"] - components["G-U"]) - (components["D-M"] - components["G-M"])


def prepare(args):
    from scripts.deepseek_selector_api import Proposal
    from worldspace.selector_followup.search import initialize, initial_digest, run_stubbed_arm
    from worldspace.selector_followup.tasks import binary_bin, binary_fixtures, load_tasks

    versions = environments()
    need(sha(args.nas_table) == NAS_TABLE_DIGEST, "wrong frozen NAS table digest")
    revision = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    need(not subprocess.check_output(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"]
    ), "commit the launcher before sealing the preparation manifest")
    tasks = load_tasks(args.nas_table, args.nas_grid)
    args.output.mkdir()

    manifest = {
        "protocol": PROTOCOL, "created_utc": utc_now(), "revision": revision,
        "offline_environment": versions, "request": request_config(),
        "nas_table_sha256": sha(args.nas_table), "nas_grid_sha256": sha(args.nas_grid),
        "nas_metadata_sha256": sha(args.nas_table.with_suffix(".meta.json")),
        "environment_lock_sha256": sha(ROOT / "scripts/requirements-phase4-linux-py312.lock"),
        "binary_grid": {"resolution": 10, "bounds": [[0, math.log1p(196)], [0, 1]],
                        "row_major": True},
        "portable_files": {name: sha(ROOT / name) for name in PORTABLE_SOURCES},
    }
    manifest["binary_grid_sha256"] = hashlib.sha256(
        canonical(manifest["binary_grid"]).encode("utf-8")
    ).hexdigest()

    def stub(task, parent, log):
        log({"status": "stub", "schema_valid": True, "usage_available": False,
             "started_utc": utc_now(), "ended_utc": utc_now()})
        return Proposal(candidate=parent, parsed=parent, attempts=1, model_responses=1)

    binary = tasks["binary"]
    report = {"geometry": geometry(binary, binary_fixtures(), binary_bin),
              "binary_initializer": {}, "stubbed_sets": []}
    union = set()
    for seed in range(305801, 305821):
        state = initialize(binary, seed)
        union.update(state.archive)
        report["binary_initializer"][str(seed)] = len(state.archive)
    report["binary_initial_cells_union"] = sorted(union)

    for name in TASK_NAMES:
        task = tasks[name]
        for seed in (305902, 305903):
            arms = ["D-U", "D-M", "G-U", "G-M"] + (["R-U"] if name == "nas" else [])
            states = {arm: initialize(task, seed) for arm in arms}
            digests = {arm: initial_digest(state.archive) for arm, state in states.items()}
            need(len(set(digests.values())) == 1, "stub initial archives did not match")
            folder = args.output / f"stub-{name}-{seed}"
            folder.mkdir()
            dump(folder / "initial.json",
                 {"digests": digests, "evaluations": states["D-U"].initial_records})
            pair = ("D-U", "D-M") if seed % 2 else ("D-M", "D-U")

            def launch(arm):
                with ledger(folder / f"{arm}.jsonl") as log:
                    return run_stubbed_arm(task, states[arm], arm,
                                           stub if arm.startswith("D") else None, log)

            with ledger(folder / "dispatch.jsonl") as log:
                log({"event": "pair_dispatch", "arms": pair, "utc": utc_now()})
                dispatch_pair(pair, launch, log)
            for arm in arms[2:]:
                launch(arm)
            dispatch_rows = [json.loads(line) for line in
                             (folder / "dispatch.jsonl").read_text(encoding="utf-8").splitlines()]
            need(tuple(row["arm"] for row in dispatch_rows if row["event"] == "arm_started")
                 == pair, "observed stub pair order differs from planned order")
            verified_auc = {}
            for arm in arms:
                rows = [json.loads(line) for line in
                        (folder / f"{arm}.jsonl").read_text(encoding="utf-8").splitlines()]
                proposals = [row for row in rows if row.get("event") == "proposal"]
                verified_auc[arm] = check_auc_trace(states[arm].initial_records[-1]["qd_score"],
                                                    proposals)
                need(len([row for row in rows if row.get("event") == "attempt"]) ==
                     (200 if arm.startswith("D") else 0), f"stubbed {arm} bad attempt log")
            full, new, replace = (interaction({arm: parts[i] for arm, parts in verified_auc.items()})
                                  for i in range(3))
            need(math.isclose(full, new + replace, rel_tol=0, abs_tol=1e-9),
                 "paired AUC interaction failed decomposition check")
            report["stubbed_sets"].append({"task": name, "seed": seed, "digests": digests,
                                          "pair_order": pair, "arms": arms,
                                          "auc_decomposition_verified": True})

    plan = {"protocol": PROTOCOL, "seed": SEED, "slots_per_task": SLOTS, "parents": {}}
    for name in TASK_NAMES:
        state = initialize(tasks[name], SEED)
        elites = [{"cell": cell, "parent_id": elite.id, "genotype": elite.genotype}
                  for cell, elite in sorted(state.archive.items())]
        need(bool(elites), "empty technical initializer")
        plan["parents"][name] = {
            "initial_digest": initial_digest(state.archive), "elites": elites,
        }
    dump(args.output / "technical-plan.json", plan)
    dump(args.output / "offline-check.json", report)
    manifest["plan_sha256"] = sha(args.output / "technical-plan.json")
    manifest["offline_check_sha256"] = sha(args.output / "offline-check.json")
    dump(args.output / "manifest.json", manifest)
    return {"status": "offline_passed", "output": str(args.output),
            "revision": revision, "stubbed_sets": len(report["stubbed_sets"])}


def verify_plan(folder):
    from scripts.probe_deepseek_selector import schema_valid

    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    plan_path = folder / "technical-plan.json"
    need(manifest["protocol"] == PROTOCOL, "wrong manifest protocol")
    need(manifest["request"] == request_config(), "wrong prepared request configuration")
    need(manifest["plan_sha256"] == sha(plan_path), "prepared parent plan is not intact")
    need(manifest["offline_check_sha256"] == sha(folder / "offline-check.json"),
         "prepared offline evidence is not intact")
    need(manifest["portable_files"] == {name: sha(ROOT / name) for name in PORTABLE_SOURCES},
         "launcher or exact prompt bytes changed since preparation")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    need(plan["protocol"] == PROTOCOL and plan["seed"] == SEED and
         plan["slots_per_task"] == SLOTS, "not the fixed technical-only plan")
    need(set(plan["parents"]) == set(TASK_NAMES), "plan must cover NAS and Binary")
    for name in TASK_NAMES:
        elites = plan["parents"][name]["elites"]
        cells = [elite["cell"] for elite in elites]
        need(bool(elites) and cells == sorted(set(cells)),
             "expected technical parents in ascending unique cell order")
        need(all(schema_valid(name, canonical(elite["genotype"])) for elite in elites),
             "technical parent violates the exact genotype schema")
    return manifest, plan


def run_technical(plan, client, emit):
    outcomes = {}
    for task in TASK_NAMES:
        archive = plan["parents"][task]
        elites = archive["elites"]
        valid = 0
        attempts = 0
        availability = 0
        for index in range(SLOTS):
            parent = elites[index % len(elites)]
            tags = {"task": task, "seed": SEED, "slot": index + 1,
                    "cell": parent["cell"], "parent_id": parent["parent_id"]}
            emit({"event": "slot_started", **tags, "started_utc": utc_now()})

            def attempt(row):
                nonlocal availability
                availability += int(bool(row.get("usage_available")))
                emit({**row, **tags, "event": "attempt"})

            reply = client.propose(task, parent["genotype"], attempt)
            accepted = reply.candidate is not None
            valid += accepted
            attempts += reply.attempts
            emit({**tags, "event": "slot_outcome", "ended_utc": utc_now(),
                  "schema_valid": accepted, "attempts": reply.attempts,
                  "model_responses": reply.model_responses, "fallback_applied": False})
        outcomes[task] = {"valid": valid, "slots": SLOTS, "attempts": attempts,
                          "attempts_with_usage": availability,
                          "unique_initial_elites": len(elites), "passed": valid >= MIN_VALID}
    return outcomes


def live(args):
    from scripts.deepseek_selector_api import CollectionPause, DeepSeekClient, fetch_mapping

    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    need(bool(key), "DEEPSEEK_API_KEY not set; no generation requests sent")
    manifest, plan = verify_plan(args.prepared)
    args.output.mkdir()
    dump(args.output / "live-manifest.json",
         {"protocol": PROTOCOL, "started_utc": utc_now(), "prepared_manifest": manifest,
          "live_python": platform.python_version(), "min_valid_per_task": MIN_VALID})
    try:
        fetch_mapping(args.output)
        with ledger(args.output / "technical-check.jsonl") as emit:
            outcomes = run_technical(plan, DeepSeekClient(key), emit)
    except CollectionPause as exc:
        result = {"status": "paused", "reason": str(exc)}
    else:
        result = {"status": "passed" if all(row["passed"] for row in outcomes.values())
                  else "failed_threshold", "tasks": outcomes}
    dump(args.output / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    offline = commands.add_parser("prepare", help="Run offline checks and seal technical parents.")
    offline.add_argument("--nas-table", type=Path,
                         default=NAS_DIR / "nas201_compact_cifar10_valid.jsonl")
    offline.add_argument("--nas-grid", type=Path, default=NAS_DIR / "nas201_bin_edges.json")
    offline.add_argument("--output", type=Path, required=True, help="new output directory")
    technical = commands.add_parser("technical", help="Live check; never runs search.")
    technical.add_argument("--prepared", type=Path, required=True)
    technical.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args(argv)
    try:
        result = prepare(args) if args.command == "prepare" else live(args)
    except (ValueError, FileExistsError) as exc:
        parser.exit(2, f"{exc}\n")
    print(canonical(result))
    return 0 if result["status"] in ("offline_passed", "passed") else 1


if __name__ == "__main__":
    sys.exit(main())
