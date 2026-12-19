"""Reproduce descriptive archive diagnostics from the Phase 4 release.

The compact traces do not record repair or playability. The optional
Sokoban diagnostic replays only the deterministic, no-LLM initialization
using the pinned evaluator, checks it against the saved initialization,
and subtracts its exact counters from the full-run summaries.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

if __package__:
    from . import confirmatory_descriptives as report
else:
    import confirmatory_descriptives as report


TRACE_FIELDS = ("qd_score", "filled_cells", "mean_best_fitness")
REUSED_ARMS = {"B-llm", "C-static"}


def seed_order(arm_runs):
    return tuple(summary["seed"] for _, summary in arm_runs)


def read_trace(directory):
    with (directory / "archive_trace.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def mean_auc(values):
    return float(np.mean(np.trapezoid(values, axis=-1) / (values.shape[-1] - 1)))


def read_archive_traces(runs):
    data = {}
    for arm, arm_runs in runs.items():
        if arm in REUSED_ARMS:
            continue
        traces = []
        for directory, summary in arm_runs:
            rows = read_trace(directory)
            floor = summary["floor_random"]
            horizon = summary["search_horizon"]
            if [r["proposals"] for r in rows] != list(range(1, floor + horizon + 1)):
                raise ValueError(f"{arm}: expected one trace row per proposal")
            trace = np.array([[r[key] for key in TRACE_FIELDS] for r in rows[floor:]], dtype=float)
            qd, occupied, fitness = trace.T
            if (
                np.any(occupied <= 0)
                or not np.allclose(qd, occupied * fitness, rtol=0, atol=1e-8)
                or not np.allclose(trace[-1], [summary[key] for key in TRACE_FIELDS], rtol=0, atol=1e-8)
                or not np.isclose(mean_auc(qd), summary[report.AUC], rtol=0, atol=1e-6)
            ):
                raise ValueError(f"{arm}: archive trace and saved outcomes disagree")
            traces.append(trace)
        data[arm] = (seed_order(arm_runs), np.array(traces))
    for arm in REUSED_ARMS & runs.keys():
        copies = runs[arm]
        reference = runs[report.REFERENCE]
        if seed_order(copies) != seed_order(reference):
            raise ValueError(f"{arm}: seed order differs from shared reference")
        for (copy, summary), (original, _) in zip(copies, reference, strict=True):
            if read_trace(copy) != read_trace(original):
                raise ValueError(f"{arm}: trace differs from shared reference at seed {summary['seed']}")
        data[arm] = data[report.REFERENCE]
    return data


def split_archive_difference(left, right, *, contrast):
    """Split a paired difference in QD-score into two additive terms."""
    left_seeds, left_traces = left
    right_seeds, right_traces = right
    if left_seeds != right_seeds:
        raise ValueError(f"{contrast}: seed order differs")
    q_a, n_a, f_a = np.moveaxis(left_traces, -1, 0)
    q_b, n_b, f_b = np.moveaxis(right_traces, -1, 0)
    occupancy = (n_a - n_b) * (f_a + f_b) / 2
    mean_fitness = (f_a - f_b) * (n_a + n_b) / 2
    if not np.allclose(occupancy + mean_fitness, q_a - q_b, rtol=0, atol=1e-8):
        raise ValueError("QD-score difference does not equal the sum of its components")
    return {
        "auc_occupancy_term": mean_auc(occupancy),
        "auc_mean_fitness_term": mean_auc(mean_fitness),
        "terminal_occupancy_term": float(occupancy[:, -1].mean()),
        "terminal_mean_fitness_term": float(mean_fitness[:, -1].mean()),
    }


def repair_total(summary):
    """Recover the integer count from the runner's stored per-proposal mean."""
    total = summary["mean_tiles_changed_by_repair"] * summary["proposals"]
    count = round(total)
    if not np.isclose(total, count, rtol=0, atol=1e-8):
        raise ValueError("The mean repair count does not recover an integer total")
    return count


def replay_sokoban_initializations(runs, edges_path):
    from worldspace.attribution.public_loop import PublicRunConfig
    from worldspace.pcg.descriptors import load_frozen_bin_edges
    from worldspace.pcg.env import BenchmarkPcgEnv
    from worldspace.pcg.runner import run_pcg_sokoban_qd
    from worldspace.pcg.spec import SOKOBAN_V0

    edges = load_frozen_bin_edges(edges_path)
    floors = {}
    with tempfile.TemporaryDirectory(prefix="sokoban-initialization-") as tmp:
        for directory, saved in runs[report.REFERENCE]:
            seed = saved["seed"]
            n = saved["floor_random"]
            output = Path(tmp) / str(seed)
            replay = run_pcg_sokoban_qd(
                BenchmarkPcgEnv(SOKOBAN_V0.problem_name, seed=seed),
                edges,
                PublicRunConfig(
                    seed=seed, generator="random", selector="uniform_frontier",
                    repair_kind=saved["repair"], floor_random=n, search_horizon=0,
                ),
                output_dir=output,
            ).summary
            actual_rows = read_trace(output)
            saved_rows = read_trace(directory)[:n]
            if (
                replay["initial_archive_hash"] != saved["initial_archive_hash"]
                or replay["proposals"] != n
                or replay["valid_proposals"] != n
                or actual_rows != saved_rows
            ):
                raise ValueError(f"Sokoban seed {seed}: replay did not match the saved initialization")
            floors[seed] = {
                "rows": saved_rows,
                "repair": saved["repair"],
                "playable": replay["playable"],
                "tiles_changed": repair_total(replay),
                "archive_hash": replay["initial_archive_hash"],
            }
    return floors


def subtract_sokoban_initializations(arm_runs, floors):
    """Subtract matched initialization counters, not an estimated random baseline."""
    proposals = playable = tiles = 0
    for directory, summary in arm_runs:
        floor = floors[summary["seed"]]
        n_init = summary["floor_random"]
        if (
            summary["initial_archive_hash"] != floor["archive_hash"]
            or summary["repair"] != floor["repair"]
            or read_trace(directory)[:n_init] != floor["rows"]
            or summary["valid_proposals"] != summary["proposals"]
        ):
            raise ValueError(f"{directory.name}: run does not match the replayed valid initialization")
        n = summary["proposals"] - n_init
        p = summary["playable"] - floor["playable"]
        t = repair_total(summary) - floor["tiles_changed"]
        if n <= 0 or not 0 <= p <= n or not 0 <= t <= 25 * n:
            raise ValueError("Invalid search counters after excluding initialization")
        proposals += n
        playable += p
        tiles += t
    return {
        "mean_tiles_changed_by_repair": tiles / proposals,
        "tiles_changed_by_repair": tiles,
        "playable_proposals": playable,
        "total_proposals": proposals,
    }


def describe_task(runs, domain, *, sokoban_edges=None):
    data = read_archive_traces(runs)
    results = {
        "contrasts": {
            name: split_archive_difference(data[left], data[right], contrast=name)
            for name, (left, right) in report.CONTRASTS.items()
        },
        "mean_terminal_occupied_cells": {
            arm: float(trace[:, -1, 1].mean())
            for arm, (_, trace) in data.items()
            if arm not in REUSED_ARMS
        },
        "max_search_occupied_cells": int(max(trace[:, :, 1].max() for _, trace in data.values())),
    }
    if domain == "pcg_sokoban" and sokoban_edges is not None:
        floors = replay_sokoban_initializations(runs, sokoban_edges)
        results["generator_repair_and_playability_search_only"] = {
            arm: subtract_sokoban_initializations(runs[arm], floors)
            for arm in (report.REFERENCE, "B-genetic", "B-random")
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Local Phase 4 release directory")
    parser.add_argument("--sokoban-edges", type=Path, help="Frozen Sokoban grid for initialization replay")
    parser.add_argument("--output", type=Path, help="Write the JSON report here instead of stdout")
    args = parser.parse_args()
    if args.output is not None and args.output.resolve().is_relative_to(args.release.resolve()):
        parser.error("--output must be outside the frozen Phase 4 release")
    manifests = sorted(args.release.glob("studies/confirmatory-*/F-*_manifest_freeze.json"))
    if len(manifests) != 6:
        raise ValueError("Expected the six confirmatory manifest freezes")
    result = {
        "source_manifest_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in manifests},
        "numpy_version": np.__version__,
    }
    if args.sokoban_edges is not None:
        result["sokoban_grid_sha256"] = hashlib.sha256(args.sokoban_edges.read_bytes()).hexdigest()
    result.update({
        domain: describe_task(
            report.load_runs(args.release, domain, short), domain, sokoban_edges=args.sokoban_edges
        )
        for domain, (short, _) in report.DOMAINS.items()
    })
    serialized = json.dumps(result, indent=2)
    if args.output is None:
        print(serialized)
    else:
        args.output.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
