"""Compute descriptive Phase 5 diagnostics using only the public Phase 4 release."""

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

# If bundled as analysis code, importing neighbors must not change the release.
sys.dont_write_bytecode = True
if __package__:
    from . import _section8_bundle as resource
    from . import archive_diagnostics as archive
    from . import confirmatory_descriptives as report
    from . import release_checksums
else:
    import _section8_bundle as resource
    import archive_diagnostics as archive
    import confirmatory_descriptives as report
    import release_checksums


QD_TOLERANCE = 1e-8
FLOOR = 20
HORIZON = 200
ARMS = tuple(dict.fromkeys((*report.BLOCK_A, *report.GENERATOR_ALLOCATION)))
ALLOCATION_ARMS = ("C-static", report.GENERATOR_ALLOCATION[-1])
FAMILY_ARMS = {
    "A": report.BLOCK_A,
    "B": ("B-llm", *report.GENERATOR_ALLOCATION[1:3]),
    "C": ALLOCATION_ARMS,
}


def validate_freezes(release, domain, short):
    hashes = {}
    for block, study in report.STUDIES.items():
        study_id = f"confirmatory-{domain}-{study}"
        family = f"F-{block}-{short}"
        path = release / "studies" / study_id / resource.STUDY_FREEZES[study_id]
        raw = path.read_bytes()
        freeze = json.loads(raw)
        expected = {(arm, seed) for arm in FAMILY_ARMS[block] for seed in report.SEEDS}
        entries = freeze["runs"]
        if (
            freeze["pre_inspection"] is not True
            or freeze["family_id"] != family
            or freeze["study_id"] != study_id
            or len(entries) != freeze["n_runs"] or len(entries) != len(expected)
            or {(row["arm_id"], row["seed"]) for row in entries} != expected
        ):
            raise ValueError(f"{family}: unexpected frozen arm/seed design")
        for row in entries:
            arm, seed, run_id = row["arm_id"], row["seed"], row["run_id"]
            if (
                type(seed) is not int
                or Path(run_id).name != run_id
                or not run_id.startswith(f"{study_id}__{arm}__seed-{seed}__")
                or row.get("reused_from") != (report.REFERENCE if arm in resource.REUSED_ARMS else None)
            ):
                raise ValueError(f"{family}/{arm} seed {seed}: invalid frozen run identity or reuse")
        hashes[family] = hashlib.sha256(raw).hexdigest()
    return hashes


def close(left, right, tolerance=QD_TOLERANCE):
    return math.isclose(left, right, rel_tol=0, abs_tol=tolerance)


def trace_metrics(rows, summary, *, context):
    """Validate one single-insertion-per-proposal trace; describe search, not its floor."""
    n_cells = summary["n_cells"]
    if (
        summary["floor_random"] != FLOOR or summary.get("floor_genetic", 0) != 0
        or summary["search_horizon"] != HORIZON or len(rows) != FLOOR + HORIZON
        or type(n_cells) is not int or n_cells <= 0
    ):
        raise ValueError(f"{context}: unexpected floor, horizon, or archive size")
    previous_filled = previous_calls = 0
    previous_score = 0.0
    occupancy, scores, improvements = [], [], []
    for index, row in enumerate(rows, start=1):
        counts = [row[key] for key in ("proposals", "evaluations", "filled_cells", "llm_calls_completed")]
        proposals, evaluations, filled, calls = counts
        score, fitness = row[report.QD], row["mean_best_fitness"]
        change = score - previous_score
        if (
            any(type(value) is not int for value in counts)
            or proposals != index or evaluations != index
            or not 0 <= filled <= n_cells or filled - previous_filled not in (0, 1)
            or calls - previous_calls not in (0, 1) or (index <= FLOOR and calls != 0)
            or not close(row["coverage"], filled / n_cells)
            or not math.isfinite(score)
            or (filled == 0 and (fitness is not None or score != 0))
            or (filled > 0 and (fitness is None or not close(score, filled * fitness)))
            or (filled == previous_filled and change < -QD_TOLERANCE)
        ):
            raise ValueError(f"{context}: invalid trace at proposal {index}")
        # Compare proposal 21 to the final floor state at 20, and so on.
        if index > FLOOR and filled == previous_filled and change > QD_TOLERANCE:
            improvements.append(change)
        occupancy.append(filled)
        scores.append(score)
        previous_filled, previous_calls, previous_score = filled, calls, score
    last = rows[-1]
    exact_keys = ("proposals", "evaluations", "filled_cells", "llm_calls_completed")
    if (
        any(last[key] != summary[key] for key in exact_keys)
        or any(not close(last[key], summary[key]) for key in (report.QD, "mean_best_fitness", "coverage"))
        or not close(resource.search_curve_auc(scores, FLOOR), summary[report.AUC], resource.AUC_TOLERANCE)
    ):
        raise ValueError(f"{context}: trace differs from frozen summary")
    return {
        "occupied_cell_auc": resource.search_curve_auc(occupancy, FLOOR),
        "improvements": len(improvements),
        "qd_gain": math.fsum(improvements),
    }


def describe_task(runs, domain):
    seeds = sorted(report.SEEDS)
    reference = {}
    by_arm = {}
    call_counts = {}
    for arm in (*ARMS, "B-llm", "C-static"):
        arm_runs = runs[arm]
        if list(archive.seed_order(arm_runs)) != seeds:
            raise ValueError(f"{domain}/{arm}: unexpected seed order")
        by_arm[arm], call_counts[arm] = {}, {}
        for directory, summary in arm_runs:
            seed = summary["seed"]
            context = f"{domain}/{arm} seed {seed}"
            if summary["domain"] != domain:
                raise ValueError(f"{context}: summary domain differs from study")
            rows = archive.read_trace(directory)
            if arm == report.REFERENCE:
                reference[seed] = rows
            elif rows[:FLOOR] != reference[seed][:FLOOR]:
                raise ValueError(f"{context}: initialization trace differs from shared reference")
            if arm in resource.REUSED_ARMS and rows != reference[seed]:
                raise ValueError(f"{context}: reused trace differs from shared reference")
            by_arm[arm][seed] = trace_metrics(rows, summary, context=context)
            calls, attempts, fallbacks, forfeited = (
                summary[key] for key in (
                    "llm_calls_completed", "llm_calls_attempted", "fallbacks", "llm_calls_forfeited"
                )
            )
            if (
                any(type(value) is not int or value < 0 for value in (calls, attempts, fallbacks, forfeited))
                or attempts != calls + fallbacks
                or attempts + forfeited != (0 if arm in FAMILY_ARMS["B"][1:] else HORIZON)
                or (arm == ALLOCATION_ARMS[0] and calls != HORIZON)
            ):
                raise ValueError(f"{context}: invalid completed-call accounting")
            call_counts[arm][seed] = calls

    contrasts = {}
    for name, (left, right) in report.CONTRASTS.items():
        differences = [
            by_arm[left][seed]["occupied_cell_auc"] - by_arm[right][seed]["occupied_cell_auc"]
            for seed in seeds
        ]
        contrasts[name] = {
            "left_arm": left,
            "right_arm": right,
            "mean_difference": statistics.mean(differences),
            "median_difference": statistics.median(differences),
            "positive_differences": sum(delta > 0 for delta in differences),
            "zero_differences": sum(delta == 0 for delta in differences),
            "differences_by_seed": differences,
        }

    return {
        "mean_occupied_cell_auc_by_arm": {
            arm: statistics.mean(run["occupied_cell_auc"] for run in by_arm[arm].values())
            for arm in ARMS
        },
        "occupied_cell_auc_contrasts": contrasts,
        "strict_existing_cell_improvements_by_arm": {
            arm: {
                "mean_count_per_run": statistics.mean(run["improvements"] for run in by_arm[arm].values()),
                "total_qd_gain": math.fsum(run["qd_gain"] for run in by_arm[arm].values()),
                "mean_qd_gain_per_run": statistics.mean(run["qd_gain"] for run in by_arm[arm].values()),
            }
            for arm in ARMS
        },
        "allocation_completed_calls_by_seed": [
            {"seed": seed, **{arm: call_counts[arm][seed] for arm in ALLOCATION_ARMS}}
            for seed in seeds
        ],
        "allocation_completed_calls_sorted": {
            arm: sorted(call_counts[arm].values()) for arm in ALLOCATION_ARMS
        },
    }


def build_report(release):
    release_checksums.verify(release)
    hashes, domains = {}, {}
    for domain, (short, _) in report.DOMAINS.items():
        hashes.update(validate_freezes(release, domain, short))
        domains[domain] = describe_task(report.load_runs(release, domain, short), domain)
    return {
        "schema_version": 1,
        "descriptive_only": True,
        "seed_order": sorted(report.SEEDS),
        "occupied_cell_auc": {
            "first_proposal": FLOOR + 1,
            "last_proposal": FLOOR + HORIZON,
            "trapezoid_divisor": HORIZON - 1,
        },
        "strict_existing_cell_improvement": {
            "first_baseline_proposal": FLOOR,
            "required_delta_filled_cells": 0,
            "exclusive_minimum_delta_qd": QD_TOLERANCE,
        },
        "reused_from": {arm: report.REFERENCE for arm in sorted(resource.REUSED_ARMS)},
        "source_manifest_sha256": hashes,
        "domains": domains,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Local public Phase 4 release directory")
    parser.add_argument("--output", type=Path, help="Create a new JSON file outside the release")
    args = parser.parse_args()
    try:
        release = args.release.resolve(strict=True)
        output = args.output.resolve() if args.output is not None else None
        if output is not None and output.is_relative_to(release):
            parser.error("--output must be outside the frozen Phase 4 release")
        body = json.dumps(build_report(release), indent=2, allow_nan=False) + "\n"
        if output is None:
            sys.stdout.write(body)
        else:
            with output.open("x", encoding="utf-8") as handle:
                handle.write(body)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
