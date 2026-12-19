"""Reproduce the Section 8 resource views from the frozen Phase 4 release.

Proposal-indexed AUC stays the locked endpoint. Evaluation and completed-call
curves are descriptive; no Holm tests are recomputed. Copied arms remain in
the curves but do not count toward new resource use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from itertools import groupby
from pathlib import Path

STUDY_FREEZES = {
    "confirmatory-nas201-allocation": "F-C-nas_manifest_freeze.json",
    "confirmatory-nas201-generator": "F-B-nas_manifest_freeze.json",
    "confirmatory-nas201-selector-channel": "F-A-nas_manifest_freeze.json",
    "confirmatory-pcg_sokoban-allocation": "F-C-pcg_manifest_freeze.json",
    "confirmatory-pcg_sokoban-generator": "F-B-pcg_manifest_freeze.json",
    "confirmatory-pcg_sokoban-selector-channel": "F-A-pcg_manifest_freeze.json",
    "robustness-nas201-selector-channel": "robustness_manifest_freeze.json",
    "sensitivity-nas201-occupancy": "block_d_manifest_freeze.json",
}
REUSED_ARMS = {"B-llm", "C-static"}
PRICE_TABLE = "openai-public-list-2026-09-02"
RATES = {
    "gpt-4o-mini-2024-07-18": (0.15, 0.60),
    "gpt-4o-2024-08-06": (2.50, 10.00),
}
AUC_TOLERANCE = 1e-6


def anytime_auc(values: list[float]) -> float:
    """Port the public runner's mean trapezoid on an equally spaced curve."""
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    area = 0.0
    for left, right in zip(values[:-1], values[1:]):
        area += 0.5 * (left + right)
    return area / (len(values) - 1)


def search_curve_auc(values: list[float], floor: int) -> float:
    if not 0 <= floor <= len(values):
        raise ValueError(f"floor {floor} is outside a curve with {len(values)} points")
    return anytime_auc(values[floor:])


def one_run(release: Path, study: str, entry: dict) -> dict:
    arm, seed, run_id = entry["arm_id"], entry["seed"], entry["run_id"]
    if Path(run_id).name != run_id or not run_id.startswith(f"{study}__{arm}__seed-{seed}__"):
        raise ValueError(f"invalid frozen run ID: {run_id}")
    reused_from = entry.get("reused_from")
    expected_source = "A-const-uniform" if arm in REUSED_ARMS else None
    if reused_from != expected_source:
        raise ValueError(f"unexpected reuse source in {run_id}: {reused_from}")

    directory = release / "runs" / run_id
    summary_path = directory / "nightly_run_summary.json"
    summary_bytes = summary_path.read_bytes()
    if hashlib.sha256(summary_bytes).hexdigest() != entry["summary_sha256"]:
        raise ValueError(f"summary does not match the freeze: {summary_path}")
    summary = json.loads(summary_bytes)
    if (
        not summary["completed"]
        or summary["seed"] != seed
        or summary["initial_archive_hash"] != entry["realized_archive_hash"]
    ):
        raise ValueError(f"summary is incomplete or does not identify the frozen run: {summary_path}")

    proposal = []
    evaluation = {}
    completed_calls = {}
    trace_path = directory / "archive_trace.jsonl"
    with trace_path.open(encoding="utf-8") as trace:
        for line in trace:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["proposals"] != len(proposal) + 1:
                raise ValueError(f"trace is not one row per proposal: {trace_path}")
            if row["proposals"] != row["evaluations"]:
                raise ValueError(f"proposal and evaluation counts diverge: {trace_path}")
            score = float(row["qd_score"])
            proposal.append(score)
            evaluation[row["evaluations"]] = score
            # Keep the last archive at a given call count, including after genetic slots.
            completed_calls[row["llm_calls_completed"]] = score

    calls = int(summary.get("llm_calls_completed") or 0)
    if (
        not proposal
        or len(proposal) != summary["proposals"]
        or len(evaluation) != summary["evaluations"]
        or min(completed_calls) < 0
        or max(completed_calls) != calls
    ):
        raise ValueError(f"trace counters do not match the frozen summary: {trace_path}")

    floor = int(summary.get("floor_random") or 0) + int(summary.get("floor_genetic") or 0)
    proposal_auc = search_curve_auc(proposal, floor)
    if not math.isclose(
        proposal_auc, float(summary["qd_score_anytime_auc"]), rel_tol=0, abs_tol=AUC_TOLERANCE
    ):
        raise ValueError(f"proposal AUC differs from the locked endpoint: {summary_path}")
    evaluation_auc = search_curve_auc([evaluation[index] for index in sorted(evaluation)], floor)
    if not math.isclose(evaluation_auc, proposal_auc, rel_tol=0, abs_tol=AUC_TOLERANCE):
        raise ValueError(f"evaluation AUC differs from proposal AUC: {trace_path}")
    call_points = [completed_calls[index] for index in sorted(completed_calls) if index > 0]

    prompt = int(summary.get("prompt_tokens") or 0)
    completion = int(summary.get("completion_tokens") or 0)
    model = summary.get("response_model")
    usd = None
    if calls and model in RATES:
        input_rate, output_rate = RATES[model]
        usd = prompt / 1e6 * input_rate + completion / 1e6 * output_rate
    return {
        "study": study,
        "arm": arm,
        "seed": seed,
        "reused": reused_from is not None,
        "generator": summary.get("generator"),
        "response_model": model,
        "floor": floor,
        "proposal_auc": proposal_auc,
        "evaluation_auc": evaluation_auc,
        "evaluation_matches_proposal": True,
        "llm_call_auc": anytime_auc(call_points) if calls else None,
        "llm_call_points": len(call_points),
        "llm_calls_completed": calls,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": int(summary.get("total_tokens") or 0),
        "wall_seconds": float(summary.get("wall_seconds") or 0),
        "usd": usd,
    }


def frozen_runs(release: Path) -> list[dict]:
    runs = []
    for study, filename in STUDY_FREEZES.items():
        path = release / "studies" / study / filename
        freeze = json.loads(path.read_bytes())
        entries = freeze["runs"]
        if not freeze["pre_inspection"] or not entries or len(entries) != freeze["n_runs"]:
            raise ValueError(f"incomplete pre-inspection freeze: {path}")
        if len({(row["arm_id"], row["seed"]) for row in entries}) != len(entries):
            raise ValueError(f"duplicate arm/seed in freeze: {path}")
        runs.extend(one_run(release, study, entry) for entry in entries)
    if len(runs) != 420:
        raise ValueError(f"expected 420 frozen Phase 4 runs, found {len(runs)}")
    return sorted(runs, key=lambda run: (run["study"], run["arm"], run["seed"]))


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def group_studies(runs: list[dict]) -> list[dict]:
    studies = []
    for study, study_runs in groupby(runs, key=lambda row: row["study"]):
        arms = []
        for arm, arm_runs in groupby(study_runs, key=lambda row: row["arm"]):
            items = list(arm_runs)
            arms.append(
                {
                    "arm": arm,
                    "n": len(items),
                    "proposal_auc_mean": mean([item["proposal_auc"] for item in items]),
                    "evaluation_auc_mean": mean([item["evaluation_auc"] for item in items]),
                    "llm_call_auc_mean": mean(
                        [item["llm_call_auc"] for item in items if item["llm_call_auc"] is not None]
                    ),
                    "llm_calls_completed": sum(item["llm_calls_completed"] for item in items),
                    "wall_seconds": sum(item["wall_seconds"] for item in items),
                    "usd": None if items[0]["reused"] else sum(item["usd"] or 0.0 for item in items),
                }
            )
        studies.append({"study": study, "runs": sum(arm["n"] for arm in arms), "arms": arms})
    return studies


def build_bundle(release: Path) -> dict:
    runs = frozen_runs(release)
    fresh = [row for row in runs if not row["reused"]]
    return {
        "price_table_id": PRICE_TABLE,
        "cached_input": "not logged; input tokens use the uncached list rate",
        "evaluation_index": (
            "Every trace row has equal proposal and evaluation counts, "
            "so the evaluation-indexed AUC matches the proposal-indexed AUC "
            "after the same floor drop."
        ),
        "llm_call_index": (
            "Completed calls only. The archive at zero completed calls is the "
            "pre-call state and is outside the integral. floor_random call "
            "points are not dropped. Arms with no completed calls have no "
            "call curve. This view is not Holm."
        ),
        "holm_recomputed": False,
        "new_llm_calls_completed": sum(row["llm_calls_completed"] for row in fresh),
        "new_prompt_tokens": sum(row["prompt_tokens"] for row in fresh),
        "new_completion_tokens": sum(row["completion_tokens"] for row in fresh),
        "new_total_tokens": sum(row["total_tokens"] for row in fresh),
        "new_wall_seconds": sum(row["wall_seconds"] for row in fresh),
        "new_usd": sum(row["usd"] for row in fresh if row["usd"] is not None),
        "studies": group_studies(runs),
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Local Phase 4 release directory")
    parser.add_argument("--output", type=Path, help="Create a new JSON file outside the release")
    args = parser.parse_args()
    try:
        release = args.release.resolve(strict=True)
        output = args.output.resolve() if args.output is not None else None
        if output is not None and output.is_relative_to(release):
            parser.error("--output must be outside the frozen Phase 4 release")
        body = json.dumps(build_bundle(release), indent=2, allow_nan=False) + "\n"
        if output is None:
            sys.stdout.write(body)
        else:
            with output.open("x", encoding="utf-8") as handle:
                handle.write(body)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
