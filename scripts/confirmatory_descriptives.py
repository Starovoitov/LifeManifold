"""Reproduce the confirmatory section's descriptives from the Phase 4 release.

This script does not perform Wilcoxon tests or Holm corrections. Those
decisions and raw p-values are transcribed from the frozen Phase 4 report.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


DOMAINS = {"nas201": ("nas", "NAS-Bench-201"), "pcg_sokoban": ("pcg", "Sokoban")}
STUDIES = {"A": "selector-channel", "B": "generator", "C": "allocation"}
SEEDS = set(range(301001, 301021))
REFERENCE = "A-const-uniform"
BLOCK_A = (REFERENCE, "A-live-uniform", "A-const-minfit", "A-live-minfit")
GENERATOR_ALLOCATION = (REFERENCE, "B-genetic", "B-random", "C-state-aware-median")
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 0
CONTRASTS = {
    "selector": ("A-const-minfit", REFERENCE),
    "channel": ("A-live-uniform", REFERENCE),
    "llm_minus_genetic": (REFERENCE, "B-genetic"),
    "llm_minus_random": (REFERENCE, "B-random"),
    "allocation": ("C-state-aware-median", REFERENCE),
}
AUC = "qd_score_anytime_auc"
QD = "qd_score"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_runs(release, domain, short):
    runs = {}
    for block, study in STUDIES.items():
        manifest = read_json(
            release / "studies" / f"confirmatory-{domain}-{study}"
            / f"F-{block}-{short}_manifest_freeze.json"
        )
        for row in manifest["runs"]:
            arm, seed = row["arm_id"], row["seed"]
            directory = release / "runs" / row["run_id"]
            raw_summary = (directory / "nightly_run_summary.json").read_bytes()
            if hashlib.sha256(raw_summary).hexdigest() != row["summary_sha256"]:
                raise ValueError(f"{domain} {arm} seed {seed}: summary hash differs from freeze")
            summary = json.loads(raw_summary)
            if (
                not summary["completed"]
                or summary["seed"] != seed
                or summary["initial_archive_hash"] != row["realized_archive_hash"]
                or summary["search_horizon"] != 200
                or summary["floor_random"] != 20
                or summary["proposals"] != 220
            ):
                raise ValueError(f"{domain} {arm} seed {seed}: run does not match freeze")
            arm_runs = runs.setdefault(arm, {})
            if seed in arm_runs:
                raise ValueError(f"{domain} {arm} seed {seed}: duplicate run")
            arm_runs[seed] = (directory, summary)
    if set(runs) != {*BLOCK_A, "B-genetic", "B-random", "C-state-aware-median", "B-llm", "C-static"}:
        raise ValueError(f"{domain}: unexpected confirmatory arm set")
    if any(set(by_seed) != SEEDS for by_seed in runs.values()):
        raise ValueError(f"{domain}: unexpected confirmatory seed set")
    for seed in sorted(SEEDS):
        ref = runs[REFERENCE][seed][1]
        for arm, by_seed in runs.items():
            summary = by_seed[seed][1]
            if summary["initial_archive_hash"] != ref["initial_archive_hash"]:
                raise ValueError(f"{domain} {arm} seed {seed}: starting archive differs")
            if arm in {"B-llm", "C-static"} and any(
                summary[key] != ref[key] for key in (AUC, QD, "llm_calls_completed", "fallbacks")
            ):
                raise ValueError(f"{domain} {arm} seed {seed}: reused result differs")
    return {arm: [by_seed[seed] for seed in sorted(SEEDS)] for arm, by_seed in runs.items()}


def values(runs, arm, key):
    return np.array([summary[key] for _, summary in runs[arm]], dtype=float)


def descriptives(runs):
    arm_means = {arm: values(runs, arm, AUC).mean() for arm in runs if arm not in {"B-llm", "C-static"}}
    by_contrast = {}
    for name, (left, right) in CONTRASTS.items():
        delta = values(runs, left, AUC) - values(runs, right, AUC)
        # A fresh RNG per contrast, sampling entire seed pairs via their differences.
        draws = np.random.default_rng(BOOTSTRAP_SEED).choice(
            delta, size=(BOOTSTRAP_DRAWS, len(delta)), replace=True
        )
        terminal = values(runs, left, QD) - values(runs, right, QD)
        by_contrast[name] = {
            "mean_auc": delta.mean(),
            "median_auc": np.median(delta),
            "positive_auc_differences": int(np.count_nonzero(delta > 0)),
            "ci95_mean_auc": np.quantile(draws.mean(axis=1), [.025, .975]).tolist(),
            "mean_terminal_qd": terminal.mean(),
        }

    def interaction(key):
        uniform, live_uniform, minfit, live_minfit = (values(runs, arm, key) for arm in BLOCK_A)
        return (live_minfit - minfit) - (live_uniform - uniform)

    auc_interaction = interaction(AUC)
    calls = values(runs, "C-state-aware-median", "llm_calls_completed")
    unused = values(runs, "C-state-aware-median", "llm_calls_forfeited")
    if not np.all(calls + unused == 200) or not np.all(values(runs, REFERENCE, "llm_calls_completed") == 200):
        raise ValueError("Block C call accounting does not match the cap")
    fallback_counts = {}
    for arm in (*BLOCK_A, "C-state-aware-median"):
        attempts = values(runs, arm, "llm_calls_attempted")
        completed = values(runs, arm, "llm_calls_completed")
        fallbacks = values(runs, arm, "fallbacks")
        if not np.array_equal(attempts, completed + fallbacks):
            raise ValueError(f"{arm}: scheduled LLM slots do not reconcile")
        fallback_counts[arm] = {"slots": int(attempts.sum()), "fallbacks": int(fallbacks.sum())}
    mutation_share = unused.mean() / 200
    linear_reference = (1 - mutation_share) * arm_means[REFERENCE] + mutation_share * arm_means["B-genetic"]
    return {
        "mean_auc_by_arm": arm_means,
        "contrasts": by_contrast,
        "interaction": {
            "mean_auc": auc_interaction.mean(),
            "median_auc": np.median(auc_interaction),
            "mean_terminal_qd": interaction(QD).mean(),
        },
        "selector_difference_relative_to_reference": by_contrast["selector"]["mean_auc"] / arm_means[REFERENCE],
        "llm_slot_fallbacks": fallback_counts,
        "median_policy_mean_calls": calls.mean(),
        "median_policy_mean_unused_calls": unused.mean(),
        "median_policy_unused_range": [unused.min(), unused.max()],
        "median_policy_mutation_share": mutation_share,
        "linear_auc_interpolation": linear_reference,
    }


def nas_grid_ceiling(table, edges_path):
    """Sum the best stored validation accuracy in each reachable frozen bin."""
    edges = read_json(edges_path)
    resolution = edges["resolution"]
    best = {}
    count = 0
    with table.open(encoding="utf-8") as rows:
        for count, line in enumerate(rows, start=1):
            record = json.loads(line)
            cell = []
            for name in ("params", "flops"):
                low, high = (edges[f"log_{name}_{end}"] for end in ("min", "max"))
                scaled = (math.log10(record[name]) - low) / (high - low)
                cell.append(min(resolution - 1, max(0, int(scaled * resolution))))
            cell = tuple(cell)
            best[cell] = max(best.get(cell, -math.inf), record["valid_accuracy"])
    if len(best) != 21 or count != 15_625 or resolution != 20:
        raise ValueError("Expected the frozen NAS table and grid (15,625 genotypes, 21 occupied bins)")
    return math.fsum(best.values())


def read_traces(arm_runs):
    curves = []
    for directory, summary in arm_runs:
        with (directory / "archive_trace.jsonl").open(encoding="utf-8") as trace:
            rows = [json.loads(line) for line in trace]
        if [row["proposals"] for row in rows] != list(range(1, 221)):
            raise ValueError("Expected one trace row per proposal")
        scores = np.array([row[QD] for row in rows[20:]])
        if not np.isclose(np.trapezoid(scores) / 199, summary[AUC], rtol=0, atol=1e-6):
            raise ValueError("Trace AUC differs from saved AUC")
        curves.append(scores)
    return np.array(curves)


def plot_trajectories(datasets, output, *, allocation=False, nas_ceiling=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.18 if allocation else 3.05))
    if allocation:
        arms = GENERATOR_ALLOCATION
        labels = ("Static LLM (reference)", "One-step mutation", "Random generation", "Median-based allocation")
        colors = ("#006499", "#9d4700", "#4d5560", "#147d56")
        # Use the same seed resamples for every arm of a task and all proposals.
        n_seeds = len(SEEDS)
        indices = np.random.default_rng(BOOTSTRAP_SEED).integers(
            n_seeds, size=(BOOTSTRAP_DRAWS, n_seeds)
        )
        weights = np.column_stack([(indices == idx).sum(axis=1) for idx in range(n_seeds)]) / n_seeds
    else:
        arms = BLOCK_A
        labels = ("Uniform, no live metrics", "Uniform, live metrics",
                  "Minimum-fitness, no live metrics", "Minimum-fitness, live metrics")
        colors = ("#006499", "#006499", "#9d4700", "#9d4700")
    x = np.arange(1, 201)
    for ax, (domain, (_, title)) in zip(axes, DOMAINS.items(), strict=True):
        for arm, label, color, line in zip(arms, labels, colors, ("-", "--", "-.", ":"), strict=True):
            traces = read_traces(datasets[domain][arm])
            if allocation:
                low, high = np.quantile(weights @ traces, [.025, .975], axis=0)
                ax.fill_between(x, low, high, color=color, alpha=.12, linewidth=0)
            ax.plot(x, traces.mean(axis=0),
                    label=label, color=color, linestyle=line, linewidth=1.6)
        if domain == "nas201" and nas_ceiling is not None:
            ax.axhline(nas_ceiling, color="#555555", linestyle=(0, (6, 3)), linewidth=.9)
            ax.annotate("Grid maximum", (7, nas_ceiling), xytext=(0, -4),
                        textcoords="offset points", va="top", fontsize=8)
        ax.set(title=title, xlim=(1, 200), xticks=[1, 50, 100, 150, 200],
               xlabel="Search proposal", ylabel="Mean QD-score")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, frameon=False)
    fig.tight_layout(rect=(0, .14, 1, 1))
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Local Phase 4 release directory")
    parser.add_argument("--figure", type=Path, help="Write the Block A mean trace figure to this PDF")
    parser.add_argument("--allocation-figure", type=Path, help="Write the generator and allocation trace figure")
    parser.add_argument("--nas-grid", nargs=2, type=Path, metavar=("TABLE", "EDGES"),
                        help="Compact NAS validation table and frozen bin edges")
    args = parser.parse_args()
    if args.allocation_figure and not args.nas_grid:
        parser.error("--allocation-figure requires --nas-grid TABLE EDGES")
    datasets = {domain: load_runs(args.release, domain, short) for domain, (short, _) in DOMAINS.items()}
    output = {domain: descriptives(runs) for domain, runs in datasets.items()}
    ceiling = nas_grid_ceiling(*args.nas_grid) if args.nas_grid else None
    if ceiling is not None:
        output["nas201"]["grid_qd_ceiling"] = ceiling
    print(json.dumps(output, indent=2))
    if args.figure:
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        plot_trajectories(datasets, args.figure)
    if args.allocation_figure:
        args.allocation_figure.parent.mkdir(parents=True, exist_ok=True)
        plot_trajectories(datasets, args.allocation_figure, allocation=True, nas_ceiling=ceiling)


if __name__ == "__main__":
    main()
