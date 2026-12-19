"""Reproduce exploratory Phase 5 diagnostics from frozen, seed-matched summaries."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import rankdata

# Running from the release must not create files inside the verified tree.
sys.dont_write_bytecode = True
if __package__:
    from . import confirmatory_descriptives as report
    from . import confirmatory_inference as inference
    from . import release_checksums
else:
    import confirmatory_descriptives as report
    import confirmatory_inference as inference
    import release_checksums


CONTRAST_LABELS = {
    "selector_at_constant": "Minimum − uniform\n(no live metrics)",
    "channel_at_uniform": "Live − no live\n(uniform)",
    "llm_minus_genetic": "LLM − mutation",
    "llm_minus_random": "LLM − random",
    "allocation": "Median-based − static",
}


def signed_rank_details(differences):
    p = inference.signed_rank(differences)
    delta = np.asarray(differences)
    nonzero = delta[delta != 0]
    magnitudes = np.abs(nonzero)
    ranks = rankdata(magnitudes, method="average")
    positive = nonzero > 0
    return {
        "p_value": p,
        "wilcoxon_auto_method": wilcoxon_auto_method(delta),
        "sign_counts": {
            "positive": int(np.count_nonzero(positive)),
            "negative": int(np.count_nonzero(nonzero < 0)),
            "zero": len(delta) - len(nonzero),
        },
        "rank_biserial": (
            float(np.dot(ranks, np.sign(nonzero)) / ranks.sum()) if len(ranks) else None
        ),
    }


def wilcoxon_auto_method(delta):
    # SciPy's public result doesn't expose the resolved method for method="auto".
    # These are the release-pinned SciPy rules (including absolute-rank ties).
    if np.all(np.abs(delta) <= 1e-15):  # Existing signed_rank short-circuit.
        return "not_run"
    if len(delta) > 50:
        return "asymptotic"
    if not np.any(delta == 0) and len(np.unique(np.abs(delta))) == len(delta):
        return "exact"
    return "permutation" if len(delta) <= 13 else "asymptotic"


def bootstrap_mean(differences):
    # Sample whole within-seed contrasts, with a fresh RNG for each interval.
    draws = np.random.default_rng(report.BOOTSTRAP_SEED).choice(
        differences, size=(report.BOOTSTRAP_DRAWS, len(differences)), replace=True
    )
    return np.quantile(draws.mean(axis=1), [.025, .975]).tolist()


def summarize(differences, *, bootstrap=False):
    result = {
        "mean_difference": float(np.mean(differences)),
        "differences_by_seed": dict(zip(map(str, sorted(report.SEEDS)), differences, strict=True)),
    }
    if bootstrap:
        result["ci95_mean_difference"] = bootstrap_mean(differences)
    return result


def describe_task(release, domain, short):
    runs = report.load_runs(release, domain, short)

    def pairs(key, left, right):
        values = {
            arm: {summary["seed"]: summary[key] for _, summary in runs[arm]}
            for arm in (left, right)
        }
        return inference.paired_differences(values, left, right, report.SEEDS)

    def subtract(left, right):
        return [a - b for a, b in zip(left, right, strict=True)]

    registered, frozen_p = {}, {}
    deltas = {}
    for block, family in inference.FAMILIES.items():
        _, inspection = inference.inspect_study(release, f"confirmatory-{domain}-{report.STUDIES[block]}")
        family_id = f"F-{block}-{short}"
        frozen = inference.by_id(inspection["holm"])
        if inspection["family_id"] != family_id or frozen.keys() != family.keys():
            raise ValueError(f"{family_id}: unexpected family membership")
        for name, contrast in family.items():
            left, right = report.CONTRASTS[contrast]
            differences = deltas[name] = pairs(report.AUC, left, right)
            details = signed_rank_details(differences)
            frozen_p[name] = frozen[name]["p_value"]
            inference.verify_p_value(details["p_value"], frozen_p[name], context=f"{family_id}/{name}")
            registered[name] = {
                "family_id": family_id,
                "left_arm": left,
                "right_arm": right,
                **summarize(differences),
                **details,
                "frozen_family_holm_reject": frozen[name]["reject"],
            }

    minimum_live_effect = pairs(report.AUC, "A-live-minfit", "A-const-minfit")
    interaction = subtract(deltas["channel_at_uniform"], minimum_live_effect)
    # Both registered gaps are oriented opposite to the review gaps; the loader
    # verifies that B-llm reuses the A-const-uniform AUC for every seed.
    gap = subtract(deltas["llm_minus_genetic"], deltas["selector_at_constant"])
    savings = pairs("llm_calls_completed", "C-static", "C-state-aware-median")
    return {
        "registered_contrasts": registered,
        "block_a_interaction": {
            **summarize(interaction, bootstrap=True),
            **signed_rank_details(interaction),
        },
        "selector_gap_minus_generator_gap": summarize(gap, bootstrap=True),
        "completed_call_savings": summarize(savings, bootstrap=True),
    }, frozen_p


def build_report(release):
    release_checksums.verify(release)
    domains, frozen_raw_p = {}, {}
    for domain, (short, _) in report.DOMAINS.items():
        domains[domain], frozen_p = describe_task(release, domain, short)
        frozen_raw_p.update({(domain, name): value for name, value in frozen_p.items()})

    def decision(p):
        return {"adjusted_p": p, "reject": p < inference.ALPHA}

    for (domain, name), p in inference.holm_adjust(frozen_raw_p).items():
        result = domains[domain]["registered_contrasts"][name]
        result["global_holm_sensitivity"] = decision(p)
    interaction_p = {domain: row["block_a_interaction"]["p_value"] for domain, row in domains.items()}
    for domain, p in inference.holm_adjust(interaction_p).items():
        domains[domain]["block_a_interaction"]["exploratory_holm"] = decision(p)

    return {
        "schema_version": 1,
        "exploratory_only": True,
        "scipy_version": scipy.__version__,
        "alpha": inference.ALPHA,
        "bootstrap": {
            "method": "paired_seed_percentile",
            "draws": report.BOOTSTRAP_DRAWS,
            "rng_seed": report.BOOTSTRAP_SEED,
            "confidence_level": 0.95,
        },
        "definitions": {
            "block_a_interaction": "(A-live-uniform − A-const-uniform) − (A-live-minfit − A-const-minfit)",
            "selector_gap_minus_generator_gap": "(A-const-uniform − A-const-minfit) − (B-genetic − B-llm)",
            "completed_call_savings": "C-static completed calls − C-state-aware-median completed calls",
            "global_holm_sensitivity": "Frozen raw p-values for the 10 registered contrasts only",
            "exploratory_holm": "Two-sided Wilcoxon p-values for the two Block A interactions only",
            "rank_biserial": "(sum of positive ranks − sum of negative ranks) / sum of ranks; zeros omitted",
        },
        "domains": domains,
    }


def build_figure(diagnostics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = sorted(report.SEEDS)
    orders = range(1, len(seeds) + 1)
    with matplotlib.rc_context({"font.size": 9, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(
            len(CONTRAST_LABELS), len(report.DOMAINS), sharex="col", sharey=True,
            figsize=(7.1, 6), layout="constrained",
        )
        for col, (domain, (_, title)) in enumerate(report.DOMAINS.items()):
            axes[0, col].set_title(title)
            contrasts = diagnostics["domains"][domain]["registered_contrasts"]
            for row, (name, label) in enumerate(CONTRAST_LABELS.items()):
                ax = axes[row, col]
                result = contrasts[name]
                points = [result["differences_by_seed"][str(seed)] for seed in seeds]
                ax.axvline(0, color="0.5", linestyle="--", linewidth=0.8, zorder=1)
                ax.scatter(points, orders, s=12, color="#006499", linewidths=0, zorder=2)
                ax.set(yticks=[1, 10, 20], ylim=(0, len(seeds) + 1))
                if col == 0:
                    ax.set_ylabel(label, rotation=0, ha="right", va="center")
            axes[-1, col].set_xlabel("Paired QD-score AUC difference")
        fig.suptitle(f"Registered contrasts · seed order {seeds[0]}–{seeds[-1]} (bottom to top)")
        return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Local public Phase 4 release directory")
    parser.add_argument("--figure", type=Path, help="Create a PDF outside the frozen release")
    args = parser.parse_args()
    release = args.release.resolve(strict=True)
    figure = args.figure.resolve() if args.figure else None
    if figure is not None and figure.is_relative_to(release):
        parser.error("--figure must be outside the frozen Phase 4 release")
    diagnostics = build_report(release)
    if figure is not None:
        fig = build_figure(diagnostics)
        with figure.open("xb") as handle:
            fig.savefig(handle, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    print(json.dumps(diagnostics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
