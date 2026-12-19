"""Verify the frozen signed-rank results from saved, seed-paired AUCs."""

import argparse
import json
import math
from pathlib import Path

import scipy
from scipy.stats import wilcoxon

if __package__:
    from . import _section8_bundle as resource
    from . import confirmatory_descriptives as report
else:
    import _section8_bundle as resource
    import confirmatory_descriptives as report


ALPHA = 0.05
FAMILIES = {
    "A": {"selector_at_constant": "selector", "channel_at_uniform": "channel"},
    "B": {"llm_minus_genetic": "llm_minus_genetic", "llm_minus_random": "llm_minus_random"},
    "C": {"allocation": "allocation"},
}


def signed_rank(differences):
    if not differences or not all(math.isfinite(x) for x in differences):
        raise ValueError("Wilcoxon requires finite paired differences")
    if all(abs(x) <= 1e-15 for x in differences):
        return 1.0
    return float(wilcoxon(differences, alternative="two-sided", zero_method="wilcox", method="auto").pvalue)


def holm_adjust(p_values):
    """Monotonic Holm-adjusted p-values; the frozen rule rejects strictly below alpha."""
    adjusted = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running_max = max(running_max, p * (len(p_values) - rank))
        adjusted[name] = min(1.0, running_max)
    return adjusted


def paired_differences(arms, left, right, seeds):
    left_values, right_values = arms[left], arms[right]
    if set(left_values) != seeds or set(right_values) != seeds:
        raise ValueError(f"{left} versus {right}: unexpected paired seed set")
    return [left_values[seed] - right_values[seed] for seed in sorted(seeds)]


def by_id(rows):
    indexed = {row["estimand_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate estimand in frozen inspection")
    return indexed


def verify_p_value(actual, frozen, *, context):
    if not math.isclose(actual, frozen, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(f"{context}: recalculated p={actual!r}, frozen p={frozen!r}")


def inspect_study(release, study):
    filename = resource.STUDY_FREEZES[study]
    directory = release / "studies" / study
    freeze = report.read_json(directory / filename)
    inspection = report.read_json(directory / filename.replace("_manifest_freeze", "_inspection"))
    if (
        freeze["pre_inspection"] is not True
        or freeze["study_id"] != study
        or inspection["family_id"] != freeze["family_id"]
        or ("freeze_sha256" in inspection and inspection["freeze_sha256"] != freeze["freeze_sha256"])
        or inspection["n_runs"] != freeze["n_runs"]
        or len(freeze["runs"]) != freeze["n_runs"]
    ):
        raise ValueError(f"{study}: the inspection does not match the pre-inspection freeze")
    return freeze, inspection


def verify_confirmatory(release):
    output = {}
    for domain, (short, _) in report.DOMAINS.items():
        runs = report.load_runs(release, domain, short)
        arms = {
            arm: {summary["seed"]: summary[report.AUC] for _, summary in items}
            for arm, items in runs.items()
        }
        for block, family in FAMILIES.items():
            study = f"confirmatory-{domain}-{report.STUDIES[block]}"
            _, frozen = inspect_study(release, study)
            family_id = f"F-{block}-{short}"
            expected = by_id(frozen["holm"])
            if frozen["family_id"] != family_id or expected.keys() != family.keys():
                raise ValueError(f"{family_id}: unexpected family membership")
            p_values = {
                name: signed_rank(paired_differences(arms, *report.CONTRASTS[contrast], report.SEEDS))
                for name, contrast in family.items()
            }
            corrected = holm_adjust(p_values)
            results = {}
            for name in family:
                context = f"{family_id}/{name}"
                verify_p_value(p_values[name], expected[name]["p_value"], context=context)
                reject = corrected[name] < ALPHA
                if reject is not expected[name]["reject"]:
                    raise ValueError(f"{context}: Holm rejection differs from the frozen decision")
                results[name] = {
                    "p_value": p_values[name], "holm_adjusted_p": corrected[name], "reject": reject,
                }
            passed = all(row["reject"] for row in results.values())
            if passed is not frozen["family_pass"]:
                raise ValueError(f"{family_id}: pass status differs from the frozen decision")
            output[family_id] = {"family_pass": passed, "contrasts": results}
    return output


def verify_additional_checks(release):
    output = {}
    for study in ("robustness-nas201-selector-channel", "sensitivity-nas201-occupancy"):
        freeze, frozen = inspect_study(release, study)
        arms = {}
        for entry in freeze["runs"]:
            run = resource.one_run(release, study, entry)
            arm = arms.setdefault(run["arm"], {})
            if run["seed"] in arm:
                raise ValueError(f"{study}: duplicate arm and seed")
            arm[run["seed"]] = run["proposal_auc"]
        seeds = set(range(303001, 303011)) if study.startswith("robustness") else set(range(304001, 304011))
        if study.startswith("robustness"):
            selector = paired_differences(arms, "A-const-minfit", "A-const-uniform", seeds)
            channel = paired_differences(arms, "A-live-uniform", "A-const-uniform", seeds)
            channel_minfit = paired_differences(arms, "A-live-minfit", "A-const-minfit", seeds)
            contrasts = {
                "selector_at_constant": selector,
                "channel_at_uniform": channel,
                "channel_x_selector": [x - y for x, y in zip(channel_minfit, channel, strict=True)],
            }
        else:
            contrasts = {
                "occupancy": paired_differences(arms, "D-floor-genetic", "D-floor-random", seeds),
            }
        expected = by_id(frozen["contrasts"])
        if expected.keys() != contrasts.keys() or frozen["multiplicity"] != "descriptive":
            raise ValueError(f"{study}: unexpected descriptive contrast set")
        output[study] = {}
        for name, differences in contrasts.items():
            p = signed_rank(differences)
            verify_p_value(p, expected[name]["wilcoxon_p"], context=f"{study}/{name}")
            output[study][name] = {"p_value": p}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    args = parser.parse_args()
    print(json.dumps({
        "scipy_version": scipy.__version__,
        "alpha": ALPHA,
        "confirmatory": verify_confirmatory(args.release),
        "additional_checks_unadjusted": verify_additional_checks(args.release),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
