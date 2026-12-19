import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import wilcoxon

from scripts import review_exploratory_diagnostics as diagnostics


EXACT_TAIL = 2**-19
RELEASE = Path("release")


def frozen_fixture():
    seeds = sorted(diagnostics.report.SEEDS)
    runs = {arm: [] for arm in (*diagnostics.report.BLOCK_A, "B-genetic", "B-random", "C-static",
                              "C-state-aware-median")}
    for i, seed in enumerate(seeds, start=1):
        baseline = 10 * i
        scores = {
            "A-const-uniform": baseline,
            "A-live-uniform": baseline + 3 * i,
            "A-const-minfit": baseline - i,
            "A-live-minfit": baseline,
            "B-genetic": baseline + 2 * i,
            "B-random": baseline + (-1)**i * i,
            "C-static": baseline,
            "C-state-aware-median": baseline + 4 * i,
        }
        for arm, score in scores.items():
            completed = 200 - i if arm == "C-state-aware-median" else 200
            runs[arm].append((None, {
                "seed": seed,
                diagnostics.report.AUC: score,
                "llm_calls_completed": completed,
            }))
    # Keep one arm ordered differently so index-based pairing would fail.
    runs["A-live-minfit"].reverse()
    random_p = wilcoxon([(-1)**i * i for i in range(1, 21)], method="exact").pvalue

    def inspect(release, study):
        short = "nas" if "nas201" in study else "pcg"
        block = next(block for block, suffix in diagnostics.report.STUDIES.items() if study.endswith(suffix))
        return {}, {
            "family_id": f"F-{block}-{short}",
            "holm": [
                {"estimand_id": name, "p_value": random_p if name == "llm_minus_random" else EXACT_TAIL,
                 "reject": name != "llm_minus_random"}
                for name in diagnostics.inference.FAMILIES[block]
            ],
        }

    return runs, inspect


def fixture_report():
    runs, inspect = frozen_fixture()
    with (
        patch.object(diagnostics.release_checksums, "verify") as verify,
        patch.object(diagnostics.report, "load_runs", return_value=runs),
        patch.object(diagnostics.inference, "inspect_study", side_effect=inspect),
    ):
        output = diagnostics.build_report(RELEASE)
    verify.assert_called_once_with(RELEASE)
    return output


class ReviewExploratoryDiagnosticsTest(unittest.TestCase):
    def test_signed_rank_effect_uses_average_ties_and_omits_zero(self):
        result = diagnostics.signed_rank_details([-1, 1, 3, 0])
        self.assertEqual(result["sign_counts"], {"positive": 2, "negative": 1, "zero": 1})
        self.assertEqual(result["rank_biserial"], 0.5)
        self.assertEqual(result["wilcoxon_auto_method"], "permutation")
        zero = diagnostics.signed_rank_details([0] * 20)
        self.assertIsNone(zero["rank_biserial"])
        self.assertEqual(zero["p_value"], 1.0)
        self.assertEqual(zero["wilcoxon_auto_method"], "not_run")

    def test_scipy_auto_method_matches_explicit_branches(self):
        for differences, method in (
            (list(range(1, 21)), "exact"),
            (list(range(20)), "asymptotic"),
            ([1] * 20, "asymptotic"),
        ):
            with self.subTest(method=method):
                result = diagnostics.signed_rank_details(differences)
                self.assertEqual(result["wilcoxon_auto_method"], method)
                self.assertEqual(result["p_value"], wilcoxon(differences, method=method).pvalue)

    def test_pairing_orientation_bootstrap_and_separate_holm_families(self):
        output = fixture_report()
        self.assertTrue(output["exploratory_only"])
        for task in output["domains"].values():
            contrasts = task["registered_contrasts"]
            self.assertEqual(contrasts.keys(), diagnostics.CONTRAST_LABELS.keys())
            selector = contrasts["selector_at_constant"]
            self.assertEqual(selector["differences_by_seed"]["301001"], -1)
            self.assertEqual(selector["rank_biserial"], -1)
            self.assertEqual(selector["global_holm_sensitivity"]["adjusted_p"], 10 * EXACT_TAIL)
            interaction = task["block_a_interaction"]
            self.assertEqual(interaction["differences_by_seed"]["301020"], 40)
            self.assertEqual(interaction["mean_difference"], 21)
            self.assertEqual(interaction["exploratory_holm"]["adjusted_p"], 2 * EXACT_TAIL)
            gap = task["selector_gap_minus_generator_gap"]
            self.assertEqual(gap["differences_by_seed"]["301001"], -1)
            self.assertEqual(gap["mean_difference"], -10.5)
            savings = task["completed_call_savings"]
            self.assertEqual(savings["differences_by_seed"]["301020"], 20)
            self.assertEqual(savings["mean_difference"], 10.5)
            np.testing.assert_allclose(savings["ci95_mean_difference"], [7.95, 12.95])
            np.testing.assert_allclose(gap["ci95_mean_difference"], [-12.95, -7.95])
            np.testing.assert_allclose(interaction["ci95_mean_difference"], [15.9, 25.9])

    def test_figure_contains_twenty_registered_points_per_panel_and_zero_lines(self):
        output = fixture_report()
        fig = diagnostics.build_figure(output)
        import matplotlib.pyplot as plt

        self.addCleanup(plt.close, fig)
        self.assertEqual(len(fig.axes), 10)
        for row, name in enumerate(diagnostics.CONTRAST_LABELS):
            for col, domain in enumerate(diagnostics.report.DOMAINS):
                ax = fig.axes[2 * row + col]
                result = output["domains"][domain]["registered_contrasts"][name]
                points = ax.collections[0].get_offsets()
                np.testing.assert_array_equal(points[:, 0], list(result["differences_by_seed"].values()))
                np.testing.assert_array_equal(points[:, 1], np.arange(1, 21))
                np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0, 0])
