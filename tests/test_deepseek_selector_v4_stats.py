import math
import unittest
from unittest.mock import patch

import numpy as np
from scipy import stats

from scripts import deepseek_selector_v4_stats as v4


def trace(changes=None):
    """Make a fixed synthetic trace with a nonzero common starting QD-score."""
    state = {}
    changes = changes or {}

    def row(phase, step, proposed):
        cell, fitness = proposed
        incumbent = state.get(cell)
        if incumbent is None:
            insertion, gain_new, gain_rep = "new_cell", fitness, 0.0
        elif fitness > incumbent:
            insertion, gain_new, gain_rep = "replacement", 0.0, fitness - incumbent
        else:
            insertion, gain_new, gain_rep = "rejected", 0.0, 0.0
        if insertion != "rejected":
            state[cell] = fitness
        return {
            "phase": phase, "status": "evaluated", "step": step,
            "destination_cell": cell, "fitness": fitness,
            "destination_prior_occupied": incumbent is not None, "incumbent_fitness": incumbent,
            "insertion": insertion, "gain_new": gain_new, "gain_replacement": gain_rep,
            "qd_score": math.fsum(state.values()), "coverage": len(state),
        }

    init = [row("initialization", step, (0, 10.0)) for step in range(1, 21)]
    search = [row("search", step, changes.get(step, (0, 8.0))) for step in range(1, 201)]
    return init, search


def endpoint(initial, new, rep):
    return {
        "initial_qd": initial, "new_auc": new, "replacement_auc": rep,
        "qd_auc": initial + new + rep, "terminal_qd": initial + new + rep, "occupied_auc": 1.0,
    }


def sample(task, n=20, zero=False):
    # Reverse the adjacent seeds to verify analysis does not use insertion order.
    return {
        305000 + i: {
            arm: endpoint(10.0 + i / 2, i if arm == "D-U" and not zero else 0.0,
                          0.25 * i if arm == "G-M" and not zero else 0.0)
            for arm in v4.ARMS[task]
        }
        for i in range(n, 0, -1)
    }


class EndpointTests(unittest.TestCase):
    def test_constant_archive_with_rejections(self):
        init, search = trace()
        self.assertEqual(v4.reconstruct_run(init, search, "nas"), endpoint(10.0, 0.0, 0.0))

    def test_early_middle_late_zero_gain_and_strict_replacement(self):
        init, search = trace({1: (1, 2.0), 2: (2, 0.0), 3: (1, 2.0),
                              4: (1, 3.0), 199: (3, 5.0), 200: (2, 6.0)})
        got = v4.reconstruct_run(init, search, "nas")
        self.assertEqual(search[1]["insertion"], "new_cell")
        self.assertEqual(search[2]["insertion"], "rejected")
        self.assertEqual(got["initial_qd"], 10.0)
        self.assertAlmostEqual(got["new_auc"], 2 + 5 * 1.5 / 199, delta=1e-9)
        self.assertAlmostEqual(got["replacement_auc"], (196.5 + 6 * 0.5) / 199, delta=1e-9)
        self.assertAlmostEqual(got["qd_auc"], 10 + got["new_auc"] + got["replacement_auc"], delta=1e-9)
        self.assertAlmostEqual(got["occupied_auc"], 2 + (198.5 + 1.5) / 199, delta=1e-9)
        self.assertEqual(got["terminal_qd"], 24.0)

    def test_rejects_mislabeled_zero_insert_and_bad_trace(self):
        init, search = trace({4: (1, 0.0)})
        search[3]["insertion"] = "rejected"
        with self.assertRaisesRegex(ValueError, "classification"):
            v4.reconstruct_run(init, search, "nas")
        init, search = trace()
        search[199]["qd_score"] += 0.001
        with self.assertRaisesRegex(ValueError, "QD-score mismatch"):
            v4.reconstruct_run(init, search, "nas")
        with self.assertRaisesRegex(ValueError, "200 search"):
            v4.reconstruct_run(init, search[:-1], "nas")

    def test_four_fixed_traces_reconstruct_paired_components(self):
        changes = {
            "D-U": {1: (1, 3.0), 110: (1, 4.0)},
            "D-M": {5: (1, 6.0), 200: (1, 7.0)},
            "G-U": {1: (1, 2.0), 7: (1, 3.0)},
            "G-M": {8: (0, 12.0)},
        }
        arms = {arm: v4.reconstruct_run(*trace(changes[arm]), "binary") for arm in changes}
        report = v4.analyze_tasks({"nas": {}, "binary": {305001: arms}})
        result = report["tasks"]["binary"]["seed_results"][0]
        pieces = result["interaction_components"]
        self.assertAlmostEqual(result["interaction"], pieces["new_cell"] + pieces["replacement"], delta=1e-9)
        self.assertAlmostEqual(pieces["new_cell"], 1 - 6 * 195.5 / 199, delta=1e-9)
        self.assertAlmostEqual(pieces["replacement"], (90.5 - 193.5 - 0.5 + 2 * 192.5) / 199,
                               delta=1e-9)


class InferenceTests(unittest.TestCase):
    def test_tick_rounding_and_absolute_ties(self):
        ticks = v4.interaction_ticks(np.array([0.49, -0.49, 0.5, 1.5, 2.5, -2.5, 4.0]) * v4.TICK)
        self.assertEqual(ticks.dtype, np.int64)
        self.assertEqual(ticks.tolist(), [0, 0, 0, 2, 2, -2, 4])
        diagnostics = v4._rank_diagnostics(ticks)
        self.assertEqual(diagnostics["sign_counts"], {"positive": 3, "negative": 1, "zero": 3})
        self.assertEqual(diagnostics["tied_nonzero_absolute_tick_multiplicities"],
                         [{"absolute_tick": 2, "count": 3}])

    def test_auto_exact_and_asymptotic_with_no_switch(self):
        exact = np.arange(1, 21, dtype=np.int64)
        tied = np.array([0, -2, 2, *range(3, 20)], dtype=np.int64)
        for ticks, method in ((exact, "exact"), (tied, "asymptotic")):
            with self.subTest(method=method):
                result = v4.signed_rank(ticks)
                self.assertEqual(result["resolved_method"], method)
                expected = stats.wilcoxon(ticks, zero_method="wilcox", correction=False,
                                          alternative="two-sided", method=method)
                self.assertEqual((result["statistic"], result["raw_p"]),
                                 (expected.statistic, expected.pvalue))

    def test_zero_and_incomplete_never_call_scipy(self):
        with patch.object(v4.stats, "wilcoxon", side_effect=AssertionError("unexpected test")):
            result = v4.analyze_tasks({"nas": sample("nas", zero=True), "binary": sample("binary", 1)})
        nas = result["tasks"]["nas"]["interaction"]
        binary = result["tasks"]["binary"]["interaction"]
        self.assertEqual(nas["test"]["status"], "all_zero_p_assigned")
        self.assertEqual(nas["test"]["raw_p"], 1.0)
        self.assertEqual(nas["sign_counts"]["zero"], 20)
        self.assertEqual(binary["test"]["status"], "not_run_incomplete")
        self.assertEqual(binary["test"]["holm_input_p"], 1.0)
        self.assertIsNone(binary["test"]["raw_p"])
        self.assertIsNone(binary["test"]["holm_adjusted_p"])
        self.assertIsNone(binary["test"]["reject"])
        self.assertEqual(binary["mean"], 1.25)
        self.assertIsNone(binary["mean_ci95"])

    def test_paired_intervals_sorted_and_holm_family_keeps_missing_position(self):
        report = v4.analyze_tasks({"nas": sample("nas"), "binary": {}})
        nas, binary = (report["tasks"][task] for task in ("nas", "binary"))
        self.assertEqual(nas["complete_seeds"], list(range(305001, 305021)))
        self.assertIsNone(binary["interaction"]["mean"])
        seed_results = nas["seed_results"]
        interaction = nas["interaction"]
        raw = interaction["test"]["raw_p"]
        self.assertEqual(interaction["test"]["holm_adjusted_p"], 2 * raw)
        self.assertTrue(interaction["test"]["reject"])
        self.assertEqual(seed_results[0]["interaction"], 1.25)
        self.assertEqual(seed_results[0]["secondary_contrasts"]["S_G"], -0.25)
        self.assertIn("deepseek_minus_random_uniform", nas["secondary_contrasts"])
        self.assertNotIn("deepseek_minus_random_uniform", binary["secondary_contrasts"])
        indices = np.random.default_rng(0).integers(0, 20, size=(10_000, 20))
        vector = np.array([row["interaction"] for row in seed_results])
        expected = np.quantile(vector[indices].mean(axis=1), [.025, .975], method="linear")
        np.testing.assert_array_equal(interaction["mean_ci95"], expected)
        with patch.object(v4.np.random, "default_rng", wraps=np.random.default_rng) as rng:
            v4.analyze_tasks({"nas": sample("nas", 19), "binary": sample("binary", 2)})
        self.assertEqual(rng.call_count, 2)

    def test_holm_monotonic_and_independent_of_input_order(self):
        self.assertEqual(v4.holm_adjust({"nas": .04, "binary": .03}), {"nas": .06, "binary": .06})

    def test_fail_closed_on_unmatched_arm_or_initial_qd(self):
        pairs = sample("nas", 2)
        del pairs[305001]["D-U"]
        with self.assertRaisesRegex(ValueError, "Partial"):
            v4.analyze_tasks({"nas": pairs, "binary": {}})
        pairs = sample("nas", 2)
        pairs[305001]["D-U"]["initial_qd"] += 1
        with self.assertRaisesRegex(ValueError, "starting QD-score"):
            v4.analyze_tasks({"nas": pairs, "binary": {}})


if __name__ == "__main__":
    unittest.main()
