"""Tests for Phase 4 descriptive reporting without archived run data."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import confirmatory_descriptives as report


def example_runs():
    arms = {
        report.REFERENCE: 10,
        "A-live-uniform": 12,
        "A-const-minfit": 7,
        "A-live-minfit": 8,
        "B-genetic": 14,
        "B-random": 9,
        "C-state-aware-median": 13,
        "B-llm": 10,
        "C-static": 10,
    }
    return {
        arm: [
            (
                Path(),
                {
                    report.AUC: baseline + shift,
                    report.QD: baseline + shift + 1,
                    "llm_calls_attempted": 140 if arm == "C-state-aware-median" else 200,
                    "llm_calls_completed": 140 if arm == "C-state-aware-median" else 200,
                    "llm_calls_forfeited": 60 if arm == "C-state-aware-median" else 0,
                    "fallbacks": 0,
                },
            )
            for shift in range(20)
        ]
        for arm, baseline in arms.items()
    }


class ConfirmatoryDescriptivesTest(unittest.TestCase):
    def test_seed_pair_intervals_and_resource_descriptives(self):
        stats = report.descriptives(example_runs())
        self.assertNotIn("B-llm", stats["mean_auc_by_arm"])
        self.assertNotIn("C-static", stats["mean_auc_by_arm"])
        self.assertEqual(stats["contrasts"]["selector"]["mean_auc"], -3)
        self.assertEqual(stats["contrasts"]["selector"]["ci95_mean_auc"], [-3, -3])
        self.assertEqual(stats["contrasts"]["allocation"]["mean_terminal_qd"], 3)
        self.assertEqual(stats["interaction"]["mean_auc"], -1)
        self.assertEqual(stats["llm_slot_fallbacks"][report.REFERENCE], {"slots": 4000, "fallbacks": 0})
        self.assertEqual(stats["llm_slot_fallbacks"]["C-state-aware-median"], {"slots": 2800, "fallbacks": 0})
        self.assertAlmostEqual(stats["median_policy_mutation_share"], .30)
        self.assertAlmostEqual(stats["linear_auc_interpolation"], 20.7)

    def test_inconsistent_call_accounting_is_rejected(self):
        runs = example_runs()
        runs["C-state-aware-median"][0][1]["llm_calls_forfeited"] = 61
        with self.assertRaisesRegex(ValueError, "call accounting"):
            report.descriptives(runs)

    def test_trace_excludes_initialization_and_checks_saved_auc(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            rows = (
                {"proposals": proposal, report.QD: 0 if proposal <= 20 else proposal - 20}
                for proposal in range(1, 221)
            )
            (run / "archive_trace.jsonl").write_text(
                "\n".join(map(json.dumps, rows)), encoding="utf-8"
            )
            traces = report.read_traces([(run, {report.AUC: 100.5})])
            np.testing.assert_array_equal(traces[0], np.arange(1, 201))
            with self.assertRaisesRegex(ValueError, "differs from saved AUC"):
                report.read_traces([(run, {report.AUC: 100})])


if __name__ == "__main__":
    unittest.main()
