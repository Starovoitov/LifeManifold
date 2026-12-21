import threading
import unittest
from types import SimpleNamespace

from scripts import run_deepseek_selector_check as check


class DeepSeekSelectorCheckTest(unittest.TestCase):
    def test_trace_decomposes_early_and_late_archive_updates(self):
        baseline = 10.0
        rows = [{"step": step, "gain_new": 0.0, "gain_replacement": 0.0, "qd_score": baseline}
                for step in range(1, 201)]
        self.assertEqual(check.check_auc_trace(baseline, rows), (baseline, 0.0, 0.0))
        rows[0]["gain_new"] = 2.0
        rows[-1]["gain_replacement"] = 3.0
        for row in rows:
            row["qd_score"] += 2.0
        rows[-1]["qd_score"] += 3.0
        auc, new, replace = check.check_auc_trace(baseline, rows)
        self.assertEqual(new, 2.0)
        self.assertAlmostEqual(replace, 1.5 / 199)
        self.assertAlmostEqual(auc, baseline + new + replace)
        rows[10]["qd_score"] += 1.0
        with self.assertRaisesRegex(ValueError, "does not match"):
            check.check_auc_trace(baseline, rows)

    def test_pair_has_two_concurrent_starts_in_preregistered_order(self):
        events = []
        rendezvous = threading.Barrier(2, timeout=5)

        def launch(arm):
            rendezvous.wait()
            return arm

        order = ["D-M", "D-U"]
        self.assertEqual(check.dispatch_pair(order, launch, events.append), order)
        self.assertEqual([event["arm"] for event in events], order)

    def test_check_cycles_fixed_parents_and_applies_per_task_threshold(self):
        class FakeClient:
            def __init__(self):
                self.calls = []

            def propose(self, task, parent, log):
                self.calls.append((task, parent))
                log({"usage_available": task == "nas"})
                failed = len(self.calls) in (20, 39, 40)
                return SimpleNamespace(candidate=None if failed else parent,
                                       attempts=1, model_responses=1)

        elites = [{"cell": 1, "parent_id": "first", "genotype": {"rows": ["0"]}},
                  {"cell": 2, "parent_id": "second", "genotype": {"rows": ["1"]}}]
        plan = {"parents": {task: {"elites": elites} for task in check.TASK_NAMES}}
        client = FakeClient()
        rows = []
        report = check.run_technical(plan, client, rows.append)
        self.assertEqual(len(client.calls), 40)
        self.assertEqual(client.calls[:4], [("nas", elite["genotype"]) for elite in elites] * 2)
        self.assertEqual(report["nas"]["valid"], 19)
        self.assertEqual(report["nas"]["attempts_with_usage"], 20)
        self.assertTrue(report["nas"]["passed"])
        self.assertEqual(report["binary"]["valid"], 18)
        self.assertEqual(report["binary"]["attempts_with_usage"], 0)
        self.assertFalse(report["binary"]["passed"])
        self.assertEqual(len(rows), 120)
        self.assertTrue(all(row["seed"] == 305901 for row in rows))
        self.assertFalse(any(row.get("fallback_applied") for row in rows))


if __name__ == "__main__":
    unittest.main()
