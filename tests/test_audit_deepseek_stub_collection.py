from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from scripts import audit_deepseek_stub_collection as audit


START = "2026-12-21T04:56:00+00:00"
AFTER = "2026-12-21T04:56:01+00:00"
GENOTYPE = {"ops": ["none"] * 6}


def initial_rows():
    return [
        {
            "event": "proposal",
            "task": "nas",
            "arm": None,
            "phase": "initialization",
            "step": step,
            "status": "evaluated",
            "generator_used": "random",
            "attempts": 0,
            "model_responses": 0,
            "candidate_after_repair": GENOTYPE,
            "destination_cell": 0,
            "fitness": 1.0,
            "destination_prior_occupied": step > 1,
            "incumbent_fitness": 1.0 if step > 1 else None,
            "insertion": "new_cell" if step == 1 else "rejected",
            "gain_new": 1.0 if step == 1 else 0.0,
            "gain_replacement": 0.0,
            "qd_score": 1.0,
            "coverage": 1,
        }
        for step in range(1, 21)
    ]


def search_rows(steps=200):
    template = initial_rows()[-1]
    for step in range(1, steps + 1):
        yield {
            "event": "attempt",
            "task": "nas",
            "arm": "D-U",
            "seed": audit.BASE_SEEDS[0],
            "step": step,
            "attempt": 1,
            "transport": "stub",
            "schema_status": "stub_valid",
            "model_response": True,
            "schema_valid": True,
            "started_at_utc": AFTER,
            "ended_at_utc": AFTER,
            "http_status": None,
            "usage_available": False,
            "pause_reason": None,
        }
        yield {
            **template,
            "arm": "D-U",
            "seed": audit.BASE_SEEDS[0],
            "phase": "search",
            "step": step,
            "generator_used": "deepseek",
            "fallback": False,
            "parent_genotype": GENOTYPE,
            "attempts": 1,
            "model_responses": 1,
        }


class AuditTraceTest(unittest.TestCase):
    def run_arm(self, rows, scenario="baseline"):
        with tempfile.TemporaryDirectory() as output:
            path = Path(output) / "D-U.jsonl"
            original = "".join(json.dumps(row) + "\n" for row in rows)
            path.write_text(original)
            try:
                return audit._check_search(
                    audit.read_ledger(path), "nas", audit.BASE_SEEDS[0], "D-U", scenario,
                    audit._initial_archive(initial_rows(), "nas"), audit._instant(START),
                )
            finally:
                self.assertEqual(original, path.read_text())

    def test_completed_arm_checks_all_attempts_and_auc(self):
        complete, steps, attempts, fallbacks, auc = self.run_arm(list(search_rows()))
        self.assertEqual((complete, steps, attempts, fallbacks), ("complete", 200, 200, 0))
        self.assertEqual(auc, (1.0, 0.0, 0.0))

    def test_auc_excludes_initialization_and_weights_last_increment(self):
        rows = [
            {"step": step, "qd_score": 3.0 if step < 200 else 7.0,
             "gain_new": 2.0 if step == 1 else 0.0,
             "gain_replacement": 4.0 if step == 200 else 0.0}
            for step in range(1, 201)
        ]
        auc, new, replace = audit._check_auc(1.0, rows)
        self.assertAlmostEqual(auc, 3.0 + 2.0 / 199)
        self.assertEqual(new, 2.0)
        self.assertAlmostEqual(replace, 2.0 / 199)
        rows[10]["qd_score"] += 1
        with self.assertRaisesRegex(audit.AuditError, "does not match gains"):
            audit._check_auc(1.0, rows)

    def test_detects_transport_and_attempt_prematurely_started(self):
        for field, value, diagnostic in (
            ("transport", "http", "transport-free"),
            ("started_at_utc", "2026-12-21T04:55:59Z", "predates"),
        ):
            with self.subTest(field=field):
                rows = list(search_rows())
                rows[0][field] = value
                with self.assertRaisesRegex(audit.AuditError, diagnostic):
                    self.run_arm(rows)

    def test_retains_abort_attempts_without_counting_a_complete_arm(self):
        rows = list(search_rows(3))
        valid_attempt, proposal = rows[-2:]
        rows[-2:] = [
            {**valid_attempt, "attempt": index, "schema_status": "stub_no_model_response",
             "model_response": False, "schema_valid": False}
            for index in range(1, 4)
        ] + [
            {**proposal, "attempts": 3, "model_responses": 0, "qd_score": None,
             "generator_used": None, "status": "technical_abort",
             "abort_reason": "no_model_response"}
        ]
        self.assertEqual(self.run_arm(rows, "recovery"), ("technical_abort", 2, 5, 0, None))
        with self.assertRaisesRegex(audit.AuditError, "matching retained attempts"):
            self.run_arm(rows[:-2] + rows[-1:], "recovery")

    def test_rejects_truncated_log(self):
        with self.assertRaisesRegex(audit.AuditError, "truncated"):
            self.run_arm(list(search_rows(3)))

    def test_scenarios_lock_replacements_to_each_tasks_queue(self):
        baseline = audit._schedule("baseline")
        for rows in baseline.values():
            self.assertEqual(len(rows), 20)
            self.assertTrue(all(replaced is None and status == "complete"
                                for _, replaced, status, _ in rows))
        recovery = audit._schedule("recovery")
        self.assertEqual(recovery["nas"][20:], [(305971, 305951, "complete", None)])
        self.assertEqual([row[:2] for row in recovery["binary"][20:]],
                         list(zip(range(305971, 305976), range(305951, 305956))))
        self.assertEqual(sum(row[2] == "complete" for row in recovery["binary"]), 19)
        self.assertEqual(audit._schedule("pause"),
                         {"nas": [(305951, None, "paused", "D-U")], "binary": []})

    def test_cli_reports_missing_evidence_without_creating_any(self):
        with tempfile.TemporaryDirectory() as output:
            stream = StringIO()
            with redirect_stdout(stream):
                self.assertEqual(audit.main([output]), 1)
            self.assertEqual(list(Path(output).iterdir()), [])
        self.assertEqual(json.loads(stream.getvalue())["audit_status"], "failed")


if __name__ == "__main__":
    unittest.main()
