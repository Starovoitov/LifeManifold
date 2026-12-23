import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.deepseek_selector_api import CollectionPause
from scripts.run_nas_context_ablation import (
    STUB_PLANNED,
    _Study3NasTask,
    _fixtures,
    _load_nas,
    _stub_factory,
)
from worldspace.selector_followup.collection import CollectionInfrastructureError
from worldspace.selector_followup.study3 import prompt, request
from worldspace.selector_followup.tasks import _NasTask


class OfflineDriverTests(unittest.TestCase):
    def test_all_eight_arms_and_maximum_prefix_in_prompt_fixtures(self):
        report = _fixtures()
        self.assertTrue(report["not_confirmatory_data"])
        self.assertEqual(len(report["fixtures"]), 32)
        by_condition = {
            tuple(case["arm"]): case
            for case in report["fixtures"]
            if case["prior_ids"] == 219
        }
        self.assertEqual(len(by_condition), 8)
        for g in (0, 1):
            for s in ("U", "M"):
                shown = by_condition[g, 1, s]
                withheld = by_condition[g, 0, s]
                self.assertGreater(shown["input_bytes"], withheld["input_bytes"])
                self.assertNotEqual(shown["user_prompt_sha256"], withheld["user_prompt_sha256"])

    def test_synthetic_attempt_budget_is_shared_across_arms(self):
        factory = _stub_factory("baseline", attempt_limit=1)
        parent = {"ops": ["none"] * 6}
        base = prompt.render_user(tuple(parent["ops"]), [], goal=False, history=False)
        attempts = []
        a = factory(STUB_PLANNED[0], (0, 0, "U"))
        b = factory(STUB_PLANNED[0], (0, 0, "M"))
        self.assertIsNotNone(a("nas", parent, base, attempts.append).candidate)
        with self.assertRaisesRegex(CollectionPause, "attempt limit"):
            b("nas", parent, base, attempts.append)
        self.assertEqual(len(attempts), 1)

    def test_recovery_stub_distinguishes_invalid_completion_and_no_response(self):
        factory = _stub_factory("recovery")
        arm = (0, 0, "U")
        parent = {"ops": ["none"] * 6}
        base = prompt.render_user(tuple(parent["ops"]), [], goal=False, history=False)
        for seed, slot, complete in ((STUB_PLANNED[0], 3, False), (STUB_PLANNED[1], 4, True)):
            with self.subTest(seed=seed):
                propose = factory(seed, arm)
                for _ in range(slot - 1):
                    propose("nas", parent, base, lambda _: None)
                attempts = []
                result = propose("nas", parent, base, attempts.append)
                self.assertIsNone(result.candidate)
                self.assertIsNone(result.parsed)
                self.assertEqual(len(attempts), request.MAX_HTTP_ATTEMPTS)
                self.assertEqual(sum(row["model_response"] for row in attempts), result.model_responses)
                self.assertTrue(all(bool(row["invalid_ops_sha256"]) is complete for row in attempts))

    def test_nonfrozen_benchmark_is_rejected(self):
        with TemporaryDirectory() as directory:
            table, edges = (Path(directory) / file for file in ("table.jsonl", "edges.json"))
            for path in (table, edges, table.with_suffix(".meta.json")):
                path.write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "not the frozen input"):
                _load_nas(table, edges)

    def test_local_lookup_failure_has_an_explicit_infrastructure_classification(self):
        task = object.__new__(_Study3NasTask)
        with patch.object(_NasTask, "evaluate", side_effect=RuntimeError("missing frozen row")):
            with self.assertRaisesRegex(CollectionInfrastructureError, "Frozen NAS evaluation failed"):
                task.evaluate({"ops": ["none"] * 6})
