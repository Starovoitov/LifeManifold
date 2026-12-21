import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_deepseek_selector_collection as driver
from scripts.deepseek_selector_api import CollectionPause


class CollectionDriverTest(unittest.TestCase):
    def test_stub_never_calls_live_services_and_uses_disjoint_seeds(self):
        stub_seeds = set(driver.STUB_PLANNED + driver.STUB_RESERVES)
        real_seeds = set(driver.PLANNED + driver.RESERVES)
        self.assertFalse(real_seeds & stub_seeds)
        self.assertNotIn(305901, stub_seeds)
        fake_report = {"status": "complete", "tasks": {}}
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "stub"
            args = argparse.Namespace(mode="stub", scenario="baseline",
                                      nas_table=Path("nas"), nas_grid=Path("grid"), output=output)
            with (patch.object(driver, "build_manifest", return_value={"mode": "stub"}),
                  patch.object(driver, "load_tasks", return_value={}),
                  patch.object(driver, "validate_evidence") as validate,
                  patch.object(driver, "DeepSeekClient") as client,
                  patch.object(driver, "fetch_mapping") as mapping,
                  patch.object(driver, "run_collection", return_value=fake_report) as run):
                self.assertEqual(driver.execute(args), fake_report)
                self.assertTrue((output / "batch-result.json").is_file())
                self.assertEqual(run.call_args.kwargs["planned"], driver.STUB_PLANNED)
                self.assertEqual(run.call_args.kwargs["reserves"], driver.STUB_RESERVES)
                validate.assert_not_called()
                client.assert_not_called()
                mapping.assert_not_called()

    def test_live_requires_key_before_preflight_or_network(self):
        args = argparse.Namespace(mode="collect", registration_url="https://osf.io/abcde/")
        with (patch.dict(driver.os.environ, {"DEEPSEEK_API_KEY": ""}),
              patch.object(driver, "build_manifest") as manifest,
              patch.object(driver, "fetch_mapping") as mapping):
            with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                driver.execute(args)
            manifest.assert_not_called()
            mapping.assert_not_called()

    def test_live_evidence_failure_blocks_network(self):
        args = argparse.Namespace(mode="collect", registration_url="https://osf.io/abcde/",
                                  nas_table=Path("nas"), nas_grid=Path("grid"),
                                  technical_evidence=Path("missing.zip"))
        with (patch.dict(driver.os.environ, {"DEEPSEEK_API_KEY": "fixture"}),
              patch.object(driver, "build_manifest", return_value={}),
              patch.object(driver, "load_tasks", return_value={}),
              patch.object(driver, "validate_evidence", side_effect=ValueError("not verified")),
              patch.object(driver, "DeepSeekClient") as client,
              patch.object(driver, "fetch_mapping") as mapping):
            with self.assertRaisesRegex(ValueError, "not verified"):
                driver.execute(args)
            client.assert_not_called()
            mapping.assert_not_called()

    def test_live_preflight_precedes_client_and_freezes_real_seed_schedule(self):
        order = []
        with tempfile.TemporaryDirectory() as folder:
            args = argparse.Namespace(mode="collect", registration_url="https://osf.io/abcde/",
                                      nas_table=Path("nas"), nas_grid=Path("grid"),
                                      output=Path(folder) / "live", technical_evidence=Path("check.zip"))
            with (patch.dict(driver.os.environ, {"DEEPSEEK_API_KEY": "fixture"}),
                  patch.object(driver, "build_manifest", return_value={"mode": "collect"}),
                  patch.object(driver, "load_tasks", return_value={}),
                  patch.object(driver, "validate_evidence",
                               side_effect=lambda *_: order.append("evidence") or {}),
                  patch.object(driver, "fetch_mapping", side_effect=lambda *_: order.append("mapping")),
                  patch.object(driver, "DeepSeekClient") as client,
                  patch.object(driver, "run_collection", return_value={"status": "complete"}) as run):
                client.side_effect = lambda *_: order.append("client") or client.return_value
                self.assertEqual(driver.execute(args)["status"], "complete")
                self.assertEqual(order, ["evidence", "mapping", "client"])
                self.assertEqual(run.call_args.kwargs["planned"], driver.PLANNED)
                self.assertEqual(run.call_args.kwargs["reserves"], driver.RESERVES)
                factory = run.call_args.args[2]
                self.assertIs(factory("nas", 305001, "D-U"), factory("binary", 305002, "D-M"))
                client.assert_called_once()

    def test_stub_distinguishes_abort_fallback_and_pause(self):
        parent = {"ops": ["none"] * 6}
        rows = []
        recovery = driver.stub_factory("recovery")
        abort = recovery("nas", driver.STUB_PLANNED[0], "D-U")
        self.assertIsNotNone(abort("nas", parent, rows.append).candidate)
        self.assertIsNotNone(abort("nas", parent, rows.append).candidate)
        result = abort("nas", parent, rows.append)
        self.assertEqual((result.attempts, result.model_responses), (3, 0))
        self.assertEqual([row["attempt"] for row in rows[-3:]], [1, 2, 3])
        fallback = recovery("nas", driver.STUB_PLANNED[1], "D-M")
        fallback("nas", parent, rows.append)
        result = fallback("nas", parent, rows.append)
        self.assertEqual((result.candidate, result.attempts, result.model_responses),
                         (None, 3, 3))
        pause = driver.stub_factory("pause")("nas", driver.STUB_PLANNED[0], "D-U")
        pause("nas", parent, rows.append)
        with self.assertRaisesRegex(CollectionPause, "stub release discrepancy"):
            pause("nas", parent, rows.append)
        self.assertEqual(rows[-1]["transport"], "stub")
