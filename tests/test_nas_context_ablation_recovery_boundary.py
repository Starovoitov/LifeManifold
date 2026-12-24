"""Verify the collector's two-pause boundary with an offline proposal stub."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.deepseek_selector_api import CollectionPause
from test_selector_followup_study3_collection import FixtureTask, respond
from worldspace.selector_followup.study3 import collection


class RecoveryBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "collection"
        self.summary = self.output / "collection_summary.json"
        self.config = dict(planned=(11, 12, 13, 14), reserves=(21, 22, 23, 24), steps=1, target=4)

    def collect(self, *, pause=None, **options):
        def factory(seed, arm):
            def propose(_task, parent, _prompt, log):
                if arm == collection.ARMS[0]:
                    if seed == pause:
                        raise CollectionPause("synthetic timeout")
                    if seed in {11, 14}:
                        return respond(log, None, tries=3, responses=0)
                return respond(log, parent)

            return propose

        return collection.collect(FixtureTask(), self.output, factory, **self.config, **options)

    def staged_prefix(self):
        first = self.collect(pause=12)["blocks"][-1]["receipt_sha256"]
        self.summary.unlink()
        second = self.collect(pause=21, resume=True, reconciled_pause_receipt_sha256=first)
        self.assertEqual(second["status"], "paused")
        self.summary.unlink()
        return dict(
            resume=True,
            earlier_reconciled_pause_receipt_sha256=first,
            reconciled_pause_receipt_sha256=second["blocks"][-1]["receipt_sha256"],
        )

    def snapshot(self):
        return {p.relative_to(self.output): p.read_bytes() for p in self.output.rglob("*") if p.is_file()}

    def assert_refused(self, reason, **options):
        before = self.snapshot()
        with patch.object(collection, "_run_block") as work:
            result = self.collect(**options)
        work.assert_not_called()
        self.assertEqual(result["status"], "manual_reconciliation")
        self.assertEqual(result["reconciliation"]["reason"], reason)
        self.assertEqual(self.snapshot(), before)

    def test_two_pauses_preserve_chain_and_exclusion_order(self):
        options = self.staged_prefix()
        before = self.snapshot()
        with patch.object(collection, "_run_block", wraps=collection._run_block) as work:
            result = self.collect(**options)
        self.assertEqual([call.args[2]["seed"] for call in work.call_args_list], [22, 23, 24])
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["complete_seeds"], [13, 22, 23, 24])
        self.assertEqual(result["used_reserves"], [21, 22, 23, 24])
        self.assertEqual(
            [(b["seed"], b["replaces_seed"], b["offset"], b["status"]) for b in result["blocks"]],
            [(11, None, 0, "technical_abort"), (12, None, 1, "paused"), (13, None, 2, "complete"),
             (14, None, 3, "technical_abort"), (21, 11, 0, "paused"), (22, 12, 1, "complete"),
             (23, 14, 2, "complete"), (24, 21, 3, "complete")],
        )
        self.assertEqual(result["blocks"][5]["previous_receipt_sha256"],
                         options["reconciled_pause_receipt_sha256"])
        self.assertEqual({name: (self.output / name).read_bytes() for name in before}, before)

    def test_refuses_bad_digests_and_summary(self):
        options = self.staged_prefix()
        earlier = "earlier_reconciled_pause_receipt_sha256"
        terminal = "reconciled_pause_receipt_sha256"
        self.assert_refused("reconciled_pause_receipt_mismatch", resume=True, **{terminal: options[terminal]})
        self.assert_refused("reconciled_pause_receipt_mismatch",
                            **(options | {earlier: options[terminal], terminal: options[earlier]}))
        self.assert_refused("reconciled_pause_receipt_mismatch", **(options | {terminal: "f" * 64}))
        for invalid in (
            {earlier: options[terminal]}, {terminal: None}, {earlier: "X" * 64}, {"resume": False},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.collect(**(options | invalid))
        for summary in (self.summary, self.summary.with_suffix(".json.partial")):
            with self.subTest(summary=summary.name):
                summary.write_text("{}\n")
                self.assert_refused("reconciled_pause_requires_prefix_without_summary", **options)
                summary.unlink()

    def test_refuses_corruption_and_missing_later_pause(self):
        options = self.staged_prefix()
        file = self.output / "13" / "G0H0U.attempts.jsonl"
        original = file.read_bytes()
        file.write_bytes(original + b"corrupt")
        self.assert_refused("corrupt_block", **options)
        file.write_bytes(original)
        for name in ("13", "seed-13.json"):
            (self.output / name).rename(self.root / name)
        self.assert_refused("gap_before_existing_blocks", **options)
        for name in ("13", "seed-13.json"):
            (self.root / name).rename(self.output / name)
        for name in ("21", "seed-21.json"):
            (self.output / name).rename(self.root / name)
        self.assert_refused("missing_reconciled_pause", **options)

    def test_refuses_evidence_after_named_terminal(self):
        options = self.staged_prefix()
        self.collect(pause=22, **options)
        self.summary.unlink()
        self.assert_refused("blocks_after_reconciled_pause", **options)

    def test_new_pause_is_sealed_without_trying_next_block(self):
        options = self.staged_prefix()
        with patch.object(collection, "_run_block", wraps=collection._run_block) as work:
            result = self.collect(pause=22, **options)
        self.assertEqual([call.args[2]["seed"] for call in work.call_args_list], [22])
        self.assertEqual(result["status"], "paused")
        last = result["blocks"][-1]
        self.assertEqual((last["seed"], last["status"]), (22, "paused"))
        self.assertEqual(collection._object((self.output / "22" / "receipt.json").read_bytes()), last)
        self.assert_refused("reconciled_pause_requires_prefix_without_summary", **options)

    def test_exhausted_schedule_does_not_start_new_work(self):
        self.config["reserves"] = (21,)
        options = self.staged_prefix()
        with patch.object(collection, "_run_block") as work:
            result = self.collect(**options)
        work.assert_not_called()
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["complete_seeds"], [13])
