"""Verify the sealed Study 3 timeout continuation without network or Git."""

import hashlib
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from unittest.mock import patch

from test_nas_context_ablation_confirmatory import FIXTURE_KEY, MockPOST, SyntheticNasTask, read_json
from test_nas_context_ablation_technical import PAGE
from worldspace.selector_followup.study3 import (
    collection, confirmatory, continuation, live_audit, pricing, replay, transport,
)


class BreakAfterFirstSeed:
    def __init__(self, error):
        self.lock = Lock()
        self.count = 0
        self.error = error
        self.ok = MockPOST()

    def open(self, outbound, *, timeout):
        with self.lock:
            self.count += 1
            fail = self.count == 9
        if fail:
            raise self.error()
        return self.ok.open(outbound, timeout=timeout)


class ContinuationAuditTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.original = self.root / "original"
        self.output = self.root / "continued"
        self.journal = self.output / "collection"
        self.marker = self.output / "continuation.json"
        self.enterContext(patch.multiple(
            confirmatory, PLANNED=(101, 102, 103), RESERVES=(104,), STEPS=1, TARGET=3,
        ))
        self.enterContext(patch("socket.socket", side_effect=AssertionError("network disabled")))
        self.task = SyntheticNasTask()
        self.preflight = {
            "git_commit": "a" * 40,
            "registration": {"osf_id": "abc12"},
            "technical_check": {"manifest_sha256": "d" * 64},
            "schedule": {"planned": [101, 102, 103], "reserves": [104], "steps": 1, "target": 3},
            "source": {
                "inputs": {"nas_table_sha256": "b" * 64},
                "source_sha256": {"worldspace/selector_followup/study3/prompt.py": "c" * 64},
                "python": "3.11",
            },
        }

    def _pause(self, error=TimeoutError):
        with (
            patch.object(pricing, "fetch_pricing", return_value=PAGE),
            patch.object(confirmatory, "DeepSeekClient", side_effect=lambda **kw:
                         transport.DeepSeekClient(**kw, opener=BreakAfterFirstSeed(error))),
        ):
            result = confirmatory.run(
                self.task, self.original, preflight=self.preflight, cap_usd="100", api_key=FIXTURE_KEY,
            )
        self.assertEqual(result["status"], "paused")
        return replay.replay(self.original / "collection")

    def _continue(self, opener=None):
        prior = self._pause()
        verified = continuation.prepare(
            self.original, preflight={**self.preflight, "git_commit": "e" * 40},
            expected_audit_sha256=continuation.audit_sha256(prior),
        )
        opener = MockPOST() if opener is None else opener
        with (
            patch.object(pricing, "fetch_pricing", return_value=PAGE + b"\n"),
            patch.object(continuation, "DeepSeekClient", side_effect=lambda **kw:
                         transport.DeepSeekClient(**kw, opener=opener)),
        ):
            continuation.run(self.task, self.output, prepared=verified, api_key=FIXTURE_KEY)
        return prior

    def test_audits_the_original_prefix_then_advances_in_schedule_order(self):
        prior = self._continue()
        result = replay.replay(self.journal)
        self.assertEqual(result["collection_status"], "complete")
        self.assertEqual(result["complete_seeds"], [101, 103, 104])
        self.assertEqual(result["used_reserves"], [104])
        self.assertEqual(result["spend_audit"]["attempts"], prior["spend_audit"]["attempts"] + 16)
        self.assertEqual(result["continuation"], {
            "marker_sha256": hashlib.sha256(self.marker.read_bytes()).hexdigest(),
            "prior_audit_sha256": continuation.audit_sha256(prior),
            "pause_receipt_sha256": prior["terminal_receipt_sha256"],
            "excluded_seed": 102,
        })
        self.assertEqual(replay.replay(self.original / "collection", audit_only=True), prior)
        summary = read_json(self.journal / "collection_summary.json")
        self.assertEqual([block["status"] for block in summary["blocks"]],
                         ["complete", "paused", "complete", "complete"])
        self.assertEqual(summary["blocks"][-1]["replaces_seed"], 102)
        self.assertNotIn("fp_mocked", json.dumps(result))
        self.assertNotIn("seed_metrics", result)

    def test_rejects_rehashed_claims_about_the_prior_audit_and_preflight(self):
        self._continue()
        marker = read_json(self.marker)
        for field, expectation in (
            ("prior_audit", "independent replay"),
            ("prior_audit_sha256", "prior audit SHA-256"),
            ("pause_receipt_sha256", "pause receipt was not found"),
            ("collection_manifest_sha256", "different collection manifest"),
            ("continuation_preflight", "pinned original inputs"),
            ("extra", "marker schema"),
        ):
            with self.subTest(field=field):
                changed = deepcopy(marker)
                if field == "prior_audit":
                    changed[field]["complete_seeds"] = []
                    changed["prior_audit_sha256"] = continuation.audit_sha256(changed[field])
                elif field == "continuation_preflight":
                    changed[field]["source"]["python"] = "3.12"
                else:
                    changed[field] = "0" * 64
                self.marker.write_bytes(collection._json(changed))
                with self.assertRaisesRegex(replay.AuditError, expectation):
                    replay.replay(self.journal)

    def test_requires_subsequent_evidence_and_does_not_cross_a_second_pause(self):
        class NoReply:
            def open(self, outbound, *, timeout):
                raise TimeoutError

        prior = self._continue(NoReply())
        result = replay.replay(self.journal)
        self.assertEqual(result["collection_status"], "paused")
        self.assertEqual(result["complete_seeds"], [101])
        self.assertGreater(result["spend_audit"]["attempts"], prior["spend_audit"]["attempts"])
        self.assertNotEqual(result["terminal_receipt_sha256"], prior["terminal_receipt_sha256"])
        self.assertFalse((self.journal / "104").exists())
        (self.journal / "seed-103.json").unlink()
        (self.journal / "103").rename(self.root / "subsequent-evidence")
        with self.assertRaisesRegex(replay.AuditError, "missing subsequent sealed evidence"):
            replay.replay(self.journal)

    def test_requires_archived_summaries_and_reparses_refreshed_pricing(self):
        self._continue()
        for name in ("prior_collection_summary.json", "prior_confirmatory_summary.json"):
            archive = self.output / name
            original = archive.read_bytes()
            altered = read_json(archive)
            altered["status"] = "complete"
            archive.write_bytes(collection._json(altered))
            with self.assertRaisesRegex(replay.AuditError, "archived summary disagrees"):
                replay.replay(self.journal)
            archive.unlink()
            with self.assertRaisesRegex(replay.AuditError, name):
                replay.replay(self.journal)
            archive.write_bytes(original)
        refreshed = self.output / "continuation_pricing.html"
        modified = PAGE.replace(b"$3.00", b"$3.20")
        self.assertNotEqual(modified, PAGE)
        refreshed.write_bytes(modified)
        with self.assertRaisesRegex(replay.AuditError, "pricing SHA-256"):
            replay.replay(self.journal)
        marker = read_json(self.marker)
        marker["refreshed_pricing_sha256"] = hashlib.sha256(modified).hexdigest()
        self.marker.write_bytes(collection._json(marker))
        with self.assertRaisesRegex(replay.AuditError, "pricing terms differ"):
            replay.replay(self.journal)

    def test_rejects_ambiguous_network_failure_even_if_latched_as_transport_uncertainty(self):
        audit = self._pause(ConnectionResetError)
        journal = self.original / "collection"
        receipt = read_json(journal / "102" / "receipt.json")
        with self.assertRaisesRegex(replay.AuditError, "ineligible timeout pause evidence"):
            live_audit.reconcile_timeout(journal, receipt, audit["spend_audit"])


if __name__ == "__main__":
    unittest.main()
