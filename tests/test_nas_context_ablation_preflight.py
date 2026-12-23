"""Network-free tests for the confirmatory launcher authorization boundary."""

import hashlib
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.run_nas_context_ablation import main
from worldspace.selector_followup.study3 import confirmatory


class ConfirmatoryPreflightTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.receipt = self.root / "registration.json"
        self.protocol = self.root / "registered-protocol.pdf"
        self.protocol.write_bytes(b"%PDF-1.6\nsynthetic OSF fixture\n")
        self.registration = {
            "osf_id": "test1",
            "registered_display": "Dec 1, 2026, 9:17 AM",
            "protocol_sha256": hashlib.sha256(self.protocol.read_bytes()).hexdigest(),
        }
        self.receipt.write_text(json.dumps(self.registration, indent=2))
        self.expected = "e" * 40
        self.arguments = [
            "--registration", str(self.receipt), "--protocol", str(self.protocol),
            "--technical-check", str(self.root / "technical"), "--expected-commit", self.expected,
        ]

    def test_hash_attests_local_pdf_without_inventing_timestamp_precision(self):
        evidence = confirmatory._registration(self.receipt, self.protocol)
        self.assertEqual(evidence["registered_display"], self.registration["registered_display"])
        self.assertEqual(evidence["metadata_verification"], "operator_attested")
        self.assertEqual(evidence["protocol_sha256"], self.registration["protocol_sha256"])
        self.assertNotIn("registered_utc", evidence)
        self.protocol.write_bytes(b"%PDF-1.6\nchanged\n")
        with self.assertRaisesRegex(ValueError, "does not match"):
            confirmatory._registration(self.receipt, self.protocol)

    def test_bad_commit_or_dirty_checkout_block_before_any_evidence_read(self):
        with self.assertRaisesRegex(ValueError, "40-character"):
            confirmatory._revision(self.root, self.expected[:7])
        steps = (str(self.root), self.expected, " M source.py")
        with patch.object(confirmatory.subprocess, "run",
                          side_effect=[type("Result", (), {"stdout": v}) for v in steps]):
            with self.assertRaisesRegex(ValueError, "requires the expected clean Git revision"):
                confirmatory._revision(self.root, self.expected)

    def test_live_flag_cannot_be_inferred_from_preflight_or_cap(self):
        with patch("scripts.run_nas_context_ablation._prepare_confirmatory") as prepare, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                main(["collect", *self.arguments, "--output", str(self.root / "out"), "--cap-usd", "45"])
            self.assertEqual(exc.exception.code, 2)
            prepare.assert_not_called()
        self.assertFalse((self.root / "out").exists())

    def test_preflight_dispatch_cannot_read_the_api_key_or_run(self):
        with (
            patch("scripts.run_nas_context_ablation._prepare_confirmatory", return_value=(object(), {"test": True})),
            patch("scripts.run_nas_context_ablation.os.environ") as environment,
            patch.object(confirmatory, "run") as run,
            redirect_stdout(io.StringIO()) as stdout,
        ):
            self.assertEqual(main(["preflight", *self.arguments]), 0)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "ready_offline")
            run.assert_not_called()
            self.assertTrue(all(call.args[0] != "DEEPSEEK_API_KEY" for call in environment.get.call_args_list))
