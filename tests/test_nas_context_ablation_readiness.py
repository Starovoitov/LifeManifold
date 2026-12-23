"""Verify readiness with synthetic technical evidence and no live requests."""

import hashlib
import json
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.run_nas_context_ablation import _fixture_prompts
from test_nas_context_ablation_technical import PAGE, MockHTTP, Reply
from worldspace.selector_followup.study3 import pricing, readiness, request, technical
from worldspace.selector_followup.study3.collection import _json


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class TechnicalReadinessTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.directory = self.root / "check"
        self.fixtures = [
            technical.Fixture(row["arm"], row["prior_ids"], ops, user, row["request_sha256"])
            for ops, user, row in _fixture_prompts()
        ]

    def simulate(self, http=None, cap="100"):
        http = MockHTTP() if http is None else http
        client = technical.DeepSeekClient
        with (
            patch.object(pricing, "fetch_pricing", return_value=PAGE),
            patch.object(technical, "DeepSeekClient", side_effect=lambda **kw: client(**kw, opener=http)),
        ):
            return technical.run(self.directory, self.fixtures, cap, "synthetic-key", {
                "expected_provider_release": request.EXPECTED_RELEASE,
                "request": request.build_payload(""),
            })

    def ledger(self):
        return [json.loads(line) for line in (self.directory / "technical_attempts.jsonl").read_bytes().splitlines()]

    def write_record(self, name, record):
        (self.directory / name).write_bytes(_json(record))

    def write_ledger(self, rows, summary):
        raw = b"".join(map(_json, rows))
        (self.directory / "technical_attempts.jsonl").write_bytes(raw)
        self.write_record("technical_summary.json", {**summary, "ledger_sha256": _sha(raw)})

    def verify(self, fixtures=None):
        # A local verifier must neither refresh pricing nor instantiate a live adapter.
        with (
            patch.object(pricing, "fetch_pricing", side_effect=AssertionError("pricing fetch")),
            patch.object(technical, "DeepSeekClient", side_effect=AssertionError("live adapter")),
        ):
            return readiness.verify_technical(self.directory, self.fixtures if fixtures is None else fixtures)

    def test_pass_returns_only_safe_identifiers_and_verified_counts(self):
        summary = self.simulate()
        report = self.verify()
        self.assertEqual(report, {
            "scheduled_slots": 32, "finished_slots": 32, "usable_slots": 32,
            "attempts": 32, "attempts_with_token_counts": 32,
            "manifest_sha256": _sha((self.directory / "technical_manifest.json").read_bytes()),
            "ledger_sha256": summary["ledger_sha256"],
            "summary_sha256": _sha((self.directory / "technical_summary.json").read_bytes()),
            "pricing_sha256": _sha(PAGE),
            "verified_pricing_sha256": _sha((self.directory / "verified_pricing.json").read_bytes()),
            "system_fingerprint_sha256": _sha(b"test-fingerprint"),
            "verified_mapping_sha256": _sha(PAGE),
        })

    def test_exact_release_and_one_exhausted_slot_are_accepted(self):
        self.simulate(MockHTTP(model=request.EXPECTED_RELEASE, invalid_until=3))
        report = self.verify()
        self.assertEqual((report["attempts"], report["usable_slots"]), (34, 31))
        self.assertIsNone(report["verified_mapping_sha256"])

    def test_retry_after_definitive_http_error_and_upper_bound_receipts(self):
        class Unavailable(Reply):
            def getcode(self):
                return 503

        class RetryHTTP(MockHTTP):
            def open(self, outgoing, *, timeout):
                with super().open(outgoing, timeout=timeout) as reply:
                    if len(self.payloads) == 1:
                        return Unavailable(b"")
                    body = json.load(reply)
                del body["usage"]["prompt_cache_hit_tokens"]
                del body["system_fingerprint"]
                return Reply(json.dumps(body).encode())

        self.simulate(RetryHTTP())
        report = self.verify()
        self.assertEqual((report["attempts"], report["attempts_with_token_counts"]), (33, 32))
        self.assertIsNone(report["system_fingerprint_sha256"])

    def test_fixture_order_and_independently_recomputed_request_digest(self):
        self.simulate()
        for fixtures in (
            list(reversed(self.fixtures)),
            [replace(self.fixtures[0], user_prompt="different"), *self.fixtures[1:]],
            self.fixtures[:-1],
        ):
            with self.subTest(length=len(fixtures)), self.assertRaisesRegex(ValueError, "fixture"):
                self.verify(fixtures)

    def test_slot_order_request_digest_and_stop_at_first_valid(self):
        summary = self.simulate(MockHTTP(invalid_until=1))
        rows = self.ledger()
        mutations = (
            ("reordered slots", rows[4:7] + rows[:4] + rows[7:]),
            ("wrong digest", [{**rows[0], "request_sha256": "0" * 64}, *rows[1:]]),
            ("retry after valid", [rows[0], {**rows[2], "attempt": 1},
                                   {**rows[2], "attempt": 2}, *rows[3:]]),
            ("wrong attempt count", [rows[0], rows[2], *rows[3:]]),
            ("missing last event", rows[:-1]),
            ("extra event", [*rows, rows[-1]]),
            ("forged usable flag", [*rows[:-1], {**rows[-1], "usable": False}]),
        )
        for name, edited in mutations:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.write_ledger(edited, summary)
                self.verify()

    def test_rejects_thirty_usable_slots_even_with_a_passed_summary(self):
        summary = self.simulate(MockHTTP(invalid_until=6))
        self.assertEqual(summary["usable_slots"], 30)
        self.write_record("technical_summary.json", {**summary, "status": "passed"})
        with self.assertRaisesRegex(ValueError, "fewer than 31"):
            self.verify()

    def test_rejects_inconsistent_receipts_even_after_resealing_the_ledger(self):
        summary = self.simulate()
        rows = self.ledger()
        attempt = rows[4]
        original_budget = attempt["budget"]
        mutations = {
            "ambiguous": {"uncertain": True},
            "paused": {"pause_reason": "synthetic pause"},
            "wrong alias mapping": {"verified_mapping_sha256": "0" * 64},
            "wrong release": {"model": "deepseek-different"},
            "backend drift": {"system_fingerprint": "changed-fingerprint"},
            "backwards time": {"ended_at_utc": "2000-01-01T00:00:00+00:00"},
            "overlap across slots": {"started_at_utc": rows[1]["started_at_utc"]},
            "wall duration disagreement": {"elapsed_ms": attempt["elapsed_ms"] + 20},
            "unavailable usage": {"usage_available": False},
            "integer flags": {"token_availability": {**attempt["token_availability"], "total_tokens": 1}},
            "boolean token count": {"total_tokens": True},
            "bad total": {"total_tokens": attempt["total_tokens"] + 1},
            "impossible completion": {"completion_tokens": request.MAX_TOKENS + 1},
            "thinking tokens": {"reasoning_tokens": 1,
                                "token_availability": {**attempt["token_availability"], "reasoning_tokens": True}},
            "authentication error": {"http_status": 401},
            "non-stop marked valid": {"finish_reason": "length"},
            "wrong reservation": {"budget": {**original_budget, "reservation_id": 1}},
            "wrong charge": {"budget": {**original_budget, "charged_picodollars": 1}},
            "wrong settlement mode": {"budget": {**original_budget, "status": "upper_bound"}},
        }
        for name, changes in mutations.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                updated = rows[:4] + [{**attempt, **changes}] + rows[5:]
                self.write_ledger(updated, summary)
                self.verify()

    def test_reparses_archive_and_uses_its_rates_for_settlement(self):
        summary = self.simulate()
        rows = self.ledger()
        receipt_path = self.directory / "verified_pricing.json"
        receipt = json.loads(receipt_path.read_bytes())
        self.write_record("verified_pricing.json", {**receipt, "hit_usd_per_million": "7.00"})
        with self.assertRaisesRegex(ValueError, "independently parsed"):
            self.verify()

        new_page = PAGE.replace(b"$1.00", b"$2.00")
        (self.directory / "official_pricing.html").write_bytes(new_page)
        self.write_record("verified_pricing.json", {
            **receipt, "hit_usd_per_million": "2.00", "sha256": _sha(new_page),
        })
        for row in rows:
            if row["event"] == "attempt":
                row["verified_mapping_sha256"] = _sha(new_page)
        self.write_ledger(rows, summary)
        with self.assertRaisesRegex(ValueError, "settlement"):
            self.verify()

    def test_rejects_spend_cap_summary_and_manifest_changes(self):
        summary = self.simulate()
        manifest_path = self.directory / "technical_manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        requested = deepcopy(manifest)
        requested["source"]["request"]["thinking"]["type"] = "enabled"
        for changed in (
            {**manifest, "cap_usd": "1"}, {**manifest, "not_confirmatory_data": 1}, requested,
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.write_record("technical_manifest.json", changed)
                self.verify()
        self.write_record("technical_manifest.json", manifest)
        for changed in (
            {**summary, "ledger_sha256": "0" * 64},
            {**summary, "attempts": 31},
            {**summary, "pause_reason": "synthetic pause"},
            {**summary, "budget": {**summary["budget"], "reserved_picodollars": 1}},
        ):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "summary"):
                self.write_record("technical_summary.json", changed)
                self.verify()

    def test_requires_canonical_sealed_regular_files(self):
        self.simulate()
        path = self.directory / "technical_summary.json"
        raw = path.read_bytes()
        path.write_bytes(b'{"attempts":32,' + raw[1:])
        with self.assertRaisesRegex(ValueError, "canonical JSON"):
            self.verify()
        path.write_bytes(raw)
        path.rename(self.root / "summary")
        with self.assertRaisesRegex(ValueError, "five sealed"):
            self.verify()
        path.symlink_to(self.root / "summary")
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.verify()
        path.unlink()
        path.write_bytes(raw)
        path.with_suffix(".json.partial").touch()
        with self.assertRaisesRegex(ValueError, "five sealed"):
            self.verify()
