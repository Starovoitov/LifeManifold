"""Verify live evidence accounting using only local files and in-memory replies."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_nas_context_ablation_technical import PAGE, MockHTTP
from test_selector_followup_study3_collection import FixtureTask
from worldspace.selector_followup.study3 import budget, collection, pricing, request, transport
from worldspace.selector_followup.study3.live_audit import audit_live
from worldspace.selector_followup.study3.replay import AuditError

_RESERVATION = 3_147_478_000_000
_EXACT = 1_100_000_000
_UPPER = 1_300_000_000


def _row(id_, *, status="exact", charge=_EXACT, marker=None, **changes):
    return {
        "event": "attempt", "step": 1, "transport": "https", "model_response": True,
        "model": request.EXPECTED_RELEASE, "model_check": "expected_release",
        "verified_mapping_sha256": None, "fingerprint_check": "missing", "system_fingerprint": None,
        "usage_available": True, "prompt_tokens": 400, "completion_tokens": 20,
        "total_tokens": 420, "prompt_cache_hit_tokens": 100, "prompt_cache_miss_tokens": 300,
        "reasoning_tokens": 0, "pause_reason": None,
        "budget": {
            "reservation_id": id_, "reserved_picodollars": _RESERVATION,
            "charged_picodollars": charge, "status": status, "pause_reason": marker,
        },
        **changes,
    }


class LiveAuditTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket", side_effect=AssertionError("network disabled")))
        root = Path(self.enterContext(TemporaryDirectory()))
        self.output = root / "collection"
        self.archive = root / "official_pricing.html"
        self.digest = hashlib.sha256(PAGE).hexdigest()
        self.archive.write_bytes(PAGE)
        self.provenance = {
            "mode": "live", "not_confirmatory_data": False, "pricing_sha256": self.digest,
            "expected_provider_release": request.EXPECTED_RELEASE, "request": request.build_payload(""),
            "budget": {"cap_usd": "40", "hit_usd_per_million": "1.00", "miss_usd_per_million": "3.00",
                       "output_usd_per_million": "5.00", "max_input_tokens": 1048576},
        }
        self.manifest = {"manifest": self.provenance, "steps": 1, "target": 1}

    def _block(self, arms, *, status="complete", seed=101):
        """Supply the sealed-arm shape that the existing replay has already checked."""
        directory = self.output / str(seed)
        directory.mkdir(parents=True, exist_ok=True)
        outcomes = {}
        for label, rows in arms.items():
            path = directory / f"{label}.attempts.jsonl"
            all_rows = [{"event": "proposal_started"}, *rows]
            path.write_text("".join(
                json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n" for row in all_rows
            ), encoding="utf-8")
            outcomes[label] = ({"status": "paused", "step": rows[-1]["step"]}
                               if rows and rows[-1]["pause_reason"] else {"status": "complete"})
        return {"seed": seed, "status": status, "arms": outcomes}

    def _audit(self, *receipts):
        return audit_live(self.output, self.manifest, list(receipts))

    def test_recomputes_all_three_modes_without_using_file_order_as_reservation_order(self):
        one = _row(1, fingerprint_check="first_observed", system_fingerprint="fp-1")
        two = _row(2, status="upper_bound", charge=_UPPER, prompt_cache_hit_tokens=None,
                   model=request.MODEL, model_check="verified_alias", verified_mapping_sha256=self.digest,
                   fingerprint_check="unchanged", system_fingerprint="fp-1")
        # A null may have hidden a malformed raw cache or optional token field.
        three = _row(3, status="reservation_retained", charge=_RESERVATION, total_tokens=None)
        result = self._audit(self._block({"G0H0U": [two, three], "G0H0M": [one]}))
        total = _EXACT + _UPPER + _RESERVATION
        self.assertEqual(result["pricing_sha256"], self.digest)
        self.assertEqual(result["charged_picodollars"], total)
        self.assertEqual(result["remaining_picodollars"], 40 * 10**12 - total)
        self.assertEqual(result["reserved_picodollars"], 0)
        self.assertEqual(result["charge_status_counts"], {"exact": 1, "upper_bound": 1, "reservation_retained": 1})
        self.assertEqual(result["model_check_counts"]["verified_alias"], 1)
        self.assertEqual(result["fingerprint_check_counts"]["unchanged"], 1)
        self.assertEqual(result["distinct_fingerprints"], 1)

    def test_checks_archive_bytes_then_reparses_release_and_prices(self):
        with patch.object(pricing, "fetch_pricing", side_effect=AssertionError("no fetch")):
            self.archive.write_bytes(PAGE + b"\n")
            with self.assertRaisesRegex(AuditError, "SHA-256"):
                self._audit()
            different = PAGE.replace(b"DeepSeek-V4-Pro-0813", b"DeepSeek-V4-Pro-other")
            self.archive.write_bytes(different)
            self.provenance["pricing_sha256"] = hashlib.sha256(different).hexdigest()
            with self.assertRaisesRegex(AuditError, "cannot verify archived release"):
                self._audit()
            self.archive.unlink()
            with self.assertRaisesRegex(AuditError, "regular archived pricing"):
                self._audit()

    def test_fails_on_invalid_live_metadata_or_archived_terms_mismatch(self):
        config = self.provenance["budget"]
        for field, value, message in (
            ("max_input_tokens", 1, "context bound"),
            ("miss_usd_per_million", "2.99", "rates disagree"),
            ("cap_usd", "1e2", "budget decimal"),
            ("cap_usd", True, "budget decimal"),
        ):
            with self.subTest(field=field, value=value), patch.dict(config, {field: value}):
                with self.assertRaisesRegex(AuditError, message):
                    self._audit()
        with patch.dict(self.provenance, {"not_confirmatory_data": 0}):
            with self.assertRaisesRegex(AuditError, "live collection provenance"):
                self._audit()
        with patch.dict(self.provenance, {"expected_provider_release": "other"}):
            with self.assertRaisesRegex(AuditError, "unexpected serving release"):
                self._audit()
        with patch.dict(self.provenance, {"model_alias": "other"}):
            with self.assertRaisesRegex(AuditError, "unexpected request model"):
                self._audit()

    def test_refuses_unsettled_or_forged_receipts_or_charges(self):
        cases = [
            (_row(1, transport="stub"), "not HTTPS"),
            (_row(1, budget=None), "no settled budget"),
            (_row(1, charge=1), "independently recomputed usage"),
            (_row(1, status="reservation_retained", charge=_RESERVATION), "complete, consistent usage"),
            (_row(1, status="upper_bound"), "independently recomputed usage"),
            (_row(1, prompt_tokens=True), "invalid sanitized token"),
            (_row(1, model=request.MODEL, model_check="verified_alias",
                  verified_mapping_sha256="0" * 64), "release classification"),
            (_row(1, model=None, model_check="missing", model_response=False),
             "independently recomputed usage"),
        ]
        for row, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(AuditError, message):
                    self._audit(self._block({"G0H0U": [row]}))

    def test_unknown_completion_can_only_be_retained_and_excluded(self):
        row = _row(1, status="reservation_retained", charge=_RESERVATION, model=None,
                   model_check="unexpected", schema_valid=True, pause_reason="serving release changed")
        result = self._audit(self._block({"G0H0U": [row]}, status="paused"))
        self.assertEqual(result["charged_picodollars"], _RESERVATION)
        self.assertEqual(result["model_check_counts"]["unexpected"], 1)
        with self.assertRaisesRegex(AuditError, "not excluded"):
            self._audit(self._block({"G0H0U": [row]}))
        row.update(model_check="missing", model_response=False, schema_valid=False, pause_reason=None)
        self.assertEqual(self._audit(self._block({"G0H0U": [row]}))["charged_picodollars"], _RESERVATION)

    def test_requires_global_reservation_sequence_and_checks_earlier_sealed_spend(self):
        for rows, message in (
            ({"G0H0U": [_row(2)]}, "not globally contiguous"),
            ({"G0H0U": [_row(1)], "G0H0M": [_row(1)]}, "duplicate or out-of-order"),
            ({"G0H0U": [_row(2), _row(1)]}, "duplicate or out-of-order"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(AuditError, message):
                self._audit(self._block(rows))
        first = self._block({"G0H0U": [_row(1)]}, status="technical_abort")
        second = self._block({"G0H0U": [_row(2)]}, seed=102)
        self.assertEqual(self._audit(first, second)["charged_picodollars"], 2 * _EXACT)
        with patch.dict(self.provenance["budget"], {"cap_usd": "3.147478"}):
            with self.assertRaisesRegex(AuditError, "admission was impossible"):
                self._audit(first, second)
        second = self._block({"G0H0U": [_row(1)]}, seed=102)
        with self.assertRaisesRegex(AuditError, "not globally contiguous"):
            self._audit(first, second)

    def test_admission_bound_allows_capacity_released_before_later_reservations(self):
        zero = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0,
                    prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=0)
        first = _row(1, charge=0, **zero)
        second = _row(2)
        with patch.dict(self.provenance["budget"], {"cap_usd": "3.147478"}):
            # There is only enough headroom for one reservation at a time. The
            # cheaper first settlement could have freed it before ID 2 was issued.
            result = self._audit(self._block({"G0H0U": [second], "G0H0M": [first]}))
        self.assertEqual(result["charged_picodollars"], _EXACT)
        self.assertFalse(result["cap_exceeded"])

    def test_reports_marked_and_excluded_overrun_without_erasing_the_charge(self):
        overrun = _row(
            1, charge=_RESERVATION + 5_000_000, marker="usage_exceeds_bounds",
            prompt_tokens=1048576, completion_tokens=351, total_tokens=1048927,
            prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=1048576,
            pause_reason="Study 3 budget paused: usage_exceeds_bounds.",
        )
        with patch.dict(self.provenance["budget"], {"cap_usd": "3.147478"}):
            result = self._audit(self._block({"G0H0U": [overrun]}, status="paused"))
            self.assertTrue(result["cap_exceeded"])
            self.assertEqual(result["charged_picodollars"], _RESERVATION + 5_000_000)
            self.assertEqual(result["remaining_picodollars"], -5_000_000)
            self.assertEqual(result["usage_bound_violation_attempts"], 1)
            with self.assertRaisesRegex(AuditError, "not excluded"):
                self._audit(self._block({"G0H0U": [overrun]}))
            overrun["budget"]["pause_reason"] = None
            with self.assertRaisesRegex(AuditError, "lacks a budget pause marker"):
                self._audit(self._block({"G0H0U": [overrun]}, status="paused"))

    def test_latched_pause_does_not_impose_settlement_order_on_reservation_ids(self):
        billed_first = _row(2, status="reservation_retained", charge=_RESERVATION,
                           total_tokens=100, marker="contradictory_usage", pause_reason="paused")
        billed_second = _row(1, marker="contradictory_usage", pause_reason="paused")
        report = self._audit(self._block({"G0H0U": [billed_second], "G0H0M": [billed_first]}, status="paused"))
        self.assertEqual(report["pause_reason"], "contradictory_usage")
        with self.assertRaisesRegex(AuditError, "pause has no matching usage evidence"):
            self._audit(self._block({"G0H0U": [billed_second]}, status="paused"))

    def test_fingerprint_drift_requires_a_baseline_and_paused_arm(self):
        one = _row(1, fingerprint_check="first_observed", system_fingerprint="base")
        two = _row(2, fingerprint_check="changed", system_fingerprint="other", pause_reason="drift")
        report = self._audit(self._block({"G0H0U": [two], "G0H0M": [one]}, status="paused"))
        self.assertEqual(report["fingerprint_check_counts"]["changed"], 1)
        self.assertEqual(report["distinct_fingerprints"], 2)
        two["system_fingerprint"] = "base"
        with self.assertRaisesRegex(AuditError, "contradict the run-wide baseline"):
            self._audit(self._block({"G0H0U": [two], "G0H0M": [one]}, status="paused"))
        two["pause_reason"] = None
        with self.assertRaisesRegex(AuditError, "lacks an attempt pause"):
            self._audit(self._block({"G0H0U": [two], "G0H0M": [one]}))

    def test_concurrent_producer_and_audit_agree_on_final_snapshot(self):
        terms = pricing.verify_pricing(PAGE)
        guard = budget.Budget(
            "40", terms.hit_usd_per_million, terms.miss_usd_per_million,
            terms.output_usd_per_million, terms.max_input_tokens,
        )
        client = transport.DeepSeekClient(
            key="fixture-key", budget=guard, verified_mapping_sha256=self.digest, opener=MockHTTP(),
        )
        collection_report = collection.collect(
            FixtureTask(), self.output, lambda _seed, _arm: client.propose,
            planned=(101,), reserves=(), steps=1, target=1, manifest=self.provenance,
        )
        self.assertEqual(collection_report["status"], "complete")
        manifest = json.loads((self.output / "collection_manifest.json").read_bytes())
        report = audit_live(self.output, manifest, collection_report["blocks"])
        self.assertEqual(report["attempts"], 8)
        self.assertEqual(report["model_check_counts"]["verified_alias"], 8)
        self.assertEqual(report["fingerprint_check_counts"]["first_observed"], 1)
        self.assertEqual(report["fingerprint_check_counts"]["unchanged"], 7)
        snapshot = guard.snapshot()
        self.assertEqual({key: report[key] for key in snapshot}, snapshot)


if __name__ == "__main__":
    unittest.main()
