import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from scripts.deepseek_selector_api import CollectionPause
from worldspace.selector_followup.study3.budget import Budget


def _budget(cap="0.000000000730", hit="0.000001", miss="0.000003", output="0.000002"):
    # 10 input tokens at 3 picodollars plus 350 output tokens at 2 picodollars.
    return Budget(cap, hit, miss, output, max_input_tokens=10)


class SpendBudgetTests(unittest.TestCase):
    def test_exact_reservation_and_settlement_at_single_picodollar_precision(self):
        guard = _budget()
        ticket = guard.reserve()
        self.assertEqual(guard.snapshot()["reserved_picodollars"], 730)
        self.assertEqual(guard.snapshot()["remaining_picodollars"], 0)
        with self.assertRaisesRegex(CollectionPause, "spend cap"):
            guard.reserve()

        receipt = guard.settle(ticket, {
            "prompt_tokens": 10, "completion_tokens": 350, "total_tokens": 360,
            "prompt_cache_hit_tokens": 4, "prompt_cache_miss_tokens": 6,
        })
        self.assertEqual(json.loads(json.dumps(receipt, allow_nan=False)), {
            "reservation_id": 1, "reserved_picodollars": 730, "charged_picodollars": 722,
            "status": "exact", "pause_reason": None,
        })
        self.assertEqual(json.loads(json.dumps(guard.snapshot(), allow_nan=False)), {
            "cap_picodollars": 730, "charged_picodollars": 722, "reserved_picodollars": 0,
            "remaining_picodollars": 8, "pause_reason": None,
        })
        for cap in ("0", "0.000000000729"):
            with self.subTest(cap=cap), self.assertRaises(CollectionPause):
                _budget(cap).reserve()

    def test_each_retry_requires_its_own_reservation_even_after_a_refund(self):
        guard = _budget("0.000000000800")
        first = guard.reserve()
        receipt = guard.settle(first, {
            "prompt_tokens": 10, "completion_tokens": 24,
            "prompt_cache_hit_tokens": 4, "prompt_cache_miss_tokens": 6,
        })
        self.assertEqual(receipt["charged_picodollars"], 70)
        second = guard.reserve()
        self.assertNotEqual(first.reservation_id, second.reservation_id)
        self.assertEqual(guard.snapshot()["remaining_picodollars"], 0)
        guard.settle(second, None)
        with self.assertRaises(CollectionPause):
            guard.reserve()
        self.assertEqual(guard.snapshot()["charged_picodollars"], 800)

    def test_incomplete_cache_breakdown_uses_more_expensive_input_rate(self):
        for hit, miss in (("0.000001", "0.000003"), ("0.000003", "0.000001")):
            for cache_fields in ({}, {"prompt_cache_hit_tokens": 1}, {"prompt_cache_miss_tokens": 1}):
                with self.subTest(hit=hit, miss=miss, cache_fields=cache_fields):
                    guard = _budget(hit=hit, miss=miss)
                    receipt = guard.settle(guard.reserve(), {
                        "prompt_tokens": 4, "completion_tokens": 5, **cache_fields,
                    })
                    self.assertEqual(receipt["reserved_picodollars"], 730)
                    self.assertEqual(receipt["charged_picodollars"], 22)
                    self.assertEqual(receipt["status"], "upper_bound")
                    self.assertIsNone(receipt["pause_reason"])

    def test_missing_and_malformed_usage_keep_the_full_reservation(self):
        cases = (
            None, {}, [], {"total_tokens": 0}, {"prompt_tokens": 0, "completion_tokens": None},
            {"prompt_tokens": 0, "completion_tokens": False},
            {"prompt_tokens": 0, "completion_tokens": -1},
            {"prompt_tokens": 0, "completion_tokens": 1.0},
            {"prompt_tokens": "1", "completion_tokens": 0},
            {"prompt_tokens": 0, "completion_tokens": 0, "prompt_cache_hit_tokens": "0"},
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": float("nan")},
        )
        for tokens in cases:
            with self.subTest(tokens=tokens):
                guard = _budget()
                receipt = guard.settle(guard.reserve(), tokens)
                self.assertEqual(receipt["status"], "reservation_retained")
                self.assertEqual(receipt["charged_picodollars"], 730)
                self.assertIsNone(receipt["pause_reason"])
                self.assertEqual(guard.snapshot()["reserved_picodollars"], 0)
                with self.assertRaises(CollectionPause):
                    guard.reserve()

    def test_parallel_workers_cannot_reserve_the_same_headroom(self):
        guard = _budget("0.000000001460")
        ready = Barrier(8)

        def reserve():
            ready.wait(timeout=10)
            try:
                return guard.reserve()
            except CollectionPause:
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            tickets = [ticket for ticket in pool.map(lambda _: reserve(), range(8)) if ticket is not None]
        self.assertEqual(sorted(ticket.reservation_id for ticket in tickets), [1, 2])
        self.assertEqual(guard.snapshot()["reserved_picodollars"], 1460)
        guard.settle(tickets[0], None)
        with self.assertRaises(CollectionPause):
            guard.reserve()
        guard.settle(tickets[1], {"prompt_tokens": 0, "completion_tokens": 0})
        self.assertEqual(guard.reserve().reservation_id, 3)
        self.assertEqual(guard.snapshot()["remaining_picodollars"], 0)

    def test_tickets_cannot_be_settled_twice_or_by_another_budget(self):
        guard, other = _budget(), _budget()
        ticket, other_ticket = guard.reserve(), other.reserve()
        self.assertEqual(ticket.reservation_id, other_ticket.reservation_id)
        with self.assertRaises(ValueError):
            guard.settle(other_ticket, None)
        self.assertEqual(guard.snapshot()["reserved_picodollars"], 730)
        guard.settle(ticket, None)
        with self.assertRaises(ValueError):
            guard.settle(ticket, None)
        self.assertEqual(guard.snapshot()["charged_picodollars"], 730)

    def test_bound_violation_accounts_for_known_charge_and_latches_global_pause(self):
        guard = _budget("0.000000001460")
        first, peer = guard.reserve(), guard.reserve()
        receipt = guard.settle(first, {
            "prompt_tokens": 11, "completion_tokens": 351, "total_tokens": 362,
            "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 11,
        })
        self.assertEqual(receipt["status"], "exact")
        self.assertEqual(receipt["charged_picodollars"], 735)
        self.assertEqual(receipt["pause_reason"], "usage_exceeds_bounds")
        self.assertEqual(guard.snapshot()["remaining_picodollars"], -5)
        self.assertEqual(guard.settle(peer, {
            "prompt_tokens": 0, "completion_tokens": 0,
        })["pause_reason"], receipt["pause_reason"])
        self.assertEqual(guard.snapshot()["remaining_picodollars"], 725)
        with self.assertRaisesRegex(CollectionPause, receipt["pause_reason"]):
            guard.reserve()

    def test_partial_usage_can_show_bound_violations(self):
        cases = (
            {"prompt_tokens": 11}, {"completion_tokens": 351}, {"total_tokens": 361},
            {"prompt_cache_hit_tokens": 7, "prompt_cache_miss_tokens": 4},
            {"total_tokens": 353, "prompt_tokens": 2},
            {"total_tokens": 12, "completion_tokens": 1},
            {"prompt_tokens": 11, "completion_tokens": "malformed"},
        )
        for tokens in cases:
            with self.subTest(tokens=tokens):
                guard = _budget("1")
                receipt = guard.settle(guard.reserve(), tokens)
                self.assertEqual(receipt["status"], "reservation_retained")
                self.assertEqual(receipt["charged_picodollars"], 730)
                self.assertEqual(receipt["pause_reason"], "usage_exceeds_bounds")
                with self.assertRaisesRegex(CollectionPause, "usage_exceeds_bounds"):
                    guard.reserve()

    def test_contradictory_metadata_retains_reservation_and_latches_pause(self):
        cases = (
            {"prompt_tokens": 5, "prompt_cache_hit_tokens": 6},
            {"prompt_tokens": 5, "prompt_cache_hit_tokens": 1, "prompt_cache_miss_tokens": 3},
            {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 7},
            {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 9},
            {"completion_tokens": 3, "total_tokens": 2},
            {"prompt_cache_hit_tokens": 2, "prompt_cache_miss_tokens": 2, "total_tokens": 3},
            {"prompt_tokens": 5, "completion_tokens": 3, "reasoning_tokens": 1},
        )
        for tokens in cases:
            with self.subTest(tokens=tokens):
                guard = _budget("1")
                receipt = guard.settle(guard.reserve(), tokens)
                self.assertEqual(receipt["pause_reason"], "contradictory_usage")
                self.assertEqual(receipt["charged_picodollars"], 730)
                self.assertEqual(receipt["status"], "reservation_retained")
                with self.assertRaisesRegex(CollectionPause, "contradictory_usage"):
                    guard.reserve()

    def test_constructor_rejects_invalid_decimal_and_bound_configuration(self):
        valid = ("1", "0.000001", "0.000001", "0.000001", 10)
        common = ("", " 1", "1\n", "+1", "-0", "1e-3", "１", "NaN", "1.2.3", False, 1, 1.0, None)
        for position in range(5):
            if position == 0:
                invalid = (*common, "0.0000000000001")
            elif position < 4:
                invalid = (*common, "0", "0.000000", "1.0000000")
            else:
                invalid = (0, -1, True, 1.0, "10", None)
            for value in invalid:
                args = list(valid)
                args[position] = value
                with self.subTest(position=position, value=value), self.assertRaises(ValueError):
                    Budget(*args)
