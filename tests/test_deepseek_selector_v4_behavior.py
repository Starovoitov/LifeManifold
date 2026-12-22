"""Synthetic-only tests for protocol-v4 behavior and resource summaries."""

import json
import unittest
from decimal import Decimal

from scripts.deepseek_selector_v4_behavior import describe_run, parse_tariff, summarize_resources


def pricing_page():
    # Synthetic rates and a cheaper neighboring model to catch column errors.
    return b"""<!DOCTYPE html><html><body>
    <table><tbody>
      <tr><th colspan="3">MODEL</th><th>deepseek-flash<sup>(1)</sup></th>
          <th><code>deepseek-v4-pro</code></th></tr>
      <tr><td colspan="3">MODEL VERSION</td><td>Another-version</td><td>DeepSeek-V4-Pro-0813</td></tr>
      <tr><td rowspan="6">PRICING<sup>(2)</sup></td>
          <td rowspan="2">1M INPUT TOKENS<br>(CACHE HIT)</td><td>OFF-PEAK</td>
          <td>$0.15</td><td>$0.50</td></tr>
      <tr><td>PEAK</td><td>$0.30</td><td>$1.00</td></tr>
      <tr><td rowspan="2">1M INPUT TOKENS (CACHE MISS)</td><td>OFF-PEAK</td>
          <td>$0.20</td><td>$1.50</td></tr>
      <tr><td>PEAK</td><td>$0.40</td><td>$3.00</td></tr>
      <tr><td rowspan="2">1M OUTPUT TOKENS</td><td>OFF-PEAK</td><td>$0.30</td><td>$2.50</td></tr>
      <tr><td>PEAK</td><td>$0.60</td><td>$5.00</td></tr>
    </tbody></table>
    <p>Off-peak rates are half of the peak rates. Peak hours are 01:00 - 04:00 and
    06:00 - 10:00 UTC, Monday through Friday, excluding Chinese public holidays.
    All other hours are off-peak, including weekends and Chinese public holidays in full.</p>
    </body></html>"""


def attempt(stamp="2026-12-21T02:00:00Z", *, ended=None, **changes):
    return {
        "started_at_utc": stamp, "ended_at_utc": stamp if ended is None else ended, "elapsed_ms": 3,
        "model_response": True, "schema_valid": True, "schema_status": "valid",
        "usage_available": True, "reasoning_details_available": False,
        "prompt_tokens": 400, "prompt_cache_hit_tokens": 100, "prompt_cache_miss_tokens": 300,
        "completion_tokens": 20, "total_tokens": 420, "reasoning_tokens": None, **changes,
    }


def nas(*ops):
    return {"ops": list(ops) + ["none"] * (6 - len(ops))}


def binary(*tiles):
    bits = ["0"] * 196
    for tile in tiles:
        bits[tile] = "1"
    return {"rows": ["".join(bits[start:start + 14]) for start in range(0, 196, 14)]}


def initial(*candidates):
    return [
        {"step": i, "status": "evaluated", "candidate_after_repair": candidates[(i - 1) % len(candidates)],
         "insertion": "new_cell" if i <= 2 else "rejected"}
        for i in range(1, 21)
    ]


def proposal(step, parent, candidate, *, used="deepseek", **changes):
    return {
        "step": step, "status": "evaluated", "parent_id": f"record-{step}", "parent_genotype": parent,
        "candidate_before_repair": candidate, "candidate_after_repair": candidate,
        "generator_used": used, "model_responses": int(used == "deepseek"),
        "fallback": False, "qd_score": 2.0, "coverage": 2, "insertion": "rejected", **changes,
    }


class TariffTests(unittest.TestCase):
    def test_selects_usd_rates_in_the_expected_release_column(self):
        tariff = parse_tariff(pricing_page())
        self.assertEqual(tariff.peak, tuple(map(Decimal, ("1.00", "3.00", "5.00"))))
        self.assertEqual(tariff.off_peak, tuple(map(Decimal, ("0.50", "1.50", "2.50"))))
        self.assertTrue(tariff.utc_schedule_verified)

    def test_unrecognized_price_table_fails_closed(self):
        for old, new in ((b"DeepSeek-V4-Pro-0813", b"DeepSeek-V4-Pro-other"),
                         (b"$1.00", b"1.00 yuan"), (b"$1.00</td>", b"</td>"),
                         (b"1M OUTPUT", b"1K OUTPUT"), (b"PEAK</td>", b"OTHER</td>")):
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                parse_tariff(pricing_page().replace(old, new))
        with self.assertRaises(ValueError):
            parse_tariff(pricing_page() + pricing_page())

    def test_unsupported_schedule_preserves_peak_only(self):
        for old, new in ((b"06:00", b"07:00"), (b"$0.50", b"$0.25")):
            tariff = parse_tariff(pricing_page().replace(old, new))
            self.assertFalse(tariff.utc_schedule_verified)
            cost = summarize_resources([attempt()], tariff)["modeled_cost"]
            self.assertEqual(cost["recorded_utc_unpriced_reasons"], {"unverified_utc_schedule": 1})
            self.assertIsNone(cost["recorded_utc"]["observed_subtotal_usd"])
            self.assertEqual(cost["all_peak_all_priceable_usage"]["complete_usd"], 0.0011)


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.tariff = parse_tariff(pricing_page())

    def test_half_open_windows_weekends_and_observed_holidays(self):
        cases = {
            "2026-12-21T00:59:59.999999Z": "off_peak",
            "2026-12-21T01:00:00Z": "peak",
            "2026-12-21T03:59:59.999999Z": "peak",
            "2026-12-21T04:00:00Z": "off_peak",
            "2026-12-21T06:00:00Z": "peak",
            "2026-12-21T10:00:00Z": "off_peak",
            "2026-10-10T02:00:00Z": "off_peak",  # Saturday make-up working day.
            "2026-10-07T06:00:00Z": "off_peak",  # Observed National Day holiday.
            "2026-10-08T06:00:00Z": "peak",
            "2027-01-01T06:00:00Z": "off_peak",  # Friday New Year's Day.
        }
        for stamp, tier in cases.items():
            with self.subTest(stamp=stamp):
                cost = summarize_resources([attempt(stamp)], self.tariff)["modeled_cost"]
                self.assertEqual(cost["recorded_utc_priced_attempts_by_tier"], {tier: 1})
                self.assertEqual(cost["recorded_utc"]["complete_usd"],
                                 0.0011 if tier == "peak" else 0.00055)
                self.assertEqual(cost["all_peak_same_usage"]["complete_usd"], 0.0011)

    def test_unknown_utc_or_boundary_retains_peak_without_changing_comparison_subset(self):
        data = [
            attempt("2026-12-21T10:30:00Z"),
            attempt("2026-12-21T03:59:59Z", ended="2026-12-21T04:00:00Z"),
            attempt("2026-12-21T00:30:00Z", ended="2026-12-21T11:00:00Z"),
            attempt("2028-01-04T02:00:00Z"),  # Tuesday, unverified holiday calendar.
            attempt("2026-12-21T02:00:00+01:00"),
            attempt("2026-12-21T07:00:00Z", ended="2026-12-21T06:00:00Z"),
        ]
        cost = summarize_resources(data, self.tariff)["modeled_cost"]
        self.assertEqual(cost["recorded_utc_unpriced_reasons"], {
            "crosses_tariff_boundary": 2, "holiday_calendar_unavailable": 1,
            "missing_or_invalid_attempt_utc": 2,
        })
        self.assertEqual(cost["recorded_utc"], {
            "priced_attempts": 1, "unpriced_attempts": 5,
            "observed_subtotal_usd": 0.00055, "complete_usd": None,
        })
        self.assertEqual(cost["all_peak_same_usage"]["priced_attempts"], 1)
        self.assertEqual(cost["all_peak_same_usage"]["observed_subtotal_usd"], 0.0011)
        self.assertEqual(cost["all_peak_all_priceable_usage"]["complete_usd"], 0.0066)

    def test_usage_availability_reports_retries_and_not_imputed_costs(self):
        rows = [
            attempt(model_response=False, schema_valid=False, schema_status="no_model_response",
                    usage_available=False, elapsed_ms=None),
            attempt(schema_valid=False, schema_status="refusal", reasoning_details_available=True,
                    reasoning_tokens=0),
            attempt(prompt_cache_hit_tokens=None, reasoning_tokens=None),
            attempt(total_tokens=421),
            attempt(prompt_tokens=None, total_tokens=None),
        ]
        result = summarize_resources(iter(rows), self.tariff)
        self.assertEqual(result["http_attempts"], 5)
        self.assertEqual(result["model_responses_per_attempt"]["rate"], 4 / 5)
        self.assertEqual(result["schema_valid_per_model_response"]["rate"], 3 / 4)
        self.assertEqual(result["schema_status_counts"], {"no_model_response": 1, "refusal": 1, "valid": 3})
        self.assertEqual(result["usage_available_per_attempt"]["rate"], 4 / 5)
        self.assertEqual(result["usage_available_per_model_response"]["rate"], 1)
        self.assertEqual(result["reasoning_details_available_per_attempt"]["rate"], 1 / 5)
        self.assertEqual(result["tokens"]["prompt_cache_hit_tokens"], {
            "observed_attempts": 3, "missing_attempts": 2, "observed_sum": 300,
        })
        self.assertEqual(result["tokens"]["reasoning_tokens"], {
            "observed_attempts": 1, "missing_attempts": 4, "observed_sum": 0,
        })
        self.assertEqual(result["attempt_elapsed_ms"], {
            "observed_attempts": 4, "missing_attempts": 1, "observed_sum": 12,
        })
        cost = result["modeled_cost"]
        self.assertEqual(cost["recorded_utc_unpriced_reasons"], {
            "missing_billable_usage": 2, "inconsistent_billable_usage": 1,
        })
        self.assertEqual(cost["recorded_utc"]["observed_subtotal_usd"], 0.0022)
        self.assertIsNone(cost["all_peak_all_priceable_usage"]["complete_usd"])

    def test_no_attempts_vs_no_tariff_vs_zero_tokens(self):
        empty = summarize_resources([], None)
        self.assertIsNone(empty["model_responses_per_attempt"]["rate"])
        self.assertEqual(empty["modeled_cost"]["recorded_utc"]["complete_usd"], 0)
        untariffed = summarize_resources([attempt()], None)
        self.assertEqual(untariffed["tokens"]["completion_tokens"]["observed_sum"], 20)
        self.assertIsNone(untariffed["modeled_cost"]["all_peak_all_priceable_usage"]["observed_subtotal_usd"])
        free = summarize_resources([attempt(prompt_tokens=0, prompt_cache_hit_tokens=0,
                                            prompt_cache_miss_tokens=0, completion_tokens=0,
                                            total_tokens=0)], self.tariff)
        self.assertEqual(free["modeled_cost"]["recorded_utc"]["complete_usd"], 0)
        json.dumps(free, allow_nan=False)


class BehaviorTests(unittest.TestCase):
    def test_nas_pipeline_and_accepted_model_locality_are_separate(self):
        a, b = nas(), nas("skip_connect")
        c, d, e = nas("nor_conv_1x1"), nas("none", "skip_connect", "skip_connect"), nas("nor_conv_3x3")
        selected = [a] * 150 + [b] * 50
        rows = [proposal(i, parent, parent, coverage=2 + (i >= 3))
                for i, parent in enumerate(selected, 1)]
        rows[1] = proposal(2, a, c, used="mutation", fallback=True, model_responses=3, model_parsed=a)
        rows[2] = proposal(3, a, d, coverage=3, insertion="new_cell", fitness=0.0)
        rows[-1] = proposal(200, b, e, coverage=3, qd_score=3.0, insertion="replacement")
        attempts = [attempt(step=i) for i in range(1, 201) if i != 2]
        attempts.extend(attempt(step=2, schema_valid=False, schema_status="invalid_genotype") for _ in range(3))
        result = describe_run(initial(a, b, c), rows, attempts, task="nas", arm="D-M",
                              elapsed_seconds=71.5, tariff=None)
        self.assertEqual(result["terminal_qd_score"], 3.0)
        self.assertAlmostEqual(result["occupied_cell_auc"], 3 - 1.5 / 199)
        self.assertEqual(result["wall_seconds"], 71.5)
        self.assertEqual(result["resources"]["http_attempts"], 202)
        self.assertEqual(result["parent_concentration"], {
            "distinct_selected_parents": 2, "sum_squared_shares": 0.625, "effective_parent_count": 1.6,
        })
        self.assertEqual(result["evaluated_pipeline"]["hamming_distance_counts"], {"0": 197, "1": 2, "2": 1})
        self.assertEqual(result["evaluated_pipeline"]["parent_copies"]["rate"], 197 / 200)
        self.assertEqual(result["repeated_evaluated_candidates"]["rate"], 198 / 200)
        self.assertEqual(result["new_cell_insertions"]["rate"], 1 / 200)
        self.assertEqual(result["within_cell_insertions"]["rate"], 1 / 200)
        model = result["model_pipeline"]
        self.assertEqual(model["accepted_model_proposals"]["hamming_distance_counts"], {"0": 197, "1": 1, "2": 1})
        self.assertEqual(model["accepted_model_proposals"]["parent_copies"]["rate"], 197 / 199)
        self.assertEqual(model["fallback_slots"]["rate"], 1 / 200)
        self.assertEqual(model["schema_valid_slots"]["rate"], 199 / 200)
        self.assertEqual(model["slots_with_model_response"]["rate"], 1)

    def test_binary_counts_tiles_and_all_fallback_has_no_model_copy_rate(self):
        a, b = binary(6), binary(13, 14, 195)
        rows = [proposal(i, a, b, used="mutation", fallback=True, model_responses=1)
                for i in range(1, 201)]
        result = describe_run(initial(a), rows, [], task="binary", arm="D-U",
                              elapsed_seconds=None, tariff=None)
        self.assertIsNone(result["wall_seconds"])
        self.assertEqual(result["evaluated_pipeline"]["hamming_distance_counts"], {"4": 200})
        self.assertEqual(result["model_pipeline"]["accepted_model_proposals"], {
            "hamming_distance_counts": {}, "parent_copies": {"count": 0, "denominator": 0, "rate": None},
        })
        self.assertEqual(result["repeated_evaluated_candidates"]["count"], 199)

    def test_local_arms_and_incomplete_input(self):
        a, b = nas(), nas("skip_connect")
        rows = [proposal(i, a, b, used="random") for i in range(1, 201)]
        kwargs = dict(task="nas", arm="R-U", elapsed_seconds=0, tariff=None)
        result = describe_run(initial(a), rows, [], **kwargs)
        self.assertIsNone(result["model_pipeline"])
        self.assertIsNone(result["parent_concentration"])
        self.assertFalse(result["parent_used_by_generator"])
        with self.assertRaisesRegex(ValueError, "200 ordered"):
            describe_run(initial(a), rows[:-1], [], **kwargs)
        with self.assertRaisesRegex(ValueError, "Only DeepSeek"):
            describe_run(initial(a), rows, [attempt()], **kwargs)
