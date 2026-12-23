"""Exercise the paid command path exclusively with in-process HTTP fixtures."""

import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from unittest.mock import patch

from scripts.run_nas_context_ablation import main
from test_deepseek_selector_v4_behavior import pricing_page
from test_selector_followup_study3_collection import FixtureTask
from worldspace.selector_followup.study3 import budget, collection, pricing, replay, request, technical

PAGE = pricing_page().replace(
    b"      <tr><td rowspan=\"6\">PRICING",
    b"      <tr><td colspan=\"3\">CONTEXT LENGTH</td><td>512K</td><td>1M</td></tr>\n"
    b"      <tr><td rowspan=\"6\">PRICING",
)


class Reply(io.BytesIO):
    def getcode(self):
        return 200


class MockHTTP:
    def __init__(self, *, model=request.MODEL, usage=True, flip_at=None, invalid_until=0):
        self.payloads = []
        self.lock = Lock()
        self.model = model
        self.include_usage = usage
        self.flip_at = flip_at
        self.invalid_until = invalid_until

    def open(self, outgoing, *, timeout):
        with self.lock:
            self.payloads.append(json.loads(outgoing.data))
            ordinal = len(self.payloads)
        reply = {
            "model": "deepseek-different" if ordinal == self.flip_at else self.model,
            "system_fingerprint": "test-fingerprint",
            "choices": [{"message": {"content": json.dumps({
                "ops": ["none"] * (1 if ordinal <= self.invalid_until else 6),
            })},
                         "finish_reason": "stop"}],
        }
        if self.include_usage:
            reply["usage"] = {"prompt_tokens": 400, "completion_tokens": 20, "total_tokens": 420,
                              "prompt_cache_hit_tokens": 100, "prompt_cache_miss_tokens": 300}
        return Reply(json.dumps(reply).encode())


class PricingTest(unittest.TestCase):
    def test_selects_the_release_context_and_uses_ceiling_rates(self):
        self.assertEqual(pricing.verify_pricing(PAGE), pricing.Pricing("1.00", "3.00", "5.00", 1048576))
        for bad in (pricing_page(), PAGE.replace(b"1M</td>", b"unknown</td>"),
                    PAGE.replace(b"DeepSeek-V4-Pro-0813", b"DeepSeek-V4-Pro-other")):
            with self.assertRaises(ValueError):
                pricing.verify_pricing(bad)

    def test_public_fetch_is_bounded_and_sends_no_credentials(self):
        class Fake:
            def open(self, outgoing, *, timeout):
                self.request = outgoing
                return Reply(b"x" * (pricing.MAX_PAGE_BYTES + 2))
        fake = Fake()
        self.assertEqual(len(pricing.fetch_pricing(opener=fake)), pricing.MAX_PAGE_BYTES + 1)
        self.assertEqual(fake.request.full_url, pricing.PRICING_URL)
        self.assertNotIn("Authorization", fake.request.headers)


class TechnicalCommandTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory())) / "technical"
        self.argv = ["technical-check", "--output", str(self.directory), "--cap-usd", "4"]
        self.enterContext(patch.dict(os.environ, {"DEEPSEEK_API_KEY": "fixture-key"}))

    def run_mock(self, http, page=PAGE):
        client = technical.DeepSeekClient
        with (
            patch.object(pricing, "fetch_pricing", return_value=page),
            patch.object(technical, "DeepSeekClient",
                         side_effect=lambda **kw: client(**kw, opener=http)),
            redirect_stdout(io.StringIO()) as stdout,
        ):
            status = main([*self.argv, "--allow-paid-api"])
        return status, json.loads(stdout.getvalue())

    def test_requires_an_explicit_paid_flag_and_fresh_output(self):
        with patch.object(pricing, "fetch_pricing") as fetch, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                main(self.argv)
            self.assertEqual(exc.exception.code, 2)
            self.assertFalse(self.directory.exists())
            self.directory.mkdir()
            with self.assertRaises(SystemExit):
                main([*self.argv, "--allow-paid-api"])
            fetch.assert_not_called()

    def test_no_model_calls_after_pricing_mismatch(self):
        http = MockHTTP()
        status, report = self.run_mock(http, PAGE.replace(b"DeepSeek-V4-Pro-0813", b"DeepSeek-V4-Pro-other"))
        self.assertEqual((status, report["status"], report["attempts"]), (1, "paused", 0))
        self.assertEqual(http.payloads, [])

    def test_thirty_two_predefined_requests_journaled_without_search(self):
        http = MockHTTP()
        status, report = self.run_mock(http)
        self.assertEqual((status, report["status"], report["attempts"], report["usable_slots"]),
                         (0, "passed", 32, 32))
        self.assertTrue(report["not_confirmatory_data"])
        self.assertEqual(report["attempts_with_token_counts"], 32)
        self.assertEqual(report["budget"]["charged_picodollars"], 32 * 1_100_000_000)
        raw = (self.directory / "technical_attempts.jsonl").read_text()
        self.assertNotIn("fixture-key", raw)
        self.assertEqual(len(raw.splitlines()), 32 * 3)
        self.assertFalse((self.directory / "collection_manifest.json").exists())

    def test_guard_pauses_on_unknown_usage_and_model_change(self):
        http = MockHTTP(usage=False)
        status, report = self.run_mock(http)
        self.assertEqual((status, report["status"], report["attempts"]), (1, "paused", 1))
        self.assertEqual(len(http.payloads), 1)
        self.directory = self.directory.with_name("drift")
        self.argv[2] = str(self.directory)
        http = MockHTTP(flip_at=2)
        status, report = self.run_mock(http)
        self.assertEqual((status, report["status"], report["attempts"], report["finished_slots"]),
                         (1, "paused", 2, 1))
        self.assertEqual(len(http.payloads), 2)

    def test_cap_can_stop_before_the_first_post(self):
        self.argv[-1] = "1"
        http = MockHTTP()
        status, report = self.run_mock(http)
        self.assertEqual((status, report["status"], report["attempts"]), (1, "paused", 0))
        self.assertEqual(http.payloads, [])

    def test_pass_requires_at_least_thirty_one_usable_slots(self):
        for invalid_attempts, expected_status in ((3, "passed"), (6, "failed")):
            with self.subTest(invalid_attempts=invalid_attempts):
                self.directory = self.directory.with_name(f"invalid-{invalid_attempts}")
                self.argv[2] = str(self.directory)
                http = MockHTTP(invalid_until=invalid_attempts)
                status, report = self.run_mock(http)
                self.assertEqual(status, int(expected_status != "passed"))
                self.assertEqual((report["status"], report["finished_slots"]), (expected_status, 32))
                self.assertEqual(report["usable_slots"], 32 - invalid_attempts // 3)
                self.assertEqual(report["attempts"], 32 + invalid_attempts // 3 * 2)
                self.assertTrue(all(payload == http.payloads[0] for payload in http.payloads[:3]))

    def test_live_adapter_contract_with_eight_arm_collector_and_replay(self):
        http = MockHTTP(model=request.EXPECTED_RELEASE)
        shared = budget.Budget("1", "1", "3", "5", 1024)
        client = technical.DeepSeekClient(key="fixture-key", budget=shared, opener=http)
        report = collection.collect(
            FixtureTask(), self.directory, lambda _seed, _arm: client.propose,
            planned=(101,), reserves=(), steps=2, target=1,
        )
        self.assertEqual(report["status"], "complete")
        audited = replay.replay(self.directory)
        self.assertEqual(audited["audited_counts"]["attempts"], 16)
        self.assertEqual(len(http.payloads), 16)
