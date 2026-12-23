"""Study 3 HTTPS transport tests; no request leaves the mock opener."""

import hashlib
import io
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.client import IncompleteRead
from threading import Barrier, Event
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from worldspace.selector_followup.study3 import request, transport
from worldspace.selector_followup.study3.budget import Budget

KEY = "test-secret-key"
USER_PROMPT = "Private arm prompt — café"
PARENT = {"ops": ["none"] * 6}
CANDIDATE = {"ops": ["skip_connect", *PARENT["ops"][1:]]}
USAGE = {
    "prompt_tokens": 25,
    "completion_tokens": 15,
    "total_tokens": 40,
    "prompt_cache_hit_tokens": 2,
    "prompt_cache_miss_tokens": 23,
    "completion_tokens_details": {"reasoning_tokens": 0},
}


class Reply(io.BytesIO):
    def __init__(self, value, status=200, *, headers=None):
        super().__init__(value if isinstance(value, bytes) else json.dumps(value).encode("utf-8"))
        self.status = status
        self.headers = headers

    def getcode(self):
        return self.status


def completion(*, finish="stop", message=None, **extra):
    if message is None:
        message = {"content": json.dumps(CANDIDATE)}
    return {
        "model": request.EXPECTED_RELEASE,
        "choices": [{"message": message, "finish_reason": finish}],
        **extra,
    }


def budget(cap="1"):
    return Budget(cap, "1", "1", "1", max_input_tokens=100)


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.opener = Mock()
        self.logs = []
        self.client = transport.DeepSeekClient(KEY, opener=self.opener)

    def propose(self, client=None, *, log=None, user_prompt=USER_PROMPT):
        return (client or self.client).propose(
            "nas", PARENT, user_prompt, self.logs.append if log is None else log
        )

    def test_exact_bytes_three_attempts_and_first_valid_wins(self):
        invalid_content = '{"ops":["private invalid op"]}'
        self.opener.open.side_effect = [
            Reply(completion(message={"refusal": "private refusal"})),
            Reply(completion(message={"content": invalid_content})),
            Reply(completion(usage=USAGE, system_fingerprint="fp_example")),
            AssertionError("must not send after a valid candidate"),
        ]
        result = self.propose()
        self.assertEqual(result, transport.Proposal(CANDIDATE, CANDIDATE, 3, 3))
        self.assertIsNot(result.candidate["ops"], result.parsed["ops"])
        self.assertEqual(self.opener.open.call_count, 3)
        expected = request.encode_payload(USER_PROMPT)
        for call, row in zip(self.opener.open.call_args_list, self.logs, strict=True):
            outbound, = call.args
            self.assertEqual(outbound.full_url, "https://api.deepseek.com/chat/completions")
            self.assertEqual(outbound.get_method(), "POST")
            self.assertEqual(outbound.get_header("Authorization"), f"Bearer {KEY}")
            self.assertEqual(outbound.data, expected)
            self.assertEqual(json.loads(outbound.data), request.build_payload(USER_PROMPT))
            self.assertEqual(row["request_sha256"], hashlib.sha256(expected).hexdigest())
            self.assertEqual(call.kwargs["timeout"], transport.TIMEOUT_SECONDS)
            self.assertEqual(row["http_status"], 200)
            start = datetime.fromisoformat(row["started_at_utc"])
            end = datetime.fromisoformat(row["ended_at_utc"])
            self.assertEqual(start.utcoffset().total_seconds(), 0)
            self.assertGreaterEqual(end, start)
            self.assertGreaterEqual(row["elapsed_ms"], 0)
        self.assertEqual([row["attempt"] for row in self.logs], [1, 2, 3])
        self.assertEqual([row["schema_status"] for row in self.logs],
                         ["refusal", "invalid_genotype", "valid"])
        self.assertEqual(self.logs[1]["invalid_ops_sha256"], request.decode(invalid_content)[2])
        self.assertEqual(self.logs[-1]["model_check"], "expected_release")
        self.assertEqual(self.logs[-1]["system_fingerprint"], "fp_example")
        self.assertEqual(self.logs[-1]["prompt_cache_hit_tokens"], 2)
        self.assertEqual(self.logs[-1]["reasoning_tokens"], 0)
        self.assertTrue(all(self.logs[-1]["token_availability"].values()))
        for secret in (KEY, USER_PROMPT, "private invalid op", "private refusal"):
            self.assertNotIn(secret, json.dumps(self.logs, ensure_ascii=False))

    def test_fallback_counts_completion_but_does_not_return_invalid_candidate(self):
        self.opener.open.side_effect = [
            Reply(completion(finish="length")),
            Reply(completion(message={"content": '{"ops":[],"ops":[]}'})),
            Reply(completion(message={"content": "x" * (request.MAX_CONTENT_CHARS + 1)})),
        ]
        self.assertEqual(self.propose(), transport.Proposal(None, None, 3, 3))
        self.assertEqual([row["schema_status"] for row in self.logs],
                         ["non_stop_finish", "invalid_json", "content_too_large"])

    def test_three_acknowledged_noncompletions_yield_no_model_response(self):
        response = Mock()
        response.close = Mock()
        error_body = HTTPError(transport.ENDPOINT, 429, "private error body", None, response)
        self.opener.open.side_effect = [
            error_body,
            Reply(b'{"model":"duplicate","model":"duplicate"}'),
            Reply({"error": {"message": "private"}, "choices": [{"refusal": "private"}]}),
        ]
        self.assertEqual(self.propose(), transport.Proposal(None, None, 3, 0))
        response.close.assert_called_once()
        response.read.assert_not_called()
        self.assertEqual([row["http_status"] for row in self.logs], [429, 200, 200])
        self.assertEqual([row["schema_status"] for row in self.logs],
                         ["no_model_response", "invalid_envelope", "no_model_response"])
        self.assertNotIn("private", json.dumps(self.logs))

    def test_bounds_and_decodes_envelope_as_strict_utf8_json(self):
        bounded = Reply(b"x" * (transport.MAX_REPLY_BYTES + 1))
        read = Mock(wraps=bounded.read)
        bounded.read = read
        self.opener.open.side_effect = [
            bounded,
            Reply(json.dumps(completion()).encode("utf-16")),
            Reply(b'{"value":1e9999}'),
        ]
        self.assertEqual(self.propose(), transport.Proposal(None, None, 3, 0))
        read.assert_called_once_with(transport.MAX_REPLY_BYTES + 1)
        self.assertEqual([row["schema_status"] for row in self.logs],
                         ["envelope_too_large", "invalid_envelope", "invalid_envelope"])

    def test_no_default_paid_opener_without_budget_and_no_proxy_or_redirect(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            transport.DeepSeekClient(KEY)
        with patch.object(transport.http, "build_opener", return_value=self.opener) as build:
            self.opener.open.return_value = Reply(completion())
            client = transport.DeepSeekClient(KEY, budget=budget())
            self.propose(client)
        proxy, redirect = build.call_args.args
        self.assertEqual(proxy.proxies, {})
        self.assertIsNone(redirect.redirect_request(
            None, None, 307, "temporary", None, "https://redirect.invalid"
        ))

    def test_missing_key_pauses_without_reserving_or_sending(self):
        guard = Mock()
        client = transport.DeepSeekClient("bad\nkey", budget=guard, opener=self.opener)
        with self.assertRaisesRegex(transport.CollectionPause, "DEEPSEEK_API_KEY"):
            self.propose(client)
        guard.reserve.assert_not_called()
        self.opener.open.assert_not_called()
        self.assertEqual(self.logs, [])

    def test_authentication_and_billing_pause_is_latched_before_retry(self):
        for status in (401, 402, 403):
            with self.subTest(status=status):
                client = transport.DeepSeekClient(KEY, opener=self.opener)
                self.opener.open.reset_mock()
                self.opener.open.side_effect = HTTPError(
                    transport.ENDPOINT, status, "private billing detail", None, None
                )
                for _ in range(2):
                    with self.assertRaisesRegex(transport.CollectionPause, str(status)):
                        self.propose(client)
                self.opener.open.assert_called_once()
                self.assertEqual(self.logs[-1]["http_status"], status)
                self.assertFalse(self.logs[-1]["model_response"])
        self.assertNotIn("private billing detail", json.dumps(self.logs))

    def test_exact_release_ignores_ascii_case_and_alias_requires_pinned_mapping(self):
        for release in (None, "", request.MODEL, "deepseek-v4-pro-0813 ", "deepſeek-v4-pro-0813"):
            with self.subTest(release=release):
                self.opener.open.return_value = Reply(completion(model=release))
                client = transport.DeepSeekClient(KEY, opener=self.opener)
                with self.assertRaisesRegex(transport.CollectionPause, "release"):
                    self.propose(client)
                self.assertIsNone(self.logs[-1]["model"])
        with self.assertRaisesRegex(ValueError, "digest"):
            transport.DeepSeekClient(KEY, opener=self.opener, verified_mapping_sha256="not a digest")
        mapping_sha = hashlib.sha256(b"mocked verified pricing evidence").hexdigest()
        client = transport.DeepSeekClient(
            KEY, opener=self.opener, verified_mapping_sha256=mapping_sha
        )
        self.opener.open.return_value = Reply(completion(model=request.MODEL.upper()))
        self.assertEqual(self.propose(client).candidate, CANDIDATE)
        self.assertEqual(self.logs[-1]["model"], request.MODEL)
        self.assertEqual(self.logs[-1]["model_check"], "verified_alias")
        self.assertEqual(self.logs[-1]["verified_mapping_sha256"], mapping_sha)
        self.opener.open.return_value = Reply(completion(model="DeepSeek-V4-Pro-0813"))
        self.propose(client)
        self.assertEqual(self.logs[-1]["model_check"], "expected_release")
        self.assertEqual(self.logs[-1]["model"], request.EXPECTED_RELEASE)
        self.assertIsNone(self.logs[-1]["verified_mapping_sha256"])
        self.opener.open.return_value = Reply(completion(model="deepseek-v4-pro-other"))
        with self.assertRaisesRegex(transport.CollectionPause, "release"):
            self.propose(client)

    def test_reasoning_and_malformed_fingerprint_pause_without_echo(self):
        for pair in (
            (completion(message={"reasoning_content": "private reasoning body"}), "non-thinking"),
            (completion(usage={"completion_tokens_details": {"reasoning_tokens": 3}}), "non-thinking"),
            (completion(system_fingerprint="private fingerprint"), "fingerprint"),
            (completion(system_fingerprint=KEY), "fingerprint"),
            (completion(system_fingerprint=""), "fingerprint"),
            (completion(system_fingerprint=42), "fingerprint"),
        ):
            body, expected = pair
            with self.subTest(expected=expected):
                self.opener.open.reset_mock()
                self.opener.open.return_value = Reply(body)
                client = transport.DeepSeekClient(KEY, opener=self.opener)
                with self.assertRaisesRegex(transport.CollectionPause, expected):
                    self.propose(client)
                self.opener.open.assert_called_once()
                self.assertIn(expected, self.logs[-1]["pause_reason"])
        self.assertNotIn("private", json.dumps(self.logs))
        self.assertNotIn(KEY, json.dumps(self.logs))

    def test_sticky_fingerprint_across_arms_even_when_provider_omits_it(self):
        self.opener.open.side_effect = [
            Reply(completion(system_fingerprint="fp_first")),
            Reply(completion(system_fingerprint=None)),
            Reply(completion(system_fingerprint="fp_first")),
            Reply(completion(system_fingerprint="fp_changed")),
        ]
        for _ in range(3):
            self.propose()
        for _ in range(2):
            with self.assertRaisesRegex(transport.CollectionPause, "fingerprint changed"):
                self.propose()
        self.assertEqual(self.opener.open.call_count, 4)
        self.assertEqual([row["fingerprint_check"] for row in self.logs],
                         ["first_observed", "missing", "unchanged", "changed"])

    def test_in_flight_arms_settle_and_cannot_accept_after_shared_pause(self):
        barrier = Barrier(2, timeout=5)
        failed_logged = Event()
        guard = budget()
        client = transport.DeepSeekClient(KEY, budget=guard, opener=self.opener)

        def open_concurrently(outbound, **kwargs):
            text = json.loads(outbound.data)["messages"][1]["content"]
            barrier.wait()
            if text == "bad":
                return Reply(completion(model="deepseek-reasoner"))
            if not failed_logged.wait(5):
                raise AssertionError("peer guard failure was not logged")
            return Reply(completion(usage=USAGE))

        def log_bad(row):
            self.logs.append(row)
            failed_logged.set()

        self.opener.open.side_effect = open_concurrently
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.propose, client, log=log_bad, user_prompt="bad")
            second = pool.submit(self.propose, client, user_prompt="good")
            for future in (first, second):
                self.assertIsInstance(future.exception(timeout=10), transport.CollectionPause)
        self.assertEqual(self.opener.open.call_count, 2)
        self.assertEqual(guard.snapshot()["reserved_picodollars"], 0)
        self.assertCountEqual([row["budget"]["reservation_id"] for row in self.logs], [1, 2])

    def test_uncertain_errors_retain_reservation_and_never_retry(self):
        class InterruptedReply(Reply):
            def read(self, size=-1):
                raise IncompleteRead(b"private partial response")

        for failure, status in (
            (URLError("private network error"), None),
            (TimeoutError("private timeout detail"), None),
            (InterruptedReply(b""), 200),
            # A syntactically complete object can still be an incomplete HTTP body.
            (Reply(completion(), headers={"Content-Length": "4096"}), 200),
        ):
            with self.subTest(failure=type(failure).__name__):
                self.opener.open.reset_mock()
                self.opener.open.side_effect = [failure]
                guard = budget()
                client = transport.DeepSeekClient(KEY, budget=guard, opener=self.opener)
                for _ in range(2):
                    with self.assertRaisesRegex(transport.CollectionPause, "uncertain"):
                        self.propose(client)
                self.opener.open.assert_called_once()
                row = self.logs[-1]
                self.assertTrue(row["uncertain"])
                self.assertEqual(row["http_status"], status)
                self.assertEqual(row["budget"]["status"], "reservation_retained")
                self.assertEqual(row["budget"]["charged_picodollars"], 450_000_000)
                self.assertEqual(guard.snapshot()["reserved_picodollars"], 0)
        self.assertNotIn("private", json.dumps(self.logs))

    def test_budget_admission_is_per_attempt_and_does_not_emit_denied_attempt(self):
        guard = budget("0.000450000000")  # Exactly one worst-case reservation.
        client = transport.DeepSeekClient(KEY, budget=guard, opener=self.opener)
        self.opener.open.return_value = Reply(completion(message={"refusal": "private"}))
        with self.assertRaisesRegex(transport.CollectionPause, "budget"):
            self.propose(client)
        self.opener.open.assert_called_once()
        self.assertEqual([row["attempt"] for row in self.logs], [1])
        self.assertEqual(self.logs[0]["budget"]["status"], "reservation_retained")

    def test_budget_settlement_pause_logs_before_raising(self):
        guard = budget()
        client = transport.DeepSeekClient(KEY, budget=guard, opener=self.opener)
        self.opener.open.return_value = Reply(completion(usage={
            "prompt_tokens": 1000, "completion_tokens": 12,
        }))
        with self.assertRaisesRegex(transport.CollectionPause, "usage_exceeds_bounds"):
            self.propose(client)
        self.assertEqual(self.logs[0]["budget"]["pause_reason"], "usage_exceeds_bounds")
        self.assertEqual(guard.snapshot()["reserved_picodollars"], 0)

    def test_only_allowlisted_scalar_usage_and_finish_reason_are_logged(self):
        guard = budget()
        client = transport.DeepSeekClient(KEY, budget=guard, opener=self.opener)
        self.opener.open.side_effect = [
            Reply(completion(finish="private finish", usage={
                "completion_tokens": 2.5,
                "total_tokens": -1,
                "prompt_tokens": True,
            })),
            Reply(completion(usage={
                "completion_tokens": 15,
                "prompt_tokens": 25,
                "prompt_cache_hit_tokens": ["private usage detail"],
                "unknown": "private other detail",
            })),
        ]
        self.assertEqual(self.propose(client).candidate, CANDIDATE)
        first, second = self.logs
        self.assertIsNone(first["finish_reason"])
        self.assertFalse(any(first["token_availability"].values()))
        self.assertIsNone(second["prompt_cache_hit_tokens"])
        self.assertEqual(second["prompt_tokens"], 25)
        self.assertEqual(second["budget"]["status"], "reservation_retained")
        self.assertNotIn("private", json.dumps(self.logs))

    def test_attempt_journal_failure_stops_future_sends(self):
        self.opener.open.return_value = Reply(completion(usage=USAGE))
        with self.assertRaisesRegex(OSError, "journal"):
            self.propose(log=Mock(side_effect=OSError("journal")))
        with self.assertRaisesRegex(transport.CollectionPause, "evidence"):
            self.propose()
        self.opener.open.assert_called_once()
