import hashlib
import io
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from scripts import deepseek_selector_api as api
from scripts import probe_deepseek_selector as probe


class Reply(io.BytesIO):
    def __init__(self, value, status=200):
        body = value if isinstance(value, bytes) else json.dumps(value).encode()
        super().__init__(body)
        self.status = status

    def getcode(self):
        return self.status


def completion(task="nas", *, message=None, finish="stop", **extra):
    if message is None:
        message = {"content": json.dumps(probe.TASKS[task][1])}
    return {
        "model": api.MODEL,
        "choices": [{"message": message, "finish_reason": finish}],
        **extra,
    }


class ApiTests(unittest.TestCase):
    def setUp(self):
        opener_patch = patch.object(api.request, "build_opener")
        self.build_opener = opener_patch.start()
        self.addCleanup(opener_patch.stop)
        self.open = self.build_opener.return_value.open
        self.client = api.DeepSeekClient(key="mock-secret-key")
        self.logs = []

    def propose(self, task="nas"):
        return self.client.propose(task, probe.TASKS[task][1], self.logs.append)

    def test_requests_use_frozen_settings_and_exact_template_bytes(self):
        for task, (prefix, parent) in probe.TASKS.items():
            with self.subTest(task=task):
                self.open.return_value = Reply(completion(task))
                result = self.propose(task)
                self.assertEqual(result, api.Proposal(parent, parent, 1, 1))
                request = self.open.call_args.args[0]
                self.assertEqual(request.get_method(), "POST")
                self.assertEqual(request.full_url, api.ENDPOINT)
                self.assertEqual(request.get_header("Authorization"), "Bearer mock-secret-key")
                self.assertGreater(self.open.call_args.kwargs["timeout"], 0)
                payload = json.loads(request.data)
                self.assertEqual(payload, probe.build_payload(task))
                system = (probe.PROMPTS / f"{prefix}_llm_emitter_system.txt").read_bytes()
                user = (probe.PROMPTS / f"{prefix}_llm_emitter_user.txt").read_bytes()
                parent_bytes = json.dumps(parent, separators=(",", ":"), sort_keys=True).encode()
                self.assertEqual(payload["messages"][0]["content"].encode(), system)
                self.assertEqual(payload["messages"][1]["content"].encode(),
                                 user.replace(b"{parent_json}", parent_bytes))
                self.assertEqual(self.logs[-1]["schema_status"], "valid")
                self.assertEqual(self.logs[-1]["model_check"], "alias_only")
        self.assertNotIn("mock-secret-key", json.dumps(self.logs))

    def test_uses_supplied_parent_not_probe_parent(self):
        parent = {"rows": ["1" * 14] * 14}
        payload = api.build_payload("binary", parent)
        self.assertIn(json.dumps(parent, separators=(",", ":")),
                      payload["messages"][1]["content"])
        self.assertNotIn("00000000000000", payload["messages"][1]["content"])

    def test_attempt_logs_mixed_transport_parse_and_success(self):
        self.open.side_effect = [
            TimeoutError("private transport detail"),
            Reply(completion(message={"content": "private malformed content"})),
            Reply(completion(
                model="DeepSeek-V4-Pro-0813",
                system_fingerprint="fp_test_01",
                usage={
                    "prompt_tokens": 25,
                    "completion_tokens": 15,
                    "total_tokens": 40,
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": 25,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            )),
        ]
        result = self.propose()
        self.assertEqual(result.attempts, 3)
        self.assertEqual(result.model_responses, 2)
        self.assertEqual(result.candidate, probe.TASKS["nas"][1])
        self.assertEqual([row["attempt"] for row in self.logs], [1, 2, 3])
        self.assertEqual([row["http_status"] for row in self.logs], [None, 200, 200])
        self.assertEqual([row["exception_class"] for row in self.logs], ["TimeoutError", None, None])
        self.assertEqual([row["model_response"] for row in self.logs], [False, True, True])
        self.assertEqual([row["schema_status"] for row in self.logs],
                         ["no_model_response", "invalid_json", "valid"])
        for row in self.logs:
            start = datetime.fromisoformat(row["started_at_utc"])
            end = datetime.fromisoformat(row["ended_at_utc"])
            self.assertEqual(start.utcoffset().total_seconds(), 0)
            self.assertEqual(end.utcoffset().total_seconds(), 0)
            self.assertGreaterEqual(end, start)
            self.assertGreaterEqual(row["elapsed_ms"], 0)
        self.assertFalse(self.logs[1]["usage_available"])
        self.assertFalse(self.logs[1]["token_availability"]["reasoning_tokens"])
        self.assertIsNone(self.logs[1]["reasoning_tokens"])
        success = self.logs[-1]
        self.assertEqual(success["model"], "DeepSeek-V4-Pro-0813")
        self.assertEqual(success["system_fingerprint"], "fp_test_01")
        self.assertEqual(success["finish_reason"], "stop")
        self.assertTrue(success["usage_available"])
        self.assertTrue(success["reasoning_details_available"])
        self.assertTrue(all(success["token_availability"].values()))
        self.assertEqual(success["prompt_cache_hit_tokens"], 0)
        self.assertEqual(success["prompt_cache_miss_tokens"], 25)
        self.assertEqual(success["reasoning_tokens"], 0)
        self.assertNotIn("private", json.dumps(self.logs))

    def test_never_counts_http_status_or_unreadable_envelope_as_model(self):
        self.open.side_effect = [
            HTTPError(api.ENDPOINT, 429, "private provider detail", None,
                      Reply(completion())),
            Reply(b"private provider envelope"),
            Reply({"error": {"message": "private provider detail"},
                   "choices": [{"message": {"refusal": "private"}}]}),
        ]
        self.assertEqual(self.propose(), api.Proposal(None, None, 3, 0))
        self.assertEqual(self.open.call_count, 3)
        self.assertEqual(self.logs[0]["http_status"], 429)
        self.assertEqual(self.logs[0]["exception_class"], "HTTPError")
        self.assertEqual(self.logs[1]["exception_class"], "JSONDecodeError")
        self.assertNotIn("private", json.dumps(self.logs))

    def test_refusal_counts_as_model_and_fallback_differs_from_abort(self):
        self.open.side_effect = [
            Reply({"model": api.MODEL, "refusal": "private refusal"}),
            Reply({"message": "unrecognized provider envelope"}),
            URLError("private network failure"),
        ]
        self.assertEqual(self.propose(), api.Proposal(None, None, 3, 1))
        self.assertEqual(self.logs[0]["schema_status"], "refusal")
        self.assertNotIn("private", json.dumps(self.logs))

    def test_invalid_genotype_preserves_only_safe_parsable_field(self):
        self.open.side_effect = [
            Reply(completion("binary", message={"content": json.dumps({
                "rows": ["0101"], "other": "private content",
            })})),
            Reply(completion("binary", message={"content": '{"rows": ["private string"]}'})),
            Reply(completion("binary", message={"content": '{"rows": [], "rows": []}'})),
        ]
        self.assertEqual(self.propose("binary"), api.Proposal(None, {"rows": ["0101"]}, 3, 3))
        self.assertEqual([row["schema_status"] for row in self.logs],
                         ["invalid_genotype", "invalid_genotype", "invalid_json"])
        self.assertNotIn("private", json.dumps(self.logs))

    def test_truncated_output_remains_an_operator_outcome_even_if_schema_parses(self):
        self.open.side_effect = [Reply(completion(finish="length")) for _ in range(3)]
        self.assertEqual(self.propose(), api.Proposal(None, probe.TASKS["nas"][1], 3, 3))
        self.assertTrue(all(row["finish_reason"] == "length" for row in self.logs))
        self.assertTrue(all(not row["schema_valid"] for row in self.logs))

    def test_rejects_bounded_and_unsafe_output(self):
        self.open.side_effect = [
            Reply(completion(message={"content": "x" * (api._MAX_CONTENT_CHARS + 1)})),
            Reply(completion(message={"content": '{"ops": ["private string"]}'})),
            Reply(completion(message={"content": '{"ops": ["none"], "other": NaN}'})),
        ]
        self.assertEqual(self.propose(), api.Proposal(None, None, 3, 3))
        self.assertEqual([row["schema_status"] for row in self.logs],
                         ["content_too_large", "invalid_genotype", "invalid_json"])

    def test_auth_and_payment_fail_immediately_after_logging(self):
        for status in (401, 402, 403):
            with self.subTest(status=status):
                self.client = api.DeepSeekClient("mock-secret-key")
                self.logs.clear()
                self.open.reset_mock()
                self.open.side_effect = HTTPError(
                    api.ENDPOINT, status, "private provider detail", None, None,
                )
                with self.assertRaisesRegex(api.CollectionPause, str(status)):
                    self.propose()
                self.open.assert_called_once()
                self.assertEqual(len(self.logs), 1)
                self.assertEqual(self.logs[0]["http_status"], status)
                self.assertFalse(self.logs[0]["model_response"])
                with self.assertRaises(api.CollectionPause):
                    self.propose()
                self.open.assert_called_once()
                self.assertNotIn("private", json.dumps(self.logs))

    def test_pauses_on_conflicting_or_missing_model_and_reasoning(self):
        failures = [
            (completion(model="deepseek-v4-pro-9999"), "release"),
            (completion(model=None), "release"),
            ({"refusal": "private refusal"}, "release"),
            (completion(message={"reasoning_content": "private reasoning"}), "non-thinking"),
            (completion(usage={"completion_tokens_details": {"reasoning_tokens": 1}}),
             "non-thinking"),
            (completion(system_fingerprint="private raw fingerprint text"), "unverifiable"),
        ]
        for response, error_regex in failures:
            with self.subTest(error_regex=error_regex):
                self.client = api.DeepSeekClient("mock-secret-key")
                self.logs.clear()
                self.open.reset_mock()
                self.open.return_value = Reply(response)
                with self.assertRaisesRegex(api.CollectionPause, error_regex):
                    self.propose()
                self.open.assert_called_once()
                self.assertEqual(len(self.logs), 1)
                self.assertIsNotNone(self.logs[0]["pause_reason"])
                self.assertNotIn("private", json.dumps(self.logs))
        self.assertEqual(self.logs[0]["fingerprint_check"], "unusable")

    def test_missing_fingerprint_does_not_clear_previous_observation(self):
        self.open.side_effect = [
            Reply(completion()),
            Reply(completion(system_fingerprint="fp_first")),
            Reply(completion()),
            Reply(completion(system_fingerprint="fp_first")),
            Reply(completion(system_fingerprint="fp_different")),
        ]
        for _ in range(4):
            self.propose()
        with self.assertRaisesRegex(api.CollectionPause, "fingerprint changed"):
            self.propose()
        self.assertEqual([row["fingerprint_check"] for row in self.logs],
                         ["missing", "first_observed", "missing", "unchanged", "changed"])

    def test_concurrent_first_fingerprints_are_compared_and_pause_latches(self):
        barrier = Barrier(2, timeout=5)
        lock = Lock()

        def open_concurrently(request, **_kwargs):
            with lock:
                body = json.loads(request.data)
                is_nas = "Parent cell" in body["messages"][1]["content"]
            barrier.wait()
            return Reply(completion("nas" if is_nas else "binary",
                                    system_fingerprint="fp_nas" if is_nas else "fp_binary"))

        self.open.side_effect = open_concurrently
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(self.propose, task) for task in ("nas", "binary")]
            failures = [future.exception() for future in futures]
        self.assertTrue(any(isinstance(exc, api.CollectionPause) for exc in failures))
        self.assertTrue(all(exc is None or isinstance(exc, api.CollectionPause) for exc in failures))
        self.assertCountEqual([row["fingerprint_check"] for row in self.logs],
                              ["first_observed", "changed"])
        with self.assertRaises(api.CollectionPause):
            self.propose()
        self.assertEqual(self.open.call_count, 2)

    def test_missing_key_pauses_without_request(self):
        with patch.dict(api.os.environ, {"DEEPSEEK_API_KEY": ""}):
            self.client = api.DeepSeekClient()
        with self.assertRaisesRegex(api.CollectionPause, "DEEPSEEK_API_KEY"):
            self.propose()
        self.open.assert_not_called()
        self.assertEqual(self.logs, [])


def pricing_page(flash="DeepSeek-V4.1-Flash-1214", pro="DeepSeek-V4-Pro-0813"):
    return f"""<!DOCTYPE html>
    <html><body>
    <p>DeepSeek-V4-Pro-0813 and deepseek-v4-pro</p>
    <table><tbody>
      <tr><th colspan="3">MODEL</th><th>deepseek-flash<sup>(1)</sup></th>
          <th><code>deepseek-v4-pro</code></th></tr>
      <tr><td colspan="3">BASE URL</td><td colspan="2">https://api.deepseek.com</td></tr>
      <tr><td colspan="3">MODEL VERSION</td><td>{flash}</td><td>{pro}</td></tr>
    </tbody></table>
    <table><tr><th>Price</th><td>$0.04</td></tr></table>
    </body></html>""".encode()


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.output = Path(self.directory.name) / "mapping"
        self.addCleanup(self.directory.cleanup)
        opener_patch = patch.object(api.request, "build_opener")
        self.open = opener_patch.start().return_value.open
        self.addCleanup(opener_patch.stop)

    def test_archives_first_party_html_with_timestamp_and_full_hash(self):
        raw = pricing_page()
        self.open.return_value = Reply(raw)
        result = api.fetch_mapping(self.output)
        self.assertTrue(result["verified"])
        self.assertEqual(result["alias"], api.MODEL)
        self.assertEqual(result["release"], "DeepSeek-V4-Pro-0813")
        self.assertEqual(result["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(datetime.fromisoformat(result["fetched_at_utc"]).utcoffset().total_seconds(), 0)
        html_path = self.output / result["html_file"]
        self.assertEqual(html_path.read_bytes(), raw)
        self.assertEqual(json.loads(html_path.with_suffix(".json").read_text()), result)
        request = self.open.call_args.args[0]
        self.assertEqual(request.get_method(), "GET")
        self.assertEqual(request.full_url, api.PRICING_URL)
        self.assertIsNone(request.get_header("Authorization"))

    def test_release_in_wrong_column_does_not_verify_even_with_expected_text_present(self):
        raw = pricing_page("DeepSeek-V4-Pro-0813", "DeepSeek-V4-Pro-9999")
        self.open.return_value = Reply(raw)
        with self.assertRaisesRegex(api.CollectionPause, "changed or is unverifiable"):
            api.fetch_mapping(self.output)
        metadata_path, = self.output.glob("*.json")
        result = json.loads(metadata_path.read_text())
        self.assertFalse(result["verified"])
        self.assertEqual(result["release"], "DeepSeek-V4-Pro-9999")
        self.assertEqual((self.output / result["html_file"]).read_bytes(), raw)

    def test_unstructured_cooccurrence_does_not_verify(self):
        self.open.return_value = Reply(b"<p>deepseek-v4-pro: DeepSeek-V4-Pro-0813</p>")
        with self.assertRaises(api.CollectionPause):
            api.fetch_mapping(self.output)
        metadata_path, = self.output.glob("*.json")
        self.assertIsNone(json.loads(metadata_path.read_text())["release"])

    def test_http_failure_pauses_and_does_not_archive_error_body(self):
        self.open.side_effect = HTTPError(api.PRICING_URL, 503, "private", None, Reply(b"private"))
        with self.assertRaisesRegex(api.CollectionPause, "HTTP 503"):
            api.fetch_mapping(self.output)
        self.open.assert_called_once()
        self.assertFalse(self.output.exists())
