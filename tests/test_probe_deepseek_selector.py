import contextlib
import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import probe_deepseek_selector as probe


def reply(task, **overrides):
    return {
        "model": probe.MODEL,
        "choices": [{"finish_reason": "stop",
                     "message": {"content": json.dumps(probe.TASKS[task][1])}}],
        "usage": {"prompt_tokens": 25, "completion_tokens": 15},
        **overrides,
    }


class ProbeDeepSeekSelectorTest(unittest.TestCase):
    def test_request_matches_protocol(self):
        for task in probe.TASKS:
            with self.subTest(task=task):
                payload = probe.build_payload(task)
                self.assertEqual(payload["thinking"], {"type": "disabled"})
                self.assertEqual(payload["model"], probe.MODEL)
                self.assertEqual(payload["temperature"], 0.2)
                self.assertEqual(payload["max_tokens"], 350)
                self.assertNotIn("top_p", payload)
                self.assertNotIn("response_format", payload)
                self.assertNotIn("seed", payload)
                self.assertIn(json.dumps(probe.TASKS[task][1], separators=(",", ":")),
                              payload["messages"][1]["content"])

    def test_schema_rejects_bad_rows_and_duplicate_keys(self):
        self.assertTrue(probe.schema_valid("binary", json.dumps(probe.TASKS["binary"][1])))
        self.assertFalse(probe.schema_valid("binary", json.dumps({"rows": ["0" * 14] * 13})))
        self.assertFalse(probe.schema_valid("nas", '{"ops":[], "ops":[] }'))

    def test_dry_run_and_missing_key_do_not_open_network(self):
        with patch.object(probe.request, "build_opener") as build:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(probe.main([]), 0)
            with patch.dict(probe.os.environ, {"DEEPSEEK_API_KEY": ""}):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    probe.main(["--live"])
            build.assert_not_called()

    def test_two_live_requests_emit_metadata_only(self):
        with patch.object(probe.request, "build_opener") as build:
            open_ = build.return_value.open
            open_.side_effect = [io.StringIO(json.dumps(reply(task))) for task in probe.TASKS]
            with patch.dict(probe.os.environ, {"DEEPSEEK_API_KEY": "fixture-key"}):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(probe.main(["--live"]), 0)
            self.assertEqual(open_.call_count, 2)
            for call in open_.call_args_list:
                req = call.args[0]
                self.assertEqual(req.full_url, probe.ENDPOINT)
                self.assertEqual(req.get_header("Authorization"), "Bearer fixture-key")
            for line in output.getvalue().splitlines():
                row = json.loads(line)
                self.assertIsNone(row["reasoning_tokens"])
                self.assertEqual(row["model_check"], "alias_only")
                self.assertTrue(row["schema_valid"])
            self.assertNotIn("fixture-key", output.getvalue())
            self.assertNotIn("skip_connect", output.getvalue())

    def test_model_mode_and_http_failures_stop_after_one_request(self):
        for response in (
            reply("nas", model="unexpected"),
            reply("nas", usage={"completion_tokens_details": {"reasoning_tokens": 1}}),
            HTTPError(probe.ENDPOINT, 401, "private provider detail", None, None),
        ):
            with patch.object(probe.request, "build_opener") as build:
                open_ = build.return_value.open
                open_.side_effect = ([io.StringIO(json.dumps(response))]
                                     if isinstance(response, dict) else response)
                with patch.dict(probe.os.environ, {"DEEPSEEK_API_KEY": "fixture-key"}):
                    with contextlib.redirect_stdout(io.StringIO()):
                        with contextlib.redirect_stderr(io.StringIO()) as err:
                            self.assertEqual(probe.main(["--live"]), 1)
                open_.assert_called_once()
                self.assertNotIn("private provider detail", err.getvalue())
