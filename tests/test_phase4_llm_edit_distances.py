import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import phase4_llm_edit_distances as distances


class EditDistancesTest(unittest.TestCase):
    template = "Parent:\n{parent_json}\nReturn one JSON object."
    parent = '{"ops":["none","none","none","none","none","none"]}'
    changed = '{"ops":["skip_connect","none","none","none","none","none"]}'
    private_marker = "PRIVATE_PAYLOAD_OR_IDENTIFIER"

    def call(self, slot, retry, reply, *, ok=True, parent=None):
        call_id = f"nas201-isolated-{slot}-{retry}-1234abcd"
        return {
            "call_id": call_id,
            "llm_call_log_schema": 2,
            "audit_context": {"stage": "nas201_isolated", "llm_call_id": call_id},
            "messages": [
                {"role": "system", "content": self.private_marker},
                {"role": "user", "content": self.template.format(parent_json=parent or self.parent)},
            ],
            "ok": ok,
            "response_content": reply,
        }

    def pairs(self, *rows):
        from worldspace.nas201.llm_emitter import parse_nas201_response

        summary = {
            "llm_http_calls": len(rows),
            "prompt_template_sha256": hashlib.sha256(
                f"{self.private_marker}\n---\n{self.template}".encode()
            ).hexdigest(),
        }
        with patch.multiple(distances, _HORIZON=2, _LAST_SLOT=22):
            return list(distances._accepted_pairs(
                iter(rows), distances._NAS, summary, self.template, parse_nas201_response,
                lambda spec: spec.canonical_json(),
            ))

    def test_selects_final_native_response_per_slot_despite_out_of_order_retries(self):
        pairs = self.pairs(
            self.call(22, 1, self.parent),
            self.call(21, 2, f"```json\n{self.changed}\n```"),
            self.call(21, 0, None, ok=False),
            self.call(22, 0, self.private_marker),
            self.call(21, 1, '{"ops":[]}', ok=True),
        )
        self.assertEqual([(a.canonical_json(), b.canonical_json()) for a, b in pairs],
                         [(self.parent, self.changed), (self.parent, self.parent)])

    def test_rejects_bad_alignment_without_printing_private_values(self):
        cases = [
            [self.call(21, 0, self.parent), self.call(21, 1, self.changed)],
            [self.call(21, 1, self.changed)],
            [self.call(21, 0, self.private_marker), self.call(21, 1, self.changed, parent=self.changed)],
            [self.call(21, 0, self.private_marker)],
            [self.call(21, 0, self.changed, parent=self.private_marker)],
        ]
        for index, rows in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(distances.ExtractionError) as error:
                self.pairs(*rows, self.call(22, 0, self.parent))
            self.assertNotIn(self.private_marker, str(error.exception))
            self.assertNotIn("1234abcd", str(error.exception))

    def test_api_drops_input_error_context_and_cli_does_not_echo_paths(self):
        with patch.object(distances, "_task_report", side_effect=ValueError(self.private_marker)):
            with self.assertRaises(distances.ExtractionError) as error:
                distances.extract_histograms(Path(self.private_marker))
        self.assertIsNone(error.exception.__context__)
        self.assertNotIn(self.private_marker, str(error.exception))

        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / self.private_marker)
            for args in (["--phase4-root", missing], ["--unknown", missing], ["--output", missing + "/file"]):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    try:
                        code = distances.main(args)
                    except SystemExit as exc:
                        code = exc.code
                self.assertIn(code, (1, 2))
                self.assertEqual(out.getvalue(), "")
                self.assertNotIn(tmp, err.getvalue())
                self.assertNotIn(self.private_marker, err.getvalue())
                self.assertNotIn("Traceback", err.getvalue())

    def test_export_rejects_non_aggregate_values(self):
        def fake_task(_, task):
            return {
                "n_seeds": 20,
                "slots_per_seed": 200,
                "accepted_responses": 4000,
                "logged_requests": 4000,
                "fallbacks": 0,
                "mean_tiles_changed_by_repair_search_only": 0.0 if task == distances._SOKOBAN else None,
                "histogram": [
                    {"distance": d, "pre_repair": n, "post_repair": n}
                    for d in range(task.max_distance + 1)
                    for n in (4000 if d == 0 else 0,)
                ],
            }

        with patch.object(distances, "_task_report", side_effect=fake_task):
            report = distances.extract_histograms(Path(self.private_marker))
        self.assertNotIn(self.private_marker, json.dumps(report))
        report["tasks"]["nas201"]["histogram"][0]["pre_repair"] = self.private_marker
        with self.assertRaisesRegex(distances.ExtractionError, "aggregate-only"):
            distances._validate_report(report)


if __name__ == "__main__":
    unittest.main()
