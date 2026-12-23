import unittest

from scripts.deepseek_selector_api import build_payload as frozen_v4_payload
from worldspace.selector_followup.study3 import prompt, request


class RequestTests(unittest.TestCase):
    def test_exact_v4_baseline_and_only_user_message_varies(self):
        ops = ("none", "skip_connect", "avg_pool_3x3", "none", "none", "none")
        base = request.build_payload(prompt.render_user(ops, [], goal=False, history=False))
        self.assertEqual(base, frozen_v4_payload("nas", {"ops": list(ops)}))
        for g in (False, True):
            for h in (False, True):
                rendered = prompt.render_user(ops, [ops], goal=g, history=h)
                self.assertEqual(request.build_payload(rendered), {
                    **base, "messages": [base["messages"][0], {"role": "user", "content": rendered}],
                })

    def test_strict_validity_and_normalized_invalid_signature(self):
        parent = {"ops": ["none"] * 6}
        self.assertEqual(request.decode('{"ops":["none","none","none","none","none","none"]}'),
                         ("valid", parent, None))
        status, candidate, digest = request.decode('{"ops":["unknown"]}')
        self.assertEqual((status, candidate), ("invalid_genotype", None))
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, request.decode(' { "ops" : [ "unknown" ] } ')[2])
        self.assertNotEqual(digest, request.decode('{"ops":["none"]}')[2])
        for body in ('{"ops": ["unknown"], "extra":"discard"}', '{"ops":[null]}', 'free text'):
            self.assertIsNone(request.decode(body)[2])

    def test_duplicate_keys_and_large_or_nonjson_output(self):
        for body in ('{"ops":[],"ops":[]}', '{"ops":[NaN]}'):
            self.assertEqual(request.decode(body), ("invalid_json", None, None))
        self.assertEqual(request.decode("x" * (request.MAX_CONTENT_CHARS + 1)),
                         ("content_too_large", None, None))
