"""Exercise the confirmatory launcher without Git, OSF, or live HTTP."""

import hashlib
import io
import json
import os
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, current_thread
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import run_nas_context_ablation as cli
from test_nas_context_ablation_technical import PAGE
from test_selector_followup_study3_collection import FixtureTask, label, read_rows
from worldspace.selector_followup.study3 import confirmatory, pricing, prompt, replay, request, transport
from worldspace.selector_followup.study3.analysis import ARMS

FIXTURE_KEY = "synthetic-study-3-key"
PLANNED = list(range(306001, 306021))
RESERVES = list(range(306021, 306026))
# The synthetic page specifies a 1M context (binary units) at a $3 worst
# input rate and $5 output rate per million tokens.
CONTEXT = 1024**2
ATTEMPT_MICRODOLLARS = CONTEXT * 3 + request.MAX_TOKENS * 5


def usd(microdollars):
    return f"{microdollars // 1_000_000}.{microdollars % 1_000_000:06}"


def read_json(path):
    return json.loads(path.read_bytes())


class Reply(io.BytesIO):
    def getcode(self):
        return 200


class SyntheticNasTask(FixtureTask):
    resolution = 20


class MockPOST:
    """Keep the real transport; only substitute its outbound HTTP opener."""

    def __init__(self, *, noncompletion_posts=0, fallback=False, use_full_reservation=False):
        self.lock = Lock()
        self.noncompletion_posts = noncompletion_posts
        self.fallback = fallback
        self.use_full_reservation = use_full_reservation
        self.posts = 0
        self.by_treatment = Counter()
        self.worker_posts = Counter()

    def open(self, outbound, *, timeout):
        assert outbound.full_url == transport.ENDPOINT
        assert outbound.get_method() == "POST"
        assert outbound.get_header("Authorization") == f"Bearer {FIXTURE_KEY}"
        payload = json.loads(outbound.data)
        user = payload["messages"][1]["content"]
        assert outbound.data == request.encode_payload(user)
        with self.lock:
            self.posts += 1
            ordinal = self.posts
            self.by_treatment[(prompt.EXPLICIT_GOAL in user, prompt.HISTORY_HEADER in user)] += 1
            worker = current_thread()
            self.worker_posts[worker] += 1
            in_worker = self.worker_posts[worker]
        if ordinal <= self.noncompletion_posts:
            raise HTTPError(outbound.full_url, 429, "synthetic rate limit", None, None)

        ops = json.loads(user.splitlines()[1])["ops"]
        ops[0] = prompt.OPS[(prompt.OPS.index(ops[0]) + 1) % len(prompt.OPS)]
        if self.fallback and in_worker <= request.MAX_HTTP_ATTEMPTS:
            ops = ["none"]  # An acknowledged but unusable completion.
        n_input, n_output = (CONTEXT, request.MAX_TOKENS) if self.use_full_reservation else (400, 20)
        return Reply(json.dumps({
            "model": request.MODEL,  # Only accepted with a verified pricing mapping.
            "system_fingerprint": "fp_mocked",
            "choices": [{"message": {"content": json.dumps({"ops": ops})}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": n_input, "completion_tokens": n_output,
                "total_tokens": n_input + n_output, "prompt_cache_miss_tokens": n_input,
                "prompt_cache_hit_tokens": 0, "completion_tokens_details": {"reasoning_tokens": 0},
            },
        }).encode())


class ConfirmatoryLauncherTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "confirmatory"
        self.journal = self.output / "collection"
        self.fetch = self.enterContext(patch.object(pricing, "fetch_pricing", return_value=PAGE))
        # Fail closed if a path accidentally bypasses either network fixture.
        self.default_opener = self.enterContext(patch.object(
            transport.http, "build_opener", side_effect=AssertionError("unexpected live HTTP opener"),
        ))

    def run_mock(self, http, *, cap="100", task=None):
        self.preflight = {
            "git_commit": "a" * 40,
            "registration": {"osf_id": "abc12", "registered_display": "Dec 1 2026",
                             "protocol_sha256": "b" * 64, "metadata_verification": "operator_attested"},
            "technical_check": {"status": "passed"},
            "source": {"fixture": True},
            "schedule": {"task": "nas", "planned": list(confirmatory.PLANNED),
                         "reserves": list(confirmatory.RESERVES), "arms": [list(arm) for arm in ARMS],
                         "steps": confirmatory.STEPS, "target": confirmatory.TARGET},
        }

        def with_mock_opener(*args, **kwargs):
            return transport.DeepSeekClient(*args, opener=http, **kwargs)

        with patch.object(confirmatory, "DeepSeekClient", side_effect=with_mock_opener) as self.client:
            try:
                return confirmatory.run(
                    SyntheticNasTask() if task is None else task, self.output,
                    preflight=self.preflight, cap_usd=cap, api_key=FIXTURE_KEY,
                )
            finally:
                self.default_opener.assert_not_called()

    def test_pricing_mismatch_archives_page_without_opening_collection(self):
        bad_page = PAGE.replace(b"DeepSeek-V4-Pro-0813", b"DeepSeek-V4-Pro-other")
        self.fetch.return_value = bad_page
        http = MockPOST()
        report = self.run_mock(http)

        self.assertEqual(report["status"], "preflight_blocked")
        self.assertEqual(report["reason"], "unverified_official_pricing")
        self.assertEqual(read_json(self.output / "confirmatory_summary.json"), report)
        self.assertEqual((self.output / "official_pricing.html").read_bytes(), bad_page)
        self.assertFalse(self.journal.exists())
        self.fetch.assert_called_once_with()
        self.client.assert_not_called()
        self.assertEqual(http.posts, 0)

    def test_duplicate_output_does_not_fetch_or_overwrite_evidence(self):
        self.output.mkdir()
        receipt = self.output / "confirmatory_summary.json"
        receipt.write_bytes(b'{"status":"paused"}\n')
        http = MockPOST()

        with self.assertRaises(FileExistsError):
            self.run_mock(http)

        self.fetch.assert_not_called()
        self.client.assert_not_called()
        self.assertEqual(http.posts, 0)
        self.assertEqual(list(self.output.iterdir()), [receipt])
        self.assertEqual(receipt.read_bytes(), b'{"status":"paused"}\n')

    def test_cap_just_below_eight_conservative_reservations_cannot_send(self):
        http = MockPOST()
        report = self.run_mock(http, cap=usd(8 * ATTEMPT_MICRODOLLARS - 1))

        self.assertEqual(report["status"], "preflight_blocked")
        self.assertEqual(report["reason"], "cap_cannot_cover_eight_opening_reservations")
        self.assertEqual(report["required_picodollars"], 8 * ATTEMPT_MICRODOLLARS * 1_000_000)
        self.assertEqual(report["budget"]["charged_picodollars"], 0)
        self.assertFalse(self.journal.exists())
        self.fetch.assert_called_once_with()
        self.client.assert_not_called()
        self.assertEqual(http.posts, 0)

    def test_real_schedule_is_pinned_and_budget_pause_never_uses_a_reserve(self):
        http = MockPOST(use_full_reservation=True)
        cap = usd(8 * ATTEMPT_MICRODOLLARS)
        report = self.run_mock(http, cap=cap)
        manifest = read_json(self.journal / "collection_manifest.json")
        collected = read_json(self.journal / "collection_summary.json")

        self.assertEqual((manifest["planned"], manifest["reserves"]), (PLANNED, RESERVES))
        self.assertEqual((manifest["steps"], manifest["target"]), (200, 20))
        self.assertEqual(manifest["arms"], [list(arm) for arm in ARMS])
        self.assertEqual(report["status"], "paused")
        self.assertEqual(collected["status"], "paused")
        self.assertEqual(collected["used_reserves"], [])
        self.assertEqual([block["seed"] for block in collected["blocks"]], PLANNED[:1])
        self.assertFalse((self.journal / f"seed-{RESERVES[0]}.json").exists())
        self.assertEqual(http.posts, 8)
        self.assertEqual(report["budget"]["charged_picodollars"], 8 * ATTEMPT_MICRODOLLARS * 1_000_000)
        self.assertEqual(report["budget"]["reserved_picodollars"], 0)
        self.client.assert_called_once()
        audit = replay.replay(self.journal)
        self.assertEqual(audit["spend_audit"]["attempts"], 8)
        self.assertEqual(audit["used_reserves"], [])

    def test_noncompletion_uses_an_eight_arm_reserve_and_fallback_stays_in_block(self):
        # Shorten just the launcher schedule; collection, journaling, the
        # proposal transport and the independent replay all run unchanged.
        with patch.multiple(
            confirmatory, PLANNED=tuple(PLANNED[:1]), RESERVES=tuple(RESERVES[:1]), STEPS=2, TARGET=1,
        ):
            http = MockPOST(noncompletion_posts=8 * request.MAX_HTTP_ATTEMPTS, fallback=True)
            report = self.run_mock(http)
            audit = replay.replay(self.journal)

        self.assertEqual(report["status"], "complete")
        self.assertEqual(read_json(self.output / "confirmatory_summary.json"), report)
        self.assertEqual(read_json(self.output / "confirmatory_preflight.json"),
                         {"preflight": self.preflight, "cap_usd": "100"})
        self.assertEqual((self.output / "official_pricing.html").read_bytes(), PAGE)
        self.assertEqual(http.posts, 8 * (3 + 3 + 1))
        self.assertEqual(http.by_treatment, {(0, 0): 14, (0, 1): 14, (1, 0): 14, (1, 1): 14})
        self.fetch.assert_called_once_with()
        self.client.assert_called_once()

        collected = read_json(self.journal / "collection_summary.json")
        first, replacement = collected["blocks"]
        self.assertEqual((first["seed"], first["status"]), (PLANNED[0], "technical_abort"))
        self.assertEqual(collected["complete_seeds"], [RESERVES[0]])
        self.assertEqual(collected["used_reserves"], [RESERVES[0]])
        self.assertEqual((replacement["seed"], replacement["status"], replacement["replaces_seed"]),
                         (RESERVES[0], "complete", PLANNED[0]))
        for arm in ARMS:
            with self.subTest(arm=arm):
                name = label(arm)
                self.assertEqual(first["arms"][name]["reason"], "no_model_response")
                attempts = [row for row in read_rows(self.journal / str(RESERVES[0]) / f"{name}.attempts.jsonl")
                            if row["event"] == "attempt"]
                self.assertEqual([(r["step"], r["attempt"], r["schema_valid"]) for r in attempts],
                                 [(1, 1, False), (1, 2, False), (1, 3, False), (2, 1, True)])
                self.assertTrue(all(r["model_check"] == "verified_alias" for r in attempts))
                self.assertEqual({r["verified_mapping_sha256"] for r in attempts},
                                 {hashlib.sha256(PAGE).hexdigest()})
                self.assertEqual(len({r["request_sha256"] for r in attempts[:3]}), 1)
                proposals = read_rows(self.journal / str(RESERVES[0]) / f"{name}.proposals.jsonl")
                fallback, accepted = proposals[-2:]
                self.assertTrue(fallback["fallback"])
                self.assertEqual(fallback["generator_used"], "mutation")
                self.assertFalse(accepted["fallback"])
        self.assertEqual(audit["complete_seeds"], [RESERVES[0]])
        self.assertEqual(audit["retained_slots"], 16)
        self.assertEqual(audit["spend_audit"]["attempts"], http.posts)
        for artifact in self.output.rglob("*"):
            if artifact.is_file():
                self.assertNotIn(FIXTURE_KEY.encode(), artifact.read_bytes())

    def cli_preflight_args(self):
        return [
            "--expected-commit", "a" * 40,
            "--registration", str(self.root / "registration.json"),
            "--protocol", str(self.root / "protocol.pdf"),
            "--technical-check", str(self.root / "technical"),
            "--nas-table", str(self.root / "table.jsonl"),
            "--nas-grid", str(self.root / "grid.json"),
        ]

    def guard_api_key_reads(self):
        get = os.environ.get

        def get_without_key(name, default=None):
            if name == "DEEPSEEK_API_KEY":
                self.fail("the CLI read an API credential before collection was authorized")
            return get(name, default)

        return patch.object(os.environ, "get", side_effect=get_without_key)

    def test_preflight_cli_does_not_read_credentials_or_start_collection(self):
        ready = {"git_commit": "a" * 40}
        with (
            patch.object(confirmatory, "prepare", return_value=ready) as prepare,
            patch.object(cli, "_load_nas", return_value=(SyntheticNasTask(), {"table": "fixture"})) as load,
            patch.object(confirmatory, "run") as run,
            self.guard_api_key_reads(),
            redirect_stdout(io.StringIO()) as stdout,
        ):
            self.assertEqual(cli.main(["preflight", *self.cli_preflight_args()]), 0)
        self.assertEqual(json.loads(stdout.getvalue()), {"status": "ready_offline", "preflight": ready})
        load.assert_called_once_with(self.root / "table.jsonl", self.root / "grid.json")
        prepare.assert_called_once()
        verified = prepare.call_args.kwargs
        self.assertEqual(verified["expected_commit"], ready["git_commit"])
        self.assertEqual(verified["registration"], self.root / "registration.json")
        self.assertEqual(verified["protocol"], self.root / "protocol.pdf")
        self.assertEqual(verified["technical"], self.root / "technical")
        self.assertEqual(len(verified["fixtures"]), 32)
        run.assert_not_called()
        self.fetch.assert_not_called()
        self.default_opener.assert_not_called()

    def test_collect_cli_requires_both_explicit_consent_and_cap(self):
        argv = ["collect", "--output", str(self.output), *self.cli_preflight_args()]
        with (
            patch.object(confirmatory, "prepare") as prepare,
            patch.object(cli, "_load_nas") as load,
            patch.object(confirmatory, "run") as run,
            self.guard_api_key_reads(),
        ):
            for args, missing in ((["--cap-usd", "30"], "--allow-confirmatory-api"),
                                  (["--allow-confirmatory-api"], "--cap-usd")):
                with self.subTest(missing=missing), redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as exc:
                        cli.main([*argv, *args])
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn(missing, stderr.getvalue())
            prepare.assert_not_called()
            load.assert_not_called()
            run.assert_not_called()
        self.fetch.assert_not_called()
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(os.environ.get("STUDY3_FULL_MOCK_NAS") == "1",
                         "set STUDY3_FULL_MOCK_NAS=1 to exercise the full frozen NAS schedule offline")
    def test_full_design_with_local_frozen_nas_and_mock_http(self):
        table = Path(os.environ.get("STUDY3_MOCK_NAS_TABLE",
                                    cli.NAS_DIR / "nas201_compact_cifar10_valid.jsonl"))
        grid = Path(os.environ.get("STUDY3_MOCK_NAS_GRID", cli.NAS_DIR / "nas201_bin_edges.json"))
        task, _ = cli._load_nas(table, grid)
        http = MockPOST()
        report = self.run_mock(http, task=task)

        self.assertEqual(report["status"], "complete")
        self.assertEqual(http.posts, 20 * 8 * 200)
        self.assertEqual(http.by_treatment, {(0, 0): 8000, (0, 1): 8000, (1, 0): 8000, (1, 1): 8000})
        self.client.assert_called_once()
        audit = replay.replay(self.journal)
        self.assertEqual(audit["complete_seeds"], PLANNED)
        self.assertEqual(audit["used_reserves"], [])
        self.assertEqual(audit["retained_slots"], 32_000)
        self.assertEqual(audit["spend_audit"]["attempts"], http.posts)
