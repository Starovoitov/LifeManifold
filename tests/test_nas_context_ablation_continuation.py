"""Exercise paid timeout recovery end to end without credentials or network."""

import hashlib
import io
import json
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

from scripts import run_nas_context_ablation as cli
from test_nas_context_ablation_confirmatory import (
    ATTEMPT_MICRODOLLARS,
    FIXTURE_KEY,
    PAGE,
    MockPOST,
    SyntheticNasTask,
    usd,
)
from test_selector_followup_study3_collection import label, read_rows
from worldspace.selector_followup.study3 import confirmatory, continuation, pricing, replay, transport
from worldspace.selector_followup.study3.analysis import ARMS

PLANNED = (306001, 306002, 306003)
RESERVES = (306021, 306022)
STEPS = 2
TARGET = len(PLANNED)
ARM_COUNT = len(ARMS)
ATTEMPTS_PER_SEED = ARM_COUNT * STEPS
CAP = "100"
RESERVATION = ATTEMPT_MICRODOLLARS * 10**6
REPLY_CHARGE = (400 * 3 + 20 * 5) * 10**6  # MockPOST's 400 uncached input and 20 output tokens.


def audit_digest(report):
    return hashlib.sha256((json.dumps(report, sort_keys=True, allow_nan=False) + "\n").encode()).hexdigest()


def evidence_snapshot(root):
    return {path.relative_to(root): path.read_bytes() if path.is_file() else None
            for path in root.rglob("*")}


def attempt_rows(journal, *seeds):
    return [
        row
        for seed in seeds
        for arm in ARMS
        for row in read_rows(journal / str(seed) / f"{label(arm)}.attempts.jsonl")
        if row["event"] == "attempt"
    ]


class RecordingPOST(MockPOST):
    """Keep the real transport and synchronize the interrupted batch at HTTPS."""

    def __init__(self, *, batch_error=None):
        super().__init__()
        self.sent = []
        self.batch_error = batch_error
        self.failure_batch = Barrier(ARM_COUNT, timeout=5) if batch_error else None

    def open(self, outbound, *, timeout):
        assert timeout == transport.TIMEOUT_SECONDS
        with self.lock:
            self.sent.append(hashlib.sha256(outbound.data).hexdigest())
            ordinal = len(self.sent)
        if self.failure_batch is not None and ATTEMPTS_PER_SEED < ordinal <= ATTEMPTS_PER_SEED + ARM_COUNT:
            # Admit all eight first-slot calls before any timeout latches the
            # pause. The exact number of uncertain spends must not depend on
            # thread scheduling.
            self.failure_batch.wait()
            raise self.batch_error("synthetic HTTPS failure")
        return super().open(outbound, timeout=timeout)


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "original"
        self.output = self.root / "continuation"
        self.journal = self.source / "collection"
        self.task = SyntheticNasTask()
        self.enterContext(patch.multiple(
            confirmatory, PLANNED=PLANNED, RESERVES=RESERVES, STEPS=STEPS, TARGET=TARGET,
        ))
        self.enterContext(patch("socket.socket", side_effect=AssertionError("network disabled")))
        self.enterContext(patch.object(
            transport.http, "build_opener", side_effect=AssertionError("unexpected HTTPS opener"),
        ))
        self.enterContext(patch.object(
            pricing, "fetch_pricing", side_effect=AssertionError("unexpected pricing fetch"),
        ))
        self.preflight = {
            "git_commit": "a" * 40,
            "registration": {
                "osf_id": "abc12", "registered_display": "Dec 1 2026",
                "protocol_sha256": "b" * 64, "metadata_verification": "operator_attested",
            },
            "technical_check": {"status": "passed"},
            "source": {
                "inputs": {
                    "nas_table_sha256": "c" * 64, "nas_grid_sha256": "d" * 64,
                    "nas_metadata_sha256": "e" * 64,
                },
                "source_sha256": {
                    "worldspace/selector_followup/study3/prompt.py": "f" * 64,
                    "worldspace/selector_followup/study3/replay.py": "1" * 64,
                },
            },
            "schedule": {
                "task": "nas", "planned": list(PLANNED), "reserves": list(RESERVES),
                "arms": [list(arm) for arm in ARMS], "steps": STEPS, "target": TARGET,
            },
        }
        self.source_http, self.source_audit = self.make_source(self.source, cap=CAP)
        self.expected_digest = audit_digest(self.source_audit)
        self.source_before = evidence_snapshot(self.source)
        self.current_preflight = deepcopy(self.preflight)
        self.current_preflight["git_commit"] = "2" * 40
        self.current_preflight["source"]["source_sha256"].update({
            "worldspace/selector_followup/study3/replay.py": "3" * 64,
            "worldspace/selector_followup/study3/continuation.py": "4" * 64,
        })

    def make_source(self, output, *, cap, batch_error=TimeoutError):
        http = RecordingPOST(batch_error=batch_error)
        with (
            patch.object(transport.http, "build_opener", return_value=http),
            patch.object(pricing, "fetch_pricing", return_value=PAGE),
        ):
            result = confirmatory.run(
                self.task, output, preflight=self.preflight, cap_usd=cap, api_key=FIXTURE_KEY,
            )
        self.assertEqual(result["status"], "paused")
        self.assertEqual(len(http.sent), ATTEMPTS_PER_SEED + ARM_COUNT)
        audit = replay.replay(output / "collection", audit_only=True)
        self.assertEqual(audit["collection_status"], "paused")
        self.assertEqual(audit["complete_seeds"], [PLANNED[0]])
        self.assertEqual(audit["attempted_seeds"], 2)
        self.assertEqual(audit["used_reserves"], [])
        self.assertEqual(audit["spend_audit"]["charged_picodollars"],
                         ATTEMPTS_PER_SEED * REPLY_CHARGE + ARM_COUNT * RESERVATION)
        return http, audit

    def prepare(self):
        return continuation.prepare(
            self.source, preflight=self.current_preflight, expected_audit_sha256=self.expected_digest,
        )

    def run_continuation(self, prepared, http, *, output=None, page=PAGE):
        with (
            patch.object(transport.http, "build_opener", return_value=http),
            patch.object(pricing, "fetch_pricing", return_value=page),
        ):
            return continuation.run(
                self.task, self.output if output is None else output, prepared=prepared, api_key=FIXTURE_KEY,
            )

    def cli_args(self):
        return [
            "--expected-commit", self.current_preflight["git_commit"],
            "--registration", str(self.root / "registration.json"),
            "--protocol", str(self.root / "protocol.pdf"),
            "--technical-check", str(self.root / "technical"),
            "--nas-table", str(self.root / "table.jsonl"),
            "--nas-grid", str(self.root / "grid.json"),
            "--prior", str(self.source),
            "--prior-audit-sha256", self.expected_digest,
        ]

    def fixture_key(self, *, allow=False):
        get = cli.os.environ.get

        def guarded_get(name, default=None):
            if name == "DEEPSEEK_API_KEY":
                if not allow:
                    self.fail("a rejected or offline mode read an API credential")
                return FIXTURE_KEY
            return get(name, default)

        return patch.object(cli.os.environ, "get", side_effect=guarded_get)

    def assert_no_send(self, operation, *, reason):
        http = RecordingPOST()
        with self.assertRaises((OSError, ValueError)) as rejection:
            report = operation(http)
            self.fail(f"unexpected continuation status: {report['status']}")
        self.assertRegex(str(rejection.exception), reason)
        self.assertEqual(http.sent, [])

    def test_timeout_keeps_prior_spend_and_replaces_the_whole_seed_after_primaries(self):
        old_rows = attempt_rows(self.journal, *PLANNED[:2])
        uncertain = attempt_rows(self.journal, PLANNED[1])
        self.assertEqual(len(uncertain), ARM_COUNT)
        for row in uncertain:
            self.assertEqual((row["step"], row["attempt"]), (1, 1))
            self.assertEqual(row["exception_class"], "TimeoutError")
            self.assertIs(row["uncertain"], True)
            self.assertIs(row["model_response"], False)
            self.assertEqual(row["budget"]["status"], "reservation_retained")
            self.assertEqual(row["budget"]["charged_picodollars"], RESERVATION)

        http = RecordingPOST()
        refreshed_page = PAGE + b"\n"  # Changed bytes, unchanged verified terms.
        with (
            patch.object(cli, "_prepare_confirmatory", return_value=(self.task, self.current_preflight)),
            patch.object(transport.http, "build_opener", return_value=http),
            patch.object(pricing, "fetch_pricing", return_value=refreshed_page) as fetch,
            self.fixture_key(allow=True),
            redirect_stdout(io.StringIO()) as stdout,
        ):
            self.assertEqual(cli.main([
                "continue", *self.cli_args(), "--output", str(self.output),
                "--allow-confirmatory-api", "--cap-usd", "100.000000",
            ]), 0)
        result = json.loads(stdout.getvalue())
        fetch.assert_called_once_with()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(len(http.sent), 2 * ATTEMPTS_PER_SEED)
        self.assertEqual(evidence_snapshot(self.source), self.source_before)
        self.assertEqual(replay.replay(self.journal, audit_only=True), self.source_audit)

        continued_journal = self.output / "collection"
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(cli.main(["replay", str(continued_journal), "--audit-only"]), 0)
        audit = json.loads(stdout.getvalue())
        self.assertEqual(audit["audit_status"], "passed")
        self.assertEqual(audit["collection_status"], "complete")
        self.assertIs(audit["audit_only"], True)
        self.assertNotIn("primary_contrasts", audit)
        self.assertEqual(audit["attempted_seeds"], 4)
        self.assertEqual(audit["complete_seeds"], [PLANNED[0], PLANNED[2], RESERVES[0]])
        self.assertEqual(audit["used_reserves"], [RESERVES[0]])
        self.assertEqual(audit["retained_slots"], TARGET * ATTEMPTS_PER_SEED)
        marker = self.output / "continuation.json"
        self.assertEqual(audit["continuation"], {
            "marker_sha256": hashlib.sha256(marker.read_bytes()).hexdigest(),
            "prior_audit_sha256": self.expected_digest,
            "pause_receipt_sha256": self.source_audit["terminal_receipt_sha256"],
            "excluded_seed": PLANNED[1],
        })

        summary = json.loads((continued_journal / "collection_summary.json").read_bytes())
        self.assertEqual([block["seed"] for block in summary["blocks"]], [*PLANNED, RESERVES[0]])
        reserve = summary["blocks"][-1]
        self.assertEqual((reserve["replaces_seed"], reserve["planned_slot"]), (PLANNED[1], 1))

        for seed in PLANNED[:2]:
            self.assertEqual(attempt_rows(continued_journal, seed), attempt_rows(self.journal, seed))
        new_rows = attempt_rows(continued_journal, PLANNED[2], RESERVES[0])
        # A request body can legitimately recur across seeds. Compare all
        # observed sends to the new sealed attempts rather than require
        # disjoint hashes across runs.
        self.assertEqual(Counter(http.sent), Counter(row["request_sha256"] for row in new_rows))
        self.assertEqual(Counter(self.source_http.sent), Counter(row["request_sha256"] for row in old_rows))
        for rows, first_id in ((old_rows, 1), (new_rows, len(old_rows) + 1)):
            self.assertEqual(sorted(row["budget"]["reservation_id"] for row in rows),
                             list(range(first_id, first_id + len(rows))))

        spend = audit["spend_audit"]
        expected_charge = TARGET * ATTEMPTS_PER_SEED * REPLY_CHARGE + ARM_COUNT * RESERVATION
        self.assertEqual(spend["attempts"], len(old_rows) + len(new_rows))
        self.assertEqual(spend["charge_status_counts"], {
            "exact": TARGET * ATTEMPTS_PER_SEED, "reservation_retained": ARM_COUNT, "upper_bound": 0,
        })
        self.assertEqual(spend["charged_picodollars"], expected_charge)
        self.assertEqual(spend["cap_picodollars"], int(CAP) * 10**12)
        self.assertEqual(spend["reserved_picodollars"], 0)
        self.assertEqual(spend["remaining_picodollars"], int(CAP) * 10**12 - expected_charge)
        self.assertEqual(spend["fingerprint_check_counts"]["first_observed"], 1)
        self.assertEqual(result["budget"]["charged_picodollars"], expected_charge)
        for data in evidence_snapshot(self.output).values():
            if data is not None:
                self.assertNotIn(FIXTURE_KEY.encode(), data)

    def test_replay_rejects_tampered_prior_summaries_and_rehashed_prior_audit(self):
        self.assertEqual(self.run_continuation(self.prepare(), RecordingPOST())["status"], "complete")
        journal = self.output / "collection"
        original_audit = replay.replay(journal, audit_only=True)
        for name, reason in (
            ("prior_collection_summary.json", "prior_collection_summary.json: archived summary disagrees"),
            ("prior_confirmatory_summary.json", "prior_confirmatory_summary.json: archived summary disagrees"),
            ("continuation.json", "prior audit disagrees with independent replay"),
        ):
            with self.subTest(artifact=name):
                path = self.output / name
                original = path.read_bytes()
                record = json.loads(original)
                if name == "prior_collection_summary.json":
                    record["status"] = "complete"
                elif name == "prior_confirmatory_summary.json":
                    record["budget"]["charged_picodollars"] -= 1
                else:
                    record["prior_audit"]["audited_counts"]["attempts"] -= 1
                    record["prior_audit_sha256"] = audit_digest(record["prior_audit"])
                try:
                    # Preserve canonical JSON (and the marker's internal hash)
                    # so replay must catch the inconsistency with the journal.
                    path.write_text(
                        json.dumps(record, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(replay.AuditError, reason):
                        replay.replay(journal, audit_only=True)
                finally:
                    path.write_bytes(original)
        self.assertEqual(replay.replay(journal, audit_only=True), original_audit)
        self.assertEqual(evidence_snapshot(self.source), self.source_before)

    def test_bad_audit_digest_and_changed_science_inputs_are_rejected_offline(self):
        wrong_input = deepcopy(self.current_preflight)
        wrong_input["source"]["inputs"]["nas_table_sha256"] = "f" * 64
        wrong_code = deepcopy(self.current_preflight)
        wrong_code["source"]["source_sha256"]["worldspace/selector_followup/study3/prompt.py"] = "f" * 63 + "0"
        for preflight, digest, reason in (
            (self.current_preflight, "0" * 64, "reviewed live pause audit"),
            (wrong_input, self.expected_digest, "Frozen benchmark inputs"),
            (wrong_code, self.expected_digest, "Source outside the checkpoint/recovery implementation changed"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                continuation.prepare(self.source, preflight=preflight, expected_audit_sha256=digest)
        self.assertEqual(evidence_snapshot(self.source), self.source_before)

    def test_valid_but_changed_rates_are_rejected_before_posts(self):
        repriced = PAGE.replace(b"$1.50", b"$2.00").replace(b"$3.00", b"$4.00")
        self.assertNotEqual(pricing.verify_pricing(repriced), pricing.verify_pricing(PAGE))
        prepared = self.prepare()
        self.assert_no_send(lambda http: self.run_continuation(prepared, http, page=repriced),
                            reason="context limit or peak pricing changed")
        self.assertEqual(evidence_snapshot(self.source), self.source_before)
        self.assertEqual(self.prepare().report(), prepared.report())

    def test_audited_uncertain_connection_failure_is_not_a_timeout(self):
        source = self.root / "connection-reset"
        _, audit = self.make_source(source, cap=CAP, batch_error=ConnectionResetError)
        with self.assertRaisesRegex(ValueError, "ineligible timeout pause evidence"):
            continuation.prepare(
                source, preflight=self.current_preflight, expected_audit_sha256=audit_digest(audit),
            )

    def test_source_changes_after_preparation_are_rejected_before_posts(self):
        for index, (artifact, reason) in enumerate((
            (self.source / "official_pricing.html", "archived pricing SHA-256 mismatch"),
            (self.journal / str(PLANNED[1]) / "receipt.json", "invalid journal object"),
        )):
            with self.subTest(artifact=artifact.name):
                prepared = self.prepare()
                before = artifact.read_bytes()
                try:
                    artifact.write_bytes(before + b"\n")
                    changed = evidence_snapshot(self.source)
                    self.assert_no_send(lambda http: self.run_continuation(
                        prepared, http, output=self.root / f"changed-{index}",
                    ), reason=reason)
                    self.assertEqual(evidence_snapshot(self.source), changed)
                finally:
                    artifact.write_bytes(before)

    def test_exhausted_original_cap_cannot_admit_a_fresh_attempt(self):
        source = self.root / "original-tight-cap"
        cap = usd((ATTEMPTS_PER_SEED * REPLY_CHARGE + ARM_COUNT * RESERVATION) // 10**6)
        _, audit = self.make_source(source, cap=cap)
        self.assertEqual(audit["spend_audit"]["remaining_picodollars"], 0)
        source_before = evidence_snapshot(source)

        def try_continuation(http):
            prepared = continuation.prepare(
                source, preflight=self.current_preflight, expected_audit_sha256=audit_digest(audit),
            )
            return self.run_continuation(prepared, http)

        self.assert_no_send(try_continuation, reason="original cap cannot fund")
        self.assertEqual(evidence_snapshot(source), source_before)

    def test_duplicate_output_and_duplicate_source_cannot_send(self):
        prepared = self.prepare()
        self.assertEqual(self.run_continuation(prepared, RecordingPOST())["status"], "complete")
        output_before = evidence_snapshot(self.output)
        self.assert_no_send(lambda http: self.run_continuation(prepared, http), reason="output must be fresh")
        # Neither reusing a stale preparation under a new path nor preparing
        # again can authorize a second spend against the same audited source.
        self.assert_no_send(lambda http: self.run_continuation(
            prepared, http, output=self.root / "another-continuation",
        ), reason="already authorized a continuation")
        with self.assertRaisesRegex(ValueError, "already authorized a continuation"):
            self.prepare()
        self.assertEqual(evidence_snapshot(self.output), output_before)
        self.assertEqual(evidence_snapshot(self.source), self.source_before)

    def test_cli_preflight_is_offline_and_reports_only_audited_spend(self):
        with (
            patch.object(cli, "_prepare_confirmatory",
                         return_value=(self.task, self.current_preflight)) as confirm,
            patch.object(continuation, "run") as run,
            self.fixture_key(),
            redirect_stdout(io.StringIO()) as stdout,
        ):
            self.assertEqual(cli.main(["continuation-preflight", *self.cli_args()]), 0)
        confirm.assert_called_once()
        self.assertTrue(confirm.call_args.kwargs["recovery"])
        run.assert_not_called()
        self.assertNotIn("fp_mocked", stdout.getvalue())
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["status"], "ready_offline")
        self.assertEqual(report["prior_audit_sha256"], self.expected_digest)
        self.assertEqual(report["prior_attempts"], ATTEMPTS_PER_SEED + ARM_COUNT)
        self.assertEqual(report["remaining_complete_sets"], TARGET - 1)
        self.assertEqual(report["cap_usd"], CAP)
        self.assertEqual(report["budget"]["charged_picodollars"],
                         self.source_audit["spend_audit"]["charged_picodollars"])
        self.assertEqual(evidence_snapshot(self.source), self.source_before)
        self.assertFalse(self.output.exists())

    def test_cli_requires_consent_audit_digest_and_unchanged_cap_before_credentials(self):
        args = ["continue", *self.cli_args(), "--output", str(self.output)]
        consent = "--allow-confirmatory-api"
        cap = ["--cap-usd", CAP]
        absent_digest = args.index("--prior-audit-sha256")
        with (
            patch.object(cli, "_prepare_confirmatory",
                         return_value=(self.task, self.current_preflight)) as confirm,
            patch.object(continuation, "run") as run,
            self.fixture_key(),
        ):
            for argv, message in (
                ([*args, *cap], "explicit consent"),
                ([*args, consent], "--cap-usd"),
                ([*args[:absent_digest], *args[absent_digest + 2:], consent, *cap], "--prior-audit-sha256"),
                ([*args, consent, "--cap-usd", "1e2"], "original cumulative cap"),
            ):
                with self.subTest(message=message), redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as exc:
                        cli.main(argv)
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn(message, stderr.getvalue())
            confirm.assert_not_called()
            with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exc:
                cli.main([*args, consent, "--cap-usd", "99"])
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("cannot change or reset", stderr.getvalue())
            confirm.assert_called_once()
            run.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual(evidence_snapshot(self.source), self.source_before)
