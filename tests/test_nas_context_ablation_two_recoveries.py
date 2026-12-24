"""Reconcile two explicitly authorized timeout pauses using only synthetic HTTP."""

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from test_nas_context_ablation_confirmatory import FIXTURE_KEY, PAGE, SyntheticNasTask, read_json
from test_nas_context_ablation_continuation import (
    ARM_COUNT, ATTEMPTS_PER_SEED, REPLY_CHARGE, RESERVATION, STEPS,
    RecordingPOST, attempt_rows, audit_digest, evidence_snapshot,
)
from worldspace.selector_followup.study3 import confirmatory, continuation, pricing, replay, transport
from worldspace.selector_followup.study3.analysis import ARMS

PRIMARIES = tuple(range(306001, 306005))
RESERVES = (306021, 306022)
CAP = "200"
MARKER = "continuation.json"
REFRESH = "continuation_pricing.html"
PRIOR_COLLECTION = "prior_collection_summary.json"
PRIOR_CONFIRMATORY = "prior_confirmatory_summary.json"
RECOVERY_FILES = (MARKER, REFRESH, PRIOR_COLLECTION, PRIOR_CONFIRMATORY)
ORIGINAL_FILES = (
    "confirmatory_preflight.json", "official_pricing.html", "verified_pricing.json",
    "collection/collection_manifest.json",
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical(record):
    return (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


class TwoRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.task = SyntheticNasTask()
        self.opener_guard = self.enterContext(patch.object(
            transport.http, "build_opener", side_effect=AssertionError("unexpected live HTTPS opener"),
        ))
        self.pricing_guard = self.enterContext(patch.object(
            pricing, "fetch_pricing", side_effect=AssertionError("unexpected live pricing fetch"),
        ))
        self.enterContext(patch("socket.socket", side_effect=AssertionError("network disabled")))

    def _schedule(self, planned=PRIMARIES, reserves=RESERVES):
        self.enterContext(patch.multiple(
            confirmatory, PLANNED=planned, RESERVES=reserves, STEPS=STEPS, TARGET=len(planned),
        ))
        return {
            "git_commit": "a" * 40,
            "registration": {"osf_id": "abc12"},
            "technical_check": {"status": "passed"},
            "source": {
                "inputs": {"nas_table_sha256": "b" * 64},
                "source_sha256": {"worldspace/selector_followup/study3/prompt.py": "c" * 64},
            },
            "schedule": {
                "task": "nas", "planned": list(planned), "reserves": list(reserves),
                "arms": [list(arm) for arm in ARMS], "steps": STEPS, "target": len(planned),
            },
        }

    @staticmethod
    def _audit(run):
        return replay.replay(run / "collection", audit_only=True)

    @staticmethod
    def _prepare(run, audit, preflight, *, revision):
        source = preflight["source"]
        hashes = {
            **source["source_sha256"],
            "worldspace/selector_followup/study3/continuation.py": revision * 64,
        }
        return continuation.prepare(
            run, preflight={
                **preflight, "git_commit": revision * 40, "source": {**source, "source_sha256": hashes},
            },
            expected_audit_sha256=audit_digest(audit),
        )

    def _original(self, run, preflight):
        http = RecordingPOST(batch_error=TimeoutError)
        with (
            patch.object(transport.http, "build_opener", return_value=http),
            patch.object(pricing, "fetch_pricing", return_value=PAGE),
        ):
            result = confirmatory.run(
                self.task, run, preflight=preflight, cap_usd=CAP, api_key=FIXTURE_KEY,
            )
        self.assertEqual(result["status"], "paused")
        return self._audit(run), http

    def _continue(self, output, prepared, *, batch_error=None, page):
        http = RecordingPOST(batch_error=batch_error)
        with (
            patch.object(transport.http, "build_opener", return_value=http),
            patch.object(pricing, "fetch_pricing", return_value=page) as fetch,
        ):
            result = continuation.run(self.task, output, prepared=prepared, api_key=FIXTURE_KEY)
        fetch.assert_called_once_with()
        audit = self._audit(output)
        self.assertEqual(result["status"], audit["collection_status"])
        self.assertEqual(result["budget"]["charged_picodollars"], audit["spend_audit"]["charged_picodollars"])
        return audit, http

    def _assert_prefix_bytes(self, source, destination, seeds):
        for name in ORIGINAL_FILES:
            self.assertEqual((destination / name).read_bytes(), (source / name).read_bytes(), name)
        for seed in seeds:
            claim = Path("collection") / f"seed-{seed}.json"
            self.assertEqual((destination / claim).read_bytes(), (source / claim).read_bytes(), claim)
            block = Path("collection") / str(seed)
            self.assertEqual(evidence_snapshot(destination / block), evidence_snapshot(source / block), block)

    def _assert_prior_summaries(self, source, archive):
        for name, old in (
            (PRIOR_COLLECTION, "collection/collection_summary.json"),
            (PRIOR_CONFIRMATORY, "confirmatory_summary.json"),
        ):
            self.assertEqual((archive / name).read_bytes(), (source / old).read_bytes(), name)

    def test_second_recovery_preserves_both_paid_prefixes_and_fills_fifo_reserves(self):
        preflight = self._schedule()
        source, first, second = (self.root / name for name in ("source", "first", "second"))
        original_audit, original_http = self._original(source, preflight)
        original_before = evidence_snapshot(source)
        first_audit, first_http = self._continue(
            first, self._prepare(source, original_audit, preflight, revision="d"),
            batch_error=TimeoutError, page=PAGE + b"\n",
        )
        first_before = evidence_snapshot(first)
        first_marker_sha = sha256((first / MARKER).read_bytes())
        first_marker = read_json(first / MARKER)
        self.assertEqual(first_marker["schema"], "nas-study3-continuation-v1")
        self.assertNotIn("previous_marker_sha256", first_marker)
        self.assertEqual(first_marker["prior_audit"], original_audit)
        self.assertEqual(first_audit["continuation"], {
            "marker_sha256": first_marker_sha,
            "prior_audit_sha256": audit_digest(original_audit),
            "pause_receipt_sha256": original_audit["terminal_receipt_sha256"],
            "excluded_seed": PRIMARIES[1],
        })
        self.assertEqual(original_audit["complete_seeds"], [PRIMARIES[0]])
        self.assertEqual(first_audit["collection_status"], "paused")
        self.assertEqual(first_audit["complete_seeds"], list(PRIMARIES[::2]))
        self.assertEqual(first_audit["used_reserves"], [])
        self.assertEqual(first_audit["attempted_seeds"], len(PRIMARIES))
        with self.assertRaisesRegex(ValueError, "reviewed live pause audit"):
            self._prepare(first, original_audit, preflight, revision="e")
        self.assertFalse(second.exists())
        self.opener_guard.assert_not_called()
        self.pricing_guard.assert_not_called()

        prepared = self._prepare(first, first_audit, preflight, revision="e")
        final_audit, second_http = self._continue(
            second, prepared, page=PAGE + b"\n\n",
        )
        self.assertEqual(evidence_snapshot(source), original_before)
        self.assertEqual(evidence_snapshot(first), first_before)
        self.assertEqual(self._audit(source), original_audit)
        self.assertEqual(self._audit(first), first_audit)
        self._assert_prefix_bytes(source, first, PRIMARIES[:2])
        self._assert_prefix_bytes(first, second, PRIMARIES)
        older = second / "previous_continuation"
        self.assertEqual({path.name for path in older.iterdir()}, set(RECOVERY_FILES))
        for name in RECOVERY_FILES:
            self.assertEqual((older / name).read_bytes(), (first / name).read_bytes(), name)
        self._assert_prior_summaries(source, older)
        self._assert_prior_summaries(first, second)
        self.assertEqual((second / REFRESH).read_bytes(), PAGE + b"\n\n")

        second_marker = read_json(second / MARKER)
        self.assertEqual(second_marker["schema"], "nas-study3-continuation-v2")
        self.assertEqual(second_marker["previous_marker_sha256"], first_marker_sha)
        self.assertEqual(second_marker["prior_audit_sha256"], audit_digest(first_audit))
        self.assertEqual(second_marker["prior_audit"], first_audit)
        self.assertEqual(second_marker["pause_receipt_sha256"], first_audit["terminal_receipt_sha256"])
        self.assertEqual(second_marker["refreshed_pricing_sha256"], sha256(PAGE + b"\n\n"))
        self.assertEqual(final_audit["previous_continuation"], first_audit["continuation"])
        self.assertEqual(final_audit["continuation"], {
            "marker_sha256": sha256((second / MARKER).read_bytes()),
            "prior_audit_sha256": audit_digest(first_audit),
            "pause_receipt_sha256": first_audit["terminal_receipt_sha256"],
            "excluded_seed": PRIMARIES[3],
        })

        self.assertEqual(final_audit["audit_status"], "passed")
        self.assertEqual(final_audit["collection_status"], "complete")
        self.assertIs(final_audit["audit_only"], True)
        self.assertNotIn("primary_contrasts", final_audit)
        self.assertEqual(final_audit["attempted_seeds"], len(PRIMARIES) + len(RESERVES))
        self.assertEqual(final_audit["complete_seeds"], [*PRIMARIES[::2], *RESERVES])
        self.assertEqual(final_audit["used_reserves"], list(RESERVES))
        self.assertEqual(final_audit["retained_slots"], len(PRIMARIES) * ATTEMPTS_PER_SEED)
        self.assertEqual(final_audit["collection_manifest_sha256"], original_audit["collection_manifest_sha256"])
        journal = second / "collection"
        blocks = read_json(journal / "collection_summary.json")["blocks"]
        self.assertEqual(
            [(block["seed"], block["status"], block["replaces_seed"], block["planned_slot"]) for block in blocks],
            [
                (PRIMARIES[0], "complete", None, 0), (PRIMARIES[1], "paused", None, 1),
                (PRIMARIES[2], "complete", None, 2), (PRIMARIES[3], "paused", None, 3),
                (RESERVES[0], "complete", PRIMARIES[1], 1), (RESERVES[1], "complete", PRIMARIES[3], 3),
            ],
        )
        self.assertEqual(final_audit["terminal_receipt_sha256"], blocks[-1]["receipt_sha256"])

        next_id = 1
        for http, seeds, count in (
            (original_http, PRIMARIES[:2], ATTEMPTS_PER_SEED + ARM_COUNT),
            (first_http, PRIMARIES[2:], ATTEMPTS_PER_SEED + ARM_COUNT),
            (second_http, RESERVES, 2 * ATTEMPTS_PER_SEED),
        ):
            # Request bodies may share hashes across seeds; count every send against only
            # the newly sealed attempts for that stage, as well as comparing old block bytes.
            rows = attempt_rows(journal, *seeds)
            self.assertEqual(len(rows), count)
            self.assertEqual(Counter(http.sent), Counter(row["request_sha256"] for row in rows))
            self.assertEqual(sorted(row["budget"]["reservation_id"] for row in rows),
                             list(range(next_id, next_id + count)))
            next_id += count
        for seed in PRIMARIES[1::2]:
            uncertain = attempt_rows(journal, seed)
            self.assertEqual(len(uncertain), ARM_COUNT)
            for row in uncertain:
                self.assertEqual((row["step"], row["attempt"], row["exception_class"]), (1, 1, "TimeoutError"))
                self.assertIs(row["uncertain"], True)
                self.assertIs(row["model_response"], False)
                self.assertEqual(row["budget"]["status"], "reservation_retained")
                self.assertEqual(row["budget"]["reserved_picodollars"], RESERVATION)
                self.assertEqual(row["budget"]["charged_picodollars"], RESERVATION)

        exact_count = len(PRIMARIES) * ATTEMPTS_PER_SEED
        self.assertEqual(original_audit["spend_audit"]["charged_picodollars"],
                         ATTEMPTS_PER_SEED * REPLY_CHARGE + ARM_COUNT * RESERVATION)
        self.assertEqual(first_audit["spend_audit"]["charged_picodollars"],
                         2 * ATTEMPTS_PER_SEED * REPLY_CHARGE + 2 * ARM_COUNT * RESERVATION)
        spend = final_audit["spend_audit"]
        expected_charge = exact_count * REPLY_CHARGE + 2 * ARM_COUNT * RESERVATION
        self.assertEqual(spend["attempts"], next_id - 1)
        self.assertEqual(final_audit["audited_counts"]["attempts"], next_id - 1)
        self.assertEqual(spend["charge_status_counts"], {
            "exact": exact_count, "reservation_retained": 2 * ARM_COUNT, "upper_bound": 0,
        })
        self.assertEqual(spend["charged_picodollars"], expected_charge)
        self.assertEqual(spend["reserved_picodollars"], 0)
        self.assertEqual(spend["cap_picodollars"], int(CAP) * 10**12)
        self.assertEqual(spend["remaining_picodollars"], spend["cap_picodollars"] - expected_charge)
        self.assertEqual(spend["distinct_fingerprints"], 1)
        self.assertEqual(spend["fingerprint_check_counts"]["first_observed"], 1)
        self.assertEqual(spend["fingerprint_check_counts"]["unchanged"], exact_count - 1)
        for row in attempt_rows(journal, PRIMARIES[2], *RESERVES):
            self.assertEqual((row["fingerprint_check"], row["system_fingerprint"]), ("unchanged", "fp_mocked"))

        duplicate = self.root / "duplicate"
        with self.assertRaisesRegex(ValueError, "already authorized a continuation"):
            continuation.run(self.task, duplicate, prepared=prepared, api_key=FIXTURE_KEY)
        self.assertFalse(duplicate.exists())
        self.opener_guard.assert_not_called()
        self.pricing_guard.assert_not_called()

    def test_third_timeout_cannot_authorize_even_with_an_unused_primary_and_reserves(self):
        planned = tuple(range(PRIMARIES[0], PRIMARIES[0] + 7))
        reserves = (*RESERVES, 306023)
        preflight = self._schedule(planned, reserves)
        source, first, second = (self.root / name for name in ("source", "first", "second"))
        original_audit, _ = self._original(source, preflight)
        first_audit, _ = self._continue(
            first, self._prepare(source, original_audit, preflight, revision="d"),
            batch_error=TimeoutError, page=PAGE,
        )
        second_audit, http = self._continue(
            second, self._prepare(first, first_audit, preflight, revision="e"),
            batch_error=TimeoutError, page=PAGE,
        )
        self.assertEqual(second_audit["collection_status"], "paused")
        self.assertEqual(second_audit["attempted_seeds"], 6)
        self.assertEqual(second_audit["complete_seeds"], list(planned[:6:2]))
        self.assertEqual(second_audit["used_reserves"], [])
        self.assertEqual(len(http.sent), ATTEMPTS_PER_SEED + ARM_COUNT)
        self.assertGreater(second_audit["spend_audit"]["remaining_picodollars"], ARM_COUNT * RESERVATION)
        self.assertFalse((second / "collection" / f"seed-{planned[-1]}.json").exists())
        before = evidence_snapshot(self.root)
        with self.assertRaisesRegex(ValueError, "(?i)at most two"):
            self._prepare(second, second_audit, preflight, revision="f")
        self.assertEqual(evidence_snapshot(self.root), before)
        self.opener_guard.assert_not_called()
        self.pricing_guard.assert_not_called()

    def test_second_pause_must_independently_be_a_timeout(self):
        def auth_error(message):
            return HTTPError(transport.ENDPOINT, 401, message, None, None)

        preflight = self._schedule()
        for failure, status in ((ConnectionResetError, None), (auth_error, 401)):
            with self.subTest(failure=failure.__name__):
                directory = self.root / failure.__name__
                directory.mkdir()
                source, first = directory / "source", directory / "first"
                original_audit, _ = self._original(source, preflight)
                first_audit, http = self._continue(
                    first, self._prepare(source, original_audit, preflight, revision="d"),
                    batch_error=failure, page=PAGE,
                )
                self.assertEqual(first_audit["collection_status"], "paused")
                self.assertEqual(first_audit["complete_seeds"], list(PRIMARIES[::2]))
                self.assertEqual(len(http.sent), ATTEMPTS_PER_SEED + ARM_COUNT)
                rows = attempt_rows(first / "collection", PRIMARIES[-1])
                self.assertEqual(len(rows), ARM_COUNT)
                self.assertTrue(all(row["http_status"] == status for row in rows))
                before = evidence_snapshot(directory)
                with self.assertRaisesRegex(ValueError, "ineligible timeout pause evidence"):
                    self._prepare(first, first_audit, preflight, revision="e")
                self.assertEqual(evidence_snapshot(directory), before)
        self.opener_guard.assert_not_called()
        self.pricing_guard.assert_not_called()

    def test_replay_rejects_tampered_archived_link_and_oldest_pause_mapping(self):
        preflight = self._schedule()
        source, first, second = (self.root / name for name in ("source", "first", "second"))
        original_audit, _ = self._original(source, preflight)
        first_audit, _ = self._continue(
            first, self._prepare(source, original_audit, preflight, revision="d"),
            batch_error=TimeoutError, page=PAGE,
        )
        final_audit, _ = self._continue(
            second, self._prepare(first, first_audit, preflight, revision="e"), page=PAGE,
        )
        top = second / MARKER
        archive = second / "previous_continuation"
        older = archive / MARKER
        reserve_claim = second / "collection" / f"seed-{RESERVES[0]}.json"
        for case, reason in (
            ("older_marker", "previous continuation marker SHA-256 mismatch"),
            ("previous_digest", "previous continuation marker SHA-256 mismatch"),
            ("rehashed_pause_order", "named continuation pauses are out of schedule order"),
            ("oldest_pricing", "archived pricing SHA-256 mismatch"),
            ("oldest_summary", "archived summary disagrees"),
            ("oldest_reserve_claim", "seed claim does not match schedule"),
        ):
            with self.subTest(case=case):
                top_record, old_record, claim = map(read_json, (top, older, reserve_claim))
                if case == "older_marker":
                    old_record["continuation_preflight"]["git_commit"] = "f" * 40
                    changes = {older: canonical(old_record)}
                elif case == "previous_digest":
                    top_record["previous_marker_sha256"] = "0" * 64
                    changes = {top: canonical(top_record)}
                elif case == "rehashed_pause_order":
                    old_record["pause_receipt_sha256"], top_record["pause_receipt_sha256"] = (
                        top_record["pause_receipt_sha256"], old_record["pause_receipt_sha256"],
                    )
                    old_bytes = canonical(old_record)
                    top_record["previous_marker_sha256"] = sha256(old_bytes)
                    # Preserve the marker link and embedded audit checksum while reversing the cuts.
                    top_record["prior_audit"]["continuation"]["marker_sha256"] = sha256(old_bytes)
                    top_record["prior_audit_sha256"] = audit_digest(top_record["prior_audit"])
                    changes = {older: old_bytes, top: canonical(top_record)}
                elif case == "oldest_pricing":
                    changes = {archive / REFRESH: PAGE + b"\n\n"}
                elif case == "oldest_summary":
                    summary = archive / PRIOR_CONFIRMATORY
                    record = read_json(summary)
                    record["budget"]["charged_picodollars"] -= 1
                    changes = {summary: canonical(record)}
                else:
                    claim.update(replaces_seed=PRIMARIES[3], planned_slot=3)
                    changes = {reserve_claim: canonical(claim)}
                originals = {path: path.read_bytes() for path in changes}
                try:
                    for path, data in changes.items():
                        path.write_bytes(data)
                    with self.assertRaisesRegex(replay.AuditError, reason):
                        self._audit(second)
                finally:
                    for path, data in originals.items():
                        path.write_bytes(data)
        self.assertEqual(self._audit(second), final_audit)
