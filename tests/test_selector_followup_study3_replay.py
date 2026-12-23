"""Replay only synthetic, transport-free Study 3 evidence."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.deepseek_selector_api import CollectionPause, Proposal
from worldspace.selector_followup.collection import CollectionInfrastructureError
from worldspace.selector_followup.study3.collection import collect
from worldspace.selector_followup.study3.prompt import OPS, canonical_id, render_user
from worldspace.selector_followup.study3.replay import AuditError, replay


def _ops(code):
    return tuple(OPS[int(digit)] for digit in code)


def _genotype(code):
    return {"ops": list(_ops(code))}


def _encoded(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class FixtureNas:
    name = "nas"
    resolution = 2

    def __init__(self):
        self.draws = 0

    def random(self, rng):
        self.draws += 1
        rng.integers(5)
        return _genotype("000000" if self.draws % 2 else "100000")

    def mutate(self, parent, _rng):
        self.assert_mutation_parent(parent)
        return _genotype("200000")

    @staticmethod
    def assert_mutation_parent(parent):
        if parent != _genotype("000000"):
            raise AssertionError("fixture requires a one-edge mutation from the initial elite")

    def evaluate(self, genotype):
        cell, fitness = {
            "000000": (0, 0.5),
            "100000": (0, 0.25),  # Rejected draw remains part of own history.
            "200000": (1, 0.25),
            "300000": (1, 0.75),
            "400000": (1, 0.70),
        }[canonical_id(tuple(genotype["ops"]))]
        return cell, fitness, (float(cell), 0.0)


def _fake_transport(*, abort_seed=None, pause_seed=None):
    def for_arm(seed, arm):
        step = 0

        def propose(_task, _parent, _prompt, emit):
            nonlocal step
            step += 1
            abort = seed == abort_seed and arm == (0, 0, "U") and step == 2
            pause = seed == pause_seed and arm == (0, 0, "U") and step == 2
            fallback = arm[2] == "M" and step == 2
            parsed = {"ops": ["bad"]}
            signature = _sha(_encoded(parsed["ops"]))
            attempts = 3 if (abort or fallback) else 1
            for attempt in range(1, attempts + 1):
                emit({
                    "attempt": attempt,
                    "schema_status": (
                        "no_completion" if abort else "pause" if pause
                        else "invalid_genotype" if fallback else "valid"
                    ),
                    "model_response": not abort,
                    "schema_valid": not (abort or fallback or pause),
                    "invalid_ops_sha256": signature if fallback else None,
                    "usage_available": False,
                    "started_at_utc": "2026-01-01T00:00:00+00:00",
                    "ended_at_utc": "2026-01-01T00:00:00+00:00",
                })
            if pause:
                raise CollectionPause("synthetic release discrepancy")
            if abort:
                return Proposal(None, None, attempts, 0)
            if fallback:
                return Proposal(None, parsed, attempts, attempts)
            sequence = ("200000", "300000", "000000", "400000") if arm[2] == "U" else (
                "100000", "200000", "300000", "200000",
            )
            result = _genotype(sequence[min(step - 1, len(sequence) - 1)])
            return Proposal(result, result, 1, 1)

        return propose

    return for_arm


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket", side_effect=AssertionError("network disabled")))
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def _collect(self, output=None, *, planned=(40,), reserves=(), target=1, steps=4, **faults):
        output = output or self.directory / "run"
        result = collect(
            FixtureNas(), output, _fake_transport(**faults), planned=planned, reserves=reserves,
            steps=steps, target=target, manifest={"mode": "stub", "not_confirmatory_data": True},
        )
        return output, result

    def _alter_rows(self, output, name, mutate):
        """Reseal deliberately altered evidence so the semantic checks must catch it."""
        path = output / "40" / name
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        mutate(rows)
        data = b"".join(_encoded(row) + b"\n" for row in rows)
        path.write_bytes(data)
        receipt_path = path.parent / "receipt.json"
        receipt = json.loads(receipt_path.read_bytes())
        receipt["files"][name] = {"sha256": _sha(data), "bytes": len(data)}
        receipt.pop("receipt_sha256")
        sealed = {**receipt, "receipt_sha256": _sha(_encoded(receipt) + b"\n")}
        receipt_path.write_bytes(_encoded(sealed) + b"\n")
        summary_path = output / "collection_summary.json"
        summary = json.loads(summary_path.read_bytes())
        summary["blocks"][0] = sealed
        summary_path.write_bytes(_encoded(summary) + b"\n")

    def test_retained_metrics_use_only_previous_own_and_aligned_other_slots(self):
        output, collection = self._collect()
        self.assertEqual(collection["status"], "complete")
        report = replay(output)
        self.assertEqual(report["audit_status"], "passed")
        self.assertEqual(report["complete_seeds"], [40])
        self.assertEqual(report["mode"], "stub")
        self.assertTrue(report["not_confirmatory_data"])
        self.assertTrue(report["descriptive_only"])
        self.assertEqual(report["audited_counts"], {
            "arms": 8, "initialization_evaluations": 160, "evaluated_slots": 32, "attempts": 40,
        })
        self.assertEqual(report["retained_totals"]["slots"], 32)
        self.assertEqual(report["retained_totals"]["cross_selector_only_model_repeat"], 4)
        for g in range(2):
            for h in range(2):
                u = report["seed_metrics"]["40"][f"G{g}H{h}U"]
                m = report["seed_metrics"]["40"][f"G{g}H{h}M"]
                self.assertEqual(u["exact_model_repeat"], 1)
                self.assertEqual(u["cross_selector_only_model_repeat"], 0)
                self.assertEqual(m["exact_model_repeat"], 2)
                self.assertEqual(m["novel_model"], 1)
                self.assertEqual(m["exact_model_repeat_rate"], 1 / 2)
                self.assertEqual(m["exact_repeat_among_usable_rate"], 2 / 3)
                self.assertEqual(m["cross_selector_only_model_repeat"], 1)
                self.assertEqual(m["attempts"]["repeated_invalid_candidates"], 2)
                self.assertEqual(m["fallback"], 1)
                self.assertAlmostEqual(m["qd_auc"], 2.875 / 3)
                self.assertAlmostEqual(m["occupied_auc"], 5.5 / 3)
                self.assertEqual(m["terminal_qd"], 1.25)
                self.assertEqual(m["terminal_coverage"], 2)
        self.assertIsNone(report["primary_contrasts"]["H"]["raw_p"])

    def test_resealed_history_and_prompt_leakage_are_rejected(self):
        def future_into_prefix(rows):
            row = rows[20]
            row["history_digest"] = _sha(_encoded(["000000", "100000", "200000"]))
            row["history_size"] = 3

        def omitted_rejected_draw(rows):
            row = rows[20]
            row["history_digest"] = _sha(_encoded(["000000"]))
            row["history_size"] = 1

        def other_selector_into_prompt(rows):
            row = rows[21]
            parent = tuple(row["parent_genotype"]["ops"])
            text = render_user(parent, [_ops("000000"), _ops("100000"), _ops("200000")],
                               goal=False, history=True)
            row["user_prompt_digest"] = _sha(text.encode())
            row["user_prompt_bytes"] = len(text.encode())

        for i, (edit, message) in enumerate((
            (future_into_prefix, "history size"),
            (omitted_rejected_draw, "history size"),
            (other_selector_into_prompt, "prompt digest"),
        )):
            with self.subTest(edit=edit.__name__):
                output, _ = self._collect(self.directory / f"leak-{i}")
                self._alter_rows(output, "G0H1M.proposals.jsonl", edit)
                if edit is other_selector_into_prompt:
                    replacement = json.loads(
                        (output / "40" / "G0H1M.proposals.jsonl").read_bytes().splitlines()[21]
                    )["user_prompt_digest"]
                    self._alter_rows(output, "G0H1M.attempts.jsonl",
                                     lambda rows: rows[2].update(user_prompt_digest=replacement))
                with self.assertRaisesRegex(AuditError, message):
                    replay(output)

    def test_resealed_slot_changes_do_not_bypass_audit(self):
        for i, (field, value, message) in enumerate((
            ("step", 3, "out of order"),
            ("user_prompt_bytes", 0, "prompt size"),
            ("qd_score", 999, "QD score"),
            ("exact_model_repeat", True, "repeat claim"),
            ("candidate_before_repair", _genotype("400000"), "repair changed"),
        )):
            with self.subTest(field=field):
                output, _ = self._collect(self.directory / f"changed-{i}")
                self._alter_rows(output, "G0H0U.proposals.jsonl",
                                 lambda rows: rows[20].update({field: value}))
                with self.assertRaisesRegex(AuditError, message):
                    replay(output)

    def test_resealed_attempt_retry_and_unsealed_file_edit_are_rejected(self):
        output, _ = self._collect()
        self._alter_rows(output, "G0H1M.attempts.jsonl",
                         lambda rows: rows[4].update(attempt=3))
        with self.assertRaisesRegex(AuditError, "reordered attempt"):
            replay(output)
        path = output / "40" / "G0H1M.attempts.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(AuditError, "file size or SHA-256"):
            replay(output)

    def test_resealed_https_digest_cannot_change_the_actual_request(self):
        output, _ = self._collect()
        self._alter_rows(output, "G0H0U.attempts.jsonl",
                         lambda rows: rows[1].update(transport="https", request_sha256="0" * 64))
        with self.assertRaisesRegex(AuditError, "HTTPS attempts do not match"):
            replay(output)

    def test_reserve_uses_its_own_offset_and_no_partial_seed_is_retained(self):
        output, collection = self._collect(planned=(40, 41), reserves=(50,), target=2, abort_seed=41)
        self.assertEqual(collection["blocks"][-1]["replaces_seed"], 41)
        self.assertEqual(collection["blocks"][-1]["planned_slot"], 1)
        self.assertEqual(collection["blocks"][-1]["offset"], 0)
        report = replay(output)
        self.assertEqual(report["complete_seeds"], [40, 50])
        self.assertEqual(report["used_reserves"], [50])
        self.assertNotIn("41", report["seed_metrics"])
        self.assertEqual(report["retained_totals"]["slots"], 64)
        self.assertGreater(report["audited_counts"]["evaluated_slots"], 64)

    def test_incomplete_and_paused_seed_sets_are_not_analyzed(self):
        for i, (faults, expected) in enumerate((
            ({"abort_seed": 40}, "incomplete"), ({"pause_seed": 40}, "paused"),
        )):
            with self.subTest(status=expected):
                output, collection = self._collect(self.directory / f"terminal-{i}", **faults)
                self.assertEqual(collection["status"], expected)
                report = replay(output)
                self.assertEqual(report["collection_status"], expected)
                self.assertEqual(report["complete_seeds"], [])
                self.assertEqual(report["retained_totals"]["slots"], 0)
                self.assertEqual(report["primary_contrasts"], {})

    def test_infrastructure_abort_after_reconciled_attempts_is_not_scored(self):
        class FailingNas(FixtureNas):
            def evaluate(self, genotype):
                if genotype == _genotype("200000"):
                    raise CollectionInfrastructureError("synthetic evaluator failure")
                return super().evaluate(genotype)

        output = self.directory / "infrastructure"
        collection = collect(FailingNas(), output, _fake_transport(), planned=(40,), reserves=(),
                             target=1, steps=4)
        self.assertEqual(collection["blocks"][0]["reason"], "infrastructure_error")
        report = replay(output)
        self.assertEqual(report["collection_status"], "incomplete")
        self.assertEqual(report["complete_seeds"], [])
        self.assertEqual(report["retained_totals"]["slots"], 0)
        self.assertEqual(report["audited_counts"]["evaluated_slots"], 4)
        self.assertEqual(report["audited_counts"]["attempts"], 20)

    def test_summary_is_checked_but_not_presently_required_to_reconstruct(self):
        output, _ = self._collect()
        report = replay(output)
        summary = output / "collection_summary.json"
        changed = json.loads(summary.read_bytes())
        changed["complete_seeds"] = []
        summary.write_bytes(_encoded(changed) + b"\n")
        with self.assertRaisesRegex(AuditError, "derived collection summary"):
            replay(output)
        summary.unlink()
        self.assertEqual(replay(output), report)

    def test_short_horizon_twenty_sets_cannot_report_inferential_p_values(self):
        output, collection = self._collect(planned=range(20), steps=1, target=20)
        self.assertEqual(collection["status"], "complete")
        report = replay(output)
        self.assertTrue(report["descriptive_only"])
        self.assertEqual(len(report["complete_seeds"]), 20)
        for row in report["primary_contrasts"].values():
            self.assertIsNone(row["raw_p"])
            self.assertIsNone(row["holm_p"])


if __name__ == "__main__":
    unittest.main()
