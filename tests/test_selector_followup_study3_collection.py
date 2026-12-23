"""Offline tests for matched Study 3 scheduling and crash recovery."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from unittest.mock import patch

from scripts.deepseek_selector_api import CollectionPause, Proposal
from worldspace.selector_followup.study3 import collection
from worldspace.selector_followup.study3.analysis import ARMS, Slot, repeat_counts
from worldspace.selector_followup.study3.prompt import HISTORY_HEADER, OPS


def genotype(op):
    return {"ops": [OPS[op], *[OPS[0]] * 5]}


def label(arm):
    return f"G{arm[0]}H{arm[1]}{arm[2]}"


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class FixtureTask:
    name = "nas"
    resolution = 2

    def random(self, rng):
        return genotype(int(rng.integers(2)))

    def mutate(self, _parent, _rng):
        return genotype(2)

    def evaluate(self, cell):
        op = OPS.index(cell["ops"][0])
        return 0, float(op), (float(op), 0.0)


def respond(log, candidate, *, tries=1, responses=1):
    for i in range(1, tries + 1):
        log({"attempt": i, "model_response": i <= responses,
             "schema_valid": candidate is not None and i == tries})
    return Proposal(candidate, candidate, tries, responses)


class Study3CollectionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "collection"
        self.task = FixtureTask()

    def collect(self, action=None, **options):
        def factory(seed, arm):
            step = 0

            def propose(task, parent, prompt, log):
                nonlocal step
                self.assertEqual(task, "nas")
                step += 1
                if action:
                    result = action(seed, arm, step, prompt, log)
                    if result is not None:
                        return result
                return respond(log, parent)

            return propose

        config = {"planned": (11,), "reserves": (21,), "steps": 2, "target": 1}
        config.update(options)
        return collection.collect(self.task, self.output, factory, **config)

    def never(self, *_):
        self.fail("unexpected proposal callback")

    def test_matched_batch_overlaps_and_logs_fallback_without_replacing(self):
        barrier = Barrier(8, timeout=5)

        def action(seed, arm, step, prompt, log):
            path = self.output / str(seed)
            intents = read_rows(path / f"{label(arm)}.attempts.jsonl.partial")
            self.assertEqual(intents[-1]["event"], "proposal_started")
            self.assertEqual(intents[-1]["step"], step)
            if step == 1:
                self.assertEqual(json.loads((path / "initialization.json").read_text())["status"],
                                 "matched")
                barrier.wait()
                if arm == (0, 1, "M"):
                    self.assertEqual(json.loads(prompt.split(HISTORY_HEADER)[1]), ["000000", "100000"])
                    return respond(log, None, tries=3, responses=2)
            elif arm[1]:
                ids = json.loads(prompt.split(HISTORY_HEADER)[1])
                self.assertEqual("200000" in ids, arm == (0, 1, "M"))

        result = self.collect(action, manifest={"fixture": True})
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["complete_seeds"], [11])
        self.assertEqual(result["used_reserves"], [])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        block, = result["blocks"]
        expected = [label(arm) for arm in ARMS]
        self.assertEqual(block["submitted_order"], expected)
        self.assertEqual([x["arm"] for x in block["submissions"]], expected)
        self.assertTrue(all(x["submitted_at_utc"].endswith("+00:00") for x in block["submissions"]))
        self.assertEqual(len(set(block["initialization"]["digests"].values())), 1)
        self.assertEqual(set(block["arms"]), set(expected))
        for arm in ARMS:
            row_label = label(arm)
            proposals = read_rows(self.output / "11" / f"{row_label}.proposals.jsonl")
            self.assertEqual(len(proposals), 22)
            self.assertTrue(any(row["insertion"] == "rejected" for row in proposals[:20]))
            self.assertEqual([row["step"] for row in proposals[20:]], [1, 2])
            self.assertEqual([row["arm"] for row in proposals], [list(arm)] * 22)
            arm_summary = block["arms"][row_label]["summary"]
            self.assertEqual((arm_summary["steps"], arm_summary["initial_qd_score"]), (2, 1.0))
            self.assertEqual(arm_summary["coverages"], [1, 1])
            if arm == (0, 1, "M"):
                fallback, accepted = proposals[20:]
                self.assertTrue(fallback["fallback"])
                self.assertIsNone(fallback["model_canonical_id"])
                self.assertEqual(fallback["evaluated_canonical_id"], "200000")
                self.assertTrue(accepted["exact_model_repeat"])
                slots = [
                    Slot(None if row["fallback"] else tuple(row["model_parsed"]["ops"]),
                         tuple(row["candidate_after_repair"]["ops"]))
                    for row in proposals[20:]
                ]
                counts = repeat_counts(
                    [tuple(row["candidate_after_repair"]["ops"]) for row in proposals[:20]],
                    slots, horizon=2,
                )
                self.assertEqual((counts.fallback, counts.exact_model_repeat), (1, 1))
        self.assertEqual(list(self.output.rglob("*.partial")), [])

    def test_full_initialization_check_includes_rejected_proposals(self):
        initialize = collection.initialize
        states = []

        def mismatched(task, seed):
            state = initialize(task, seed)
            if seed == 11:
                states.append(state)
                if len(states) == 8:
                    row = next(row for row in state.initial_records if row["insertion"] == "rejected")
                    row["candidate_after_repair"] = genotype(4)
            return state

        def action(seed, *_):
            self.assertEqual(seed, 21)

        with patch.object(collection, "initialize", side_effect=mismatched):
            result = self.collect(action)
        self.assertEqual(len({id(state.rng) for state in states}), 8)
        self.assertTrue(all(state.archive == states[0].archive for state in states))
        failed, reserve = result["blocks"]
        self.assertEqual(failed["reason"], "initialization_mismatch")
        self.assertEqual(failed["submitted_order"], [])
        self.assertEqual(len(set(failed["initialization"]["digests"].values())), 2)
        self.assertEqual(reserve["replaces_seed"], 11)
        self.assertEqual(result["complete_seeds"], [21])

    def test_reserves_replace_whole_blocks_in_order_with_their_own_offsets(self):
        def action(seed, arm, step, _prompt, log):
            if seed in {12, 13, 21} and arm == ARMS[0] and step == 1:
                return respond(log, None, tries=3, responses=0)

        result = self.collect(action, planned=(13, 11, 12), reserves=(24, 23, 21, 22), target=3)
        self.assertEqual(result["complete_seeds"], [11, 22, 23])
        self.assertEqual(result["used_reserves"], [21, 22, 23])
        self.assertEqual(
            [(b["seed"], b["replaces_seed"], b["offset"], b["status"]) for b in result["blocks"]],
            [(11, None, 0, "complete"), (12, None, 1, "technical_abort"),
             (13, None, 2, "technical_abort"), (21, 12, 0, "technical_abort"),
             (22, 13, 1, "complete"), (23, 21, 2, "complete")],
        )
        self.assertFalse((self.output / "seed-24.json").exists())
        for block in result["blocks"]:
            self.assertEqual(block["submitted_order"], [label(ARMS[i ^ block["offset"]]) for i in range(8)])
        failed = result["blocks"][1]["arms"]
        self.assertEqual(failed[label(ARMS[0])]["status"], "technical_abort")
        self.assertTrue(all(failed[label(arm)]["status"] == "complete" for arm in ARMS[1:]))
        self.assertEqual(self.collect(self.never, resume=True, planned=(11, 12, 13),
                                      reserves=(21, 22, 23, 24), target=3), result)

    def test_global_pause_takes_precedence_and_is_not_resumed(self):
        barrier = Barrier(8, timeout=5)

        def action(seed, arm, step, _prompt, log):
            self.assertEqual(seed, 11)
            if step != 1:
                # Another worker may already be admitted before the pause is observed.
                return None
            barrier.wait()
            if arm == ARMS[0]:
                log({"attempt": 1, "model_response": True, "schema_valid": False})
                raise CollectionPause("do not persist the provider exception message")
            if arm == ARMS[1]:
                return respond(log, None, tries=3, responses=0)

        result = self.collect(action, planned=(11, 12), target=2)
        self.assertEqual(result["status"], "paused")
        self.assertEqual(result["complete_seeds"], [])
        self.assertEqual(result["used_reserves"], [])
        [block] = result["blocks"]
        self.assertEqual(block["arms"][label(ARMS[0])], {"status": "paused", "step": 1})
        self.assertEqual(block["arms"][label(ARMS[1])]["status"], "technical_abort")
        self.assertEqual(len(read_rows(self.output / "11" / "G0H0U.attempts.jsonl")), 2)
        self.assertNotIn("provider exception", (self.output / "11" / "receipt.json").read_text())
        self.assertEqual(self.collect(self.never, resume=True, planned=(11, 12), target=2), result)

    def test_false_or_unverified_outcomes_require_manual_reconciliation(self):
        for kind in ("zero", "short", "four", "invalid_acceptance", "early_valid",
                     "swallowed_invalid", "unknown_io", "in_flight_infrastructure"):
            with self.subTest(kind=kind):
                self.output = self.root / kind

                def action(_seed, arm, _step, _prompt, log):
                    if arm != ARMS[0]:
                        return None
                    if kind == "zero":
                        return Proposal(None, None, 0, 0)
                    if kind == "short":
                        return respond(log, None, tries=2, responses=0)
                    if kind == "four":
                        return respond(log, None, tries=4, responses=0)
                    if kind == "unknown_io":
                        raise OSError("the request might have arrived")
                    if kind == "in_flight_infrastructure":
                        raise collection.CollectionInfrastructureError("request result unknown")
                    if kind == "early_valid":
                        log({"attempt": 1, "model_response": True, "schema_valid": True})
                        log({"attempt": 2, "model_response": True, "schema_valid": False})
                        return Proposal(genotype(3), None, 2, 2)
                    if kind == "swallowed_invalid":
                        try:
                            log({"attempt": 0, "model_response": True, "schema_valid": False})
                        except RuntimeError:
                            return respond(log, genotype(3))
                    log({"attempt": 1, "model_response": True, "schema_valid": False})
                    return Proposal(genotype(3), None, 1, 1)

                result = self.collect(action)
                self.assertEqual(result["status"], "manual_reconciliation")
                self.assertEqual(result["used_reserves"], [])
                self.assertEqual(result["reconciliation"]["seed"], 11)
                path = self.output / "11"
                self.assertFalse((path / "receipt.json").exists())
                self.assertEqual(len(read_rows(path / "G0H0U.proposals.jsonl.partial")), 20)
                self.assertTrue((path / "G0H0U.attempts.jsonl.partial").exists())
                self.assertFalse((self.output / "seed-21.json").exists())
                resumed = self.collect(self.never, resume=True)
                self.assertEqual(resumed["reconciliation"]["reason"], "uncommitted_block")

    def test_explicit_startup_and_reconciled_evaluation_failures_are_replaceable(self):
        error = collection.CollectionInfrastructureError

        class BadEvaluation(FixtureTask):
            def evaluate(self, cell):
                if cell == genotype(3):
                    raise error("benchmark unavailable")
                return super().evaluate(cell)

        def factory(seed, arm):
            if seed == 11 and arm == ARMS[0]:
                raise error("worker could not set up")

            def propose(_task, parent, _prompt, log):
                return respond(log, genotype(3) if seed == 11 and arm == ARMS[1] else parent)

            return propose

        result = collection.collect(
            BadEvaluation(), self.output, factory, planned=(11,), reserves=(21,), steps=1, target=1
        )
        self.assertEqual(result["complete_seeds"], [21])
        self.assertEqual(result["used_reserves"], [21])
        failed = result["blocks"][0]
        self.assertEqual((failed["status"], failed["reason"]), ("technical_abort", "infrastructure_error"))
        startup, evaluation = [failed["arms"][label(arm)] for arm in ARMS[:2]]
        self.assertEqual(startup, {"status": "technical_abort", "reason": "infrastructure_error",
                                   "phase": "startup", "step": None, "request_result": None})
        self.assertEqual(evaluation, {
            "status": "technical_abort", "reason": "infrastructure_error", "phase": "search",
            "step": 1, "request_result": {"attempts": 1, "model_responses": 1, "accepted": True},
        })
        self.assertEqual(read_rows(self.output / "11" / "G0H0U.attempts.jsonl"), [])
        self.assertEqual(len(read_rows(self.output / "11" / "G0H0M.attempts.jsonl")), 2)
        self.assertEqual(len(read_rows(self.output / "11" / "G0H0M.proposals.jsonl")), 20)
        self.assertEqual(self.collect(self.never, steps=1, resume=True), result)

    def test_interrupted_reserve_is_counted_but_next_reserve_cannot_launch(self):
        def action(seed, arm, step, _prompt, log):
            if arm == ARMS[0] and step == 1:
                if seed == 11:
                    return respond(log, None, tries=3, responses=0)
                self.assertEqual(seed, 21)
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.collect(action, reserves=(21, 22))
        recovered = self.collect(self.never, resume=True, reserves=(21, 22))
        self.assertEqual(recovered["used_reserves"], [21])
        self.assertEqual(recovered["status"], "manual_reconciliation")
        self.assertEqual(recovered["reconciliation"]["exception_type"], "KeyboardInterrupt")
        self.assertEqual([block["seed"] for block in recovered["blocks"]], [11])
        self.assertFalse((self.output / "seed-22.json").exists())

    def test_restart_counts_only_durable_receipts_and_refuses_corruption(self):
        write = collection._atomic

        def stop_after_commit(path, data, **kwargs):
            if path.name == "seed-12.json":
                raise KeyboardInterrupt
            write(path, data, **kwargs)

        with patch.object(collection, "_atomic", side_effect=stop_after_commit):
            with self.assertRaises(KeyboardInterrupt):
                self.collect(planned=(11, 12), target=2)
        self.assertFalse((self.output / "collection_summary.json").exists())
        self.assertTrue((self.output / "11" / "receipt.json").exists())

        def action(seed, *_):
            self.assertEqual(seed, 12)

        result = self.collect(action, resume=True, planned=(11, 12), target=2)
        self.assertEqual(result["complete_seeds"], [11, 12])
        with (self.output / "12" / "G0H0U.proposals.jsonl").open("ab") as stream:
            stream.write(b'{"corrupt":true}\n')
        corrupt = self.collect(self.never, resume=True, planned=(11, 12), target=2)
        self.assertEqual(corrupt["status"], "manual_reconciliation")
        self.assertEqual(corrupt["complete_seeds"], [11])
        self.assertEqual(corrupt["reconciliation"]["reason"], "corrupt_block")
        (self.output / "12").rename(self.root / "moved")
        missing = self.collect(self.never, resume=True, planned=(11, 12), target=2)
        self.assertEqual(missing["reconciliation"]["reason"], "uncommitted_block")
        self.assertEqual(missing["complete_seeds"], [11])

    def test_sealed_arm_logs_without_a_block_commit_are_not_recovered(self):
        write = collection._atomic

        def stop_before_receipt(path, data, **kwargs):
            if path.name == "receipt.json":
                raise collection.CollectionWriteError("disk unavailable")
            write(path, data, **kwargs)

        with patch.object(collection, "_atomic", side_effect=stop_before_receipt):
            with self.assertRaises(collection.CollectionWriteError):
                self.collect()
        self.assertEqual(len(list((self.output / "11").glob("*.jsonl"))), 16)
        result = self.collect(self.never, resume=True)
        self.assertEqual(result["status"], "manual_reconciliation")
        self.assertEqual(result["complete_seeds"], [])
        self.assertEqual(result["used_reserves"], [])

    def test_terminal_summary_witnesses_a_missing_tail_and_is_not_overwritten(self):
        self.collect(planned=(11, 12), target=2)
        summary = self.output / "collection_summary.json"
        original = summary.read_bytes()
        (self.output / "12").rename(self.root / "tail-block")
        (self.output / "seed-12.json").rename(self.root / "tail-claim")

        result = self.collect(self.never, resume=True, planned=(11, 12), target=2)
        self.assertEqual(result["status"], "manual_reconciliation")
        self.assertEqual(result["complete_seeds"], [11])
        self.assertEqual(result["reconciliation"]["reason"], "summary_without_expected_block")
        self.assertEqual(summary.read_bytes(), original)
        self.assertFalse((self.output / "seed-12.json").exists())

        (self.root / "tail-block").rename(self.output / "12")
        (self.root / "tail-claim").rename(self.output / "seed-12.json")
        altered = json.loads(original)
        altered["complete_seeds"].pop()
        altered_bytes = (json.dumps(altered, sort_keys=True, separators=(",", ":")) + "\n").encode()
        summary.write_bytes(altered_bytes)
        result = self.collect(self.never, resume=True, planned=(11, 12), target=2)
        self.assertEqual(result["status"], "manual_reconciliation")
        self.assertEqual(result["complete_seeds"], [11, 12])
        self.assertEqual(result["reconciliation"]["reason"], "summary_disagrees_with_receipts")
        self.assertEqual(summary.read_bytes(), altered_bytes)

    def test_output_is_exclusive_and_resume_requires_the_same_manifest(self):
        entered, release = Event(), Event()

        def action(_seed, arm, step, _prompt, _log):
            if arm == ARMS[0] and step == 1:
                entered.set()
                self.assertTrue(release.wait(5))

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.collect, action, manifest={"fixture": 1})
            try:
                self.assertTrue(entered.wait(5))
                for resume in (False, True):
                    with self.assertRaises(FileExistsError):
                        self.collect(self.never, resume=resume, manifest={"fixture": 1})
            finally:
                release.set()
            result = future.result()
        self.assertEqual(result["status"], "complete")
        with self.assertRaisesRegex(ValueError, "resume configuration differs"):
            self.collect(self.never, resume=True, manifest={"fixture": 2})
        self.assertEqual(self.collect(self.never, resume=True, manifest={"fixture": 1}), result)


if __name__ == "__main__":
    unittest.main()
