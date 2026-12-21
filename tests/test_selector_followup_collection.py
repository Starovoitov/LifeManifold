"""Offline tests of the v4 collection scheduler and its evidence."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from unittest.mock import patch

from scripts.deepseek_selector_api import CollectionPause, Proposal
from worldspace.selector_followup import collection


class FixtureTask:
    resolution = 2

    def __init__(self, name):
        self.name = name

    def random(self, rng):
        return self._genotype(int(rng.integers(0, 2)))

    def mutate(self, parent, _rng):
        return self._genotype(1 - self._bit(parent))

    def evaluate(self, genotype):
        bit = self._bit(genotype)
        return bit, float(bit), (float(bit), 0.0)

    def _genotype(self, bit):
        if self.name == "binary":
            return {"rows": [str(bit) + "0" * 13, *["0" * 14] * 13]}
        return {"ops": ["skip_connect" if bit else "none", *["none"] * 5]}

    def _bit(self, genotype):
        if self.name == "binary":
            return int(genotype["rows"][0][0])
        return int(genotype["ops"][0] == "skip_connect")


class CollectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(TemporaryDirectory())
        self.output = Path(self.temp) / "collection"
        self.tasks = {"nas": FixtureTask("nas"), "binary": FixtureTask("binary")}
        self.factories = []

    def _read_events(self, path="collection.jsonl"):
        return [json.loads(line) for line in (self.output / path).read_text().splitlines()]

    def _factory(self, action=None):
        def factory(name, seed, arm):
            self.factories.append((name, seed, arm))
            slot = 0

            def propose(task, parent, log):
                nonlocal slot
                self.assertEqual(task, name)
                slot += 1
                if action:
                    result = action(name, seed, arm, slot, log)
                    if result is not None:
                        return result
                log({"attempt": 1, "model_response": True})
                return Proposal(parent, deepcopy(parent), 1, 1)

            return propose
        return factory

    def _run(self, factory=None, *, planned=(11,), reserves=(21,), target=1, tasks=None):
        return collection.run_collection(
            self.tasks if tasks is None else tasks, self.output,
            self._factory() if factory is None else factory,
            planned=planned, reserves=reserves, target=target,
        )

    def _nas(self):
        return {"nas": self.tasks["nas"]}

    def test_collection_completes_both_tasks_with_fixed_budget_and_frozen_ledger(self):
        result = self._run(planned=(12, 11), target=2)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(json.loads((self.output / "collection_summary.json").read_text()), result)
        journal = self._read_events()
        self.assertEqual(journal[0]["search_steps"], 200)
        self.assertEqual(journal[-1]["event"], "collection_finished")
        self.assertEqual(journal[-1]["status"], "complete")
        for name, task in result["tasks"].items():
            self.assertEqual(task["complete_seeds"], [11, 12])
            self.assertEqual(task["consumed_reserves"], [])
            self.assertFalse(task["descriptive_only"])
            for attempt in task["sets"]:
                arms = attempt["arms"]
                expected = {"D-U", "D-M", "G-U", "G-M"}
                self.assertEqual(set(arms), expected | ({"R-U"} if name == "nas" else set()))
                self.assertEqual({info["status"] for info in arms.values()}, {"complete"})
                self.assertEqual({info["pairing"] for info in arms.values()}, {"retained"})
                check = attempt["initial_check"]
                self.assertEqual(check["status"], "matched")
                self.assertEqual(set(check["digests"]), set(arms))
                self.assertEqual(len(set(check["digests"].values())), 1)
                for arm, info in arms.items():
                    rows = self._read_events(info["log"])
                    self.assertEqual([row["step"] for row in rows[:20]], list(range(1, 21)))
                    self.assertEqual({row["phase"] for row in rows[:20]}, {"initialization"})
                    self.assertEqual(rows[20]["digest"], check["digests"][arm])
                    self.assertEqual(info["search_records_logged"], 200)
                    self.assertEqual(info["http_attempts_logged"], 200 if arm.startswith("D") else 0)
                    self.assertEqual(rows[-1]["pairing"], "retained")
                    self.assertTrue(all(row["seed"] == attempt["seed"] for row in rows))

    def test_initial_mismatch_is_journaled_and_replaced_before_any_calls(self):
        real_initialize = collection.initialize
        original_count = 0

        def initialize(task, seed):
            nonlocal original_count
            state = real_initialize(task, seed)
            if seed == 11:
                original_count += 1
                if original_count == 3:
                    state.archive.pop(next(iter(state.archive)))
            return state

        def check_receipts(name, seed, _arm, slot, _log):
            if slot == 1:
                self.assertEqual(seed, 21)
                checks = [row for row in self._read_events() if row["event"] == "initial_check"]
                self.assertEqual([(row["seed"], row["status"]) for row in checks],
                                 [(11, "mismatch"), (21, "matched")])
                for arm, digest in checks[-1]["digests"].items():
                    self.assertEqual(self._read_events(f"{name}/{seed}/{arm}.jsonl")[20]["digest"],
                                     digest)

        with patch.object(collection, "initialize", side_effect=initialize):
            result = self._run(self._factory(check_receipts), tasks=self._nas())
        task = result["tasks"]["nas"]
        self.assertEqual(original_count, 5)
        self.assertEqual(task["complete_seeds"], [21])
        self.assertEqual(task["consumed_reserves"], [21])
        failed, reserve = task["sets"]
        self.assertEqual(failed["reason"], "initial_archive_mismatch")
        self.assertEqual(failed["initial_check"]["differing_arms"], ["G-U"])
        self.assertEqual(failed["dispatch"]["actual_order"], [])
        self.assertEqual({info["status"] for info in failed["arms"].values()}, {"not_started"})
        self.assertEqual(reserve["replaces_seed"], 11)
        self.assertEqual(self.factories, [("nas", 21, "D-U"), ("nas", 21, "D-M")])

    def test_transport_abort_replaces_whole_set_and_preserves_peer_and_attempts(self):
        def abort_first(name, seed, arm, slot, log):
            if (name, seed, arm, slot) == ("nas", 11, "D-U", 3):
                for attempt in range(1, 4):
                    log({"attempt": attempt, "model_response": False, "http_status": 429})
                return Proposal(None, None, 3, 0)

        result = self._run(self._factory(abort_first))
        nas, binary = result["tasks"]["nas"], result["tasks"]["binary"]
        self.assertEqual(nas["complete_seeds"], [21])
        self.assertEqual(nas["consumed_reserves"], [21])
        self.assertEqual(binary["complete_seeds"], [11])
        self.assertEqual(binary["consumed_reserves"], [])
        failed, reserve = nas["sets"]
        self.assertEqual(failed["status"], "technical_abort")
        self.assertEqual(failed["triggering_arms"], ["D-U"])
        self.assertEqual(failed["arms"]["D-U"]["step"], 3)
        self.assertEqual(failed["arms"]["D-U"]["http_attempts_logged"], 5)
        self.assertEqual(failed["arms"]["D-M"]["status"], "complete")
        self.assertEqual(failed["arms"]["D-M"]["pairing"], "discarded_for_pairing")
        self.assertEqual(failed["arms"]["G-U"]["status"], "not_started")
        self.assertEqual(reserve["replaces_seed"], 11)
        self.assertEqual({info["status"] for info in reserve["arms"].values()}, {"complete"})
        failed_rows = self._read_events(failed["arms"]["D-U"]["log"])
        self.assertEqual(
            [row["attempt"] for row in failed_rows if row["event"] == "attempt" and row["step"] == 3],
            [1, 2, 3],
        )
        self.assertIn("technical_abort", [row.get("status") for row in failed_rows])

    def test_fallback_is_retained_and_does_not_spend_a_reserve(self):
        def fallback(_name, _seed, arm, slot, log):
            if arm == "D-M" and slot == 1:
                for attempt in range(1, 4):
                    log({"attempt": attempt, "model_response": True, "schema_valid": False})
                return Proposal(None, {"ops": []}, 3, 3)

        result = self._run(self._factory(fallback), tasks=self._nas())
        task = result["tasks"]["nas"]
        self.assertEqual(task["complete_seeds"], [11])
        self.assertEqual(task["consumed_reserves"], [])
        info = task["sets"][0]["arms"]["D-M"]
        self.assertEqual(info["http_attempts_logged"], 202)
        rows = self._read_events(info["log"])
        [record] = [row for row in rows if row.get("phase") == "search" and row.get("step") == 1]
        self.assertTrue(record["fallback"])
        self.assertEqual(record["generator_used"], "mutation")
        self.assertEqual(record["status"], "evaluated")

    def test_global_pause_takes_precedence_over_simultaneous_technical_abort(self):
        barrier = Barrier(2, timeout=5)

        def pause_or_abort(name, seed, arm, slot, log):
            self.assertEqual((name, seed, slot), ("nas", 11, 1))
            barrier.wait()
            if arm == "D-M":
                log({"attempt": 1, "model_response": True, "model_check": "unexpected"})
                raise CollectionPause("a raw provider error could contain this secret")
            for attempt in range(1, 4):
                log({"attempt": attempt, "model_response": False})
            return Proposal(None, None, 3, 0)

        result = self._run(self._factory(pause_or_abort), planned=(11, 12), target=2)
        self.assertEqual(result["status"], "paused")
        self.assertEqual(self.factories, [("nas", 11, "D-U"), ("nas", 11, "D-M")])
        task = result["tasks"]["nas"]
        self.assertEqual(task["consumed_reserves"], [])
        self.assertIsNone(task["descriptive_only"])
        self.assertEqual(result["tasks"]["binary"]["sets"], [])
        self.assertIsNone(result["tasks"]["binary"]["descriptive_only"])
        [attempt] = task["sets"]
        self.assertEqual(attempt["status"], "paused")
        self.assertEqual(attempt["paused_arms"], ["D-M"])
        self.assertEqual(attempt["triggering_arms"], ["D-U"])
        self.assertEqual(attempt["arms"]["D-M"]["reason"], "collection_pause")
        self.assertEqual(attempt["arms"]["D-U"]["reason"], "no_model_response")
        for path in self.output.rglob("*"):
            if path.is_file():
                self.assertNotIn("this secret", path.read_text())
        with self.assertRaises(FileExistsError):
            self._run(tasks=self._nas())
        self.assertEqual(len(self.factories), 2)

    def test_reserve_exhaustion_is_descriptive_and_keeps_every_attempt(self):
        def sometimes_abort(_name, seed, arm, slot, _log):
            if seed != 12 and arm == "D-U" and slot == 1:
                return Proposal(None, None, 3, 0)

        result = self._run(self._factory(sometimes_abort), planned=[12, 11],
                           reserves=[22, 21], target=2, tasks=self._nas())
        self.assertEqual(result["status"], "incomplete")
        task = result["tasks"]["nas"]
        self.assertEqual(task["complete_seeds"], [12])
        self.assertEqual(task["consumed_reserves"], [21, 22])
        self.assertTrue(task["descriptive_only"])
        self.assertEqual([(row["seed"], row["replaces_seed"]) for row in task["sets"]],
                         [(11, None), (12, None), (21, 11), (22, 21)])

    def test_completed_task_keeps_its_stopping_decision_when_later_task_pauses(self):
        def pause_binary(name, _seed, arm, _slot, _log):
            if name == "binary" and arm == "D-U":
                raise CollectionPause

        result = self._run(self._factory(pause_binary))
        self.assertEqual(result["status"], "paused")
        self.assertEqual(result["tasks"]["nas"]["status"], "complete")
        self.assertIs(result["tasks"]["nas"]["descriptive_only"], False)
        self.assertIsNone(result["tasks"]["binary"]["descriptive_only"])
        self.assertEqual(result["tasks"]["binary"]["consumed_reserves"], [])

    def test_dispatch_orders_arm_starts_and_overlaps_both_workers(self):
        barrier = Barrier(2, timeout=5)
        lock = Lock()
        active = {}

        def overlap(_name, seed, arm, slot, _log):
            if slot == 1:
                with lock:
                    active.setdefault(seed, set()).add(arm)
                barrier.wait()
                with lock:
                    self.assertEqual(active[seed], {"D-U", "D-M"})

        result = self._run(self._factory(overlap), planned={"nas": [12, 11]},
                           reserves={"nas": [21]}, tasks=self._nas(), target=2)
        expected = [("nas", 11, "D-U"), ("nas", 11, "D-M"),
                    ("nas", 12, "D-M"), ("nas", 12, "D-U")]
        self.assertEqual(self.factories, expected)
        events = self._read_events()
        starts = [row for row in events if row["event"] == "arm_started" and row["arm"].startswith("D")]
        self.assertEqual([(row["task"], row["seed"], row["arm"]) for row in starts], expected)
        sets = result["tasks"]["nas"]["sets"]
        for attempt, order in zip(sets, (["D-U", "D-M"], ["D-M", "D-U"]), strict=True):
            seed = attempt["seed"]
            relevant = [row["event"] for row in events if row.get("seed") == seed]
            self.assertLess(relevant.index("initial_check"), relevant.index("pair_dispatched"))
            self.assertLess(relevant.index("pair_dispatched"), relevant.index("arm_started"))
            self.assertEqual(attempt["dispatch"]["expected_order"], order)
            self.assertEqual(attempt["dispatch"]["actual_order"], order)
            self.assertIsNone(attempt["dispatch"]["departure"])
            for start in attempt["dispatch"]["starts"]:
                self.assertTrue(start["started_at_utc"].endswith("+00:00"))

    def test_explicit_infrastructure_error_is_replaceable_but_bug_is_not(self):
        def broken_evaluator(_name, seed, arm, _slot, _log):
            if seed == 11 and arm == "D-U":
                raise OSError("filesystem failed with secrets")
            if seed == 21 and arm == "D-U":
                raise ValueError("unexpected development error with secrets")

        with self.assertRaises(ValueError):
            self._run(self._factory(broken_evaluator), tasks=self._nas(), reserves=(21, 22))
        events = self._read_events()
        [failed] = [row for row in events if row["event"] == "set_finished"]
        self.assertEqual(failed["arms"]["D-U"]["reason"], "infrastructure_error")
        self.assertEqual(failed["arms"]["D-U"]["exception_type"], "OSError")
        self.assertEqual(events[-1]["event"], "collection_interrupted")
        self.assertEqual(events[-1]["exception_type"], "ValueError")
        self.assertFalse((self.output / "nas" / "22").exists())
        self.assertFalse((self.output / "collection_summary.json").exists())
        self.assertNotIn("with secrets", (self.output / "collection.jsonl").read_text())

    def test_local_arm_infrastructure_failure_excludes_other_completed_arms(self):
        run_arm = collection.run_stubbed_arm
        faulted = False

        def fail_first_local(task, state, arm, propose, emit, *, steps):
            nonlocal faulted
            if arm == "G-U" and not faulted:
                faulted = True
                raise collection.CollectionInfrastructureError("Evaluator unavailable")
            return run_arm(task, state, arm, propose, emit, steps=steps)

        with patch.object(collection, "run_stubbed_arm", side_effect=fail_first_local):
            result = self._run(tasks=self._nas())
        failed, reserve = result["tasks"]["nas"]["sets"]
        self.assertEqual(failed["triggering_arms"], ["G-U"])
        self.assertEqual(failed["arms"]["G-U"]["phase"], "search")
        self.assertEqual(failed["arms"]["G-M"]["status"], "not_started")
        for arm in ("D-U", "D-M"):
            self.assertEqual(failed["arms"][arm]["pairing"], "discarded_for_pairing")
        self.assertEqual(reserve["status"], "complete")

    def test_durable_log_failure_stops_instead_of_spending_a_reserve(self):
        real_sync = collection.os.fsync
        disk_failure = False

        def fsync(fd):
            if disk_failure:
                raise OSError("filesystem error containing confidential path")
            real_sync(fd)

        def break_log(_name, _seed, _arm, _slot, log):
            nonlocal disk_failure
            disk_failure = True
            log({"attempt": 1})

        with patch.object(collection.os, "fsync", side_effect=fsync):
            with self.assertRaises(collection.CollectionWriteError) as caught:
                self._run(self._factory(break_log), tasks=self._nas())
        self.assertNotIn("confidential path", str(caught.exception))
        self.assertFalse((self.output / "nas" / "21").exists())
        self.assertFalse((self.output / "collection_summary.json").exists())
        self.assertNotIn("collection_finished", [row["event"] for row in self._read_events()])


if __name__ == "__main__":
    unittest.main()
