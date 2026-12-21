"""Offline tests for the v4 selector-follow-up search loop."""

import unittest
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from worldspace.selector_followup import search

OPS = ("none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3")


def nas(op=0):
    return {"ops": [OPS[op], *([OPS[0]] * 5)]}


class FixtureNas:
    name = "nas"
    resolution = 3

    def __init__(self):
        self.draws = []
        self.evaluations = []
        self.mutations = []

    def random(self, rng):
        draw = int(rng.integers(0, len(OPS)))
        self.draws.append(draw)
        # Alternate an elite and a rejected candidate at initialization.
        index = (len(self.draws) - 1) % 2 if len(self.draws) <= 20 else draw
        return nas(index)

    def mutate(self, parent, rng):
        self.mutations.append(deepcopy(parent))
        # In-place to exercise ownership on the search/adapter boundary.
        parent["ops"][0] = OPS[2]
        return parent

    def evaluate(self, genotype):
        self.evaluations.append(deepcopy(genotype))
        index = OPS.index(genotype["ops"][0])
        cell, fitness = ((0, 0.5), (0, 0.25), (1, 0.0), (1, 0.75), (1, 0.75))[index]
        return cell, fitness, (float(index), 0.0)


def elite(cell, fitness=0.0, op=0):
    return search.Elite(nas(op), fitness, cell, (0.0, 0.0), f"elite-{cell}")


def result(candidate, *, attempts=1, responses=1, parsed=None):
    return SimpleNamespace(
        candidate=candidate,
        parsed=deepcopy(candidate) if parsed is None else parsed,
        attempts=attempts,
        model_responses=responses,
    )


class ArchiveTest(unittest.TestCase):
    def test_bounded_row_major_cardinal_neighbors(self):
        self.assertEqual(set(search.neighbors(0, 3)), {1, 3})
        self.assertEqual(set(search.neighbors(2, 3)), {1, 5})
        self.assertEqual(set(search.neighbors(3, 3)), {0, 4, 6})
        self.assertEqual(set(search.neighbors(4, 3)), {1, 3, 5, 7})
        self.assertEqual(search.neighbors(0, 1), ())

    def test_selectors_share_frontier_and_fall_back_to_occupied(self):
        rng = np.random.default_rng(59)
        replay = np.random.default_rng(59)
        archive = {cell: elite(cell, float(cell)) for cell in reversed(range(9)) if cell != 6}
        archive[3], archive[7], archive[4] = elite(3, 1.0), elite(7, 1.0), elite(4, 0.0)
        self.assertEqual(search.eligible_cells(archive, 3), [3, 7])
        self.assertEqual(search.select_parent(archive, 3, "minimum", rng).cell, 3)
        # The minimum selector must not consume RNG; uniform uses a sorted pool.
        self.assertEqual(
            search.select_parent(archive, 3, "uniform", rng).cell,
            [3, 7][int(replay.integers(0, 2))],
        )
        archive[6] = elite(6, 0.0)
        self.assertEqual(search.eligible_cells(archive, 3), list(range(9)))
        self.assertEqual(search.select_parent(archive, 3, "minimum", rng).cell, 0)
        self.assertEqual(
            search.select_parent(archive, 3, "uniform", rng).cell,
            int(replay.integers(0, 9)),
        )

    def test_zero_fitness_still_occupies_and_only_strict_improvement_replaces(self):
        archive = {}
        first = elite(0)
        self.assertEqual(search.insert_elite(archive, first), "new_cell")
        self.assertEqual(search.insert_elite(archive, elite(0, 0.0, 1)), "rejected")
        self.assertEqual(search.insert_elite(archive, elite(0, -0.01, 1)), "rejected")
        self.assertIs(archive[0], first)
        better = elite(0, 0.01, 2)
        self.assertEqual(search.insert_elite(archive, better), "replacement")
        self.assertIs(archive[0], better)

    def test_digest_pairs_by_cell_genotype_fitness_not_order_ids_or_descriptors(self):
        a = {1: elite(1, 0.25), 0: elite(0, 0.5, 1)}
        b = {0: a[0], 1: replace(a[1], id="different", descriptors=(1.0, 2.0))}
        digest = search.initial_digest(a)
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, search.initial_digest(b))
        for variant in (
            {0: a[0], 2: replace(a[1], cell=2)},
            {0: a[0], 1: replace(a[1], genotype=nas(2))},
            {0: a[0], 1: replace(a[1], fitness=0.26)},
        ):
            self.assertNotEqual(digest, search.initial_digest(variant))


class SearchTest(unittest.TestCase):
    def test_initialization_retains_every_evaluation_and_rng_position(self):
        task = FixtureNas()
        state = search.initialize(task, 401)
        replay = np.random.default_rng(401)
        self.assertEqual(task.draws, [int(replay.integers(0, len(OPS))) for _ in range(20)])
        self.assertEqual(state.rng.integers(100), replay.integers(100))
        self.assertEqual(len(task.evaluations), 20)
        self.assertEqual(set(state.archive), {0})
        self.assertEqual(state.history, {search.genotype_hash(nas(0)), search.genotype_hash(nas(1))})
        self.assertEqual([row["step"] for row in state.initial_records], list(range(1, 21)))
        self.assertEqual([row["candidate_after_repair"] for row in state.initial_records],
                         task.evaluations)
        first, second, third = state.initial_records[:3]
        self.assertEqual(first["event"], "proposal")
        self.assertEqual(first["phase"], "initialization")
        self.assertEqual(first["insertion"], "new_cell")
        self.assertIsNone(first["parent_id"])
        self.assertFalse(first["repeated_candidate"])
        self.assertFalse(second["repeated_candidate"])
        self.assertTrue(third["repeated_candidate"])
        self.assertEqual(second["insertion"], "rejected")
        self.assertNotEqual(first["candidate_id"], third["candidate_id"])
        self.assertEqual(first["candidate_id"], state.archive[0].id)
        self.assertEqual(search.initial_digest(state.archive),
                         search.initial_digest(search.initialize(FixtureNas(), 401).archive))

    def test_pipeline_traces_fallback_replacement_rejection_and_copies(self):
        task = FixtureNas()
        state = search.initialize(task, 401)
        first_parent = state.archive[0]
        responses = iter([
            result(None, attempts=3, responses=1, parsed={"ops": []}),
            result(nas(3), attempts=2),
            result(nas(4)),
            result(nas(1)),
            result(nas(0)),
        ])
        events, proposed_parents = [], []

        def propose(task_name, parent, attempt_log):
            self.assertEqual(task_name, "nas")
            proposed_parents.append(parent)
            response = next(responses)
            for attempt in range(1, response.attempts + 1):
                attempt_log({"attempt": attempt, "event": "untrusted", "step": -1})
            return response

        summary = search.run_stubbed_arm(task, state, "D-M", propose, events.append, steps=5)
        records = [row for row in events if row["event"] == "proposal"]
        attempts = [row for row in events if row["event"] == "attempt"]
        self.assertEqual(len(attempts), 8)
        self.assertEqual([row["step"] for row in attempts], [1, 1, 1, 2, 2, 3, 4, 5])
        self.assertTrue(all(row["task"] == "nas" and row["arm"] == "D-M" for row in events))
        self.assertEqual([row["event"] for row in events[:4]],
                         ["attempt", "attempt", "attempt", "proposal"])
        self.assertEqual(proposed_parents, [nas(0), nas(2), nas(0), nas(0), nas(0)])
        self.assertEqual(task.mutations, [nas(0)])
        self.assertEqual(task.evaluations[-5:], [nas(2), nas(3), nas(4), nas(1), nas(0)])
        self.assertEqual(summary["initial_qd_score"], 0.5)
        self.assertEqual(summary["qd_scores"], [0.5, 1.25, 1.25, 1.25, 1.25])
        self.assertEqual(summary["coverages"], [2] * 5)
        self.assertEqual([row["step"] for row in records], [1, 2, 3, 4, 5])
        self.assertEqual([row["phase"] for row in records], ["search"] * 5)
        self.assertEqual([row["gain_new"] for row in records], [0.0] * 5)
        self.assertEqual([row["gain_replacement"] for row in records], [0.0, 0.75, 0.0, 0.0, 0.0])
        self.assertEqual([row["insertion"] for row in records],
                         ["new_cell", "replacement", "rejected", "rejected", "rejected"])
        self.assertEqual([row["repeated_candidate"] for row in records],
                         [False, False, False, True, True])
        self.assertEqual([row["model_hamming_distance"] for row in records],
                         [None, 1, 1, 1, 0])
        self.assertEqual([row["hamming_distance"] for row in records], [1, 1, 1, 1, 0])
        self.assertEqual(summary["attempts"], 8)
        self.assertEqual(summary["model_responses"], 5)
        self.assertEqual(summary["model_accepts"], 4)
        self.assertEqual(summary["fallbacks"], 1)
        self.assertEqual((summary["new_cells"], summary["replacements"], summary["rejections"]),
                         (1, 1, 3))

        fallback, replacement = records[:2]
        self.assertEqual(fallback["target_cell"], 0)
        self.assertEqual(fallback["parent_id"], first_parent.id)
        self.assertEqual(fallback["parent_genotype"], nas(0))
        self.assertEqual(fallback["parent_hash"], search.genotype_hash(nas(0)))
        self.assertEqual(fallback["destination_cell"], 1)
        self.assertEqual(fallback["descriptors"], (2.0, 0.0))
        self.assertFalse(fallback["destination_prior_occupied"])
        self.assertIsNone(fallback["incumbent_fitness"])
        self.assertEqual(fallback["model_parsed"], {"ops": []})
        self.assertEqual(fallback["generator_used"], "mutation")
        self.assertTrue(fallback["fallback"])
        self.assertEqual(fallback["fitness"], 0.0)
        self.assertEqual(fallback["candidate_before_repair"], nas(2))
        self.assertEqual(fallback["candidate_after_repair"], nas(2))
        self.assertEqual(fallback["candidate_before_repair_hash"], search.genotype_hash(nas(2)))
        self.assertEqual(fallback["candidate_after_repair_hash"], search.genotype_hash(nas(2)))
        self.assertEqual(replacement["parent_id"], fallback["candidate_id"])
        self.assertTrue(replacement["destination_prior_occupied"])
        self.assertEqual(replacement["incumbent_fitness"], 0.0)
        self.assertEqual(replacement["generator_used"], "deepseek")
        self.assertFalse(replacement["fallback"])
        self.assertEqual(state.archive[0], first_parent)
        self.assertEqual(state.archive[1].genotype, nas(3))

    def test_no_model_response_aborts_without_mutation_or_scoring_failed_slot(self):
        task = FixtureNas()
        state = search.initialize(task, 401)
        initial = search.initial_digest(state.archive)
        initial_history = state.history.copy()
        records = []
        responses = iter([result(nas(0)), result(None, attempts=3, responses=0)])

        def propose(_task, _parent, attempt_log):
            response = next(responses)
            for attempt in range(1, response.attempts + 1):
                attempt_log({"attempt": attempt})
            return response

        with self.assertRaises(search.TechnicalAbort) as error:
            search.run_stubbed_arm(task, state, "D-U", propose, records.append, steps=3)
        self.assertEqual(error.exception.step, 2)
        self.assertEqual(error.exception.reason, "no_model_response")
        self.assertEqual(len(task.evaluations), 21)
        self.assertFalse(task.mutations)
        self.assertEqual(search.initial_digest(state.archive), initial)
        self.assertEqual(state.history, initial_history)
        self.assertEqual([row["event"] for row in records],
                         ["attempt", "proposal", "attempt", "attempt", "attempt", "proposal"])
        scored, aborted = (row for row in records if row["event"] == "proposal")
        self.assertEqual(scored["qd_score"], 0.5)
        self.assertEqual(aborted["status"], "technical_abort")
        self.assertEqual(aborted["abort_reason"], "no_model_response")
        self.assertEqual(aborted["attempts"], 3)
        self.assertEqual(aborted["model_responses"], 0)
        self.assertFalse(aborted["fallback"])
        for key in ("candidate_id", "fitness", "qd_score", "coverage", "insertion",
                    "gain_new", "gain_replacement"):
            self.assertIsNone(aborted[key])

    def test_callback_pause_propagates_without_fallback(self):
        task = FixtureNas()
        state = search.initialize(task, 401)

        class ModePause(RuntimeError):
            pass

        def propose(_task, _parent, attempt_log):
            attempt_log({"outcome": "mode_pause"})
            raise ModePause

        records = []
        with self.assertRaises(ModePause):
            search.run_stubbed_arm(task, state, "D-U", propose, records.append, steps=1)
        self.assertFalse(task.mutations)
        self.assertEqual(records, [{"event": "attempt", "task": "nas", "arm": "D-U",
                                    "step": 1, "outcome": "mode_pause"}])

    def test_nas_random_advances_selector_rng_but_ignores_parent_genotype(self):
        task = FixtureNas()
        state = search.initialize(task, 401)
        other_task = FixtureNas()
        other_state = search.initialize(other_task, 401)
        for run_state in (state, other_state):
            run_state.archive[2] = elite(2, 0.25, 1)
        other_state.archive[0] = elite(0, 0.25, 3)
        other_state.archive[2] = elite(2, 0.5, 4)
        replay = deepcopy(state.rng)
        chosen = [0, 2][int(replay.integers(0, 2))]
        expected = nas(int(replay.integers(0, len(OPS))))

        def no_model(_task, _parent, _attempt_log):
            self.fail("R-U must not call the model")

        for run_task, run_state in ((task, state), (other_task, other_state)):
            records = []
            search.run_stubbed_arm(run_task, run_state, "R-U", no_model, records.append, steps=1)
            self.assertEqual(records[0]["target_cell"], chosen)
            self.assertEqual(records[0]["candidate_after_repair"], expected)
            self.assertEqual(records[0]["generator_used"], "random")
            self.assertFalse(run_task.mutations)

    def test_binary_distance_counts_tiles_and_has_no_random_arm(self):
        class FixtureBinary:
            name, resolution = "binary", 10

            def random(self, rng):
                return {"rows": ["0" * 14] * 14}

            def mutate(self, parent, rng):
                parent["rows"][13] = "0" * 13 + "1"
                return parent

            def evaluate(self, genotype):
                opens = sum(row.count("1") for row in genotype["rows"])
                return opens, float(opens), (0.0, opens / 196)

        task = FixtureBinary()
        state = search.initialize(task, 401)
        records = []
        with self.assertRaisesRegex(ValueError, "only on NAS"):
            search.run_stubbed_arm(task, state, "R-U", None, records.append, steps=1)
        model_child = {"rows": ["110" + "0" * 11] + ["0" * 14] * 12 + ["0" * 13 + "1"]}
        search.run_stubbed_arm(task, state, "D-U", lambda *_: result(model_child),
                               records.append, steps=1)
        self.assertEqual(records[0]["hamming_distance"], 3)
        self.assertEqual(records[0]["model_hamming_distance"], 3)
        search.run_stubbed_arm(task, state, "G-M", None, records.append, steps=1)
        self.assertEqual(records[1]["generator_used"], "mutation")
        self.assertEqual(records[1]["hamming_distance"], 1)
        self.assertIsNone(records[1]["model_hamming_distance"])


if __name__ == "__main__":
    unittest.main()
