"""Synthetic, network-disabled tests of the per-arm Study 3 journal."""

import itertools
import json
import unittest
from copy import deepcopy
from hashlib import sha256
from unittest.mock import patch

from scripts.deepseek_selector_api import CollectionPause, Proposal
from worldspace.selector_followup import search
from worldspace.selector_followup.study3 import prompt
from worldspace.selector_followup.study3.analysis import ARMS, Slot, repeat_counts
from worldspace.selector_followup.study3.trajectory import run_trajectory


def genotype(code):
    return {"ops": [prompt.OPS[int(digit)] for digit in code]}


def ops_of(code):
    return tuple(genotype(code)["ops"])


def code_of(candidate):
    return prompt.canonical_id(tuple(candidate["ops"]))


def accepted(code):
    return Proposal(genotype(code), genotype(code), 1, 1)


class FixtureNas:
    name = "nas"
    resolution = 2

    def __init__(self, draws, scores=None):
        self.draws = iter(draws)
        self.scores = scores or {}
        self.evaluations = []
        self.mutations = []

    def random(self, rng):
        rng.integers(0, 5)  # Match the ownership of a real initialization RNG draw.
        return genotype(next(self.draws))

    def mutate(self, parent, _rng):
        self.mutations.append(code_of(parent))
        parent["ops"][0] = prompt.OPS[2]
        return parent

    def evaluate(self, candidate):
        code = code_of(candidate)
        self.evaluations.append(code)
        cell, fitness = self.scores.get(code, (0, 0.5))
        return cell, fitness, (float(cell), 0.0)


class TrajectoryTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket", side_effect=AssertionError("network disabled")))

    def _run(self, task, state, arm, responses, *, steps=None):
        events, calls = [], []
        responses = iter(responses)

        def propose(name, parent, user_prompt, attempt_emit):
            step = len(calls) + 1
            self.assertEqual(name, task.name)
            self.assertEqual(len(task.evaluations), 20 + step - 1)
            self.assertEqual(
                [row["step"] for row in events if row["event"] == "proposal"],
                list(range(1, step)),
            )
            self.assertEqual(events[-1], {
                "event": "proposal_started", "task": name, "phase": "search",
                "step": step, "arm": list(arm),
                "user_prompt_digest": sha256(user_prompt.encode("utf-8")).hexdigest(),
            })
            calls.append((code_of(parent), user_prompt))
            result = next(responses)
            for attempt in range(1, result.attempts + 1):
                attempt_emit({
                    "attempt": attempt, "event": "ignored", "task": "ignored",
                    "arm": "ignored", "phase": "ignored", "step": -1,
                })
            parent["ops"][0] = prompt.OPS[4]  # The journal/elite must keep the original parent.
            return result

        kwargs = {} if steps is None else {"steps": steps}
        summary = run_trajectory(task, state, arm, propose, events.append, **kwargs)
        self.assertTrue(all(
            (row["task"], row["arm"], row["phase"]) == (task.name, list(arm), "search")
            for row in events
        ))
        proposals = [row for row in events if row["event"] == "proposal"]
        return summary, events, proposals, calls

    def _assert_prompt(self, arm, parent, user_prompt, row, expected_ids):
        goal, history, _ = arm
        ids = sorted(set(expected_ids))
        ids_json = json.dumps(ids, separators=(",", ":"))
        base = prompt.BASE_USER.replace(
            "{parent_json}", json.dumps(genotype(parent), separators=(",", ":"), sort_keys=True)
        )
        expected = base + ("\n" + prompt.EXPLICIT_GOAL if goal else "")
        if history:
            expected += "\n" + prompt.HISTORY_HEADER + ids_json + "\n"
        self.assertEqual(user_prompt, expected)
        self.assertNotIn("history_ids", row)
        self.assertEqual(row["history_size"], len(ids))
        self.assertEqual(row["history_digest"], sha256(ids_json.encode("utf-8")).hexdigest())
        self.assertEqual(row["user_prompt_digest"], sha256(expected.encode("utf-8")).hexdigest())
        self.assertEqual(row["user_prompt_bytes"], len(expected.encode("utf-8")))

    def test_independent_arms_see_only_own_evaluated_prefix(self):
        init = ["000000", "100000"] * 10
        digests = set()
        for i, arm in enumerate(ARMS):
            own_codes = [f"11{i // 5}{i % 5}{suffix}" for suffix in ("00", "01", "02")]
            scores = {"100000": (1, 0.25)}
            with self.subTest(arm=arm):
                task = FixtureNas(init, scores)
                state = search.initialize(task, 401)
                digests.add(search.initial_digest(state.archive))
                state.history.add(search.genotype_hash(genotype("444444")))  # Not an init draw.
                snapshot = deepcopy(state)
                rng = deepcopy(state.rng)
                _, _, rows, calls = self._run(
                    task, state, arm, map(accepted, own_codes), steps=len(own_codes)
                )
                for slot, ((parent, user_prompt), row) in enumerate(zip(calls, rows, strict=True)):
                    target = 1 if arm[2] == "M" else int(rng.integers(0, 2))
                    self.assertEqual(row["target_cell"], target)
                    self.assertEqual(parent, init[target])
                    self._assert_prompt(arm, parent, user_prompt, row, init + own_codes[:slot])
                    self.assertFalse(row["exact_model_repeat"])
                self.assertEqual(state.archive, snapshot.archive)
                self.assertEqual(state.history, snapshot.history)
                self.assertEqual(state.initial_records, snapshot.initial_records)
                self.assertEqual(state.rng.bit_generator.state, snapshot.rng.bit_generator.state)
        self.assertEqual(len(digests), 1)

    def test_default_horizon_carries_all_219_prior_ids_at_last_slot(self):
        codes = ["".join(digits) for digits in itertools.islice(
            itertools.product("43210", repeat=6), 220
        )]
        initial, candidates = codes[:20], codes[20:]
        task = FixtureNas(initial)
        state = search.initialize(task, 401)
        self.assertEqual(len(state.archive), 1)
        arm = (1, 1, "M")
        summary, events, rows, calls = self._run(task, state, arm, map(accepted, candidates))
        self.assertEqual(summary["steps"], 200)
        self.assertEqual(len(calls), 200)
        self.assertEqual(len(rows), 200)
        self.assertEqual(len(events), 600)
        self.assertEqual(task.evaluations, codes)
        for slot, ((parent, user_prompt), row) in enumerate(zip(calls, rows, strict=True)):
            self._assert_prompt(arm, parent, user_prompt, row, codes[:20 + slot])
            self.assertEqual(row["evaluated_canonical_id"], candidates[slot])
            self.assertFalse(row["exact_evaluated_repeat"])
        self.assertEqual(rows[-1]["history_size"], 219)
        self.assertEqual(summary["qd_scores"], [0.5] * 200)
        self.assertEqual(summary["coverages"], [1] * 200)

    def test_exact_acceptance_fallback_and_rejected_proposals_are_auditable(self):
        initial = ["000000", "100000"] * 10
        task = FixtureNas(initial, {
            "100000": (0, 0.25),
            "200000": (1, 0.25),
            "300000": (1, 0.75),
            "400000": (1, 0.7),
        })
        state = search.initialize(task, 401)
        self.assertEqual(state.initial_records[1]["insertion"], "rejected")
        self.assertEqual(len(state.archive), 1)
        evaluated = ["100000", "200000", "200000", "300000", "400000", "400000", "200000"]
        # A schema-invalid reply may retain a sanitized parsed ops array for audit.
        # Its genotype is not an evaluation and must not enter any later prompt.
        invalid = Proposal(None, genotype("333333"), 3, 1)
        responses = [accepted(code) if i not in (1, 6) else invalid
                     for i, code in enumerate(evaluated)]
        arm = (0, 1, "M")
        summary, events, rows, calls = self._run(
            task, state, arm, responses, steps=len(responses)
        )

        self.assertEqual(task.evaluations[20:], evaluated)
        self.assertEqual(task.mutations, ["000000", "000000"])
        self.assertEqual([r["insertion"] for r in rows], [
            "rejected", "new_cell", "rejected", "replacement", "rejected", "rejected", "rejected",
        ])
        self.assertEqual([r["generator_used"] for r in rows], [
            "deepseek", "mutation", "deepseek", "deepseek", "deepseek", "deepseek", "mutation",
        ])
        self.assertEqual([r["exact_model_repeat"] for r in rows],
                         [True, False, True, False, False, True, False])
        self.assertEqual([r["exact_evaluated_repeat"] for r in rows],
                         [True, False, True, False, False, True, True])
        self.assertEqual([r["repeated_candidate"] for r in rows],
                         [r["exact_evaluated_repeat"] for r in rows])
        for slot, ((parent, user_prompt), row) in enumerate(zip(calls, rows, strict=True)):
            code = evaluated[slot]
            self._assert_prompt(arm, parent, user_prompt, row, initial + evaluated[:slot])
            self.assertEqual(row["parent_genotype"], genotype(parent))
            self.assertEqual(row["parent_hash"], search.genotype_hash(genotype(parent)))
            self.assertEqual(row["evaluated_canonical_id"], code)
            for phase in ("before", "after"):
                field = f"candidate_{phase}_repair"
                self.assertEqual(row[field], genotype(code))
                self.assertEqual(row[f"{field}_hash"], search.genotype_hash(genotype(code)))
            self.assertEqual(row["model_canonical_id"], None if row["fallback"] else code)
        self.assertIsNone(rows[1]["model_parsed"])
        self.assertIsNone(rows[1]["invalid_ops_sha256"])
        self.assertEqual(rows[2]["model_hamming_distance"], 0)  # Identical parent still evaluated.
        self.assertEqual(rows[3]["parent_id"], rows[1]["candidate_id"])
        self.assertEqual(rows[3]["incumbent_fitness"], 0.25)
        self.assertEqual(rows[3]["gain_replacement"], 0.5)
        self.assertEqual(summary["initial_qd_score"], 0.5)
        self.assertEqual(summary["initial_coverage"], 1)
        self.assertEqual(summary["qd_scores"], [0.5, 0.75, 0.75, 1.25, 1.25, 1.25, 1.25])
        self.assertEqual(summary["coverages"], [1, 2, 2, 2, 2, 2, 2])
        keys = (
            "attempts", "model_responses", "model_accepts", "fallbacks",
            "new_cells", "replacements", "rejections",
        )
        self.assertEqual([summary[key] for key in keys], [11, 7, 5, 2, 1, 1, 5])
        self.assertEqual(
            [(r["step"], r["event"], r.get("attempt")) for r in events],
            [marker for r in rows for marker in [
                (r["step"], "proposal_started", None),
                *((r["step"], "attempt", n) for n in range(1, r["attempts"] + 1)),
                (r["step"], "proposal", None),
            ]],
        )

        slots = [Slot(None if r["fallback"] else ops_of(code), ops_of(code))
                 for r, code in zip(rows, evaluated, strict=True)]
        counts = repeat_counts(list(map(ops_of, initial)), slots, horizon=len(slots))
        self.assertEqual(counts.exact_model_repeat, sum(r["exact_model_repeat"] for r in rows))
        self.assertEqual(counts.exact_evaluated_repeat, sum(r["exact_evaluated_repeat"] for r in rows))

    def test_invalid_ops_diagnostics_keep_only_candidate_shaped_signatures(self):
        unknown = "arbitrary string not in the operation vocabulary"
        invalid = [
            {"ops": ["none"]},
            {"ops": ["none"] * 5 + [unknown]},
            {"ops": [unknown, 42]},
            {"ops": [unknown], "unexpected": unknown},
            {"text": unknown},
        ]
        sigs = [
            sha256(json.dumps(parsed["ops"], separators=(",", ":")).encode("utf-8")).hexdigest()
            for parsed in invalid[:2]
        ]
        task = FixtureNas(["000000"] * 20)
        state = search.initialize(task, 401)
        results = iter(invalid)
        rows = []

        def propose(_task, _parent, _prompt, log):
            parsed = next(results)
            log({"attempt": 1, "invalid_ops_sha256": sigs[0] if parsed == invalid[0] else None})
            return Proposal(None, parsed, 1, 1)

        run_trajectory(task, state, (0, 0, "M"), propose, rows.append, steps=len(invalid))
        attempts, proposals = rows[1::3], rows[2::3]
        self.assertEqual(attempts[0]["invalid_ops_sha256"], sigs[0])
        self.assertEqual([r["invalid_ops_sha256"] for r in proposals], [*sigs, None, None, None])
        self.assertTrue(all(r["model_parsed"] is None for r in proposals))
        self.assertNotIn(unknown, json.dumps(rows))

    def test_no_model_response_journals_abort_without_mutating_or_scoring(self):
        task = FixtureNas(["000000"] * 20)
        state = search.initialize(task, 401)
        events = []
        replies = iter([accepted("100000"), Proposal(None, None, 3, 0)])

        def propose(_task, _parent, _prompt, log):
            result = next(replies)
            for attempt in range(1, result.attempts + 1):
                log({"attempt": attempt})
            return result

        with self.assertRaises(search.TechnicalAbort) as error:
            run_trajectory(task, state, (0, 1, "U"), propose, events.append)
        self.assertEqual((error.exception.step, error.exception.reason), (2, "no_model_response"))
        self.assertEqual(task.evaluations[20:], ["100000"])
        self.assertEqual(task.mutations, [])
        self.assertEqual([(r["step"], r["event"]) for r in events], [
            (1, "proposal_started"), (1, "attempt"), (1, "proposal"),
            (2, "proposal_started"), (2, "attempt"), (2, "attempt"), (2, "attempt"),
            (2, "proposal"),
        ])
        abort = events[-1]
        self.assertEqual((abort["status"], abort["abort_reason"]),
                         ("technical_abort", "no_model_response"))
        self.assertEqual(abort["history_size"], 2)
        self.assertEqual(abort["history_digest"], sha256(b'["000000","100000"]').hexdigest())
        self.assertFalse(abort["fallback"])
        self.assertFalse(abort["exact_model_repeat"])
        for field in ("candidate_id", "evaluated_canonical_id", "exact_evaluated_repeat",
                      "insertion", "qd_score", "coverage"):
            self.assertIsNone(abort[field])

    def test_collection_wide_and_infrastructure_errors_propagate(self):
        pause = CollectionPause("backend changed")
        write_error = OSError("journal unavailable")
        evaluator_error = OSError("evaluator unavailable")
        for failure, expected_events in (
            (pause, ["proposal_started", "attempt"]),
            (write_error, []),
            (evaluator_error, ["proposal_started", "attempt"]),
        ):
            with self.subTest(failure=failure):
                events = []
                task = FixtureNas(["000000"] * 20)
                state = search.initialize(task, 401)

                def propose(_task, _parent, _prompt, log):
                    self.assertIsNot(failure, write_error)  # No request if intent could not persist.
                    log({"attempt": 1})
                    if failure is pause:
                        raise pause
                    return accepted("100000")

                def emit(record):
                    if failure is write_error:
                        raise write_error
                    events.append(record)

                evaluator = patch.object(
                    task, "evaluate", wraps=task.evaluate,
                    side_effect=evaluator_error if failure is evaluator_error else None,
                )
                with evaluator, self.assertRaises(type(failure)) as caught:
                    run_trajectory(task, state, (1, 0, "M"), propose, emit)
                self.assertIs(caught.exception, failure)
                self.assertEqual(len(task.evaluations), 20)
                self.assertEqual(task.mutations, [])
                self.assertEqual([r["event"] for r in events], expected_events)


if __name__ == "__main__":
    unittest.main()
