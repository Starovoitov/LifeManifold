import hashlib
import itertools
import json
import unittest

from worldspace.selector_followup.study3.analysis import (
    ARMS,
    Slot,
    _conditional_signed_rank,
    analyze,
    numerators,
    repeat_counts,
)
from worldspace.selector_followup.study3.prompt import (
    BASE_USER,
    EXPLICIT_GOAL,
    HISTORY_HEADER,
    OPS,
    SYSTEM,
    canonical_id,
    render_user,
)


def decode(code):
    return tuple(OPS[int(digit)] for digit in code)


class PromptTests(unittest.TestCase):
    def test_baseline_matches_frozen_study2_bytes(self):
        self.assertEqual(
            hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest(),
            "373ecefdfb040e7b8a5cbc79ff400522cc509512c68f071209522c066cbe3b00",
        )
        self.assertEqual(
            hashlib.sha256(BASE_USER.encode("utf-8")).hexdigest(),
            "95e192f17552450d616bde1ff7e95fc1bf1b76dcb204d563d4ab56cd7f0ae1e5",
        )

    def test_factors_do_not_modify_the_edit_task_or_each_other(self):
        parent, other = decode("000000"), decode("400000")
        base = render_user(parent, [], goal=False, history=False)
        goal = render_user(parent, [other], goal=True, history=False)
        history = render_user(parent, [other, parent, other], goal=False, history=True)
        both = render_user(parent, [parent, other], goal=True, history=True)
        self.assertEqual(goal, base + "\n" + EXPLICIT_GOAL)
        self.assertEqual(history, base + "\n" + HISTORY_HEADER + '["000000","400000"]\n')
        self.assertEqual(both, goal + history[len(base):])
        self.assertEqual(
            render_user(parent, [other], goal=False, history=False), base
        )

    def test_full_maximal_history_contains_no_extra_fields_or_truncation(self):
        ops = list(itertools.islice(itertools.product(OPS, repeat=6), 220))
        user = render_user(ops[0], ops[:-1], goal=False, history=True)
        seen = json.loads(user.split(HISTORY_HEADER, 1)[1])
        self.assertEqual(seen, sorted(canonical_id(x) for x in ops[:-1]))
        self.assertNotIn(canonical_id(ops[-1]), seen)
        self.assertEqual(len(seen), 219)

    def test_invalid_operation_cannot_be_exposed_as_history(self):
        parent = decode("000000")
        with self.assertRaises(ValueError):
            render_user(parent, [("not-an-op",) + parent[1:]], goal=False, history=True)


class RepeatTests(unittest.TestCase):
    def test_outcome_has_no_lookahead_and_uses_all_slots(self):
        a, b, c, distant = map(decode, ("000000", "100000", "200000", "444444"))
        r = repeat_counts(
            [a] * 20,
            [Slot(b, b), Slot(None, c), Slot(c, c), Slot(a, a), Slot(distant, distant)],
            horizon=5,
        )
        self.assertEqual((r.slots, r.accepted_model, r.exact_model_repeat, r.novel_model), (5, 4, 2, 2))
        self.assertEqual((r.distinct_valid_model, r.near_novel_model, r.fallback), (4, 1, 1))
        self.assertEqual(r.exact_evaluated_repeat, 2)

    def test_fallback_repeat_counts_only_for_evaluated_pipeline(self):
        a = decode("000000")
        r = repeat_counts([a] * 20, [Slot(None, a)], horizon=1)
        self.assertEqual((r.exact_model_repeat, r.exact_evaluated_repeat, r.slots), (0, 1, 1))

    def test_abort_or_nonidentity_is_not_a_valid_complete_trajectory(self):
        a, b = map(decode, ("000000", "100000"))
        for slots, horizon in (([Slot(a, a)], 2), ([Slot(a, b)], 1)):
            with self.assertRaises(ValueError):
                repeat_counts([a] * 20, slots, horizon=horizon)


class AnalysisTests(unittest.TestCase):
    def test_factorial_orientation_and_scaling(self):
        counts = {}
        for g, h, s in ARMS:
            u = s == "U"
            counts[g, h, s] = 100 + 10*g - 20*h + 5*u + 8*g*h + 4*h*u + 2*g*u + 6*g*h*u
        r = analyze({1: counts})
        expected = {"G": 8.25, "H": -6.25, "GH": 5.5, "HS": 3.5, "GS": 2.5, "GHS": 3}
        for term, value in expected.items():
            self.assertEqual(r[term]["mean_pp"], value, term)
            self.assertEqual(r[term]["hodges_lehmann_pp"], value, term)
            self.assertIsNone(r[term]["raw_p"], term)
            self.assertIsNone(r[term]["mean_interval_pp"], term)

    def test_signed_rank_ties_and_zeros_match_explicit_sign_enumeration(self):
        # Absolute ranks for 1, 1, 2, 4 are 1.5, 1.5, 3, 4.
        ranks = [3, 3, 6, 8]
        observed = abs(3 - 3 - 6 - 8)
        possible = [sum(w*s for w, s in zip(ranks, signs, strict=True))
                    for signs in itertools.product([-1, 1], repeat=4)]
        p, rb = _conditional_signed_rank([1, -1, -2, -4, 0])
        self.assertEqual(p, sum(abs(x) >= observed for x in possible) / len(possible))
        self.assertEqual(rb, -0.7)
        self.assertEqual(_conditional_signed_rank([0] * 20), (1.0, None))

    def test_holm_family_uses_only_complete_seed_sets(self):
        counts = {arm: 180 - 20 * arm[1] for arm in ARMS}
        r = analyze(dict.fromkeys(range(20), counts))
        self.assertEqual(r["H"]["mean_pp"], -10.0)
        self.assertEqual(r["H"]["mean_interval_pp"], (-10.0, -10.0))
        self.assertEqual(r["H"]["raw_p"], 2 / (2 ** 20))
        self.assertEqual(r["H"]["holm_p"], 10 / (2 ** 20))
        self.assertEqual(r["GH"]["holm_p"], 1.0)
        self.assertIsNone(r["GHS"]["holm_p"])
        self.assertIsNone(analyze(dict.fromkeys(range(19), counts))["H"]["holm_p"])
        with self.assertRaises(ValueError):
            numerators({(0, 0, "U"): 180})

    def test_dispatch_plan_balances_each_factor_at_each_position(self):
        offsets = [*range(8), *range(8), 0, 3, 5, 6]
        for position in range(8):
            arms = [ARMS[position ^ offset] for offset in offsets]
            self.assertEqual(sum(a[0] for a in arms), 10)
            self.assertEqual(sum(a[1] for a in arms), 10)
            self.assertEqual(sum(a[2] == "U" for a in arms), 10)


if __name__ == "__main__":
    unittest.main()
