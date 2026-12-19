import unittest

from scripts import confirmatory_inference as inference


class ConfirmatoryInferenceTest(unittest.TestCase):
    def test_pairs_by_seed_and_rejects_missing_seeds(self):
        arms = {"left": {2: 10, 1: 20}, "right": {1: 1, 2: 2}}
        self.assertEqual(inference.paired_differences(arms, "left", "right", {1, 2}), [19, 8])
        with self.assertRaisesRegex(ValueError, "paired seed set"):
            inference.paired_differences(arms, "left", "right", {1})

    def test_signed_rank_all_zero_and_exact_tail(self):
        self.assertEqual(inference.signed_rank([0.0] * 20), 1.0)
        self.assertEqual(inference.signed_rank(list(range(1, 21))), 2**-19)

    def test_holm_steps_are_monotonic_and_strict_at_alpha(self):
        adjusted = inference.holm_adjust({"later": 0.03, "first": 0.025})
        self.assertEqual(adjusted, {"first": 0.05, "later": 0.05})
        self.assertFalse(any(value < inference.ALPHA for value in adjusted.values()))
        self.assertEqual(inference.holm_adjust({"singleton": 0.019}), {"singleton": 0.019})

    def test_frozen_value_mismatch_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "frozen p"):
            inference.verify_p_value(0.01923370361328125, 0.019, context="F-C-pcg/allocation")
