import unittest

from scripts import review_trace_diagnostics as diagnostics


def fixture():
    rows = []
    floor = diagnostics.FLOOR
    for proposal in range(1, floor + diagnostics.HORIZON + 1):
        filled = 1 if proposal <= floor + 1 else 2
        if proposal < floor:
            score = 0.25
        elif proposal == floor:
            score = 0.5
        elif proposal == floor + 1:
            score = 0.75
        elif proposal == floor + 2:
            score = 1.0
        else:
            score = 1.0 + diagnostics.QD_TOLERANCE / 2 + (
                0.125 if proposal >= floor + 4 else 0
            )
        rows.append({
            "proposals": proposal,
            "evaluations": proposal,
            "filled_cells": filled,
            "coverage": filled / 10,
            "qd_score": score,
            "mean_best_fitness": score / filled,
            "llm_calls_completed": int(proposal > floor),
        })
    summary = {
        **rows[-1],
        "n_cells": 10,
        "floor_random": floor,
        "search_horizon": diagnostics.HORIZON,
        "qd_score_anytime_auc": diagnostics.resource.search_curve_auc(
            [row["qd_score"] for row in rows], floor
        ),
    }
    return rows, summary


class ReviewTraceDiagnosticsTest(unittest.TestCase):
    def test_auc_excludes_floor_but_improvements_start_from_last_floor_state(self):
        rows, summary = fixture()
        metrics = diagnostics.trace_metrics(rows, summary, context="fixture")
        self.assertAlmostEqual(metrics["occupied_cell_auc"], 2 - 0.5 / (diagnostics.HORIZON - 1))
        # Includes the first search proposal; excludes the floor, a new cell,
        # a sub-tolerance gain, and all later same-score proposals.
        self.assertEqual(metrics["improvements"], 2)
        self.assertAlmostEqual(metrics["qd_gain"], 0.375)

    def test_rejects_invalid_trace_steps(self):
        floor = diagnostics.FLOOR
        for index, edits in (
            (floor, {"evaluations": floor}),
            (floor, {"llm_calls_completed": 2}),
            (floor - 1, {"llm_calls_completed": 1}),
            (floor, {"filled_cells": 0, "coverage": 0, "qd_score": 0, "mean_best_fitness": None}),
            (floor, {"qd_score": 0.1, "mean_best_fitness": 0.1}),
        ):
            with self.subTest(index=index, edits=edits):
                rows, summary = fixture()
                rows[index].update(edits)
                with self.assertRaisesRegex(ValueError, "invalid trace at proposal"):
                    diagnostics.trace_metrics(rows, summary, context="fixture")

    def test_rejects_summary_mismatch(self):
        rows, summary = fixture()
        summary["qd_score_anytime_auc"] += 0.1
        with self.assertRaisesRegex(ValueError, "trace differs from frozen summary"):
            diagnostics.trace_metrics(rows, summary, context="fixture")
