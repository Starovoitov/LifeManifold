import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import archive_diagnostics as diagnostics
from scripts import confirmatory_descriptives as report


def write_trace(directory, rows):
    directory.mkdir(exist_ok=True)
    (directory / "archive_trace.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


class ArchiveDiagnosticsTest(unittest.TestCase):
    def test_seed_order_checked_before_decomposition(self):
        traces = np.array([[[2, 1, 2], [6, 2, 3]], [[5, 1, 5], [12, 2, 6]]])
        left = ((1, 2), traces)
        right = ((2, 1), traces[::-1])
        with self.assertRaisesRegex(ValueError, "generator: seed order differs"):
            diagnostics.split_archive_difference(left, right, contrast="generator")

    def test_aliases_are_validated_even_for_unused_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                dict(proposals=n, qd_score=2, filled_cells=1, mean_best_fitness=2, llm_calls_completed=n - 1)
                for n in (1, 2, 3)
            ]
            summary = dict(
                seed=1, floor_random=1, search_horizon=2, qd_score_anytime_auc=2,
                **{field: rows[-1][field] for field in diagnostics.TRACE_FIELDS},
            )
            runs = {}
            for arm in (report.REFERENCE, "B-llm", "C-static"):
                write_trace(root / arm, rows)
                runs[arm] = [(root / arm, summary)]
            data = diagnostics.read_archive_traces(runs)
            self.assertIs(data[report.REFERENCE], data["B-llm"])
            self.assertIs(data[report.REFERENCE], data["C-static"])
            rows[1]["llm_calls_completed"] = 0
            write_trace(root / "C-static", rows)
            with self.assertRaisesRegex(ValueError, "C-static: trace differs.*seed 1"):
                diagnostics.read_archive_traces(runs)

    def test_repair_and_playability_subtract_matched_floor_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            rows = [{"proposals": 1}, {"proposals": 2}]
            write_trace(directory, rows)
            summary = {
                "seed": 1, "initial_archive_hash": "hash", "floor_random": 2,
                "repair": "structural_counts", "proposals": 5, "valid_proposals": 5,
                "playable": 3, "mean_tiles_changed_by_repair": 11 / 5,
            }
            floor = {
                "archive_hash": "hash", "repair": "structural_counts",
                "playable": 1, "tiles_changed": 8, "rows": rows,
            }
            result = diagnostics.subtract_sokoban_initializations([(directory, summary)], {1: floor})
            self.assertEqual(result, {
                "mean_tiles_changed_by_repair": 1, "tiles_changed_by_repair": 3,
                "playable_proposals": 2, "total_proposals": 3,
            })
            summary["playable"] = 0
            with self.assertRaisesRegex(ValueError, "Invalid search counters"):
                diagnostics.subtract_sokoban_initializations([(directory, summary)], {1: floor})


if __name__ == "__main__":
    unittest.main()
