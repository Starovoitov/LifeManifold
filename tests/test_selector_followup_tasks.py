"""Fixture-only tests of the v4 NAS and Binary adapters."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from worldspace.nas201.emitters import mutate_one_edge, random_spec
from worldspace.nas201.spec import Nas201Spec
from worldspace.selector_followup.tasks import binary_bin, binary_fixtures, load_tasks

_NAS_ROOT = (
    Path(__file__).resolve().parents[1] / "artifacts" / "controlled_attribution" / "nas201"
)
_NAS_TABLE = _NAS_ROOT / "nas201_compact_cifar10_valid.jsonl"
_NAS_GRID = _NAS_ROOT / "nas201_bin_edges.json"


class TestSelectorFollowupTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = load_tasks(_NAS_TABLE, _NAS_GRID)

    def test_nas_evaluates_frozen_validation_row(self) -> None:
        self.assertEqual(set(self.tasks), {"nas", "binary"})
        nas = self.tasks["nas"]
        self.assertEqual((nas.name, nas.resolution), ("nas", 20))
        # Architecture 0 has different axis bins, so swapping them changes the ID.
        genotype = {
            "ops": [
                "avg_pool_3x3", "nor_conv_1x1", "skip_connect",
                "nor_conv_1x1", "skip_connect", "skip_connect",
            ]
        }
        self.assertEqual(
            nas.evaluate(genotype),
            (64, 81.98266665690103, (math.log10(0.129306), math.log10(15.64737))),
        )

    def test_nas_uses_native_rng_and_single_edge_mutation(self) -> None:
        nas = self.tasks["nas"]
        actual_rng = np.random.default_rng(42)
        native_rng = np.random.default_rng(42)
        self.assertEqual(nas.random(actual_rng), random_spec(native_rng).to_json_dict())
        parent = Nas201Spec(ops=("none",) * 6)
        original = parent.to_json_dict()
        child = nas.mutate(original, actual_rng)
        self.assertEqual(child, mutate_one_edge(parent, native_rng).to_json_dict())
        self.assertEqual(child["ops"].count("none"), 5)
        self.assertEqual(original, parent.to_json_dict())
        self.assertEqual(actual_rng.integers(10_000), native_rng.integers(10_000))

    def test_nas_rejects_noncanonical_genotypes(self) -> None:
        nas = self.tasks["nas"]
        for genotype in (
            {"ops": ["none"] * 6, "extra": 0},
            {"ops": ["none"] * 5},
            {"ops": ["unknown"] * 6},
        ):
            with self.subTest(genotype=genotype), self.assertRaises(ValueError):
                nas.evaluate(genotype)

    def test_rejects_different_nas_grid_or_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "changed.json"
            payload = json.loads(_NAS_GRID.read_text(encoding="utf-8"))
            payload["log_params_max"] += 0.001
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen NAS grid"):
                load_tasks(_NAS_TABLE, path)
            with self.assertRaisesRegex(ValueError, "compact NAS table SHA-256"):
                load_tasks(path, _NAS_GRID)

    def test_binary_fixed_geometry_and_native_quality(self) -> None:
        from pcg_benchmark.probs.binary import BinaryProblem

        binary = self.tasks["binary"]
        self.assertEqual((binary.name, binary.resolution), ("binary", 10))
        benchmark = BinaryProblem(width=14, height=14)
        cases = {
            "all_walls": (0, 0),
            "all_open": (196, 69),
            "lone_open": (1, 0),
            "checkerboard": (98, 5),
            "first_row": (14, 40),
            "serpentine": (104, 85),
        }
        fixtures = binary_fixtures()
        self.assertEqual(set(fixtures), set(cases))
        for name, (open_tiles, expected_cell) in cases.items():
            with self.subTest(name=name):
                genotype = fixtures[name]
                grid = np.array(
                    [list(row) for row in genotype["rows"]], dtype=np.int64
                )
                self.assertEqual(grid.shape, (14, 14))
                self.assertEqual(grid.sum(), open_tiles)
                expected_open = {
                    (i, j)
                    for i in range(14)
                    for j in range(14)
                    if name == "all_open"
                    or (name == "lone_open" and i == j == 0)
                    or (name == "checkerboard" and (i + j) % 2 == 0)
                    or (name == "first_row" and i == 0)
                    or (
                        name == "serpentine"
                        and i < 13
                        and (i % 2 == 0 or j == (13 if i % 4 == 1 else 0))
                    )
                }
                self.assertEqual(set(zip(*grid.nonzero())), expected_open)
                cell, fitness, (log_path, open_fraction) = binary.evaluate(genotype)
                self.assertEqual(cell, expected_cell)
                self.assertTrue(math.isfinite(fitness) and 0 <= fitness <= 1)
                info = benchmark.info(grid)
                self.assertEqual(fitness, benchmark.quality(info))
                self.assertEqual(log_path, math.log1p(info["path"]))
                self.assertLessEqual(log_path, math.log1p(max(0, open_tiles - 1)))
                if open_tiles <= 1:
                    self.assertEqual(log_path, 0)
                self.assertEqual(open_fraction, open_tiles / 196)

    def test_binary_bin_floors_and_clamps_both_axes(self) -> None:
        max_path = math.log1p(196)
        self.assertEqual(binary_bin((0, 0)), (0, 0))
        self.assertEqual(binary_bin((max_path, 1)), (9, 9))
        self.assertEqual(binary_bin((-1, 2)), (0, 9))
        self.assertEqual(binary_bin((max_path + 1, -1)), (9, 0))
        self.assertEqual(binary_bin((0.39 * max_path, 0.79)), (3, 7))
        self.assertEqual(binary_bin((0.41 * max_path, 0.81)), (4, 8))

    def test_binary_rng_draw_and_flat_single_bit_mutation(self) -> None:
        binary = self.tasks["binary"]
        actual_rng = np.random.default_rng(42)
        expected_rng = np.random.default_rng(42)
        expected_grid = expected_rng.integers(0, 2, size=(14, 14), dtype=np.int64)
        expected_rows = ["".join(str(bit) for bit in row) for row in expected_grid]
        self.assertEqual(binary.random(actual_rng), {"rows": expected_rows})
        parent = binary_fixtures()["checkerboard"]
        child = binary.mutate(parent, actual_rng)
        expected_flat = int(expected_rng.integers(0, 196))
        before = "".join(parent["rows"])
        after = "".join(child["rows"])
        self.assertEqual(
            [i for i in range(196) if before[i] != after[i]], [expected_flat]
        )
        self.assertEqual(parent, binary_fixtures()["checkerboard"])
        self.assertEqual(actual_rng.integers(10_000), expected_rng.integers(10_000))

    def test_binary_rejects_noncanonical_genotypes(self) -> None:
        binary = self.tasks["binary"]
        for genotype in (
            {"rows": ["0" * 14] * 14, "extra": 0},
            {"rows": ["0" * 14] * 13},
            {"rows": ["0" * 13] * 14},
            {"rows": ["2" * 14] * 14},
            {"rows": [[0] * 14] * 14},
        ):
            with self.subTest(genotype=genotype), self.assertRaises(ValueError):
                binary.evaluate(genotype)


if __name__ == "__main__":
    unittest.main()
