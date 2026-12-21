"""Local, frozen task adapters for the v4 selector follow-up."""

from __future__ import annotations

import hashlib
import json
import math
from importlib.metadata import distribution
from pathlib import Path
from typing import Protocol

import numpy as np

from worldspace.nas201.archive import Nas201Archive
from worldspace.nas201.descriptors import Nas201BinEdges, load_frozen_bin_edges
from worldspace.nas201.emitters import mutate_one_edge, random_spec
from worldspace.nas201.evaluation import evaluate_spec
from worldspace.nas201.spec import Nas201Spec
from worldspace.nas201.table import CompactNas201Table
from worldspace.pcg.env import PINNED_COMMIT, PINNED_VERSION

Genotype = dict[str, object]
Descriptors = tuple[float, float]
Evaluation = tuple[int, float, Descriptors]

_NAS_TABLE_SHA256 = "6a0d9d1acd6aa939991af757082fdf188156b065fb96c267bbe70ca7f1b5f411"
_NAS_EDGES = Nas201BinEdges(
    resolution=20,
    log_params_min=-1.1348604774700697,
    log_params_max=0.18513004537775413,
    log_flops_min=0.8911498204596081,
    log_flops_max=2.3426588925118965,
    n_architectures=15_625,
    source_sha256="7ecc7932fabec6b80551e07b845346de99d83c673f67a1891d619576b3fa053c",
)
_BINARY_SIZE = 14
_BINARY_AREA = _BINARY_SIZE**2
_BINARY_RESOLUTION = 10
_BINARY_PATH_MAX = math.log1p(_BINARY_AREA)


class TaskAdapter(Protocol):
    name: str
    resolution: int

    def random(self, rng: np.random.Generator) -> Genotype: ...
    def mutate(self, parent: Genotype, rng: np.random.Generator) -> Genotype: ...
    def evaluate(self, genotype: Genotype) -> Evaluation: ...


def load_tasks(nas_table: Path, nas_grid: Path) -> dict[str, TaskAdapter]:
    """Load both adapters; the compact NAS JSONL requires its sibling .meta.json."""
    edges = load_frozen_bin_edges(nas_grid)
    if edges != _NAS_EDGES:
        raise ValueError(f"{nas_grid}: does not match the v4 frozen NAS grid")
    with nas_table.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != _NAS_TABLE_SHA256:
        raise ValueError(f"{nas_table}: does not match the v4 compact NAS table SHA-256")
    table = CompactNas201Table.from_jsonl(nas_table, nas_table.with_suffix(".meta.json"))
    if (
        len(table) != edges.n_architectures
        or table.meta.source_sha256 != edges.source_sha256
        or table.meta.fitness_scale != "percent"
    ):
        raise ValueError("compact NAS metadata does not match the v4 search contract")
    return {"nas": _NasTask(table, edges), "binary": _BinaryTask()}


def _nas_spec(genotype: Genotype) -> Nas201Spec:
    if not isinstance(genotype, dict) or not isinstance(genotype.get("ops"), list):
        raise ValueError("NAS genotype must be an object with an ops array")
    return Nas201Spec.model_validate(genotype)


class _NasTask:
    name = "nas"

    def __init__(self, table: CompactNas201Table, edges: Nas201BinEdges) -> None:
        self._table = table
        self._edges = edges
        self._grid = Nas201Archive(edges)
        self.resolution = edges.resolution

    def random(self, rng: np.random.Generator) -> Genotype:
        return random_spec(rng).to_json_dict()

    def mutate(self, parent: Genotype, rng: np.random.Generator) -> Genotype:
        return mutate_one_edge(_nas_spec(parent), rng).to_json_dict()

    def evaluate(self, genotype: Genotype) -> Evaluation:
        spec = _nas_spec(genotype)
        result = evaluate_spec(spec, self._table, self._edges)
        if result.bin is None or result.fitness is None or result.measures is None:
            raise RuntimeError(f"frozen NAS table lookup failed for {spec.arch_str}")
        return self._grid.cell_id_from_bin(result.bin), result.fitness, result.measures


def binary_bin(descr: Descriptors) -> tuple[int, int]:
    """Bin Binary's (log1p(path), open fraction), in that axis order."""
    path, open_fraction = descr

    def axis(unit: float) -> int:
        return min(_BINARY_RESOLUTION - 1, max(0, math.floor(unit * _BINARY_RESOLUTION)))

    return axis(path / _BINARY_PATH_MAX), axis(open_fraction)


def _binary_rows(genotype: Genotype) -> list[str]:
    rows = genotype.get("rows") if isinstance(genotype, dict) else None
    if (
        not isinstance(rows, list)
        or set(genotype) != {"rows"}
        or len(rows) != _BINARY_SIZE
        or any(
            not isinstance(row, str)
            or len(row) != _BINARY_SIZE
            or not set(row) <= {"0", "1"}
            for row in rows
        )
    ):
        raise ValueError("Binary genotype must contain only rows: 14 strings of 14 bits")
    return rows


class _BinaryTask:
    name = "binary"
    resolution = _BINARY_RESOLUTION

    def __init__(self) -> None:
        pcg = distribution("pcg-benchmark")
        provenance = json.loads(pcg.read_text("direct_url.json") or "{}")
        if (
            pcg.version != PINNED_VERSION
            or provenance.get("vcs_info", {}).get("commit_id") != PINNED_COMMIT
        ):
            raise RuntimeError(
                f"install PCG Benchmark {PINNED_VERSION} at {PINNED_COMMIT}"
            )
        from pcg_benchmark.probs.binary import PROBLEMS

        problem, kwargs = PROBLEMS["binary-v0"]
        self._problem = problem(**kwargs)

    def random(self, rng: np.random.Generator) -> Genotype:
        grid = rng.integers(0, 2, size=(_BINARY_SIZE, _BINARY_SIZE), dtype=np.int64)
        return {"rows": ["".join(map(str, row)) for row in grid.tolist()]}

    def mutate(self, parent: Genotype, rng: np.random.Generator) -> Genotype:
        rows = _binary_rows(parent).copy()
        i, j = divmod(int(rng.integers(0, _BINARY_AREA)), _BINARY_SIZE)
        row = rows[i]
        bit = "0" if row[j] == "1" else "1"
        rows[i] = row[:j] + bit + row[j + 1 :]
        return {"rows": rows}

    def evaluate(self, genotype: Genotype) -> Evaluation:
        rows = _binary_rows(genotype)
        grid = np.array([[int(bit) for bit in row] for row in rows], dtype=np.int64)
        info = self._problem.info(grid)
        fitness = float(self._problem.quality(info))
        open_tiles = int(np.count_nonzero(grid))
        measures = (math.log1p(info["path"]), open_tiles / _BINARY_AREA)
        row, column = binary_bin(measures)
        return row * self.resolution + column, fitness, measures


def binary_fixtures() -> dict[str, Genotype]:
    """Return fresh copies of the six fixed v4 Binary geometry checks."""
    wall = "0" * _BINARY_SIZE
    open_row = "1" * _BINARY_SIZE
    left = "1" + wall[1:]
    right = wall[:-1] + "1"
    return {
        "all_walls": {"rows": [wall] * _BINARY_SIZE},
        "all_open": {"rows": [open_row] * _BINARY_SIZE},
        "lone_open": {"rows": [left] + [wall] * (_BINARY_SIZE - 1)},
        "checkerboard": {
            "rows": [
                "".join("1" if (i + j) % 2 == 0 else "0" for j in range(_BINARY_SIZE))
                for i in range(_BINARY_SIZE)
            ]
        },
        "first_row": {"rows": [open_row] + [wall] * (_BINARY_SIZE - 1)},
        "serpentine": {
            "rows": [
                wall if i == 13 else (open_row, right, open_row, left)[i % 4]
                for i in range(_BINARY_SIZE)
            ]
        },
    }
