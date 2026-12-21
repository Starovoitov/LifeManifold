"""Offline search and archive primitives for the v4 selector follow-up."""

from __future__ import annotations

import hashlib
import json
import math
import operator
from collections import Counter
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol, cast

import numpy as np

Genotype = dict[str, object]
Record = dict[str, Any]
Emit = Callable[[Record], None]
INITIAL_PROPOSALS = 20
ARMS = {
    "D-U": ("uniform", "deepseek"),
    "D-M": ("minimum", "deepseek"),
    "G-U": ("uniform", "mutation"),
    "G-M": ("minimum", "mutation"),
    "R-U": ("uniform", "random"),
}


class Task(Protocol):
    name: str
    resolution: int

    def random(self, rng: np.random.Generator) -> Genotype: ...
    def mutate(self, parent: Genotype, rng: np.random.Generator) -> Genotype: ...
    def evaluate(self, genotype: Genotype) -> tuple[int, float, tuple[float, float]]: ...


class ProposalResult(Protocol):
    @property
    def candidate(self) -> Genotype | None: ...

    @property
    def parsed(self) -> Any: ...

    @property
    def attempts(self) -> int: ...

    @property
    def model_responses(self) -> int: ...


@dataclass(frozen=True)
class Elite:
    genotype: Genotype
    fitness: float
    cell: int
    descriptors: tuple[float, float]
    id: str


@dataclass
class State:
    archive: dict[int, Elite]
    rng: np.random.Generator
    history: set[str]
    initial_records: list[Record]


class TechnicalAbort(RuntimeError):
    """A search slot never received a model response."""

    def __init__(self, step: int):
        self.reason = "no_model_response"
        self.step = step
        super().__init__(f"{self.reason} at search step {step}")


def _digest(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def genotype_hash(genotype: Genotype) -> str:
    return _digest(genotype)


def initial_digest(archive: Mapping[int, Elite]) -> str:
    """Digest only cell, genotype, and fitness, sorted by cell index."""
    return _digest([
        {"cell": cell, "genotype": archive[cell].genotype, "fitness": archive[cell].fitness}
        for cell in sorted(archive)
    ])


def neighbors(cell: int, resolution: int) -> tuple[int, ...]:
    """In-bounds orthogonal neighbors in a square, row-major archive."""
    if not 0 <= cell < resolution**2 or resolution <= 0:
        raise ValueError(f"cell {cell} outside resolution-{resolution} archive")
    row, col = divmod(cell, resolution)
    return tuple(
        r * resolution + c
        for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
        if 0 <= r < resolution and 0 <= c < resolution
    )


def eligible_cells(archive: Mapping[int, Elite], resolution: int) -> list[int]:
    """Return the sorted frontier, or the sorted occupied cells if there is none."""
    occupied = sorted(archive)
    frontier = [
        cell for cell in occupied
        if any(neighbor not in archive for neighbor in neighbors(cell, resolution))
    ]
    return frontier or occupied


def select_parent(
    archive: Mapping[int, Elite], resolution: int, selector: str, rng: np.random.Generator
) -> Elite:
    cells = eligible_cells(archive, resolution)
    if not cells:
        raise ValueError("search requires an occupied archive")
    if selector == "uniform":
        cell = cells[int(rng.integers(0, len(cells)))]
    elif selector == "minimum":
        cell = min(cells, key=lambda cell: (archive[cell].fitness, cell))
    else:
        raise ValueError(f"unknown selector {selector!r}")
    return archive[cell]


def insert_elite(archive: dict[int, Elite], elite: Elite) -> str:
    """Classify by prior occupancy, and never replace on a tie."""
    incumbent = archive.get(elite.cell)
    if incumbent is not None and elite.fitness <= incumbent.fitness:
        return "rejected"
    archive[elite.cell] = elite
    return "new_cell" if incumbent is None else "replacement"


def _qd_score(archive: Mapping[int, Elite]) -> float:
    return math.fsum(elite.fitness for elite in archive.values())


def _distance(parent: Genotype, candidate: Genotype) -> int:
    if "ops" in parent:
        left, right = cast(list[str], parent["ops"]), cast(list[str], candidate["ops"])
        return sum(a != b for a, b in zip(left, right, strict=True))
    left_rows = cast(list[str], parent["rows"])
    right_rows = cast(list[str], candidate["rows"])
    return sum(
        a != b
        for left, right in zip(left_rows, right_rows, strict=True)
        for a, b in zip(left, right, strict=True)
    )


def _record(task: Task, arm: str | None, phase: str, step: int, parent: Elite | None) -> Record:
    parent_genotype = deepcopy(parent.genotype) if parent is not None else None
    return {
        "event": "proposal",
        "task": task.name,
        "arm": arm,
        "phase": phase,
        "step": step,
        "target_cell": parent.cell if parent is not None else None,
        "parent_id": parent.id if parent is not None else None,
        "parent_genotype": parent_genotype,
        "parent_hash": genotype_hash(parent_genotype) if parent_genotype is not None else None,
        "fallback": False,
        "attempts": 0,
        "model_responses": 0,
        "model_parsed": None,
        "generator_used": None,
        "candidate_id": None,
        "candidate_before_repair": None,
        "candidate_before_repair_hash": None,
        "candidate_after_repair": None,
        "candidate_after_repair_hash": None,
        "fitness": None,
        "descriptors": None,
        "destination_cell": None,
        "destination_prior_occupied": None,
        "incumbent_fitness": None,
        "insertion": None,
        "repeated_candidate": None,
        "hamming_distance": None,
        "model_hamming_distance": None,
        "qd_score": None,
        "coverage": None,
        "gain_new": None,
        "gain_replacement": None,
        "status": None,
    }


def _evaluate(
    task: Task, state: State, candidate: Genotype, generator: str, record: Record
) -> None:
    # Repair is identity for both tasks. Keep the logged snapshots independent
    # of each other and of the archive's owned genotype.
    genotype = deepcopy(candidate)
    digest = genotype_hash(genotype)
    parent = record["parent_genotype"]
    distance = _distance(parent, genotype) if parent is not None else None
    cell, fitness, (x, y) = task.evaluate(deepcopy(genotype))
    cell = operator.index(cell)
    fitness, x, y = float(fitness), float(x), float(y)
    if not 0 <= cell < task.resolution**2:
        raise ValueError(f"evaluator returned out-of-bounds destination cell {cell}")
    if not all(map(math.isfinite, (fitness, x, y))):
        raise ValueError("evaluator returned nonfinite fitness or descriptors")

    candidate_id = f"{digest}-{record['phase']}-{record['step']}"
    elite = Elite(genotype, fitness, cell, (x, y), candidate_id)
    incumbent = state.archive.get(cell)
    prior_fitness = incumbent.fitness if incumbent is not None else None
    insertion = insert_elite(state.archive, elite)
    repeated = digest in state.history
    state.history.add(digest)
    record.update(
        status="evaluated",
        generator_used=generator,
        candidate_id=candidate_id,
        candidate_before_repair=deepcopy(genotype),
        candidate_before_repair_hash=digest,
        candidate_after_repair=deepcopy(genotype),
        candidate_after_repair_hash=digest,
        fitness=fitness,
        descriptors=elite.descriptors,
        destination_cell=cell,
        destination_prior_occupied=incumbent is not None,
        incumbent_fitness=prior_fitness,
        insertion=insertion,
        repeated_candidate=repeated,
        hamming_distance=distance,
        model_hamming_distance=distance if generator == "deepseek" else None,
        qd_score=_qd_score(state.archive),
        coverage=len(state.archive),
        gain_new=fitness if insertion == "new_cell" else 0.0,
        gain_replacement=fitness - incumbent.fitness
        if insertion == "replacement" and incumbent is not None else 0.0,
    )


def initialize(task: Task, seed: int) -> State:
    """Evaluate all 20 independent draws; retain even rejected ones in history."""
    state = State({}, np.random.default_rng(seed), set(), [])
    for step in range(1, INITIAL_PROPOSALS + 1):
        record = _record(task, None, "initialization", step, None)
        _evaluate(task, state, task.random(state.rng), "random", record)
        state.initial_records.append(record)
    return state


def run_stubbed_arm(
    task: Task,
    state: State,
    arm: str,
    propose: Callable[[str, Genotype, Emit], ProposalResult] | None,
    emit: Emit,
    steps: int = 200,
) -> Record:
    """Run one arm, consuming its initialized state and RNG.

    The callback receives the task name, the parent, and a per-attempt emitter
    for this slot. It owns requests and retries; the emitter tags its records
    with the arm and step. Callers deal with paired runs and any exceptions.
    Coverage is an occupied-cell count, and curves omit all initialization slots.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    selector, generator = ARMS[arm]
    if generator == "random" and task.name not in {"nas", "nas201"}:
        raise ValueError("R-U is available only on NAS")
    if generator == "deepseek" and propose is None:
        raise ValueError("DeepSeek arms require a proposal callback")
    if steps < 0:
        raise ValueError("steps cannot be negative")

    initial_qd_score = _qd_score(state.archive)
    initial_coverage = len(state.archive)
    qd_scores: list[float] = []
    coverages: list[int] = []
    insertions: Counter[str] = Counter()
    attempts = model_responses = model_accepts = fallbacks = 0
    for step in range(1, steps + 1):
        parent = select_parent(state.archive, task.resolution, selector, state.rng)
        record = _record(task, arm, "search", step, parent)
        used = generator
        if generator == "random":
            # Preserve the native selector draw, but do not use its genotype.
            candidate = task.random(state.rng)
        elif generator == "deepseek":
            assert propose is not None

            def attempt_log(attempt: Record, *, slot: int = step) -> None:
                emit({**attempt, "event": "attempt", "task": task.name, "arm": arm, "step": slot})

            result = propose(task.name, deepcopy(parent.genotype), attempt_log)
            record.update(
                attempts=result.attempts,
                model_responses=result.model_responses,
                model_parsed=deepcopy(result.parsed),
            )
            attempts += result.attempts
            model_responses += result.model_responses
            if result.model_responses == 0:
                abort = TechnicalAbort(step)
                record.update(status="technical_abort", abort_reason=abort.reason)
                emit(record)
                raise abort
            if result.candidate is None:
                used = "mutation"
                record["fallback"] = True
                fallbacks += 1
                candidate = task.mutate(deepcopy(parent.genotype), state.rng)
            else:
                model_accepts += 1
                candidate = result.candidate
        else:
            candidate = task.mutate(deepcopy(parent.genotype), state.rng)

        _evaluate(task, state, candidate, used, record)
        qd_scores.append(record["qd_score"])
        coverages.append(record["coverage"])
        insertions[record["insertion"]] += 1
        emit(record)

    return {
        "task": task.name,
        "arm": arm,
        "completed": True,
        "steps": steps,
        "initial_qd_score": initial_qd_score,
        "initial_coverage": initial_coverage,
        "qd_scores": qd_scores,
        "coverages": coverages,
        "new_cells": insertions["new_cell"],
        "replacements": insertions["replacement"],
        "rejections": insertions["rejected"],
        "attempts": attempts,
        "model_responses": model_responses,
        "model_accepts": model_accepts,
        "fallbacks": fallbacks,
    }
