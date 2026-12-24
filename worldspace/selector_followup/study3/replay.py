"""Verify Study 3 evidence and recompute endpoints without running search or transport."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, deque
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .analysis import ARMS, Arm, Slot, analyze, repeat_counts
from .prompt import Genotype, canonical_id, render_user
from .request import EXPECTED_RELEASE, MODEL, build_payload, encode_payload

_Row = dict[str, Any]
_OFFSETS = (*range(8), *range(8), 0, 3, 5, 6)
_RESERVE_OFFSETS = tuple(range(5))
_TOKEN_FIELDS = (
    "prompt_tokens", "completion_tokens", "total_tokens",
    "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "reasoning_tokens",
)
_CONTINUATION_V1 = "nas-study3-continuation-v1"
_CONTINUATION_V2 = "nas-study3-continuation-v2"
_PREVIOUS_CONTINUATION = "previous_continuation"
_CONTINUATION_MARKER = "continuation.json"
_CONTINUATION_PRICING = "continuation_pricing.html"
_PRIOR_COLLECTION = "prior_collection_summary.json"
_PRIOR_CONFIRMATORY = "prior_confirmatory_summary.json"


class AuditError(ValueError):
    """Missing, malformed, or internally inconsistent Study 3 evidence."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def _unique_keys(pairs: list[tuple[str, Any]]) -> _Row:
    result: _Row = {}
    for key, value in pairs:
        _require(key not in result, "duplicate JSON object key")
        result[key] = value
    return result


def _parse_float(value: str) -> float:
    number = float(value)
    _require(math.isfinite(number), "nonfinite JSON value")
    return number


def _parse_record(text: str) -> _Row:
    row = json.loads(
        text, object_pairs_hook=_unique_keys,
        parse_constant=_parse_float, parse_float=_parse_float,
    )
    _require(isinstance(row, dict), "expected a JSON object")
    return row


def _read_rows(path: Path) -> Iterator[tuple[int, _Row]]:
    try:
        _require(path.is_file() and not path.is_symlink(), f"{path.name}: expected a regular file")
        with path.open(encoding="utf-8", newline="") as stream:
            for line, text in enumerate(stream, 1):
                try:
                    row = _parse_record(text)
                    _require(_json_bytes(row).decode() + "\n" == text, "noncanonical NDJSON row")
                except (ValueError, RecursionError) as exc:
                    raise AuditError(f"{path.name}:{line}: invalid NDJSON record") from exc
                yield line, row
    except (OSError, UnicodeError) as exc:
        raise AuditError(f"{path.name}: missing or unreadable evidence") from exc


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")


def _read_object(path: Path) -> tuple[_Row, str]:
    try:
        _require(path.is_file() and not path.is_symlink(), f"{path.name}: expected a regular file")
        raw = path.read_bytes()
        row = _parse_record(raw.decode("utf-8"))
        _require(_json_bytes(row) + b"\n" == raw, "expected canonical journal JSON")
        return row, _digest(raw)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise AuditError(f"{path.name}: missing, unreadable, or invalid journal object") from exc


def _ops(value: Any) -> Genotype:
    _require(isinstance(value, list), "expected an operation array")
    result = tuple(value)
    try:
        canonical_id(result)
    except ValueError as exc:
        raise AuditError("invalid six-edge genotype") from exc
    return result


def _genotype(value: Any) -> Genotype:
    _require(isinstance(value, dict) and value.keys() == {"ops"}, "expected a NAS genotype")
    return _ops(value["ops"])


def _integer(value: Any, message: str, *, minimum: int = 0, maximum: int | None = None) -> int:
    _require(type(value) is int and value >= minimum and (maximum is None or value <= maximum),
             message)
    return value


def _number(value: Any, message: str) -> float:
    try:
        _require(type(value) in (float, int) and math.isfinite(value), message)
    except OverflowError as exc:
        raise AuditError(message) from exc
    return float(value)


def _close(value: Any, expected: float, message: str) -> None:
    _require(math.isclose(_number(value, message), expected, rel_tol=0, abs_tol=1e-9), message)


def _auc(points: Sequence[float | int]) -> float:
    """Mean trapezoid on post-slot points only, not the initialization point."""
    if len(points) == 1:  # single-point test schedules have no area to normalize
        return float(points[0])
    return math.fsum((points[0] / 2, *points[1:-1], points[-1] / 2)) / (len(points) - 1)


@dataclass(frozen=True)
class _Evaluation:
    ops: Genotype
    cell: int
    fitness: float
    descriptors: tuple[float, float]
    id: str


def _insert(archive: dict[int, _Evaluation], evaluation: _Evaluation) -> str:
    incumbent = archive.get(evaluation.cell)
    if incumbent is not None and incumbent.fitness >= evaluation.fitness:
        return "rejected"
    archive[evaluation.cell] = evaluation
    return "new_cell" if incumbent is None else "replacement"


def _frontier(archive: dict[int, _Evaluation], resolution: int) -> list[int]:
    eligible = []
    for cell in sorted(archive):
        x, y = divmod(cell, resolution)
        if any(
            r * resolution + c not in archive
            for r, c in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
            if 0 <= r < resolution and 0 <= c < resolution
        ):
            eligible.append(cell)
    return eligible or sorted(archive)


def _replay_evaluation(
    row: _Row,
    archive: dict[int, _Evaluation],
    known: dict[Genotype, tuple[int, float, tuple[float, float]]],
    prefix: set[Genotype],
    resolution: int,
    phase: str,
    step: int,
) -> tuple[Genotype, float, int]:
    _require(row.get("status") == "evaluated", "expected an evaluated proposal")
    ops = _genotype(row.get("candidate_after_repair"))
    _require(_genotype(row.get("candidate_before_repair")) == ops, "repair changed the genotype")
    digest = _digest(_json_bytes({"ops": ops}))
    _require(row.get("candidate_before_repair_hash") == row.get("candidate_after_repair_hash")
             == digest, "candidate genotype hash mismatch")
    id_ = f"{digest}-{phase}-{step}"
    _require(row.get("candidate_id") == id_, "candidate ID mismatch")
    cell = _integer(row.get("destination_cell"), "invalid destination cell", maximum=resolution**2 - 1)
    fitness = _number(row.get("fitness"), "invalid evaluation fitness")
    descriptors = row.get("descriptors")
    _require(isinstance(descriptors, list) and len(descriptors) == 2, "invalid evaluation descriptors")
    dx, dy = (_number(x, "invalid evaluation descriptor") for x in descriptors)
    evaluation = (cell, fitness, (dx, dy))
    _require(known.setdefault(ops, evaluation) == evaluation,
             "one genotype has inconsistent benchmark evaluations")
    incumbent = archive.get(cell)
    _require(row.get("destination_prior_occupied") is (incumbent is not None),
             "destination occupancy does not match replayed archive")
    if incumbent is None:
        _require("incumbent_fitness" in row and row["incumbent_fitness"] is None,
                 "empty destination cannot have an incumbent fitness")
    else:
        _close(row.get("incumbent_fitness"), incumbent.fitness, "incumbent fitness mismatch")
    insertion = _insert(archive, _Evaluation(ops, cell, fitness, (dx, dy), id_))
    _require(row.get("insertion") == insertion, "insertion does not match replayed archive")
    _close(row.get("gain_new"), fitness if insertion == "new_cell" else 0, "new-cell gain mismatch")
    gain = fitness - incumbent.fitness if insertion == "replacement" and incumbent else 0
    _close(row.get("gain_replacement"), gain, "replacement gain mismatch")
    _require(row.get("repeated_candidate") is (ops in prefix), "evaluated-repeat claim mismatch")
    score = math.fsum(elite.fitness for elite in archive.values())
    _close(row.get("qd_score"), score, "QD score does not match replayed archive")
    _require(_integer(row.get("coverage"), "invalid coverage") == len(archive),
             "coverage does not match replayed archive")
    return ops, score, len(archive)


def _history_and_parent(
    row: _Row, arm: Arm, archive: dict[int, _Evaluation], prefix: set[Genotype], resolution: int
) -> Genotype:
    ids = sorted(map(canonical_id, prefix))
    _require("history_ids" not in row, "raw history IDs must not be persisted in slot rows")
    _require(_integer(row.get("history_size"), "invalid history size") == len(ids),
             "history size does not match own pre-slot prefix")
    _require(row.get("history_digest") == _digest(_json_bytes(ids)),
             "history digest does not match own pre-slot prefix")
    goal, shown, selector = arm
    target = _integer(row.get("target_cell"), "missing parent cell")
    eligible = _frontier(archive, resolution)
    _require(target in eligible, "parent is outside the eligible frontier")
    if selector == "M":
        _require(target == min(eligible, key=lambda cell: (archive[cell].fitness, cell)),
                 "parent violates the minimum-fitness selector or its tie rule")
    parent = archive[target]
    _require(_genotype(row.get("parent_genotype")) == parent.ops and row.get("parent_id") == parent.id
             and row.get("parent_hash") == _digest(_json_bytes({"ops": parent.ops})),
             "parent does not match the pre-slot archive elite")
    rendered = render_user(parent.ops, prefix, goal=bool(goal), history=bool(shown)).encode("utf-8")
    _require(row.get("user_prompt_digest") == _digest(rendered),
             "user prompt digest does not match the replayed prompt")
    _require(_integer(row.get("user_prompt_bytes"), "invalid user prompt size") == len(rendered),
             "user prompt size does not match the replayed prompt")
    return parent.ops


def _instant(value: Any) -> datetime:
    _require(isinstance(value, str), "missing attempt timestamp")
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as exc:
        raise AuditError("invalid attempt timestamp") from exc
    offset = timestamp.utcoffset()
    _require(offset is not None and offset.total_seconds() == 0, "attempt timestamp must be UTC")
    return timestamp


def _hamming(left: Genotype, right: Genotype) -> int:
    return sum(a != b for a, b in zip(left, right, strict=True))


@dataclass
class _Trajectory:
    slots: list[Slot]
    scores: list[float]
    coverage: list[int]
    insertions: Counter[str]
    hamming: Counter[int]
    attempts: Counter[str]

    def endpoints(self, initialization: Sequence[Genotype], horizon: int) -> _Row:
        repeat = repeat_counts(initialization, self.slots, horizon=horizon)
        usable = repeat.accepted_model
        return {
            **asdict(repeat),
            "exact_model_repeat_rate": repeat.exact_model_repeat / horizon,
            "exact_repeat_among_usable_rate": repeat.exact_model_repeat / usable if usable else None,
            "usable_model_rate": usable / horizon,
            "novel_model_rate": repeat.novel_model / horizon,
            "near_novel_model_rate": repeat.near_novel_model / horizon,
            "exact_evaluated_repeat_rate": repeat.exact_evaluated_repeat / horizon,
            "fallback_rate": repeat.fallback / horizon,
            "parent_copy_count": self.hamming[0],
            "parent_copy_rate": self.hamming[0] / horizon,
            "model_hamming_to_parent": dict(self.hamming),
            "qd_auc": _auc(self.scores),
            "terminal_qd": self.scores[-1],
            "occupied_auc": _auc(self.coverage),
            "terminal_coverage": self.coverage[-1],
            "insertions": dict(self.insertions),
            "attempts": dict(self.attempts),
        }


def _cross_selector(
    initialization: Sequence[Genotype], trajectories: dict[Arm, list[Slot]]
) -> dict[Arm, int]:
    """Compare two pre-slot prefixes before appending either slot's evaluation."""
    counts = dict.fromkeys(trajectories, 0)
    for uniform in trajectories:
        goal, history, selector = uniform
        if selector != "U":
            continue
        minimum = (goal, history, "M")
        prior_u, prior_m = set(initialization), set(initialization)
        for u, m in zip(trajectories[uniform], trajectories[minimum], strict=True):
            counts[uniform] += (
                u.model_ops is not None and u.model_ops not in prior_u and u.model_ops in prior_m
            )
            counts[minimum] += (
                m.model_ops is not None and m.model_ops not in prior_m and m.model_ops in prior_u
            )
            prior_u.add(u.evaluated_ops)
            prior_m.add(m.evaluated_ops)
    return counts


def _initial_archive(
    rows: Any,
    known: dict[Genotype, tuple[int, float, tuple[float, float]]],
    resolution: int,
) -> tuple[list[Genotype], dict[int, _Evaluation]]:
    _require(isinstance(rows, list) and len(rows) == 20,
             "expected 20 chronological initialization evaluations")
    initialization: list[Genotype] = []
    prefix: set[Genotype] = set()
    archive: dict[int, _Evaluation] = {}
    for step, row in enumerate(rows, 1):
        _require(isinstance(row, dict) and row.get("event") == "proposal"
                 and row.get("phase") == "initialization" and type(row.get("step")) is int
                 and row["step"] == step, f"invalid initialization at draw {step}")
        _require(row.get("generator_used") == "random" and row.get("fallback") is False
                 and type(row.get("attempts")) is int and row["attempts"] == 0
                 and type(row.get("model_responses")) is int and row["model_responses"] == 0,
                 "initialization must come from native draws, not model evaluations")
        ops, _, _ = _replay_evaluation(row, archive, known, prefix, resolution, "initialization", step)
        initialization.append(ops)
        prefix.add(ops)
    return initialization, archive


def _attempt(
    row: _Row, pending: list[_Row], trajectory: _Trajectory,
    previous_end: datetime | None, seen_invalid: set[str],
) -> datetime | None:
    ordinal = _integer(row.get("attempt"), "invalid attempt ordinal", minimum=1, maximum=3)
    _require(ordinal == len(pending) + 1 and not any(r["schema_valid"] for r in pending),
             "missing attempt, reordered attempt, or retry after a usable model response")
    response, valid = row.get("model_response"), row.get("schema_valid")
    schema_status = row.get("schema_status", "unavailable")
    _require(type(response) is bool and type(valid) is bool and (response or not valid)
             and isinstance(schema_status, str) and schema_status, "invalid attempt response metadata")
    if schema_status in {"valid", "stub_valid"}:
        _require(valid, "attempt validation category contradicts its usability flag")
    trajectory.attempts["calls"] += 1
    trajectory.attempts["model_responses"] += response
    trajectory.attempts[f"schema:{schema_status}"] += 1
    if "started_at_utc" in row or "ended_at_utc" in row:
        start, end = _instant(row.get("started_at_utc")), _instant(row.get("ended_at_utc"))
        _require(start <= end and (previous_end is None or previous_end <= start),
                 "attempt timestamps are out of sequence")
        previous_end = end
    if "usage_available" in row:
        _require(type(row["usage_available"]) is bool, "invalid token usage availability")
        trajectory.attempts["usage_available"] += row["usage_available"]
    if "elapsed_ms" in row:
        trajectory.attempts["elapsed_ms"] += _integer(row["elapsed_ms"], "invalid elapsed time")
        trajectory.attempts["elapsed_ms_observed"] += 1
    available = row.get("token_availability")
    if available is not None:
        expected = set(_TOKEN_FIELDS)
        if "reasoning_tokens" not in row:
            expected.remove("reasoning_tokens")
        _require(isinstance(available, dict) and set(available) == expected
                 and all(available[key] is (row.get(key) is not None) for key in expected),
                 "token availability disagrees with reported token counts")
    for key in _TOKEN_FIELDS:
        if row.get(key) is not None:
            trajectory.attempts[key] += _integer(row[key], f"invalid {key}")
            trajectory.attempts[f"{key}_observed"] += 1
    signature = row.get("invalid_ops_sha256")
    if signature is not None:
        _require(response and not valid and _sha256(signature),
                 "invalid candidate signature is not a SHA-256 digest of an unusable response")
        trajectory.attempts["signed_invalid_candidates"] += 1
        trajectory.attempts["repeated_invalid_candidates"] += signature in seen_invalid
        seen_invalid.add(signature)
    pending.append(row)
    return previous_end


def _replay_slot(
    row: _Row, arm: Arm, step: int, pending: list[_Row],
    archive: dict[int, _Evaluation], prefix: set[Genotype],
    known: dict[Genotype, tuple[int, float, tuple[float, float]]],
    trajectory: _Trajectory, resolution: int,
) -> bool:
    """Audit the slot and return whether it was evaluated (false for a technical abort)."""
    parent = _history_and_parent(row, arm, archive, prefix, resolution)
    n_attempts = _integer(row.get("attempts"), "invalid slot attempt count", minimum=1, maximum=3)
    n_responses = _integer(row.get("model_responses"), "invalid slot model-response count")
    _require(n_attempts == len(pending) and n_responses == sum(r["model_response"] for r in pending),
             "slot attempt or model-response counts contradict actual attempt rows")
    if n_responses == 0:
        _require(n_attempts == 3 and row.get("status") == "technical_abort"
                 and row.get("abort_reason") == "no_model_response" and row.get("fallback") is False
                 and row.get("exact_model_repeat") is False
                 and all(key in row and row[key] is None for key in (
                     "evaluated_canonical_id", "model_canonical_id", "exact_evaluated_repeat",
                     "candidate_after_repair", "candidate_before_repair", "model_parsed",
                     "qd_score", "coverage", "generator_used", "insertion",
                 )), "slot without a model response must abort without evaluation")
        return False

    fallback = not pending[-1]["schema_valid"]
    _require(row.get("fallback") is fallback and (not fallback or n_attempts == 3)
             and row.get("generator_used") == ("mutation" if fallback else "deepseek"),
             "fallback or generator contradicts the attempt outcomes")
    signature = row.get("invalid_ops_sha256")
    _require(signature is None or fallback and _sha256(signature),
             "invalid candidate signature on an evaluated model proposal")
    _require(not fallback or row.get("model_parsed") is None,
             "fallback row must not retain an invalid model object")
    last_signature = next((r["invalid_ops_sha256"] for r in reversed(pending)
                           if r.get("invalid_ops_sha256") is not None), None)
    if fallback and signature is not None and last_signature is not None:
        _require(signature == last_signature, "invalid candidate signature disagrees with attempts")
    ops, score, coverage = _replay_evaluation(
        row, archive, known, prefix, resolution, "search", step,
    )
    model = None if fallback else _genotype(row.get("model_parsed"))
    _require(model is None or model == ops, "usable model proposal was not evaluated unchanged")
    repeated = ops in prefix
    _require(row.get("evaluated_canonical_id") == canonical_id(ops)
             and "model_canonical_id" in row
             and row["model_canonical_id"] == (None if fallback else canonical_id(ops)),
             "canonical proposal ID mismatch")
    _require(row.get("exact_model_repeat") is (not fallback and repeated)
             and row.get("exact_evaluated_repeat") is repeated, "slot repeat claim mismatch")
    distance = _hamming(parent, ops)
    _require(_integer(row.get("hamming_distance"), "invalid parent Hamming distance") == distance
             and (not fallback or distance == 1), "wrong edit distance or non-single-edge fallback")
    if fallback:
        _require("model_hamming_distance" in row and row["model_hamming_distance"] is None,
                 "fallback must not have a model edit distance")
    else:
        _require(_integer(row.get("model_hamming_distance"), "invalid model Hamming distance")
                 == distance, "wrong model Hamming distance")
        trajectory.hamming[distance] += 1
    prefix.add(ops)
    trajectory.slots.append(Slot(model, ops))
    trajectory.scores.append(score)
    trajectory.coverage.append(coverage)
    trajectory.insertions[row["insertion"]] += 1
    return True


def _arm_label(arm: Arm) -> str:
    return f"G{arm[0]}H{arm[1]}{arm[2]}"


class _ArmReplay:
    def __init__(
        self, arm: Arm, initialization: Sequence[Genotype], archive: dict[int, _Evaluation],
        known: dict[Genotype, tuple[int, float, tuple[float, float]]],
        resolution: int, horizon: int, task: str,
    ):
        self.arm = arm
        self.archive = archive.copy()
        self.prefix = set(initialization)
        self.known = known
        self.resolution = resolution
        self.horizon = horizon
        self.task = task
        self.initial_qd = math.fsum(elite.fitness for elite in archive.values())
        self.initial_coverage = len(archive)
        self.trajectory = _Trajectory([], [], [], Counter(), Counter(), Counter())
        self.pending: list[_Row] = []
        self.previous_end: datetime | None = None
        self.seen_invalid: set[str] = set()
        self.aborted = False

    def consume(self, row: _Row) -> None:
        step = len(self.trajectory.slots) + 1
        _require(not self.aborted and step <= self.horizon, "extra row after trajectory termination")
        _require(type(row.get("step")) is int and row["step"] == step
                 and row.get("task") == self.task and row.get("phase") == "search",
                 "search rows are foreign, missing, duplicated, or out of order")
        if row.get("event") == "attempt":
            self.previous_end = _attempt(
                row, self.pending, self.trajectory, self.previous_end, self.seen_invalid,
            )
        else:
            _require(row.get("event") == "proposal", "unknown search event")
            self.aborted = not _replay_slot(
                row, self.arm, step, self.pending, self.archive, self.prefix, self.known,
                self.trajectory, self.resolution,
            )
            self.pending.clear()

    def verify_complete(self, summary: Any) -> None:
        trajectory = self.trajectory
        _require(len(trajectory.slots) == self.horizon and not self.pending and not self.aborted,
                 "a complete arm is missing chronological evaluated slots")
        _require(isinstance(summary, dict) and summary.get("completed") is True
                 and summary.get("task") == self.task and _same_arm(summary.get("arm"), self.arm),
                 "complete arm is missing its successful summary")
        counts = {
            "steps": self.horizon,
            "initial_coverage": self.initial_coverage,
            "new_cells": trajectory.insertions["new_cell"],
            "replacements": trajectory.insertions["replacement"],
            "rejections": trajectory.insertions["rejected"],
            "attempts": trajectory.attempts["calls"],
            "model_responses": trajectory.attempts["model_responses"],
            "model_accepts": sum(s.model_ops is not None for s in trajectory.slots),
            "fallbacks": sum(s.model_ops is None for s in trajectory.slots),
        }
        for field, expected in counts.items():
            _require(type(summary.get(field)) is int and summary[field] == expected,
                     f"arm summary has inconsistent {field}")
        _close(summary.get("initial_qd_score"), self.initial_qd, "arm summary has incorrect initial QD")
        scores, coverage = summary.get("qd_scores"), summary.get("coverages")
        _require(isinstance(scores, list) and len(scores) == self.horizon
                 and isinstance(coverage, list) and all(type(c) is int for c in coverage)
                 and coverage == trajectory.coverage, "arm summary curves contradict search evidence")
        for score, expected in zip(scores, trajectory.scores, strict=True):
            _close(score, expected, "arm summary QD curve contradicts the replay")


def _same_arm(value: Any, arm: Arm) -> bool:
    return (isinstance(value, list) and len(value) == 3 and type(value[0]) is int
            and type(value[1]) is int and value == list(arm))


def _tagged(row: _Row, seed: int, arm: Arm, task: str) -> bool:
    return (type(row.get("seed")) is int and row["seed"] == seed
            and row.get("task") == task and _same_arm(row.get("arm"), arm))


def _split_proposals(path: Path, seed: int, arm: Arm, task: str) -> tuple[list[_Row], list[_Row]]:
    initial, search = [], []
    for line, row in _read_rows(path):
        _require(_tagged(row, seed, arm, task) and row.get("event") == "proposal",
                 f"{path.name}:{line}: foreign or unexpected proposal row")
        if row.get("phase") == "initialization":
            _require(not search, f"{path.name}:{line}: initialization appears after search")
            initial.append(row)
        else:
            _require(row.get("phase") == "search", f"{path.name}:{line}: unknown proposal phase")
            search.append(row)
    return initial, search


def _attempt_groups(
    path: Path, seed: int, arm: Arm, task: str, horizon: int,
) -> Iterator[tuple[_Row, list[_Row]]]:
    intent: _Row | None = None
    pending: list[_Row] = []
    expected_step = 1
    for line, row in _read_rows(path):
        where = f"{path.name}:{line}"
        _require(_tagged(row, seed, arm, task) and row.get("phase") == "search",
                 f"{where}: foreign attempt or proposal intent")
        step = _integer(row.get("step"), f"{where}: invalid step", minimum=1, maximum=horizon)
        if row.get("event") == "proposal_started":
            if intent is not None:
                yield intent, pending
                expected_step += 1
            _require(step == expected_step, f"{where}: missing, duplicate, or reordered proposal intent")
            intent, pending = row, []
        else:
            _require(row.get("event") == "attempt" and intent is not None and step == expected_step,
                     f"{where}: attempt has no matching preceding proposal intent")
            pending.append(row)
    if intent is not None:
        yield intent, pending


def _check_intent(row: _Row, runner: _ArmReplay) -> str:
    """Validate the retained intent and return the exact user text it commits to."""
    digest = row.get("user_prompt_digest")
    _require(_sha256(digest), "proposal intent is missing a user prompt SHA-256")
    goal, shown, selector = runner.arm
    if "parent_genotype" in row:
        parent = _history_and_parent(row, runner.arm, runner.archive, runner.prefix, runner.resolution)
        parents = [parent]
    else:
        eligible = _frontier(runner.archive, runner.resolution)
        _require(bool(eligible), "proposal intent has no initialized archive")
        if selector == "M":
            eligible = [min(eligible, key=lambda cell: (runner.archive[cell].fitness, cell))]
        parents = [runner.archive[cell].ops for cell in eligible]
    for parent in parents:
        user = render_user(parent, runner.prefix, goal=bool(goal), history=bool(shown))
        if _digest(user.encode("utf-8")) == digest:
            return user
    raise AuditError("proposal intent digest does not match the pre-slot prefix and eligible parents")


def _read_arm(
    directory: Path, seed: int, task: str, arm: Arm, outcome: _Row,
    runner: _ArmReplay, proposals: list[_Row], horizon: int,
) -> None:
    path = directory / f"{_arm_label(arm)}.attempts.jsonl"
    in_flight = None
    last_step = 0
    for intent, attempts in _attempt_groups(path, seed, arm, task, horizon):
        _require(in_flight is None and not runner.aborted, "new proposal intent follows unresolved work")
        step = intent["step"]
        last_step = step
        https = [row for row in attempts if row.get("transport") == "https"]
        verified_intent = False
        if https:
            user = _check_intent(intent, runner)
            verified_intent = True
            expected = _digest(encode_payload(user))
            _require(len(https) == len(attempts)
                     and all(row.get("request_sha256") == expected for row in https),
                     "HTTPS attempts do not match the exact replayed request")
        for attempt in attempts:
            runner.consume(attempt)
        if step <= len(proposals):
            proposal = proposals[step - 1]
            _require(intent.get("user_prompt_digest") == proposal.get("user_prompt_digest"),
                     "proposal intent and result disagree on user prompt digest")
            if not verified_intent and "parent_genotype" in intent:
                _check_intent(intent, runner)
            runner.consume(proposal)
        else:
            if not verified_intent:
                _check_intent(intent, runner)
            in_flight = step
    _require(len(proposals) <= last_step, "proposal has no retained request intent")
    status = outcome.get("status")
    if status == "complete":
        _require(in_flight is None, "complete arm has unresolved work")
        runner.verify_complete(outcome.get("summary"))
    else:
        _require("summary" not in outcome, "non-complete arm must not have a successful summary")
        if status == "technical_abort" and outcome.get("reason") == "infrastructure_error":
            phase = outcome.get("phase")
            _require(phase in ("startup", "search") and "step" in outcome
                     and outcome["step"] == in_flight and not runner.aborted
                     and len(runner.trajectory.slots) < horizon,
                     "infrastructure abort does not match the retained arm prefix")
            if phase == "startup":
                _require(not last_step, "startup infrastructure abort contains search work")
            expected_result = None
            if in_flight is not None:
                responses = sum(row["model_response"] for row in runner.pending)
                accepted = bool(runner.pending) and runner.pending[-1]["schema_valid"]
                _require(responses > 0 and (accepted or len(runner.pending) == 3),
                         "evaluator abort lacks a reconciled callback response")
                expected_result = {
                    "attempts": len(runner.pending), "model_responses": responses, "accepted": accepted,
                }
            _require("request_result" in outcome
                     and _json_bytes(outcome["request_result"]) == _json_bytes(expected_result),
                     "infrastructure abort request receipt contradicts attempt rows")
        elif status == "technical_abort" and outcome.get("phase") != "initialization":
            _require(runner.aborted and outcome.get("reason") == "no_model_response"
                     and type(outcome.get("step")) is int and outcome["step"] == last_step,
                     "technical abort receipt does not match a retained response-free slot")
        elif status in {"paused", "interrupted"} and outcome.get("phase") != "initialization":
            _require(not runner.aborted and "step" in outcome and outcome["step"] == in_flight,
                     "pause or interruption receipt does not match the retained arm prefix")
        else:
            _require(not last_step and not proposals,
                     "unstarted or initialization-aborted arm contains search evidence")


def _inventory(path: Path, expected: set[str]) -> dict[str, _Row]:
    try:
        _require(path.is_dir() and not path.is_symlink(), "invalid seed directory")
        members = {member.name: member for member in path.iterdir()}
        _require(members.keys() == expected | {"receipt.json"}, "missing or unexpected seed evidence file")
        result = {}
        for name in sorted(expected):
            member = members[name]
            _require(member.is_file() and not member.is_symlink(), "invalid seed evidence file")
            data = member.read_bytes()
            result[name] = {"sha256": _digest(data), "bytes": len(data)}
        return result
    except OSError as exc:
        raise AuditError("missing or unreadable seed evidence") from exc


def _sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _audit_block(
    directory: Path, entry: _Row, manifest: _Row,
    known: dict[Genotype, tuple[int, float, tuple[float, float]]],
    *, outcomes_requested: bool,
) -> tuple[_Row, dict[Arm, _Row], Counter[str]]:
    receipt, _ = _read_object(directory / "receipt.json")
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    _require(receipt.get("receipt_sha256") == _digest(_json_bytes(body) + b"\n"),
             "seed receipt checksum mismatch")
    _require(all(k in receipt and _json_bytes(receipt[k]) == _json_bytes(v) for k, v in entry.items()),
             "seed receipt does not match the fixed schedule or previous receipt")
    initial = receipt.get("initialization")
    _require(isinstance(initial, dict) and initial.get("status") in (
        "matched", "mismatch", "paused", "technical_abort",
    ), "missing initialization disposition")
    labels = {_arm_label(arm) for arm in ARMS}
    expected = {"initialization.json"} | {
        f"{label}.{kind}.jsonl" for label in labels for kind in ("attempts", "proposals")
    }
    matched = initial["status"] == "matched"
    if matched:
        expected.add("dispatch.json")
    _require(_json_bytes(receipt.get("files")) == _json_bytes(_inventory(directory, expected)),
             "seed evidence file size or SHA-256 disagrees with the receipt")
    _require(_read_object(directory / "initialization.json")[0] == initial,
             "initialization receipt disagrees with its sealed evidence")
    submitted = [_arm_label(ARMS[i ^ entry["offset"]]) for i in range(len(ARMS))] if matched else []
    _require(receipt.get("submitted_order") == submitted, "incorrect XOR submission order")
    if matched:
        dispatch, _ = _read_object(directory / "dispatch.json")
        submissions = dispatch.get("submissions")
        _require(dispatch.get("submitted_order") == submitted
                 and submissions == receipt.get("submissions")
                 and isinstance(submissions, list) and len(submissions) == len(submitted),
                 "dispatch evidence does not match the fixed XOR order")
        stamps = []
        for label, row in zip(submitted, submissions, strict=True):
            _require(isinstance(row, dict) and row.get("arm") == label,
                     "submission labels do not match the fixed XOR order")
            stamps.append(_instant(row.get("submitted_at_utc")))
        _require(stamps == sorted(stamps), "submission timestamps are out of sequence")
    else:
        _require(receipt.get("submissions") == [], "unmatched block records unexpected submissions")

    digests, outcomes = initial.get("digests"), receipt.get("arms")
    _require(isinstance(digests, dict) and set(digests) <= labels
             and all(_sha256(digest) for digest in digests.values()),
             "invalid initialization digests")
    _require(isinstance(outcomes, dict) and outcomes.keys() == labels
             and all(isinstance(row, dict) and row.get("status") in {
                 "not_started", "complete", "technical_abort", "paused", "interrupted",
             } for row in outcomes.values()), "invalid arm dispositions")
    initialized_order = [_arm_label(arm) for arm in ARMS[:len(digests)]]
    reference = next(iter(initialized_order), None)
    _require(set(digests) == set(initialized_order) and "reference_arm" in initial
             and initial["reference_arm"] == reference, "initialization verification order mismatch")
    arm_statuses = {row["status"] for row in outcomes.values()}
    if matched:
        _require(digests.keys() == labels and len(set(digests.values())) == 1,
                 "matched initialization requires eight matching archive/draw receipts")
        if "paused" in arm_statuses:
            disposition, reason = "paused", "collection_pause"
        elif "technical_abort" in arm_statuses:
            _require(arm_statuses <= {"technical_abort", "complete"},
                     "technical abort cannot discard unexecuted peers")
            disposition = "technical_abort"
            reason = ("infrastructure_error" if any(
                row.get("reason") == "infrastructure_error" for row in outcomes.values()
            ) else "no_model_response")
        else:
            _require(arm_statuses == {"complete"}, "matched block has unresolved arm dispositions")
            disposition, reason = "complete", None
    elif initial["status"] == "mismatch":
        _require(digests.keys() == labels and len(set(digests.values())) > 1
                 and arm_statuses == {"not_started"}, "invalid initialization-mismatch disposition")
        disposition, reason = "technical_abort", "initialization_mismatch"
    else:
        failure = initial["status"]
        _require(len(digests) < len(ARMS) and all(
            row == ({"status": failure, "phase": "initialization"} if label == _arm_label(ARMS[len(digests)])
                    else {"status": "not_started"})
            for label, row in outcomes.items()
        ), "invalid initialization failure disposition")
        disposition = failure
        reason = "collection_pause" if failure == "paused" else "initialization_infrastructure_error"
    _require(receipt.get("status") == disposition and "reason" in receipt and receipt["reason"] == reason,
             "block status or reason contradicts its arm evidence")

    seed, task = entry["seed"], manifest["task"]
    horizon, resolution = manifest["steps"], manifest["resolution"]
    first_draws = None
    initialization: list[Genotype] = []
    runners = {}
    audited: Counter[str] = Counter()
    for arm in ARMS:
        label = _arm_label(arm)
        try:
            init, search = _split_proposals(directory / f"{label}.proposals.jsonl", seed, arm, task)
            _require(bool(init) == (label in digests), "missing or unexpected initialization evidence")
            if init:
                initialization, archive = _initial_archive(init, known, resolution)
                audited["initialization_evaluations"] += len(init)
                # The logged initialization digest also includes unretained RNG state.
                # Compare the actual ordered draw/evaluation rows independently.
                draw_bytes = _json_bytes([{k: v for k, v in row.items() if k != "arm"} for row in init])
                if first_draws is None:
                    first_draws = draw_bytes
                elif matched:
                    _require(draw_bytes == first_draws, "the arms have different initialization draws")
            else:
                initialization, archive = [], {}
            runner = _ArmReplay(arm, initialization, archive, known, resolution, horizon, task)
            if not matched:
                _require(not search, "a block without matched initialization contains search proposals")
            _read_arm(directory, seed, task, arm, outcomes[label], runner, search, horizon)
        except AuditError as exc:
            raise AuditError(f"{label}: {exc}") from exc
        runners[arm] = runner.trajectory
        audited["arms"] += 1
        audited["evaluated_slots"] += len(runner.trajectory.slots)
        audited["attempts"] += runner.trajectory.attempts["calls"]
    metrics = {}
    if disposition == "complete" and outcomes_requested:
        cross = _cross_selector(initialization, {arm: r.slots for arm, r in runners.items()})
        metrics = {
            arm: {
                **runner.endpoints(initialization, horizon),
                "cross_selector_only_model_repeat": cross[arm],
                "cross_selector_only_model_repeat_rate": cross[arm] / horizon,
            }
            for arm, runner in runners.items()
        }
    return receipt, metrics, audited


def _seed_list(value: Any) -> list[int]:
    _require(isinstance(value, list) and all(type(s) is int and s >= 0 for s in value)
             and value == sorted(set(value)), "expected an ascending list of distinct seeds")
    return value


def _root_members(output: Path, allowed: set[int]) -> set[int]:
    try:
        _require(output.is_dir() and not output.is_symlink(), "invalid collection evidence directory")
        witnessed = set()
        for member in output.iterdir():
            name = member.name
            if name in {"collection_manifest.json", "collection_summary.json"}:
                _require(member.is_file() and not member.is_symlink(), "invalid collection journal file")
                continue
            if name.startswith("seed-") and name.endswith(".json"):
                raw, valid_kind = name[5:-5], member.is_file()
            else:
                raw, valid_kind = name, member.is_dir()
            _require(valid_kind and not member.is_symlink() and raw.isascii() and raw.isdecimal(),
                     "unexpected evidence artifact or unsealed collection state")
            seed = int(raw)
            _require(str(seed) == raw and seed in allowed, "evidence seed is outside the manifest schedule")
            witnessed.add(seed)
        return witnessed
    except (OSError, ValueError) as exc:
        if isinstance(exc, AuditError):
            raise
        raise AuditError("unreadable collection evidence directory") from exc


@dataclass(frozen=True)
class _Continuation:
    directory: Path
    marker: _Row
    marker_sha256: str

    @property
    def pause_receipt_sha256(self) -> str:
        return self.marker["pause_receipt_sha256"]

    def report(self, seed: int) -> _Row:
        return {
            "marker_sha256": self.marker_sha256,
            "prior_audit_sha256": self.marker["prior_audit_sha256"],
            "pause_receipt_sha256": self.pause_receipt_sha256,
            "excluded_seed": seed,
        }


def _read_continuation(
    directory: Path, manifest_sha: str, provenance: _Row, *, archived: bool = False,
) -> _Continuation:
    from .continuation import audit_sha256, check_preflight

    marker, marker_sha = _read_object(directory / _CONTINUATION_MARKER)
    schema = marker.get("schema")
    digest_fields = {
        "collection_manifest_sha256", "pause_receipt_sha256", "prior_audit_sha256",
        "refreshed_pricing_sha256",
    }
    if schema == _CONTINUATION_V2 and not archived:
        digest_fields.add("previous_marker_sha256")
    _require(
        (schema == _CONTINUATION_V1 or (schema == _CONTINUATION_V2 and not archived))
        and marker.keys() == digest_fields | {"schema", "prior_audit", "continuation_preflight"}
        and all(_sha256(marker[field]) for field in digest_fields)
        and isinstance(marker["prior_audit"], dict)
        and isinstance(marker["continuation_preflight"], dict),
        "invalid continuation marker schema, fields, or digests",
    )
    _require(marker["collection_manifest_sha256"] == manifest_sha,
             "continuation names a different collection manifest")
    _require(marker["prior_audit_sha256"] == audit_sha256(marker["prior_audit"]),
             "continuation prior audit SHA-256 mismatch")

    try:
        check_preflight(provenance["preflight"], marker["continuation_preflight"])
    except ValueError as exc:
        raise AuditError("continuation preflight does not match the pinned original inputs") from exc
    return _Continuation(directory, marker, marker_sha)


def _read_continuations(output: Path, manifest_sha: str, provenance: _Row) -> tuple[_Continuation, ...]:
    root = output.parent
    marker = root / _CONTINUATION_MARKER
    archive = root / _PREVIOUS_CONTINUATION
    if not (marker.exists() or marker.is_symlink()):
        _require(not (archive.exists() or archive.is_symlink()), "unexpected previous continuation archive")
        return ()
    _require(provenance.get("mode") == "live", "continuation requires live confirmatory evidence")
    latest = _read_continuation(root, manifest_sha, provenance)
    if latest.marker["schema"] == _CONTINUATION_V1:
        _require(not (archive.exists() or archive.is_symlink()), "unexpected previous continuation archive")
        return (latest,)
    try:
        _require(archive.is_dir() and not archive.is_symlink(), "invalid previous continuation archive")
        _require({member.name for member in archive.iterdir()} == {
            _CONTINUATION_MARKER, _CONTINUATION_PRICING, _PRIOR_COLLECTION, _PRIOR_CONFIRMATORY,
        }, "missing or unexpected previous continuation archive file")
    except OSError as exc:
        raise AuditError("unreadable previous continuation archive") from exc
    prior = _read_continuation(archive, manifest_sha, provenance, archived=True)
    _require(prior.marker_sha256 == latest.marker["previous_marker_sha256"],
             "previous continuation marker SHA-256 mismatch")
    _require(prior.pause_receipt_sha256 != latest.pause_receipt_sha256,
             "continuation pause receipts must be distinct")
    from .continuation import check_preflight

    try:
        check_preflight(prior.marker["continuation_preflight"], latest.marker["continuation_preflight"])
    except ValueError as exc:
        raise AuditError("continuation preflight does not match the previous continuation inputs") from exc
    return prior, latest


def replay(output: Path, *, audit_only: bool = False) -> dict:
    """Audit the journal; live mode does not produce outcome summaries or contrasts.

    Raise ``AuditError`` for missing, unsealed, or inconsistent evidence. This
    verifies consistency, not authenticity against a writer who can replace
    the entire receipt chain. No evaluator, provider, or saved result is used.
    """
    manifest, manifest_sha = _read_object(output / "collection_manifest.json")
    _require(manifest.get("schema") == "nas-study3-collection-v1"
             and manifest.get("task") in ("nas", "nas201")
             and _json_bytes(manifest.get("arms")) == _json_bytes(ARMS)
             and _json_bytes(manifest.get("offsets")) == _json_bytes(_OFFSETS)
             and _json_bytes(manifest.get("reserve_offsets")) == _json_bytes(_RESERVE_OFFSETS),
             "unsupported collection schema, task, arms, or dispatch offsets")
    horizon = _integer(manifest.get("steps"), "invalid search horizon", minimum=1, maximum=200)
    _integer(manifest.get("resolution"), "invalid archive resolution", minimum=1, maximum=20)
    target = _integer(manifest.get("target"), "invalid complete-seed target", minimum=1, maximum=20)
    planned, reserves = _seed_list(manifest.get("planned")), _seed_list(manifest.get("reserves"))
    _require(len(planned) <= len(_OFFSETS) and len(reserves) <= len(_RESERVE_OFFSETS)
             and not set(planned).intersection(reserves),
             "invalid planned/reserve schedule")
    provenance = manifest.get("manifest")
    _require(provenance is None or isinstance(provenance, dict), "invalid collection provenance")
    provenance = provenance or {}
    mode = provenance.get("mode")
    _require(mode is None or isinstance(mode, str), "invalid collection mode")
    not_confirmatory = provenance.get("not_confirmatory_data")
    _require(not_confirmatory is None or type(not_confirmatory) is bool,
             "invalid collection confirmatory data flag")
    if mode == "live":
        from . import confirmatory

        _require(
            not_confirmatory is False and manifest["task"] == "nas" and manifest["resolution"] == 20
            and planned == list(confirmatory.PLANNED) and reserves == list(confirmatory.RESERVES)
            and horizon == confirmatory.STEPS and target == confirmatory.TARGET,
            "live evidence does not use the fixed confirmatory NAS schedule",
        )
        _require(
            provenance.get("model_alias") == MODEL and provenance.get("expected_provider_release") == EXPECTED_RELEASE
            and _json_bytes(provenance.get("request")) == _json_bytes(build_payload(""))
            and isinstance(provenance.get("preflight"), dict) and isinstance(provenance.get("budget"), dict),
            "live evidence has an unexpected model, request configuration or missing preflight",
        )
        _require(
            _json_bytes(_read_object(output.parent / "confirmatory_preflight.json")[0]) == _json_bytes({
                "preflight": provenance["preflight"], "cap_usd": provenance["budget"].get("cap_usd"),
            }),
            "confirmatory preflight evidence disagrees with the collection manifest",
        )
        from .live_audit import ReconciledPause, audit_live, reconcile_timeout

        audit_only = True
    continuations = _read_continuations(output, manifest_sha, provenance)
    cuts = tuple(continuation.pause_receipt_sha256 for continuation in continuations)
    witnessed = _root_members(output, set(planned) | set(reserves))
    planned_queue, reserve_queue = deque(enumerate(planned)), deque(enumerate(reserves))
    excluded: deque[tuple[int, int]] = deque()
    previous = None
    receipts: list[_Row] = []
    complete: dict[int, dict[Arm, _Row]] = {}
    used_reserves = []
    audit_totals: Counter[str] = Counter()
    known: dict[Genotype, tuple[int, float, tuple[float, float]]] = {}
    reconciled_reports: list[_Row] = []

    def audit_spend() -> _Row:
        return audit_live(
            output, manifest, receipts,
            reconciled_pauses=tuple(
                ReconciledPause(
                    continuation.pause_receipt_sha256,
                    continuation.directory / _CONTINUATION_PRICING,
                    continuation.marker["refreshed_pricing_sha256"],
                )
                for continuation in continuations[:len(reconciled_reports)]
            ),
        )

    def summary_snapshot(status: str) -> _Row:
        return {
            "status": status, "complete_seeds": list(complete), "used_reserves": used_reserves,
            "blocks": receipts, "reconciliation": None,
        }

    def live_snapshot(status: str, spend: _Row) -> _Row:
        return {
            "status": status, "complete_sets": len(complete), "reserves_used": len(used_reserves),
            "reconciliation": None,
            "budget": {key: spend[key] for key in (
                "reserved_picodollars", "charged_picodollars", "cap_picodollars",
                "remaining_picodollars", "pause_reason",
            )},
        }

    def report_snapshot(status: str, *, spend: _Row | None = None) -> _Row:
        report: _Row = {
            "audit_status": "passed",
            "collection_status": status,
            "mode": mode,
            "not_confirmatory_data": not_confirmatory is not False or mode != "live",
            "search_steps": horizon,
            "attempted_seeds": len(receipts),
            "complete_seeds": list(complete),
            "used_reserves": list(used_reserves),
            "descriptive_only": len(complete) < 20 or horizon != 200,
            "audited_counts": {key: audit_totals[key] for key in (
                "arms", "initialization_evaluations", "evaluated_slots", "attempts",
            )},
        }
        if spend is not None:
            _require(spend["attempts"] == audit_totals["attempts"],
                     "live spend ledger does not match the replayed attempt count")
            report["spend_audit"] = spend
        if audit_only:
            report.update(
                audit_only=True, retained_trajectories=len(complete) * len(ARMS),
                retained_slots=len(complete) * len(ARMS) * horizon,
                collection_manifest_sha256=manifest_sha, terminal_receipt_sha256=previous,
            )
        if reconciled_reports:
            report["continuation"] = reconciled_reports[-1]
        if len(reconciled_reports) == 2:
            report["previous_continuation"] = reconciled_reports[0]
        return report

    status = "incomplete"
    while len(complete) < target and (planned_queue or (excluded and reserve_queue)):
        if planned_queue:
            slot, seed = planned_queue.popleft()
            replaces = None
            offset = _OFFSETS[slot]
        else:
            reserve_index, seed = reserve_queue.popleft()
            slot, replaces = excluded.popleft()
            offset = _RESERVE_OFFSETS[reserve_index]
        _require(seed in witnessed, "missing claimed seed in scheduled collection prefix")
        witnessed.remove(seed)
        entry = {
            "seed": seed, "source": "planned" if replaces is None else "reserve",
            "replaces_seed": replaces, "planned_slot": slot, "offset": offset,
            "manifest_sha256": manifest_sha, "previous_receipt_sha256": previous,
        }
        try:
            claim, _ = _read_object(output / f"seed-{seed}.json")
            _require(_json_bytes(claim) == _json_bytes(entry), "seed claim does not match schedule")
            directory = output / str(seed)
            _require(directory.is_dir() and not directory.is_symlink(), "invalid seed directory")
            receipt, metrics, checked = _audit_block(
                directory, entry, manifest, known, outcomes_requested=not audit_only,
            )
        except AuditError as exc:
            raise AuditError(f"seed {seed}: {exc}") from exc
        except (KeyError, TypeError, OverflowError, RecursionError) as exc:
            raise AuditError(f"seed {seed}: malformed evidence records") from exc
        previous = receipt["receipt_sha256"]
        receipts.append(receipt)
        audit_totals.update(checked)
        if replaces is not None:
            used_reserves.append(seed)
        if previous in cuts:
            index = len(reconciled_reports)
            _require(index < len(cuts) and previous == cuts[index],
                     "named continuation pauses are out of schedule order")
            _require(receipt["status"] == "paused", "named continuation receipt is not a single sealed pause")
            continuation = continuations[index]
            prior_spend = audit_spend()
            _require(_json_bytes(report_snapshot("paused", spend=prior_spend))
                     == _json_bytes(continuation.marker["prior_audit"]),
                     "continuation prior audit disagrees with independent replay of the paused prefix")
            for name, expected in (
                (_PRIOR_COLLECTION, summary_snapshot("paused")),
                (_PRIOR_CONFIRMATORY, live_snapshot("paused", prior_spend)),
            ):
                _require(_json_bytes(_read_object(continuation.directory / name)[0]) == _json_bytes(expected),
                         f"{name}: archived summary disagrees with the audited paused prefix")
            reconcile_timeout(output, receipt, prior_spend)
            _require(bool(witnessed), "continuation is missing subsequent sealed evidence")
            reconciled_reports.append(continuation.report(seed))
        elif receipt["status"] == "paused":
            status = "paused"
            break
        if receipt["status"] == "complete":
            complete[seed] = metrics
        else:
            excluded.append((slot, seed))
    _require(len(reconciled_reports) == len(cuts), "named continuation pause receipt was not found")
    _require(not witnessed, "unexpected seed evidence after the terminal schedule")
    if len(complete) == target:
        status = "complete"
    summary = output / "collection_summary.json"
    if summary.exists() or summary.is_symlink():
        _require(_json_bytes(_read_object(summary)[0]) == _json_bytes(summary_snapshot(status)),
                 "derived collection summary disagrees with the audited journal")

    spend = None
    if mode == "live":
        final, _ = _read_object(output.parent / "confirmatory_summary.json")
        spend = audit_spend()
        expected = live_snapshot(status, spend)
        if continuations:
            matches = _json_bytes(final) == _json_bytes(expected)
        else:
            expected_budget = expected.pop("budget")
            snapshot = final.get("budget")
            matches = (
                all(final.get(key) == value for key, value in expected.items())
                and isinstance(snapshot, dict)
                and all(snapshot.get(key) == value for key, value in expected_budget.items())
            )
        _require(matches, "confirmatory summary disagrees with the audited schedule or spend ledger")
    report = report_snapshot(status, spend=spend)
    if audit_only:
        return report

    counts = {seed: {arm: row["exact_model_repeat"] for arm, row in metrics.items()}
              for seed, metrics in complete.items()}
    retained: dict[str, Counter[str]] = {_arm_label(arm): Counter() for arm in ARMS}
    summed = (
        "slots", "accepted_model", "exact_model_repeat", "novel_model", "near_novel_model",
        "exact_evaluated_repeat", "fallback", "parent_copy_count", "cross_selector_only_model_repeat",
    )
    attempt_counts = {
        "calls": "attempts", "model_responses": "model_responses",
        "signed_invalid_candidates": "signed_invalid_candidates",
        "repeated_invalid_candidates": "repeated_invalid_candidates",
    }
    insertion_counts = {"new_cell": "new_cells", "replacement": "replacements", "rejected": "rejections"}
    for metrics in complete.values():
        for arm, row in metrics.items():
            totals = retained[_arm_label(arm)]
            totals.update({key: row[key] for key in summed})
            totals.update({key: row["attempts"].get(field, 0) for field, key in attempt_counts.items()})
            totals.update({key: row["insertions"].get(field, 0) for field, key in insertion_counts.items()})
    summed += (*attempt_counts.values(), *insertion_counts.values())
    contrasts = analyze(counts, horizon=horizon)
    if horizon != 200:
        for result in contrasts.values():
            result.update(raw_p=None, holm_p=None)
    secondary_fields = ("qd_auc", "terminal_qd", "occupied_auc", "terminal_coverage")
    secondary_arm_means = {
        _arm_label(arm): {
            field: math.fsum(metrics[arm][field] for metrics in complete.values()) / len(complete)
            for field in secondary_fields
        }
        for arm in ARMS
    } if complete else {}
    return {
        **report,
        "retained_counts": {label: {key: totals[key] for key in summed}
                            for label, totals in retained.items()},
        "retained_totals": {key: sum(totals[key] for totals in retained.values()) for key in summed},
        "seed_metrics": {str(seed): {_arm_label(arm): row for arm, row in metrics.items()}
                         for seed, metrics in complete.items()},
        "secondary_arm_means": secondary_arm_means,
        "primary_contrasts": contrasts,
    }
