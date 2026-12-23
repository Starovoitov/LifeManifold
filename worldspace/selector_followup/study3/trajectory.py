"""Run one Study 3 NAS trajectory without owning the proposal transport."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from hashlib import sha256
from typing import cast

from .. import search
from . import prompt
from .analysis import ARMS, Arm

ProposalCallback = Callable[[str, search.Genotype, str, search.Emit], search.ProposalResult]


def _ops(genotype: search.Genotype) -> prompt.Genotype:
    ops = genotype.get("ops")
    if genotype.keys() != {"ops"} or not isinstance(ops, (list, tuple)):
        raise ValueError("expected a NAS genotype containing only an ops array")
    return tuple(cast(list[str] | tuple[str, ...], ops))


def _invalid_ops_digest(parsed: object) -> str | None:
    if not isinstance(parsed, dict) or parsed.keys() != {"ops"}:
        return None
    ops = parsed["ops"]
    if not isinstance(ops, list) or not all(isinstance(op, str) for op in ops):
        return None
    try:
        prompt.canonical_id(tuple(ops))
    except ValueError:
        return search._digest(ops)
    return None


def run_trajectory(
    task: search.Task,
    state: search.State,
    arm: Arm,
    propose: ProposalCallback,
    emit: search.Emit,
    *,
    steps: int = 200,
) -> search.Record:
    """Run serial slots from an independently initialized state without mutating it.

    The collector verifies and logs initialization. This runner rebuilds its
    own history from the initialization records, not from surviving elites or
    the supplied state's mutable history. The callback receives the exact user
    prompt; it owns the fixed request envelope (including ``prompt.SYSTEM``)
    and all retries, emitting their attempt records before returning. A slot
    intent is emitted before the callback can start a request.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown Study 3 arm {arm!r}")
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if len(state.initial_records) != search.INITIAL_PROPOSALS:
        raise ValueError(f"expected {search.INITIAL_PROPOSALS} initialization proposals")

    goal, show_history, selector = arm
    history: dict[str, prompt.Genotype] = {}
    initial_hashes = set()
    for record in state.initial_records:
        genotype = record["candidate_after_repair"]
        ops = _ops(genotype)
        history[prompt.canonical_id(ops)] = ops
        initial_hashes.add(search.genotype_hash(genotype))
    own = search.State(deepcopy(state.archive), deepcopy(state.rng), initial_hashes, [])

    initial_qd_score = search._qd_score(own.archive)
    initial_coverage = len(own.archive)
    qd_scores: list[float] = []
    coverages: list[int] = []
    insertions: Counter[str] = Counter()
    attempts = model_responses = model_accepts = fallbacks = 0

    for step in range(1, steps + 1):
        parent = search.select_parent(
            own.archive, task.resolution, "uniform" if selector == "U" else "minimum", own.rng
        )
        history_ids = sorted(history)
        user_prompt = prompt.render_user(
            _ops(parent.genotype), history.values(), goal=bool(goal), history=bool(show_history)
        )
        prompt_bytes = user_prompt.encode("utf-8")
        coordinates = {"task": task.name, "phase": "search", "step": step}
        record = search._record(task, None, "search", step, parent)
        record.update(
            arm=list(arm),
            history_digest=search._digest(history_ids),
            history_size=len(history_ids),
            user_prompt_digest=sha256(prompt_bytes).hexdigest(),
            user_prompt_bytes=len(prompt_bytes),
            invalid_ops_sha256=None,
            model_canonical_id=None,
            evaluated_canonical_id=None,
            exact_model_repeat=False,
            exact_evaluated_repeat=None,
        )

        def attempt_emit(attempt: search.Record, *, identity: search.Record = coordinates) -> None:
            emit({
                **deepcopy(attempt), **identity, "event": "attempt", "arm": list(arm),
            })

        emit({
            **coordinates, "event": "proposal_started", "arm": list(arm),
            "user_prompt_digest": record["user_prompt_digest"],
        })
        result = propose(task.name, deepcopy(parent.genotype), user_prompt, attempt_emit)
        tries, replies = result.attempts, result.model_responses
        if type(tries) is not int or type(replies) is not int or not 0 <= replies <= tries:
            raise ValueError("inconsistent proposal attempt and response counts")
        record.update(attempts=tries, model_responses=replies)
        if replies == 0:
            abort = search.TechnicalAbort(step)
            record.update(status="technical_abort", abort_reason=abort.reason)
            emit(record)
            raise abort

        candidate = result.candidate
        fallback = candidate is None
        if candidate is None:
            candidate = task.mutate(deepcopy(parent.genotype), own.rng)
        ops = _ops(candidate)
        evaluated_id = prompt.canonical_id(ops)
        repeated = evaluated_id in history
        record.update(
            fallback=fallback,
            # Only the validated, accepted genotype may be logged as parsed.
            model_parsed=None if fallback else deepcopy(candidate),
            invalid_ops_sha256=_invalid_ops_digest(result.parsed) if fallback else None,
            model_canonical_id=None if fallback else evaluated_id,
            evaluated_canonical_id=evaluated_id,
            exact_model_repeat=not fallback and repeated,
            exact_evaluated_repeat=repeated,
        )
        search._evaluate(task, own, candidate, "mutation" if fallback else "deepseek", record)
        history[evaluated_id] = ops

        attempts += tries
        model_responses += replies
        model_accepts += not fallback
        fallbacks += fallback
        qd_scores.append(record["qd_score"])
        coverages.append(record["coverage"])
        insertions[record["insertion"]] += 1
        emit(record)

    return {
        "task": task.name,
        "arm": list(arm),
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
