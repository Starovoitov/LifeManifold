"""Offline reference for the Study 3 repeat endpoint and matched contrasts."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from random import Random
from statistics import median
from typing import TypeAlias

from .prompt import Genotype, canonical_id

Arm: TypeAlias = tuple[int, int, str]
ARMS: tuple[Arm, ...] = tuple(
    (goal, history, selector) for goal in (0, 1) for history in (0, 1) for selector in ("U", "M")
)
FAMILY = ("H", "G", "GH", "HS", "GS")
_TERMS = (*FAMILY, "S", "GHS")


@dataclass(frozen=True)
class Slot:
    model_ops: Genotype | None
    evaluated_ops: Genotype


@dataclass(frozen=True)
class RepeatCounts:
    slots: int
    accepted_model: int
    exact_model_repeat: int
    novel_model: int
    near_novel_model: int
    distinct_valid_model: int
    exact_evaluated_repeat: int
    fallback: int


def repeat_counts(
    initialization: Sequence[Genotype], slots: Sequence[Slot], *, horizon: int = 200
) -> RepeatCounts:
    """Score each slot against the same latent own history in all arms."""
    if len(initialization) != 20 or horizon < 1 or len(slots) != horizon:
        raise ValueError("expected 20 initialization proposals and a complete search trajectory")
    seen = {canonical_id(ops) for ops in initialization}
    distinct_model: set[str] = set()
    accepted = repeats = near = evaluated_repeats = 0
    for slot in slots:
        evaluated_id = canonical_id(slot.evaluated_ops)
        if slot.model_ops is not None:
            model_id = canonical_id(slot.model_ops)
            if model_id != evaluated_id:
                raise ValueError("usable model proposal must be evaluated unchanged under identity repair")
            accepted += 1
            distinct_model.add(model_id)
            if model_id in seen:
                repeats += 1
            elif any(sum(a != b for a, b in zip(model_id, prev, strict=True)) == 1 for prev in seen):
                near += 1
        evaluated_repeats += evaluated_id in seen
        seen.add(evaluated_id)
    return RepeatCounts(horizon, accepted, repeats, accepted - repeats, near,
                        len(distinct_model), evaluated_repeats, horizon - accepted)


def numerators(counts: Mapping[Arm, int], horizon: int = 200) -> dict[str, int]:
    """Integer contrasts; divide by horizon and by the term's averaging factor."""
    if counts.keys() != set(ARMS) or any(type(c) is not int or not 0 <= c <= horizon for c in counts.values()):
        raise ValueError("need one in-range integer count for each of the eight arms")
    out = dict.fromkeys(_TERMS, 0)
    for (goal, history, selector), count in counts.items():
        g, h, s = 2 * goal - 1, 2 * history - 1, 1 if selector == "U" else -1
        for key, sign in zip(_TERMS, (h, g, g * h, h * s, g * s, s, g * h * s), strict=True):
            out[key] += sign * count
    return out


def _conditional_signed_rank(values: Sequence[int]) -> tuple[float, float | None]:
    """Exact sign enumeration via a histogram of positive doubled rank sums."""
    order = sorted((abs(x), x > 0) for x in values if x)
    if not order:
        return 1.0, None
    weights = []
    plus = start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and order[end][0] == order[start][0]:
            end += 1
        doubled_rank = start + 1 + end
        weights.extend([doubled_rank] * (end - start))
        plus += doubled_rank * sum(positive for _, positive in order[start:end])
        start = end
    total = sum(weights)
    distribution = [1] + [0] * total
    for w in weights:
        for r in range(total, w - 1, -1):
            distribution[r] += distribution[r - w]
    distance = abs(2 * plus - total)
    extreme = sum(n for r, n in enumerate(distribution) if abs(2 * r - total) >= distance)
    return extreme / (1 << len(weights)), (2 * plus - total) / total


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    pos = (len(sorted_values) - 1) * q
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (pos - low) * (sorted_values[high] - sorted_values[low])


def analyze(
    complete_seeds: Mapping[int, Mapping[Arm, int]], *, horizon: int = 200
) -> dict[str, dict]:
    """Analyze the primary endpoint from complete, equally weighted matched sets."""
    n = len(complete_seeds)
    if horizon < 1 or n > 20:
        raise ValueError("expected a positive horizon and at most 20 complete matched seeds")
    if not n:
        return {}
    rows = [numerators(complete_seeds[seed], horizon) for seed in sorted(complete_seeds)]
    rng = Random(0)
    bootstrap = [tuple(rng.randrange(n) for _ in range(n)) for _ in range(10_000)] if n >= 2 else []
    results = {}
    for term in _TERMS:
        values = [row[term] for row in rows]
        denominator = horizon * 2 ** (3 - len(term))
        rates = [100 * value / denominator for value in values]
        samples = sorted(100 * sum(values[i] for i in ix) / (n * denominator) for ix in bootstrap)
        p, rb = _conditional_signed_rank(values)
        results[term] = {
            "seed_differences_pp": rates,
            "mean_pp": 100 * sum(values) / (n * denominator),
            "mean_interval_pp": tuple(_percentile(samples, q) for q in (0.025, 0.975)) if samples else None,
            "hodges_lehmann_pp": 50 * median(
                a + b for i, a in enumerate(values) for b in values[i:]
            ) / denominator,
            "rank_biserial": rb,
            "raw_p": p if n == 20 and term in FAMILY else None,
            "holm_p": None,
        }
    if n == 20:
        running_max = 0.0
        for i, term in enumerate(sorted(FAMILY, key=lambda x: results[x]["raw_p"])):
            running_max = max(running_max, min(1.0, (len(FAMILY) - i) * results[term]["raw_p"]))
            results[term]["holm_p"] = running_max
    return results
