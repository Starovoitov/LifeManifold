"""Descriptive v4 summaries of supplied ledger records; no I/O or inference."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from dataclasses import dataclass
from decimal import Decimal

from scripts.deepseek_selector_api import EXPECTED_RELEASE, MODEL, _PricingTables, _column_layout
from scripts.probe_deepseek_selector import NAS_OPS

_TOKEN_FIELDS = (
    "prompt_tokens", "completion_tokens", "total_tokens",
    "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "reasoning_tokens",
)
_CHARGED_FIELDS = ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "completion_tokens")
_PRICE_ROWS = (
    "1m input tokens(cache hit)", "1m input tokens(cache miss)", "1m output tokens",
)
_WINDOWS = ((1, 4), (6, 10))
_SCHEDULE = re.compile(
    r"peak hours are 01:00\s*-\s*04:00 and 06:00\s*-\s*10:00 utc, "
    r"monday through friday, excluding chinese public holidays\. "
    r"all other hours are off-peak, including weekends and chinese public holidays in full\."
)
_CHINA_TIME = timezone(timedelta(hours=8))
# State Council notices: observed nationwide days off, including adjusted weekdays.
_HOLIDAY_NOTICES = {
    2026: "https://www.gov.cn/zhengce/zhengceku/202511/content_7047091.htm",
    2027: "https://www.gov.cn/gongbao/2026/issue_13106/202611/content_7086651.html",
}
_HOLIDAY_RANGES = {
    2026: ((1, 1, 3), (2, 15, 23), (4, 4, 6), (5, 1, 5), (6, 19, 21), (9, 25, 27), (10, 1, 7)),
    2027: ((1, 1, 3), (2, 5, 13), (4, 3, 5), (5, 1, 5), (6, 9, 9), (9, 15, 15), (10, 1, 7)),
}


@dataclass(frozen=True)
class Tariff:
    """USD per 1M cached input, uncached input, and output tokens, in that order."""

    peak: tuple[Decimal, Decimal, Decimal]
    off_peak: tuple[Decimal, Decimal, Decimal]
    utc_schedule_verified: bool


class _PricingPage(_PricingTables):
    def __init__(self):
        super().__init__()
        self.text = []
        self._hidden = None

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self._hidden = tag
        super().handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if tag == self._hidden:
            self._hidden = None
        super().handle_endtag(tag)

    def handle_data(self, data):
        if self._hidden is None:
            self.text.append(data)
            super().handle_data(data)


def _expanded_rows(table):
    """Resolve the model-column position and all inherited pricing labels."""
    layout = iter(_column_layout(table))
    cells = {}
    for index, row in enumerate(table):
        if row:
            for (text, start, stop), (_, _, rowspan) in zip(next(layout), row, strict=True):
                for column in range(start, stop):
                    cells[column] = (text.casefold(), index + rowspan)
        yield {column: text for column, (text, end) in cells.items() if end > index}


def parse_tariff(raw_html: bytes) -> Tariff:
    """Parse the archived first-party USD table, never fetch or substitute prices.

    An unrecognized schedule disables time-specific pricing, not the peak scenario.
    A missing, conflicting, or unrecognized USD model table raises ValueError.
    """
    page = _PricingPage()
    page.feed(raw_html.decode("utf-8"))
    page.close()
    tables = [list(_expanded_rows(table)) for table in page.tables]
    matches = [
        (rows, column)
        for rows in tables
        for row in rows if row.get(0) == "model"
        for column, label in row.items() if column > 0 and label == MODEL
    ]
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous DeepSeek Pro price table")
    rows, column = matches[0]
    releases = [row.get(column) for row in rows if row.get(0) == "model version"]
    if releases != [EXPECTED_RELEASE]:
        raise ValueError("Price table does not verify the expected serving release")
    prices = {}
    for row in rows:
        if row.get(0) != "pricing":
            continue
        left = {re.sub(r"\s+\(", "(", row.get(i, "")) for i in range(1, column)}
        categories = left.intersection(_PRICE_ROWS)
        tiers = left.intersection({"peak", "off-peak"})
        price = row.get(column, "")
        if len(categories) != 1 or len(tiers) != 1 or not re.fullmatch(r"\$\s*\d+(?:\.\d+)?", price):
            raise ValueError("Unrecognized DeepSeek Pro USD price row")
        key = (categories.pop(), tiers.pop())
        if key in prices:
            raise ValueError("Ambiguous DeepSeek Pro USD price row")
        prices[key] = Decimal(price[1:].strip())
    if len(prices) != 6:
        raise ValueError("Incomplete DeepSeek Pro USD price table")
    peak = tuple(prices[category, "peak"] for category in _PRICE_ROWS)
    off_peak = tuple(prices[category, "off-peak"] for category in _PRICE_ROWS)
    prose = " ".join(" ".join(page.text).casefold().split()).replace("–", "-").replace("—", "-")
    verified = bool(_SCHEDULE.search(prose)) and all(2 * low == high for low, high in zip(off_peak, peak))
    return Tariff(peak, off_peak, verified)


def _utc(value):
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return stamp if stamp.utcoffset() == timedelta(0) else None


def _holiday(local_day: date) -> bool | None:
    ranges = _HOLIDAY_RANGES.get(local_day.year)
    if ranges is None:
        return None
    return any(local_day.month == month and start <= local_day.day <= end
               for month, start, end in ranges)


def _attempt_tier(row):
    """Price only when the entire recorded UTC interval lies in one known tier."""
    start, end = (_utc(row.get(f"{side}_at_utc")) for side in ("started", "ended"))
    if start is None or end is None or start > end:
        return None, "missing_or_invalid_attempt_utc"
    # The English schedule gives UTC windows; the Chinese page confirms local
    # holiday dates (UTC+8). Make-up workdays do not override "all weekends."
    day, last_day = start.date(), end.date()
    tier = None
    while True:
        midnight = datetime.combine(day, time(), timezone.utc)
        lo = (start - midnight).total_seconds() if day == start.date() else 0
        hi = (end - midnight).total_seconds() if day == last_day else 86400
        windows = [(a * 3600, b * 3600) for a, b in _WINDOWS
                   if lo < b * 3600 and hi >= a * 3600]
        if windows and day.weekday() < 5:
            holiday = _holiday((midnight + timedelta(hours=_WINDOWS[0][0])).astimezone(_CHINA_TIME).date())
            if holiday is None:
                return None, "holiday_calendar_unavailable"
            if not holiday:
                if not any(a <= lo <= hi < b for a, b in windows):
                    return None, "crosses_tariff_boundary"
                day_tier = "peak"
            else:
                day_tier = "off_peak"
        else:
            day_tier = "off_peak"
        if tier is not None and tier != day_tier:
            return None, "crosses_tariff_boundary"
        tier = day_tier
        if day == last_day:
            return tier, None
        day += timedelta(days=1)


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _ratio(count, denominator):
    return {"count": count, "denominator": denominator,
            "rate": count / denominator if denominator else None}


def _observed(values, total):
    return {"observed_attempts": len(values), "missing_attempts": total - len(values),
            "observed_sum": sum(values) if values else None}


def _cost(counts, prices):
    return sum(count * price for count, price in zip(counts, prices, strict=True)) / 1_000_000


def _cost_summary(costs, total):
    subtotal = float(sum(costs)) if costs or not total else None
    return {"priced_attempts": len(costs), "unpriced_attempts": total - len(costs),
            "observed_subtotal_usd": subtotal,
            "complete_usd": subtotal if len(costs) == total else None}


def summarize_resources(attempts, tariff: Tariff | None) -> dict:
    """Summarize every logged attempt, including retries, failures and excluded arms.

    Missing usage is never assumed to be free. Require observed cache-hit,
    cache-miss and output counts to price an attempt; reject inconsistent
    supplied prompt/total counts. Compare time-specific and peak estimates on
    the same subset, and additionally show peak on all priceable usage.
    """
    attempts = list(attempts)
    total = len(attempts)
    responses = valid = usage_reports = response_usage_reports = reasoning_details = 0
    statuses, tiers, unpriced = Counter(), Counter(), Counter()
    usage = {field: [] for field in _TOKEN_FIELDS}
    elapsed_ms = []
    utc_costs, matched_peak_costs, peak_costs = [], [], []
    for row in attempts:
        response = row.get("model_response") is True
        responses += response
        valid += response and row.get("schema_valid") is True
        statuses[row.get("schema_status") or "unavailable"] += 1
        available = row.get("usage_available") is True
        usage_reports += available
        response_usage_reports += response and available
        reasoning_details += available and row.get("reasoning_details_available") is True
        tokens = {field: _count(row.get(field)) if available else None for field in usage}
        for field, value in tokens.items():
            if value is not None:
                usage[field].append(value)
        elapsed = _count(row.get("elapsed_ms"))
        if elapsed is not None:
            elapsed_ms.append(elapsed)
        if tariff is None:
            unpriced["tariff_unavailable"] += 1
            continue
        counts = tuple(tokens[field] for field in _CHARGED_FIELDS)
        if None in counts:
            unpriced["missing_billable_usage"] += 1
            continue
        hit, miss, output = counts
        if (tokens["prompt_tokens"] not in (None, hit + miss)
                or tokens["total_tokens"] not in (None, hit + miss + output)):
            unpriced["inconsistent_billable_usage"] += 1
            continue
        peak_costs.append(_cost(counts, tariff.peak))
        if not tariff.utc_schedule_verified:
            unpriced["unverified_utc_schedule"] += 1
            continue
        tier, reason = _attempt_tier(row)
        if reason is not None:
            unpriced[reason] += 1
            continue
        tiers[tier] += 1
        utc_costs.append(_cost(counts, tariff.peak if tier == "peak" else tariff.off_peak))
        matched_peak_costs.append(peak_costs[-1])

    return {
        "http_attempts": total,
        "model_responses_per_attempt": _ratio(responses, total),
        "schema_valid_per_model_response": _ratio(valid, responses),
        "schema_status_counts": dict(sorted(statuses.items())),
        "usage_available_per_attempt": _ratio(usage_reports, total),
        "usage_available_per_model_response": _ratio(response_usage_reports, responses),
        "reasoning_details_available_per_attempt": _ratio(reasoning_details, total),
        "tokens": {field: _observed(values, total) for field, values in usage.items()},
        "attempt_elapsed_ms": _observed(elapsed_ms, total),
        "modeled_cost": {
            "tariff_usd_per_million": None if tariff is None else {
                tier: {field: str(price) for field, price in zip(_CHARGED_FIELDS, prices, strict=True)}
                for tier, prices in (("peak", tariff.peak), ("off_peak", tariff.off_peak))
            },
            "utc_schedule_verified": None if tariff is None else tariff.utc_schedule_verified,
            "recorded_utc": _cost_summary(utc_costs, total),
            "all_peak_same_usage": _cost_summary(matched_peak_costs, total),
            "all_peak_all_priceable_usage": _cost_summary(peak_costs, total),
            "recorded_utc_priced_attempts_by_tier": dict(sorted(tiers.items())),
            "recorded_utc_unpriced_reasons": dict(sorted(unpriced.items())),
            "holiday_calendar_sources": _HOLIDAY_NOTICES.copy(),
            "modeling_note": (
                "Not a bill; estimates cover logged attempts only. Recorded-UTC estimates require "
                "one known rate throughout the recorded request interval (half-open peak windows). "
                "Chinese holidays are modeled "
                "as State Council observed days off in China local time. DeepSeek does not "
                "specify a billing timestamp or how adjusted holidays are treated; all weekends "
                "are modeled off-peak. Unpriceable attempts are not imputed."
            ),
        },
    }


def _genotype(task, value):
    """Use ordered operations or row-major tiles, independent of record IDs/hashes."""
    field = "ops" if task == "nas" else "rows"
    values = value[field] if isinstance(value, dict) and value.keys() == {field} else None
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"Missing canonical {task} genotype")
    if task == "nas":
        if len(values) == 6 and all(op in NAS_OPS for op in values):
            return tuple(values)
    elif len(values) == 14 and all(
        isinstance(row, str) and len(row) == 14 and set(row) <= {"0", "1"} for row in values
    ):
        return tuple("".join(values))
    raise ValueError(f"Invalid canonical {task} genotype")


def _distance(parent, candidate):
    return sum(left != right for left, right in zip(parent, candidate, strict=True))


def _locality(histogram):
    # JSON object keys are strings; order by numeric distance.
    return {"hamming_distance_counts": {str(k): histogram[k] for k in sorted(histogram)},
            "parent_copies": _ratio(histogram[0], sum(histogram.values()))}


def _seconds(value):
    if value is None:
        return None
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("Elapsed wall seconds must be finite and nonnegative")
    return value


def describe_run(initialization, search, attempts, *, task, arm, elapsed_seconds, tariff) -> dict:
    """Describe one complete v4 run from its ordered evaluated proposal records.

    Use summarize_resources for excluded or partial runs. Wall time is supplied
    by the caller from arm execution timestamps and is not the sum of API times.
    """
    if (task not in {"nas", "binary"} or arm not in {"D-U", "D-M", "G-U", "G-M", "R-U"}
            or (arm == "R-U" and task != "nas")):
        raise ValueError("Unknown v4 task or arm")
    initialization, search, attempts = map(list, (initialization, search, attempts))
    for rows, size, phase in ((initialization, 20, "initialization"), (search, 200, "search")):
        if len(rows) != size or any(row.get("step") != i or row.get("status") != "evaluated"
                                    for i, row in enumerate(rows, 1)):
            raise ValueError(f"Expected {size} ordered, evaluated {phase} proposals")
    deepseek = arm.startswith("D-")
    if not deepseek and attempts:
        raise ValueError("Only DeepSeek arms have API attempts")
    history = {_genotype(task, row["candidate_after_repair"]) for row in initialization}
    parents, evaluated, model, insertions = Counter(), Counter(), Counter(), Counter()
    repeats = fallbacks = responding_slots = 0
    for row in search:
        parent = _genotype(task, row["parent_genotype"])
        candidate = _genotype(task, row["candidate_after_repair"])
        parents[parent] += 1
        evaluated[_distance(parent, candidate)] += 1
        repeats += candidate in history
        history.add(candidate)
        insertion = row["insertion"]
        if insertion not in {"new_cell", "replacement", "rejected"}:
            raise ValueError("Unrecognized insertion outcome")
        insertions[insertion] += 1
        if deepseek:
            responding_slots += row["model_responses"] > 0
            if row["generator_used"] == "deepseek" and row["fallback"] is False:
                accepted = _genotype(task, row["candidate_before_repair"])
                model[_distance(parent, accepted)] += 1
            elif row["generator_used"] == "mutation" and row["fallback"] is True:
                fallbacks += 1
            else:
                raise ValueError("Unrecognized DeepSeek proposal outcome")

    n = len(search)
    concentration = sum(count**2 for count in parents.values()) / n**2
    coverages = [row["coverage"] for row in search]
    return {
        "task": task, "arm": arm, "search_proposals": n,
        "wall_seconds": _seconds(elapsed_seconds),
        "terminal_qd_score": search[-1]["qd_score"],
        "occupied_cell_auc": math.fsum([0.5 * coverages[0], *coverages[1:-1], 0.5 * coverages[-1]]) / (n - 1),
        "parent_used_by_generator": arm != "R-U",
        "parent_concentration": None if arm == "R-U" else {
            "distinct_selected_parents": len(parents),
            "sum_squared_shares": concentration,
            "effective_parent_count": 1 / concentration,
        },
        "evaluated_pipeline": _locality(evaluated),
        "repeated_evaluated_candidates": _ratio(repeats, n),
        "new_cell_insertions": _ratio(insertions["new_cell"], n),
        "within_cell_insertions": _ratio(insertions["replacement"], n),
        "model_pipeline": None if not deepseek else {
            "accepted_model_proposals": _locality(model),
            "slots_with_model_response": _ratio(responding_slots, n),
            "schema_valid_slots": _ratio(sum(model.values()), n),
            "fallback_slots": _ratio(fallbacks, n),
        },
        "resources": summarize_resources(attempts, tariff),
    }
