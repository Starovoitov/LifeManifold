"""In-process spend guard shared by all Study 3 request workers."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from threading import Lock

from scripts.deepseek_selector_api import CollectionPause

from .request import MAX_TOKENS

_TOKEN_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
    "reasoning_tokens",
)


def _decimal_units(text: str, places: int, field: str, *, positive: bool = False) -> int:
    match = re.fullmatch(r"([0-9]+)(?:\.([0-9]+))?", text) if isinstance(text, str) else None
    requirement = "a positive" if positive else "a nonnegative"
    message = f"{field} must be {requirement} decimal string with at most {places} fractional digits"
    if match is None:
        raise ValueError(message)
    whole, fraction = match[1], match[2] or ""
    if len(fraction) > places:
        raise ValueError(message)
    units = int(whole + fraction.ljust(places, "0"))
    if positive and units == 0:
        raise ValueError(message)
    return units


@dataclass(frozen=True, eq=False)
class _Ticket:
    # Identity, not reservation_id, ties the ticket to its issuing guard.
    reservation_id: int
    reserved_picodollars: int


class Budget:
    """Reserve each HTTP attempt separately, including retries.

    All values in receipts and snapshots are JSON primitives. Prices are
    configured ceilings, not a claim about what the provider actually bills.
    This guard has no automatic refund, expiry, or cross-process persistence.
    A caller may restore totals from an audited prefix whose admissions all
    settled within their reservations and whose original budget terms apply.
    """

    def __init__(
        self,
        cap_usd: str,
        cache_hit_usd_per_million: str,
        cache_miss_usd_per_million: str,
        output_usd_per_million: str,
        max_input_tokens: int,
        *,
        initial_charged_picodollars: int = 0,
        initial_admissions: int = 0,
    ) -> None:
        self._cap = _decimal_units(cap_usd, 12, "cap_usd")
        # One millionth of a USD/million price is one picodollar per token.
        self._hit_rate = _decimal_units(
            cache_hit_usd_per_million, 6, "cache_hit_usd_per_million", positive=True
        )
        self._miss_rate = _decimal_units(
            cache_miss_usd_per_million, 6, "cache_miss_usd_per_million", positive=True
        )
        self._output_rate = _decimal_units(
            output_usd_per_million, 6, "output_usd_per_million", positive=True
        )
        if type(max_input_tokens) is not int or max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be a positive integer")
        self._max_input = max_input_tokens
        self._max_input_rate = max(self._hit_rate, self._miss_rate)
        self._per_attempt = max_input_tokens * self._max_input_rate + MAX_TOKENS * self._output_rate
        if type(initial_admissions) is not int or initial_admissions < 0:
            raise ValueError("initial_admissions must be a nonnegative integer")
        if type(initial_charged_picodollars) is not int or not 0 <= initial_charged_picodollars <= self._cap:
            raise ValueError("initial_charged_picodollars must be an integer within the spend cap")
        if (
            (initial_admissions and self._per_attempt > self._cap)
            or initial_charged_picodollars > initial_admissions * self._per_attempt
        ):
            raise ValueError("Initial charges and admissions are inconsistent with the budget terms")
        self._lock = Lock()
        self._charged = initial_charged_picodollars
        self._next_id = initial_admissions + 1
        self._outstanding: set[_Ticket] = set()
        self._pause_reason: str | None = None

    @property
    def reservation_picodollars(self) -> int:
        """Worst-case charge reserved for each admitted request."""
        return self._per_attempt

    def reserve(self) -> _Ticket:
        """Admit one attempt, or raise CollectionPause without making a reservation."""
        with self._lock:
            if self._pause_reason is not None:
                raise CollectionPause(self._pause_reason)
            if self._charged + (len(self._outstanding) + 1) * self._per_attempt > self._cap:
                raise CollectionPause("Study 3 spend cap would be exceeded by another attempt.")
            ticket = _Ticket(self._next_id, self._per_attempt)
            self._outstanding.add(ticket)
            self._next_id += 1
            return ticket

    def _charge(self, tokens: Mapping[str, object] | None) -> tuple[int, str, str | None]:
        retained = (self._per_attempt, "reservation_retained")
        if not isinstance(tokens, Mapping):
            return *retained, None

        counts: list[int | None] = []
        malformed = False
        for field in _TOKEN_FIELDS:
            value = tokens.get(field)
            if value is None or (type(value) is int and value >= 0):
                counts.append(value)
            else:
                malformed = True
                counts.append(None)
        prompt, output, total, hits, misses, reasoning = counts

        # Even partial metadata can disprove a bound or contradict a known total.
        cache_min = (hits or 0) + (misses or 0)
        cache_complete = hits is not None and misses is not None
        prompt_min = prompt if prompt is not None else cache_min
        prompt_max = prompt if prompt is not None else cache_min if cache_complete else None
        if (
            (prompt is not None and (cache_min > prompt or (cache_complete and cache_min != prompt)))
            or bool(reasoning)  # Study 3 explicitly disables thinking.
            or (total is not None and (
                total < prompt_min + (output or 0)
                or (prompt_max is not None and output is not None and total != prompt_max + output)
            ))
        ):
            return *retained, "contradictory_usage"

        max_total = (
            (self._max_input if prompt_max is None else prompt_max)
            + (MAX_TOKENS if output is None else output)
        )
        reason = "usage_exceeds_bounds" if (
            prompt_min > self._max_input
            or (output is not None and output > MAX_TOKENS)
            or (total is not None and total > max_total)
        ) else None

        if malformed or prompt is None or output is None:
            return *retained, reason
        output_charge = output * self._output_rate
        if hits is not None and misses is not None:
            return hits * self._hit_rate + misses * self._miss_rate + output_charge, "exact", reason
        return prompt * self._max_input_rate + output_charge, "upper_bound", reason

    def settle(self, ticket: _Ticket, tokens: Mapping[str, object] | None) -> dict:
        """Consume a ticket once and report the charge; None means no known usage.

        A receipt reports any latched pause, so callers can journal the attempt
        before raising CollectionPause. Already-admitted attempts still settle.
        """
        with self._lock:
            if not isinstance(ticket, _Ticket) or ticket not in self._outstanding:
                raise ValueError("expected an outstanding reservation from this budget")
            charged, status, reason = self._charge(tokens)
            self._outstanding.remove(ticket)
            self._charged += charged
            if self._pause_reason is None:
                self._pause_reason = reason
            return {
                "reservation_id": ticket.reservation_id,
                "reserved_picodollars": self._per_attempt,
                "charged_picodollars": charged,
                "status": status,
                "pause_reason": self._pause_reason,
            }

    def snapshot(self) -> dict:
        """Return a consistent view; remaining may be negative on a bound violation."""
        with self._lock:
            reserved = len(self._outstanding) * self._per_attempt
            return {
                "cap_picodollars": self._cap,
                "charged_picodollars": self._charged,
                "reserved_picodollars": reserved,
                "remaining_picodollars": self._cap - self._charged - reserved,
                "pause_reason": self._pause_reason,
            }
