"""Verify Study 3 release and pricing inputs from the official pricing page."""

import re
from dataclasses import dataclass
from http.client import HTTPException
from urllib import error, request

from scripts.deepseek_selector_api import PRICING_URL, CollectionPause
from scripts.deepseek_selector_v4_behavior import _PricingPage, _expanded_rows, parse_tariff
from scripts.probe_deepseek_selector import _NoRedirect

from .request import MODEL

MAX_PAGE_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class Pricing:
    hit_usd_per_million: str
    miss_usd_per_million: str
    output_usd_per_million: str
    max_input_tokens: int


def _context_ceiling(raw: bytes) -> int:
    page = _PricingPage()
    page.feed(raw.decode("utf-8"))
    page.close()
    bounds = []
    for table in page.tables:
        rows = list(_expanded_rows(table))
        for row in rows:
            if row.get(0) != "model":
                continue
            for column, model in row.items():
                if column == 0 or model != MODEL:
                    continue
                bounds.extend(
                    record.get(column, "") for record in rows
                    if record.get(0) in {"context length", "context window"}
                )
    if len(bounds) != 1:
        raise ValueError("Missing or ambiguous DeepSeek Pro context limit")
    match = re.fullmatch(r"([0-9]{1,8}|[0-9]{1,3}(?:,[0-9]{3}){1,2})\s*([km]?)"
                         r"(?:\s+tokens?)?", bounds[0])
    if match is None:
        raise ValueError("Unrecognized DeepSeek Pro context limit")
    value = int(match[1].replace(",", "")) * {"": 1, "k": 1024, "m": 1024**2}[match[2]]
    if not 1024 <= value <= 16 * 1024**2:
        raise ValueError("Invalid DeepSeek Pro context limit")
    # Reserve for the entire published context, not a local tokenizer estimate.
    # Binary units are at least as large as decimal K/M.
    return value


def verify_pricing(raw: bytes) -> Pricing:
    if not raw or len(raw) > MAX_PAGE_BYTES:
        raise ValueError("DeepSeek pricing page has an invalid size")
    tariff = parse_tariff(raw)  # includes the exact alias-to-release association
    upper_rates = tuple(format(max(pair), "f") for pair in zip(tariff.peak, tariff.off_peak, strict=True))
    return Pricing(*upper_rates, _context_ceiling(raw))


def fetch_pricing(*, opener=None) -> bytes:
    """Fetch the fixed first-party page once without API credentials or redirects."""
    if opener is None:
        opener = request.build_opener(request.ProxyHandler({}), _NoRedirect())
    req = request.Request(PRICING_URL, headers={"Accept": "text/html", "Accept-Encoding": "identity"})
    try:
        with opener.open(req, timeout=20) as reply:
            if reply.getcode() != 200:
                raise ValueError("Unsuccessful DeepSeek pricing response")
            return reply.read(MAX_PAGE_BYTES + 1)
    except error.HTTPError as exc:
        exc.close()
        raise CollectionPause(f"DeepSeek pricing verification failed (HTTP {exc.code}).") from None
    except (OSError, HTTPException, ValueError):
        raise CollectionPause("DeepSeek pricing page is unavailable.") from None
