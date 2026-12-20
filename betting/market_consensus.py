"""Comparable, single-response full-time 1X2 bookmaker lines."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from datetime import timedelta
from statistics import median

from betting.market_math import proportional_devig


PICKS = ("H", "D", "A")
QUOTE_MAX_AGE = timedelta(minutes=30)
MAX_BOOKMAKERS = 12
# Prefer the provider with the widest independent archive coverage.
VALIDATED_1X2_BOOKMAKERS = ("bet365", "bwin", "pinnacle")
VALIDATED_BOOK_RULE = "validated-book-priority"


def bookmaker_lines(entries) -> list[dict]:
    """Validate intact lines and discard names with conflicting triplets."""
    if not isinstance(entries, list):
        return []
    by_book = defaultdict(dict)
    for entry in entries[:MAX_BOOKMAKERS]:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("odds"), Mapping):
            continue
        name = " ".join(str(entry.get("bookmaker") or "").split())
        odds = entry["odds"]
        probabilities = proportional_devig(odds, PICKS, bookmaker_by_pick=dict.fromkeys(PICKS, name))
        if probabilities is None:
            continue
        triplet = tuple(float(odds[pick]) for pick in PICKS)
        if not 0.85 <= sum(1 / price for price in triplet) <= 1.35:
            continue
        by_book[name.casefold()][triplet] = {
            "bookmaker": name, "odds": dict(zip(PICKS, triplet)), "probabilities": probabilities,
        }
    return [next(iter(lines.values())) for lines in by_book.values() if len(lines) == 1]


def market_consensus(lines: list[dict]) -> dict | None:
    if len(lines) < 2:
        return None
    samples = {key: [line["probabilities"][key] for line in lines] for key in PICKS}
    center = {key: median(values) for key, values in samples.items()}
    total = sum(center.values())
    return {
        "probabilities": {key: value / total for key, value in center.items()},
        "books": len(lines),
        "spread": max(max(values) - min(values) for values in samples.values()),
    }


def consensus_movement(before: list[dict], after: list[dict]) -> dict | None:
    """Compare two responses using only the bookmaker names present in both."""
    old = {line["bookmaker"].casefold(): line for line in before}
    new = {line["bookmaker"].casefold(): line for line in after}
    books = sorted(old.keys() & new.keys())
    if len(books) < 2:
        return None
    # Hold the book set constant, so a change of feed coverage cannot move the estimate.
    early = market_consensus([old[name] for name in books])["probabilities"]
    late = market_consensus([new[name] for name in books])["probabilities"]
    delta = {key: late[key] - early[key] for key in PICKS}
    supporting = {
        key: sum(
            (new[name]["probabilities"][key] - old[name]["probabilities"][key]) * (1 if change > 0 else -1)
            >= 0.0025 for name in books
        ) if abs(change) >= 0.0025 else 0
        for key, change in delta.items()
    }
    return {"books": len(books), "delta": delta, "supporting": supporting}


def fresh_quote(received_at, now, provider_at=None):
    """Use provider time when present. Reject unknown, future or out-of-order receipts."""
    from datetime import datetime, timezone

    try:
        receipt = datetime.fromisoformat(str(received_at).replace("Z", "+00:00"))
        updated = datetime.fromisoformat(str(provider_at).replace("Z", "+00:00")) if provider_at else receipt
        if any(stamp.utcoffset() is None for stamp in (receipt, updated, now)):
            return False
        return updated <= receipt <= now and now.astimezone(timezone.utc) - updated <= QUOTE_MAX_AGE
    except (ValueError, TypeError, OverflowError):
        return False


def fresh_card_price(card, pick, now):
    received = (card.get("odds_received_at_by_pick") or {}).get(pick)
    provider = card.get("odds_provider_updated_at") if pick in ("П1", "X", "П2") else None
    return fresh_quote(received, now, provider)
