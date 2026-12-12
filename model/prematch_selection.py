"""Selective 1X2 forecasts from fresh, verified single-bookmaker lines."""
from __future__ import annotations

from datetime import datetime, timezone
import json

from betting.market_consensus import QUOTE_MAX_AGE
from betting.market_math import proportional_devig
from model.forecast_ledger import OUTCOMES
from model.holdout import TOP_FIVE_LEAGUES


MIN_FAVORITE_PROBABILITY = 0.75
LIVE_EVALUATION_START = datetime(2026, 12, 12, tzinfo=timezone.utc)
SELECTION_LABEL = "Отбор 75%"
SUPPORTED_BOOKMAKERS = {"bet365", "bwin", "pinnacle"}

# Football-Data.co.uk pre-match B365H/D/A, BWH/D/A and PSH/D/A,
# five divisions, 2025–26 through December 7, 2026. Bounds are one-sided
# 95% percentiles from 10,000 resampled matchdays, seed 20261212.
ARCHIVE_RESULTS = (
    {"book": "Bet365", "period": "15.08.2025–07.12.2026", "matches": 2408, "selected": 127, "hits": 107, "lower": 0.7879},
    {"book": "Bwin", "period": "15.08.2025–07.12.2026", "matches": 2407, "selected": 128, "hits": 110, "lower": 0.8103},
    {"book": "Pinnacle", "period": "2025/26", "matches": 902, "selected": 54, "hits": 47, "lower": 0.7778},
)


def verified_market_probabilities(
    *, division, bookmaker, odds, kickoff, observed_at, provider_updated_at,
) -> dict[str, float] | None:
    if division not in TOP_FIVE_LEAGUES or str(bookmaker or "").strip().casefold() not in SUPPORTED_BOOKMAKERS:
        return None
    stamps = (kickoff, observed_at, provider_updated_at)
    if any(not isinstance(stamp, datetime) or stamp.utcoffset() is None for stamp in stamps):
        return None
    if not provider_updated_at <= observed_at < kickoff or observed_at - provider_updated_at > QUOTE_MAX_AGE:
        return None
    return proportional_devig(odds, OUTCOMES, bookmaker_by_pick=dict.fromkeys(OUTCOMES, bookmaker))


def qualifying_favorite(probabilities):
    if not probabilities:
        return None
    favorite = max(OUTCOMES, key=probabilities.__getitem__)
    return favorite if probabilities[favorite] >= MIN_FAVORITE_PROBABILITY else None


def evaluate_live_selection(rows):
    """Score the first qualifying observation per fixture against its later FT result."""
    eligible = set()
    selections = {}
    for row in rows:
        try:
            fixture_id = str(row["fixture_id"] or "")
            context = json.loads(row["market_context_json"] or "{}")
            observed = datetime.fromisoformat(row["recorded_at"])
            kickoff = datetime.fromisoformat(row["kickoff_at"])
            receipt = datetime.fromisoformat(row["odds_received_at"])
            provider_time = datetime.fromisoformat(context["provider_updated_at"])
            if not fixture_id or observed < LIVE_EVALUATION_START or not provider_time <= receipt <= observed:
                continue
            probs = verified_market_probabilities(
                division=context["division"], bookmaker=row["bookmaker"], odds=json.loads(row["odds_json"]),
                kickoff=kickoff, observed_at=observed, provider_updated_at=provider_time,
            )
        except (KeyError, TypeError, ValueError):
            continue
        if probs is None:
            continue
        eligible.add(fixture_id)
        favorite = qualifying_favorite(probs)
        previous = selections.get(fixture_id)
        if favorite and (previous is None or observed < previous[0]):
            selections[fixture_id] = (observed, kickoff, favorite, row)

    settled = hits = 0
    for _, kickoff, favorite, row in selections.values():
        try:
            settled_at = datetime.fromisoformat(row["settled_at"])
            result = row["result"]
            if (settled_at <= kickoff or result not in OUTCOMES or row["home_score"] is None
                    or row["away_score"] is None):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        settled += 1
        hits += int(favorite == result)
    return {"eligible": len(eligible), "selected": len(selections), "settled": settled, "hits": hits}
