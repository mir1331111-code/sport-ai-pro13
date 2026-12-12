"""Fixture-level reliability for forecasts with verified timing and final scores."""
from __future__ import annotations

from collections import defaultdict
from math import sqrt

from model.forecast_ledger import OUTCOMES, _probabilities
from model.independent_forecasts import _fixture_identity, _observed_time


FAVORITE_RELIABILITY_MIN = 50


def favorite_bucket(probability):
    return min(int(probability * 10), 9) / 10


def verified_forecast(row):
    """Return original probabilities and time bounds for one verified FT pair."""
    kickoff, predicted, saved, settled = (_observed_time(row.get(field)) for field in (
        "kickoff_at", "forecast_at", "created_at", "settled_at",
    ))
    if (not row.get("timing_verified") or row.get("result") not in OUTCOMES
            or row.get("home_score") is None or row.get("away_score") is None
            or not all((kickoff, predicted, saved, settled))
            or not predicted <= saved < kickoff < settled):
        return None
    try:
        probabilities = _probabilities(row["probabilities"])
    except (TypeError, KeyError, ValueError):
        return None
    return probabilities, kickoff, saved, settled


def league_favorite_reliability(forecasts):
    buckets = defaultdict(list)
    totals = defaultdict(int)
    seen = set()
    for row in forecasts:
        fixture_id = row.get("fixture_id")
        forecast = verified_forecast(row)
        if not fixture_id or fixture_id in seen or not forecast:
            continue
        seen.add(fixture_id)
        probabilities = forecast[0]
        favorite = max(probabilities, key=probabilities.get)
        probability = probabilities[favorite]
        league = row.get("league") or "Турнир не указан"
        totals[league] += 1
        buckets[league, favorite_bucket(probability)].append((probability, favorite == row["result"]))

    report = []
    for (league, bucket), observations in sorted(buckets.items()):
        count = len(observations)
        hits = sum(hit for _, hit in observations)
        rate = hits / count
        z = 1.96
        width = 1 + z * z / count
        center = (rate + z * z / (2 * count)) / width
        radius = z * sqrt((rate * (1 - rate) + z * z / (4 * count)) / count) / width
        report.append({
            "league": league, "low": bucket, "high": round(bucket + .1, 1),
            "settled": count, "hits": hits, "mean": sum(p for p, _ in observations) / count,
            "accuracy": rate, "coverage": count / totals[league],
            "interval": (max(0.0, center - radius), min(1.0, center + radius)),
        })
    return report


def match_league_reliability(forecasts, *, division, league, probability):
    """Verify the competition encoded in the journal identity before grouping."""
    if not division or division == "G":
        return None
    same_competition = []
    for row in forecasts:
        fixture_id = str(row.get("fixture_id") or "")
        if not fixture_id.startswith("ind:"):
            continue
        day = fixture_id.split(":", 2)[1]
        identity = _fixture_identity({
            "date_iso": day, "div": division, "match": f"{row.get('home_team')} vs {row.get('away_team')}",
        })
        if identity and identity[0] == fixture_id:
            same_competition.append({**row, "league": league})
    low = favorite_bucket(probability)
    return next((row for row in league_favorite_reliability(same_competition) if row["low"] == low), None)
