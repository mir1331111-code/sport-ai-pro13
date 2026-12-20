"""Fixture-level reliability for forecasts with verified timing and final scores."""
from __future__ import annotations

from collections import defaultdict
from math import sqrt

from model.forecast_ledger import OUTCOMES, _probabilities
from model.independent_forecasts import _fixture_identity
from model.error_learner import verified_learning_times


FAVORITE_RELIABILITY_MIN = 50


def favorite_bucket(probability):
    return min(int(probability * 10), 9) / 10


def verified_forecast(row):
    """Return original probabilities and time bounds for one verified FT pair."""
    times = verified_learning_times(row)
    if times is None:
        return None
    _, saved, kickoff, settled = times
    try:
        probabilities = _probabilities(row["probabilities"])
    except (TypeError, KeyError, ValueError):
        return None
    return probabilities, kickoff, saved, settled


def verified_results(rows, *, now=None):
    """Count the first verified result for each fixture in a single model cohort."""
    seen = set()
    for row in rows:
        identity = row.get("fixture_id")
        if not identity or identity in seen:
            continue
        checked = verified_forecast(row)
        if checked and (now is None or checked[3] <= now):
            seen.add(identity)
            yield row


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
