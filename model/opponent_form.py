"""Recent results relative to opponent strength as known before each match."""
from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from datetime import date, timedelta
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from data.team_names import normalize_team
from model.forecast_ledger import OUTCOMES
from model.forecast_quality import verified_forecast
from model.holdout import TOP_FIVE_LEAGUES, _canonical_league


VERSION = "opponent-form-v1"
MAX_RECENT_MATCHES = 5
MIN_RECENT_MATCHES = 3
MAX_FORM_AGE = timedelta(days=120)


class OpponentForm:
    """Track the difference between result and pre-match Elo expectation."""

    def __init__(self):
        self.ratings = {}
        self.recent = defaultdict(lambda: deque(maxlen=MAX_RECENT_MATCHES))

    def observe_day(self, day, results):
        # A match played earlier on this date does not influence any other
        # forecast on the date. Even rating updates use the prior state.
        deltas = defaultdict(float)
        seen = set()
        for division, home, away, result in results:
            h = division, normalize_team(home)
            a = division, normalize_team(away)
            if not all((h[1], a[1])) or h == a or (h, a) in seen or result not in OUTCOMES:
                continue
            seen.add((h, a))
            home_rating, away_rating = self.ratings.get(h, 1500.0), self.ratings.get(a, 1500.0)
            expected = 1 / (1 + 10 ** ((away_rating - home_rating - 60) / 400))
            score = {"H": 1.0, "D": .5, "A": 0.0}[result]
            residual = score - expected
            self.recent[h].append((day, residual))
            self.recent[a].append((day, -residual))
            deltas[h] += 24 * residual
            deltas[a] -= 24 * residual
        for key, delta in deltas.items():
            self.ratings[key] = self.ratings.get(key, 1500.0) + delta

    def matchup(self, home, away, division, day):
        values = []
        for team in (home, away):
            recent = self.recent.get((division, normalize_team(team)), ())
            sample = [value for observed, value in recent if timedelta(0) < day - observed <= MAX_FORM_AGE]
            if len(sample) < MIN_RECENT_MATCHES:
                return None
            values.append({"n": len(sample), "residual": sum(sample) / len(sample)})
        return {"home": values[0], "away": values[1],
                "gap": values[0]["residual"] - values[1]["residual"]}

    def snapshot(self):
        return [{
            "division": division, "team": name, "rating": round(rating, 8),
            "recent": [[day.isoformat(), round(value, 8)] for day, value in self.recent[division, name]],
        } for (division, name), rating in sorted(self.ratings.items())]

    @classmethod
    def from_snapshot(cls, rows):
        state = cls()
        for row in rows:
            key = row["division"], row["team"]
            state.ratings[key] = float(row["rating"])
            state.recent[key].extend((date.fromisoformat(day), float(value)) for day, value in row["recent"])
        return state


def adjusted_form_probabilities(probabilities, gap, weight):
    tilt = math.exp(weight * gap)
    adjusted = {"H": probabilities["H"] * tilt, "D": probabilities["D"], "A": probabilities["A"] / tilt}
    total = sum(adjusted.values())
    return {outcome: value / total for outcome, value in adjusted.items()}


@lru_cache(maxsize=1)
def _archive():
    try:
        asset = json.loads(Path(__file__).with_name("opponent_form_archive.json").read_text(encoding="utf-8"))
        if asset["version"] == VERSION:
            return asset
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return {}


def form_archive_report():
    return _archive().get("report")


def live_opponent_form(forecasts, now):
    """Extend the archived ratings with verified full-time results from earlier dates."""
    asset = _archive()
    if not asset:
        return OpponentForm()
    cutoff = date.fromisoformat(asset["as_of"])
    state = OpponentForm.from_snapshot(asset["teams"])
    updates = {}
    for row in forecasts:
        fixture_id = str(row.get("fixture_id") or "")
        verified = verified_forecast(row)
        division = _canonical_league(row.get("league"))
        if not fixture_id.startswith("ind:") or verified is None or division not in TOP_FIVE_LEAGUES:
            continue
        day = date.fromisoformat(fixture_id.split(":", 2)[1])
        if not cutoff < day < now.date() or verified[3] > now:
            continue
        home, away = str(row.get("home_team") or ""), str(row.get("away_team") or "")
        home_key, away_key = (division, normalize_team(home)), (division, normalize_team(away))
        # Names alone are ambiguous across countries in feeds called "Premier League".
        if home_key not in state.ratings or away_key not in state.ratings:
            continue
        key = day, division, home_key[1], away_key[1]
        result = row["result"]
        if key in updates and updates[key][-1] != result:
            updates[key] = (day, division, home, away, None)
        else:
            updates[key] = (day, division, home, away, result)
    for day, rows in groupby(sorted(updates.values(), key=lambda row: row[0]), key=lambda row: row[0]):
        state.observe_day(day, (row[1:] for row in rows))
    return state
