"""Opponent-adjusted strength from archived prices of *previously completed* games."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
import math

import numpy as np

from data.team_names import normalize_team
from data.seasonal import SEASON_FILES
from model.forecast_ledger import OUTCOMES
from model.holdout import TOP_FIVE_LEAGUES
from model.training import _parse_match_date, _score

VERSION = "historical-market-ratings-v1"
# Only divisions passing the frozen 2024/25 screen are added to live ratings.
EXTRA_DIVISIONS = frozenset("B1 D2 E1 E2 E3 F2 I2 N1 P1 SC1 SP2 T1".split())
RATING_DIVISIONS = frozenset(TOP_FIVE_LEAGUES) | EXTRA_DIVISIONS
HALF_LIFE = 65
LOOKBACK = 400
MIN_TEAM_GAMES = 5
MIN_LEAGUE_GAMES = 100
MAX_IDLE_DAYS = 120


def historical_line(row):
    """Fixed Football-Data historical average line. No closing or live prices."""
    try:
        odds = [float(row["Avg" + k]) for k in OUTCOMES]
    except (KeyError, ValueError, TypeError, OverflowError):
        return None
    if not all(1 < v <= 1000 for v in odds) or not 1 <= sum(1 / v for v in odds) <= 1.2:
        return None
    h, d, a = odds
    # Ratios cancel a proportional overround.
    return math.log(a / h), math.log(math.sqrt(h * a) / d)


class TeamRatings:
    """Fit a weighted ridge regression within each league once per prediction date."""

    def __init__(self):
        self.games = defaultdict(dict)
        self._fits = {}

    def add(self, row):
        if not isinstance(row, dict) or str(row.get("Div")) not in SEASON_FILES:
            return
        day = _parse_match_date(row.get("Date"))
        home, away = (normalize_team(row.get(key)) for key in ("HomeTeam", "AwayTeam"))
        score = _score(row.get("FTHG")), _score(row.get("FTAG"))
        line = historical_line(row)
        if not day or not home or not away or home == away or None in score or line is None:
            return
        games = self.games[row["Div"]]
        key = day.toordinal(), home, away
        sample = (score, line)
        # Conflicting repeated rows are excluded regardless of ingestion order.
        games[key] = sample if games.get(key, sample) == sample else None
        self._fits.pop(row["Div"], None)

    def _fit(self, division, cutoff):
        teams = {}
        rows = []
        for (stamp, home, away), game in sorted(self.games.get(division, {}).items()):
            # A one-day embargo avoids late fixtures near a local midnight.
            if game is None or not 2 <= cutoff - stamp <= LOOKBACK:
                continue
            rows.append((stamp, teams.setdefault(home, len(teams)), teams.setdefault(away, len(teams)),
                         *game[1]))
        # Bound the dense matrix even for malformed imported archives.
        if len(rows) < MIN_LEAGUE_GAMES or len(teams) > 64:
            return None
        stamps, home, away, ratio, draws = np.asarray(rows).T
        home, away = home.astype(int), away.astype(int)
        weights = np.exp2((stamps - cutoff) / HALF_LIFE)
        design = np.zeros((len(rows), len(teams) + 1))
        design[:, -1] = 1.0  # league home advantage
        design[np.arange(len(rows)), home] = 1
        design[np.arange(len(rows)), away] = -1
        weighted = design.T * weights
        penalty = np.eye(len(teams) + 1) * 0.35
        penalty[-1, -1] = 0
        coefficients = np.linalg.solve(weighted @ design + penalty, weighted @ ratio)
        count = np.bincount(np.concatenate((home, away)), minlength=len(teams))
        latest = np.zeros(len(teams))
        np.maximum.at(latest, home, stamps)
        np.maximum.at(latest, away, stamps)
        return teams, coefficients, float(np.average(draws, weights=weights)), count, latest

    def predict(self, division, home, away, *, as_of: date):
        if division not in self.games:
            return None
        cutoff = as_of.toordinal()
        if self._fits.get(division, (None,))[0] != cutoff:
            self._fits[division] = cutoff, self._fit(division, cutoff)
        fit = self._fits[division][1]
        if fit is None:
            return None
        teams, beta, draw, count, latest = fit
        i, j = teams.get(normalize_team(home)), teams.get(normalize_team(away))
        if i is None or j is None or i == j or min(count[i], count[j]) < MIN_TEAM_GAMES:
            return None
        if cutoff - min(latest[i], latest[j]) > MAX_IDLE_DAYS:
            return None
        # Davidson three-way probabilities. Small correction for ridge shrinkage.
        gap = 1.08 * (beta[i] - beta[j]) + beta[-1]
        scores = np.exp([gap / 2, draw, -gap / 2])
        return dict(zip(OUTCOMES, (scores / scores.sum()).tolist()))


def saved_rating(card):
    """Only consume complete predictions from the current version and audited divisions."""
    from model.forecast_ledger import _probabilities

    if (card.get("rating_version") != VERSION or card.get("div") not in RATING_DIVISIONS
            or card.get("model_history_stale")
            or (card.get("div") in EXTRA_DIVISIONS and card.get("model_matrix_n") != 12)
            or card.get("model_support_status") != "team_supported"):
        return None
    try:
        return _probabilities(card.get("rating_forecast"))
    except (ValueError, TypeError, OverflowError):
        return None
