"""Recency-weighted opponent-adjusted team attack and defence for 1X2."""
from __future__ import annotations

from collections import defaultdict
from datetime import date

import numpy as np

from data.team_names import normalize_team
from model.engine import Engine
from model.forecast_ledger import OUTCOMES
from model.training import _parse_match_date, _score


JOINT_POISSON_VERSION = "joint-poisson-1x2-v1"
HALF_LIFE_DAYS = 450
LOOKBACK_DAYS = 4 * HALF_LIFE_DAYS
TEAM_PRIOR_GOALS = 8.0


class JointPoisson:
    """Fit teams jointly within each competition using completed games before the scan date."""

    def __init__(self, rows, *, as_of: date, divisions):
        cutoff = as_of.toordinal()
        observations = defaultdict(dict)
        conflicts = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            division = str(row.get("Div") or "").strip()
            if division not in divisions:
                continue
            day = _parse_match_date(row.get("Date"))
            if day is None or not 0 < cutoff - day.toordinal() <= LOOKBACK_DAYS:
                continue
            home = normalize_team(str(row.get("HomeTeam") or ""))
            away = normalize_team(str(row.get("AwayTeam") or ""))
            home_goals, away_goals = _score(row.get("FTHG")), _score(row.get("FTAG"))
            if not home or not away or home == away or home_goals is None or away_goals is None:
                continue
            key = (day.toordinal(), home, away)
            result = (home_goals, away_goals)
            league = observations[division]
            if key in league and league[key] != result:
                conflicts.add((division, key))
            league[key] = result
        for division, key in conflicts:
            del observations[division][key]
        self._observations = observations
        self._cutoff = cutoff
        self._fits = {}
        self._score_matrix = Engine(matrix_n=15)

    def _fit(self, observations):
        teams = {}
        matches = [
            (day, teams.setdefault(home, len(teams)), teams.setdefault(away, len(teams)), home_goals, away_goals)
            for (day, home, away), (home_goals, away_goals) in sorted(observations.items())
        ]
        if len(matches) < 70:
            return None
        days, home, away, home_goals, away_goals = np.asarray(matches).T
        weights = np.exp2((days - self._cutoff) / HALF_LIFE_DAYS)
        home_rate = (weights @ home_goals + 40 * 1.5) / (weights.sum() + 40)
        away_rate = (weights @ away_goals + 40 * 1.2) / (weights.sum() + 40)

        def by_team(home_values, away_values):
            return (np.bincount(home, home_values, minlength=len(teams))
                    + np.bincount(away, away_values, minlength=len(teams)))

        attack_goals = by_team(weights * home_goals, weights * away_goals) + TEAM_PRIOR_GOALS
        defence_goals = by_team(weights * away_goals, weights * home_goals) + TEAM_PRIOR_GOALS
        home_base, away_base = weights * home_rate, weights * away_rate
        defence = np.ones(len(teams))
        # Alternate the attack and defence Poisson updates, shrinking each multiplier towards 1.
        for _ in range(14):
            attack = attack_goals / (by_team(home_base * defence[away], away_base * defence[home]) + TEAM_PRIOR_GOALS)
            defence = defence_goals / (by_team(away_base * attack[away], home_base * attack[home]) + TEAM_PRIOR_GOALS)
        return teams, attack, defence, home_rate, away_rate, by_team(weights, weights)

    def predict(self, division, home, away):
        if division not in self._fits:
            self._fits[division] = self._fit(self._observations.get(division, {}))
        fitted = self._fits[division]
        if fitted is None:
            return None
        teams, attack, defence, home_rate, away_rate, support = fitted
        home = teams.get(normalize_team(home))
        away = teams.get(normalize_team(away))
        if home is None or away is None or home == away or min(support[home], support[away]) < 7:
            return None
        home_goals = float(np.clip(home_rate * attack[home] * defence[away], .2, 5.0))
        away_goals = float(np.clip(away_rate * attack[away] * defence[home], .2, 5.0))
        win, draw, _ = self._score_matrix._p1px(home_goals, away_goals, -.08)
        return dict(zip(OUTCOMES, (win, draw, 1.0 - win - draw)))
