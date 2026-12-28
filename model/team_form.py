"""Pre-match team form. All features use only completed games through D-2."""

import json
import math
from collections import defaultdict
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np

from data.team_names import normalize_team
from model.forecast_ledger import OUTCOMES
from model.prematch_challenger import _score as score_trees
from model.training import _parse_match_date, _score

VERSION = "form-1x2-2026-12-28"
FEATURES = (
    "draw",
    "home_goals",
    "away_goals",
    "advantage",
    "home_n",
    "away_n",
    "home_rest",
    "away_rest",
    "elo_slow",
    "elo_medium",
    "elo_fast",
    "goal_diff_slow",
    "goal_diff_fast",
    "home_split",
    "away_split",
    "total",
    "home_slow",
    "away_slow",
    "home_fast",
    "away_fast",
    "home_at_home",
    "away_at_away",
)
norm = lru_cache(30000)(normalize_team)


class Form:
    """State by competition and team: count, last day, three Elo rates,
    two moving goal differences, home/away splits and total goals."""

    def __init__(self):
        self.strength = defaultdict(
            lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        )
        self.league = defaultdict(lambda: [30, 9, 47, 37])
        self.last_day = {}

    def features(self, game):
        d, division, h, a = game
        x = self.strength.get((division, h))
        y = self.strength.get((division, a))
        if not x or not y or h == a or d - max(x[1], y[1]) < 2:
            return None
        if min(x[0], y[0]) < 5 or d - min(x[1], y[1]) > 160:
            return None
        n, draw, hg, ag = self.league[division]
        return [
            draw / n,
            hg / n,
            ag / n,
            (hg - ag) / n,
            x[0],
            y[0],
            d - x[1],
            d - y[1],
            *[x[k] - y[k] for k in range(2, 10)],
            x[5],
            y[5],
            x[6],
            y[6],
            x[7],
            y[8],
        ]

    def update(self, game, scores):
        d, division, h, a = game
        x = self.strength[division, h]
        y = self.strength[division, a]
        self.last_day[division] = d
        hg, ag = scores
        diff = hg - ag
        win = 1 if diff > 0 else 0 if diff < 0 else 0.5
        n, draw, home, away = self.league[division]
        adv = (home - away) / n
        for k, rate in [(2, 0.11), (3, 0.24), (4, 0.50)]:
            gap = x[k] - y[k]
            error = win - 1 / (1 + math.exp(-gap - adv * 0.86))
            delta = rate * error * (1 + 0.35 * math.log(1 + abs(diff)))
            x[k] = 0.996 * x[k] + delta
            y[k] = 0.996 * y[k] - delta
        for t, g, b, f in ((x, hg, ag, 1), (y, ag, hg, -1)):
            t[0] += 1
            t[1] = d
            t[5] = 0.94 * t[5] + 0.06 * (g - b - adv * f)
            t[6] = 0.78 * t[6] + 0.22 * (g - b - adv * f)
            k = 7 if f == 1 else 8
            t[k] = 0.87 * t[k] + 0.13 * (g - b - adv * f)
            t[9] = 0.9 * t[9] + 0.1 * (g + b)
        self.league[division] = [n + 1, draw + int(diff == 0), home + hg, away + ag]


def completed_games(rows, as_of=None):
    games = {}
    for r in rows:
        if not isinstance(r, dict) or not all(
            isinstance(r.get(k), str) and r[k].strip()
            for k in ("Div", "HomeTeam", "AwayTeam")
        ):
            continue
        d = _parse_match_date(r.get("Date"))
        if not d or (as_of and d.toordinal() >= as_of.toordinal() - 1):
            continue
        k = (d.toordinal(), r["Div"], norm(r["HomeTeam"]), norm(r["AwayTeam"]))
        score = (_score(r.get("FTHG")), _score(r.get("FTAG")))
        if None in score or max(score) > 100 or not k[2] or not k[3] or k[2] == k[3]:
            continue
        games[k] = score if games.get(k, score) == score else None
    return [(g, games[g]) for g in sorted(games) if games[g] is not None]


@lru_cache(maxsize=1)
def _asset():
    asset = json.loads(Path(__file__).with_name("team_form_1x2.json").read_text())
    if (
        asset["version"] != VERSION
        or tuple(asset["features"]) != FEATURES
        or tuple(asset["outcomes"]) != OUTCOMES
    ):
        raise ValueError("Incompatible team form model")
    asset["trees"] = tuple(
        (
            np.asarray(i, dtype=np.intp),
            np.asarray(b, dtype=np.float32),
            np.asarray(v).reshape(2 ** len(i), 3),
            1 << np.arange(len(i)),
        )
        for i, b, v in asset["trees"]
    )
    return asset


def recent_results(ledger_rows, now):
    """Use only matches closed before local midnight and played through D-2."""
    from model.forecast_quality import verified_results

    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for row in verified_results(ledger_rows, now=midnight):
        parts = row["fixture_id"].split(":")
        if len(parts) != 3 or parts[0] != "ind":
            continue
        day = _parse_match_date(parts[1])
        if not day or day.toordinal() >= now.date().toordinal() - 1:
            continue
        yield (
            row["fixture_id"],
            day,
            row.get("league"),
            row.get("home_team"),
            row.get("away_team"),
            row["home_score"],
            row["away_score"],
        )


def extend_archive(state, aliases, results, cutoff):
    """Append verified FT scores strictly after the archive, never guessing a division."""
    from model.independent_forecasts import _fixture_identity

    extra = []
    for identity, day, league, home, away, hg, ag in results:
        if not home or not away:
            continue
        for division in set(aliases.get(league, ())) | {league}:
            if division not in state.league or day.toordinal() <= state.last_day.get(
                division, cutoff
            ):
                continue
            match = _fixture_identity(
                {
                    "match": f"{home} vs {away}",
                    "div": division,
                    "date_iso": day.isoformat(),
                }
            )
            if match and match[0] == identity:
                extra.append(
                    {
                        "Div": division,
                        "Date": day,
                        "HomeTeam": home,
                        "AwayTeam": away,
                        "FTHG": hg,
                        "FTAG": ag,
                    }
                )
                break
    for game, scores in completed_games(extra):
        state.update(game, scores)


def build_form(rows, as_of, results=()):
    state = Form()
    aliases = defaultdict(set)
    cutoff = 0

    def capture_aliases():
        for row in rows:
            if (
                isinstance(row, dict)
                and isinstance(row.get("League"), str)
                and isinstance(row.get("Div"), str)
                and (stamp := _parse_match_date(row.get("Date"))) is not None
                and stamp.toordinal() < as_of.toordinal() - 1
            ):
                aliases[row["League"]].add(row["Div"])
            yield row

    for game, scores in completed_games(capture_aliases(), as_of):
        cutoff = game[0]
        state.update(game, scores)
    if cutoff and results:
        extend_archive(state, aliases, results, cutoff)
    return state, dict(aliases)


def predict_form(history, fixtures, as_of):
    """Score (date, division, league, home, away) in order, preserving abstentions."""
    state, aliases = history
    result = [None] * len(fixtures)
    if not fixtures or as_of < date(2026, 1, 1):
        return result
    features = {}
    for i, (day, division, league, home, away) in enumerate(fixtures):
        if not day or day < as_of or not home or not away:
            continue
        # Older saved schedules only have league names. Require a unique match.
        divisions = (division,) if division else aliases.get(league, ())
        matches = [
            x
            for div in divisions
            if (x := state.features((day.toordinal(), div, norm(home), norm(away))))
        ]
        if len(matches) == 1:
            features[i] = matches[0]
    if features:
        scores = score_trees(list(features.values()), _asset())
        for i, p in zip(features, scores):
            result[i] = dict(zip(OUTCOMES, p.tolist()))
    return result


def seasonal_estimates(archive, fixtures, as_of):
    """Use only the engine's completed results, ignoring every odds field."""
    if not archive or not fixtures:
        return [None] * len(fixtures)
    games = [
        (
            kickoff.date() if kickoff else None,
            row.get("Div"),
            None,
            row.get("HomeTeam"),
            row.get("AwayTeam"),
        )
        for row, _, kickoff, _ in fixtures
    ]
    divisions = {g[1] for g in games if g[1]}
    history = build_form((r for r in archive if r.get("Div") in divisions), as_of)
    return predict_form(history, games, as_of)
