"""Out-of-time comparison of confirmed XI and injury information for 1X2."""
from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from datetime import timedelta

import numpy as np

from data.context_data import fixture_row_key
from data.team_names import normalize_team
from model.context_model import assess_context_quality
from model.forecast_ledger import OUTCOMES
from model.forecast_quality import verified_forecast
from model.independent_forecasts import _observed_time
from model.prematch_calibration import (
    MIN_EVALUATION_DAYS, MIN_EVALUATION_MATCHES, MIN_FIT_MATCHES, MIN_OUTCOME_MATCHES, _softmax,
)
from model.walk_forward import _metrics, _paired_differences


SIDES = ("home", "away")


def _player_key(value):
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).casefold().split())


def _starting_xi(payload):
    lineup = payload.get("lineup") or {}
    sides = [lineup.get(side) or {} for side in SIDES]
    squads = [set(map(_player_key, side.get("starting_xi") or [])) - {""} for side in sides]
    if not assess_context_quality(payload)["lineup_confirmed"] or any(len(xi) != 11 for xi in squads):
        return None
    return squads


def _regular_starters(history, observed):
    recent = [xi for kickoff, xi in reversed(history) if timedelta(0) < observed - kickoff <= timedelta(days=120)][:5]
    if len(recent) < 3:
        return set()
    return {player for player, count in Counter(player for xi in recent for player in xi).items()
            if count * 5 >= len(recent) * 3}


def _absence_features(payload, teams, regular, squads):
    missing = [players - squad for players, squad in zip(regular, squads)]
    injury_players = [set(), set()]
    for injury in payload.get("injuries") or []:
        if not isinstance(injury, dict):
            continue
        player = _player_key(injury.get("player_name"))
        team = normalize_team(str(injury.get("team_name") or ""))
        matches = [index for index, names in enumerate(missing)
                   if player in names and (not team or team == teams[index])]
        if len(matches) == 1:
            injury_players[matches[0]].add(player)
    return [len(names) / len(players) for names, players in zip(missing, regular)] + [
        len(names) / len(players) for names, players in zip(injury_players, regular)
    ]


def _observations(forecasts, snapshots):
    """Join on teams, local fixture date and exact kickoff. Reject ambiguous identities."""
    by_match = defaultdict(list)
    for row in forecasts:
        fixture = str(row.get("fixture_id") or "")
        kickoff = _observed_time(row.get("kickoff_at"))
        if not fixture.startswith("ind:") or not kickoff:
            continue
        day = fixture.split(":", 2)[1]
        identity = fixture_row_key(row.get("home_team"), row.get("away_team"), day)
        if all(identity):
            by_match[("|".join(identity), kickoff)].append((identity, row))

    confirmed = defaultdict(list)
    for row in snapshots:
        kickoff = _observed_time(row.get("kickoff_at"))
        observed = _observed_time(row.get("observed_at"))
        key = (row["fixture_id"], kickoff)
        if len(by_match.get(key, ())) != 1 or not (observed and kickoff and observed < kickoff):
            continue
        try:
            payload = row.get("payload")
            if payload is None:
                payload = json.loads(row["payload_json"])
            squads = _starting_xi(payload)
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        if squads:
            confirmed[key].append((observed, payload, squads))

    history = defaultdict(list)
    paired = []
    with_injuries = 0
    for key, observations in sorted(confirmed.items(), key=lambda item: item[0][1]):
        _, kickoff = key
        (_, *teams), forecast = by_match[key][0]
        team_keys = [(forecast.get("league"), name) for name in teams]
        base = verified_forecast(forecast)
        injured = [row for row in observations if assess_context_quality(row[1])["injuries_confirmed"]]
        with_injuries += bool(injured)
        for observed, payload, squads in sorted(injured, key=lambda row: row[0], reverse=True):
            if not base or base[2] > observed:
                continue
            regular = [_regular_starters(history[team], observed) for team in team_keys]
            if all(regular):
                paired.append({
                    "base": base[0], "known_at": base[3], "observed": observed,
                    "matchday": forecast["fixture_id"].split(":", 2)[1], "result": forecast["result"],
                    "features": _absence_features(payload, teams, regular, squads),
                })
            break
        _, _, squads = max(observations, key=lambda row: row[0])
        for team, squad in zip(team_keys, squads):
            history[team].append((kickoff, squad))
    return len(confirmed), with_injuries, paired


def _fit_residual(training, evaluation, features):
    """Regularized multinomial residual using the earlier model as a fixed offset."""
    def inputs(rows):
        x = np.asarray([row["features"] for row in rows])[:, features]
        offsets = np.log(np.clip([[row["base"][key] for key in OUTCOMES] for row in rows], 1e-9, 1))
        return x, offsets

    x, offsets = inputs(training)
    targets = np.eye(len(OUTCOMES))[[OUTCOMES.index(row["result"]) for row in training]]
    weights = np.zeros((x.shape[1], len(OUTCOMES)))
    for _ in range(150):
        error = _softmax(offsets + x @ weights) - targets
        weights -= 0.3 * (x.T @ error / len(training) + 0.03 * weights)
    x, offsets = inputs(evaluation)
    return [dict(zip(OUTCOMES, vector)) for vector in _softmax(offsets + x @ weights)]


def evaluate_player_context(forecasts, snapshots):
    lineups, injuries, rows = _observations(forecasts, snapshots)
    report = {"lineups": lineups, "with_injuries": injuries, "pairs": len(rows),
              "training": 0, "test": 0, "days": 0, "scores": {}}
    ordered = sorted(rows, key=lambda row: row["observed"])
    days = sorted({row["observed"].date() for row in ordered})
    if len(days) < 2:
        return report
    cutoff = days[max(1, int(0.7 * len(days)))]
    evaluation = [row for row in ordered if row["observed"].date() >= cutoff]
    first_prediction = evaluation[0]["observed"]
    training = [row for row in ordered if row["known_at"] < first_prediction]
    counts = Counter(row["result"] for row in training)
    report["training"] = len(training)
    if len(training) < MIN_FIT_MATCHES or any(counts[key] < MIN_OUTCOME_MATCHES for key in OUTCOMES):
        return report

    matchdays = len({row["matchday"] for row in evaluation})
    report.update(test=len(evaluation), days=matchdays)
    bootstrap = 400 if len(evaluation) >= MIN_EVALUATION_MATCHES and matchdays >= MIN_EVALUATION_DAYS else 0
    baseline = [(row["base"], row["result"], row["matchday"]) for row in evaluation]
    arms = {"base": baseline}
    for name, columns in (("lineup", [0, 1]), ("injuries", [2, 3]), ("combined", [0, 1, 2, 3])):
        fitted = _fit_residual(training, evaluation, columns)
        arms[name] = [(probabilities, row["result"], row["matchday"])
                      for probabilities, row in zip(fitted, evaluation)]
    report["scores"] = {
        name: {**_metrics(records, bootstrap_samples=0),
               **_paired_differences(records, baseline, bootstrap_samples=bootstrap)}
        for name, records in arms.items()
    }
    return report
