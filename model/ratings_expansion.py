"""Chronological league screen and out-of-period comparison for 1X2 ratings."""
from datetime import date
from itertools import groupby
import json

from data.seasonal import SEASON_FILES
from model.engine import Engine
from model.forecast_ledger import OUTCOMES
from model.holdout import TOP_FIVE_LEAGUES
from model.team_ratings import TeamRatings
from model.walk_forward import _metrics, _paired_differences


def replay(games):
    base = Engine(matrix_n=12)
    ratings = TeamRatings()
    for stamp, day_games in groupby(games, key=lambda g: g["match_date"]):
        batch = list(day_games)
        day = stamp.date()
        if day > date(2026, 12, 24):
            break
        if day >= date(2024, 7, 1):
            for game in batch:
                lg, home, away = game["league"], game["home"], game["away"]
                if lg in TOP_FIVE_LEAGUES or lg not in SEASON_FILES:
                    continue
                p = base.predict(home, away, lg, match_date=stamp)
                if p["model_support_status"] != "team_supported":
                    continue
                r = ratings.predict(lg, home, away, as_of=day)
                h, a = game["home_goals"], game["away_goals"]
                yield (lg, day.isoformat(), [p[k] for k in ("p1", "x", "p2")],
                       [r[k] for k in OUTCOMES] if r else None, 0 if h > a else 2 if h < a else 1)
        base.learn_batch(batch)
        for game in batch:
            ratings.add(game["row"])


def compare(records, intervals=False):
    base, ratings = [], []
    for _, day, p, q, actual in records:
        base.append((dict(zip(OUTCOMES, p)), OUTCOMES[actual], day))
        ratings.append((dict(zip(OUTCOMES, q or p)), OUTCOMES[actual], day))

    def score(data):
        scores = _metrics(data, bootstrap_samples=0)
        return {k: scores[k] for k in ("n", "cluster_count", "accuracy", "brier", "log_loss")}

    result = {"base": score(base), "rating": score(ratings)}
    if intervals:
        result["paired"] = _paired_differences(ratings, base)
    return result


def summarize(records):
    development = {}
    selected = []
    for league in sorted(set(SEASON_FILES) - set(TOP_FIVE_LEAGUES)):
        result = compare(r for r in records if r[0] == league and r[1] < "2025-07-01" and r[3])
        development[league] = result
        old, new = result["base"], result["rating"]
        if (new["n"] >= 150 and new["accuracy"] > old["accuracy"]
                and new["brier"] < old["brier"] and new["log_loss"] < old["log_loss"]):
            selected.append(league)
    later = [r for r in records if r[0] in selected and r[1] >= "2025-07-01"]
    paired = [r for r in later if r[3]]
    return dict(development=development, selected=selected, last_day=max(r[1] for r in paired),
                common=compare(paired, True), with_fallback=compare(later, True),
                by_league={lg: compare(r for r in paired if r[0] == lg) for lg in selected})


if __name__ == "__main__":
    from model.shot_xg import enrich_history_with_shot_xg
    from model.training import prepare_completed_training_rows
    from ui.scanner_engine import _load_seasonal_history
    source = _load_seasonal_history([], lambda *_: None)
    enrich_history_with_shot_xg(source["history"], source["train_divs"])
    games, _ = prepare_completed_training_rows(source["history"], source["train_divs"])
    print(json.dumps(summarize(list(replay(games))), indent=2))
