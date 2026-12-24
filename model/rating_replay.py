"""Walk-forward comparison of origin-day team ratings against the scanner's engine."""
import argparse
import csv
from collections import defaultdict
from datetime import date
import hashlib
from itertools import groupby
import json
from pathlib import Path

from betting.market_math import proportional_devig
from model.engine import Engine
from model.joint_poisson import JointPoisson
from model.forecast_ledger import OUTCOMES
from model.holdout import TOP_FIVE_LEAGUES
from model.shot_xg import enrich_history_with_shot_xg
from model.team_ratings import TeamRatings, VERSION
from model.training import prepare_completed_training_rows
from model.walk_forward import _metrics, _paired_differences


def compare(pairs):
    def score(records):
        metrics = _metrics(records, bootstrap_samples=0)
        return {k: metrics[k] for k in ("n", "cluster_count", "accuracy", "brier", "log_loss")}

    def paired(left, right):
        result = _paired_differences(left, right)
        return {k: result[k] for k in ("differences", "confidence_intervals_95")}

    base, ratings, market, priced, joint, common = [], [], [], [], [], []
    for lg, day, old, new, line, result, poisson in pairs:
        if poisson:
            joint.append((poisson, result, day))
            common.append((new, result, day))
        base.append((old, result, day))
        ratings.append((new, result, day))
        if line:
            market.append((line, result, day))
            priced.append((new, result, day))
    return dict(baseline=score(base), ratings=score(ratings), vs_baseline=paired(ratings, base),
                market=score(market), on_priced=score(priced), vs_market=paired(priced, market),
                joint=score(joint), on_joint=score(common), vs_joint=paired(common, joint))


def replay(path, start, end):
    history, files = defaultdict(list), {}
    for file in sorted(path.glob("*.csv")):
        files[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        with file.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("Div") in TOP_FIVE_LEAGUES:
                    history[row["Div"]].append(row)
    seasons = {division: [items] for division, items in history.items()}
    enrich_history_with_shot_xg(seasons, list(TOP_FIVE_LEAGUES))
    games, skipped = prepare_completed_training_rows(seasons, TOP_FIVE_LEAGUES)
    base, model = Engine(matrix_n=12), TeamRatings()
    pairs, seen = [], set()
    eligible = 0
    history_by_league = defaultdict(list)
    policy, original = [], []
    for stamp, group in groupby(games, key=lambda g: g["match_date"]):
        day = stamp.date()
        if day > end:
            break
        batch = list(group)
        joint = {}
        for g in batch:
            lg, home, away = g["league"], g["home"], g["away"]
            identity = day, lg, home, away
            if identity in seen:
                raise ValueError(f"Duplicate fixture {identity}")
            seen.add(identity)
            if day < start:
                continue
            prediction = base.predict(home, away, lg, match_date=stamp)
            if prediction["model_support_status"] != "team_supported":
                continue
            eligible += 1
            rating = model.predict(lg, home, away, as_of=day)
            old = dict(zip(OUTCOMES, (prediction[k] for k in ("p1", "x", "p2"))))
            market = proportional_devig({k: g["row"].get("B365" + k) for k in OUTCOMES},
                                        OUTCOMES, bookmaker_by_pick=dict.fromkeys(OUTCOMES, "Bet365"))
            h, a = g["home_goals"], g["away_goals"]
            result = "H" if h > a else "A" if h < a else "D"
            original.append((old, result, day.isoformat()))
            policy.append((rating or old, result, day.isoformat()))
            if rating is None:
                continue
            if lg not in joint:
                joint[lg] = JointPoisson(history_by_league[lg], as_of=day, divisions={lg})
            poisson = joint[lg].predict(lg, home, away)
            pairs.append((lg, day.isoformat(), old, rating, market, result, poisson))
        base.learn_batch(batch)
        for g in batch:
            model.add(g["row"])
            history_by_league[g["league"]].append(dict(g["row"], Date=day))
    if not pairs:
        raise ValueError("No common forecasts")
    def season(stamp):
        return int(stamp[:4]) - int(stamp[5:7] < "07")

    def compact(records):
        scores = _metrics(records, bootstrap_samples=0)
        return {key: scores[key] for key in ("n", "accuracy", "brier", "log_loss")}

    return dict(version=VERSION, start=str(start), end=str(end), eligible=eligible, skipped=skipped,
                source="https://www.football-data.co.uk/data.php", odds_timing="unknown",
                policy_with_fallback={"base": compact(original), "new": compact(policy)},
                seasons={str(year): compare([r for r in pairs if season(r[1]) == year])
                         for year in sorted({season(r[1]) for r in pairs})},
                all=compare(pairs), leagues={lg: compare([r for r in pairs if r[0] == lg])
                                            for lg in sorted({r[0] for r in pairs})},
                files=files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.folder, args.start, args.end), indent=2))
