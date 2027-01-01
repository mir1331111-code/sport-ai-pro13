"""Experimental chronological 1X2 replay. No current-match odds in candidate predictions."""

import argparse, csv, json, hashlib, math
from collections import defaultdict
from datetime import date
from itertools import groupby
from pathlib import Path
from betting.market_math import proportional_devig
from model.selection_economics import economics, ticket
from model.engine import Engine
from model.joint_poisson import JointPoisson
from model.forecast_ledger import OUTCOMES
from model.holdout import TOP_FIVE_LEAGUES
from model.shot_xg import enrich_history_with_shot_xg
from model.team_ratings import TeamRatings
from model.training import prepare_completed_training_rows
from config import MIN_FAVORITE_HISTORY
from model.walk_forward import _metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "history", type=Path, help="35 Football-Data season CSV files, 2020/21–2026/27"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Write the aggregate audit JSON"
    )
    parser.add_argument(
        "--picks-output", type=Path, help="Frozen holdout selections CSV"
    )
    args = parser.parse_args()
    root = args.history
    files = {}
    history = defaultdict(list)
    for p in sorted(root.glob("*.csv")):
        files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        with p.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("Div") in TOP_FIVE_LEAGUES:
                    history[row["Div"]].append(row)
    assert len(files) == 35, len(files)
    seasons = {k: [v] for k, v in history.items()}
    enrich_history_with_shot_xg(seasons, list(TOP_FIVE_LEAGUES))
    games, skipped = prepare_completed_training_rows(seasons, TOP_FIVE_LEAGUES)
    engine, ratings = Engine(matrix_n=12), TeamRatings()
    by_league = defaultdict(list)
    pairs = []
    seen = set()
    eligibility = defaultdict(int)
    total = defaultdict(int)
    examined = 0
    period = lambda day: (
        "dev_2425"
        if day < date(2025, 7, 1)
        else "test_2526"
        if day < date(2026, 7, 1)
        else "test_2627"
    )
    for stamp, group in groupby(games, key=lambda g: g["match_date"]):
        day = stamp.date()
        if day > date(2026, 12, 23):
            break
        batch = list(group)
        joint_by_league = {}
        for game in batch:
            league, h, a = game["league"], game["home"], game["away"]
            identity = (day, league, h, a)
            if identity in seen:
                raise ValueError(f"duplicate fixture: {identity}")
            seen.add(identity)
            if day < date(2024, 7, 1):
                continue
            cohort = period(day)
            total[cohort] += 1
            old = engine.predict(h, a, league, match_date=stamp)
            if (
                old["model_support_status"] != "team_supported"
                or min(
                    old["home_venue_history_matches"], old["away_venue_history_matches"]
                )
                < MIN_FAVORITE_HISTORY
            ):
                continue
            eligibility[cohort] += 1
            rating = ratings.predict(league, h, a, as_of=day)
            if rating is None:
                continue
            if league not in joint_by_league:
                joint_by_league[league] = JointPoisson(
                    by_league[league], as_of=day, divisions={league}
                )
            joint = joint_by_league[league].predict(league, h, a)
            if joint is None:
                continue
            base = dict(zip(OUTCOMES, (old[k] for k in ("p1", "x", "p2"))))
            market = proportional_devig(
                {k: game["row"].get("B365" + k) for k in OUTCOMES},
                OUTCOMES,
                bookmaker_by_pick=dict.fromkeys(OUTCOMES, "Bet365"),
            )
            actual = (
                "H"
                if game["home_goals"] > game["away_goals"]
                else "A"
                if game["home_goals"] < game["away_goals"]
                else "D"
            )
            prices = (
                {k: float(game["row"]["B365" + k]) for k in OUTCOMES} if market else {}
            )
            pairs.append(
                dict(
                    home=h,
                    away=a,
                    prices=prices,
                    cohort=cohort,
                    day=day.isoformat(),
                    league=league,
                    actual=actual,
                    base=base,
                    rating=rating,
                    joint=joint,
                    market=market,
                )
            )
        engine.learn_batch(batch)
        for game in batch:
            ratings.add(game["row"])
            by_league[game["league"]].append(dict(game["row"], Date=day))
        examined += len(batch)
        if examined % 100 < len(batch):
            print("trained", examined, "day", day, "pairs", len(pairs), flush=True)

    # Fixed candidate grid declared before scoring the holdouts. Fit mixture using
    # dev only and score all test fixtures with the frozen candidate; no market.
    weights = [(b / 4, r / 4, (4 - b - r) / 4) for b in range(5) for r in range(5 - b)]

    def mix(row, w):
        return {
            k: sum(
                wj * row[name][k] for name, wj in zip(("base", "rating", "joint"), w)
            )
            for k in OUTCOMES
        }

    def logloss(rows, w):
        return sum(
            -math.log(max(mix(row, w)[row["actual"]], 1e-15)) for row in rows
        ) / len(rows)

    dev = [row for row in pairs if row["cohort"] == "dev_2425"]
    chosen = min(weights, key=lambda w: (logloss(dev, w), w))

    # Selection rule fixed using only development data. Require >=5% of common pool,
    # >=50 selected, point estimate >=70%, lower bound of matchday interval >=60%.
    def report(rows, name, threshold):
        p = []
        tickets = []
        for row in rows:
            dist = mix(row, chosen) if name == "stack" else row[name]
            if not dist:
                continue
            if max(dist.values()) + 1e-12 >= threshold:
                tickets.append(ticket(row, dist))
                p.append((dist, row["actual"], row["day"]))
        eligible = sum(1 for row in rows if name != "market" or row["market"])
        m = _metrics(p, bootstrap_samples=1000, seed=20261224)
        return dict(
            economics=economics(tickets),
            n=len(p),
            hits=round((m["accuracy"] or 0) * len(p)),
            accuracy=m["accuracy"],
            matchdays=m["cluster_count"],
            coverage=len(p) / eligible if eligible else None,
            eligible=eligible,
            brier=m["brier"],
            log_loss=m["log_loss"],
            interval=m["confidence_intervals_95"].get("accuracy"),
        )

    thresholds = (0.0, 0.65, 0.70, 0.75, 0.80)
    report_data = {}
    for label in ("dev_2425", "test_2526", "test_2627"):
        rows = [r for r in pairs if r["cohort"] == label]
        if not rows:
            continue
        report_data[label] = {
            name: {str(t): report(rows, name, t) for t in thresholds}
            for name in ("base", "rating", "joint", "stack", "market")
        }
        # Identical coverage comparison: market and base on the stack's selected matches.
        same = {}
        for t in thresholds[1:]:
            subset = [r for r in rows if max(mix(r, chosen).values()) + 1e-12 >= t]
            same[str(t)] = {
                name: report(subset, name, 0.0)
                for name in ("base", "rating", "joint", "stack", "market")
            }
        report_data[label]["same_stack_cohort"] = same
    # Freeze the broadest qualifying model-only confidence threshold on dev only.
    rd = report_data["dev_2425"]["stack"]
    accepted = []
    for t in thresholds[1:]:
        v = rd[str(t)]
        interval = v["interval"] or {}
        low = interval.get("low", 0) if isinstance(interval, dict) else interval[0]
        if (
            v["n"] >= 50
            and v["coverage"] >= 0.05
            and v["accuracy"] >= 0.70
            and low >= 0.60
        ):
            accepted.append(t)
    threshold = min(accepted) if accepted else None
    holdout = []
    if threshold is not None:
        for row in pairs:
            if row["cohort"] in ("test_2526", "test_2627"):
                dist = mix(row, chosen)
                if max(dist.values()) + 1e-12 >= threshold:
                    holdout.append(ticket(row, dist))
    if args.picks_output:
        if args.picks_output.resolve() == args.output.resolve():
            parser.error("Choose different output paths")
        with args.picks_output.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(
                out, fieldnames=list(ticket(dev[0], mix(dev[0], chosen)))
            )
            writer.writeheader()
            writer.writerows(holdout)
    frozen = {
        label: economics(
            [t for t in holdout if label == "pooled" or t["cohort"] == label],
            bootstrap=True,
        )
        for label in ("test_2526", "test_2627", "pooled")
    }
    print("Bet365 holdout", json.dumps(frozen))
    report_obj = dict(
        holdout_economics=frozen,
        pricing="Flat 1 unit on complete Bet365 B365H/D/A lines only. No fees. Break-even winning odds = stakes / priced wins. ROI intervals resample matchdays.",
        files=files,
        skipped=skipped,
        trained=examined,
        total=dict(total),
        strong_history=dict(eligibility),
        common={k: sum(p["cohort"] == k for p in pairs) for k in total},
        weights=chosen,
        dev_selected_threshold=threshold,
        report=report_data,
        limitations="Historical reused evaluation periods; market quote receipt timestamps unknown; does not validate live accuracy. Fixed paired model predictions before same-day results. No current-game odds as input to candidate stack.",
    )
    args.output.write_text(
        json.dumps(report_obj, indent=2, default=str), encoding="utf-8"
    )
    print(
        "FINAL",
        json.dumps(
            {
                k: report_obj[k]
                for k in (
                    "trained",
                    "total",
                    "strong_history",
                    "common",
                    "weights",
                    "dev_selected_threshold",
                )
            },
            default=str,
        ),
        flush=True,
    )
    for label, r in report_data.items():
        print(
            label,
            "\n",
            json.dumps(
                {
                    name: {
                        t: {
                            k: v[k]
                            for k in (
                                "n",
                                "hits",
                                "accuracy",
                                "coverage",
                                "matchdays",
                                "interval",
                            )
                        }
                        for t, v in info.items()
                        if t in ("0.0", "0.65", "0.7", "0.75", "0.8")
                    }
                    for name, info in r.items()
                    if name != "same_stack_cohort"
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
