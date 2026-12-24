"""Chronological diagnostic on Football-Data CSVs. Never issues a promotion marker."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import date
import hashlib
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from betting.market_math import proportional_devig
from model.engine import Engine
from model.forecast_ledger import OUTCOMES
from model.holdout import TOP_FIVE_LEAGUES
from model.joint_poisson import JointPoisson
from model.prematch_calibration import _archived_calibration, _blend, calibrated_probabilities
from model.prematch_challenger import _load_asset, challenger_forecast
from model.training import prepare_completed_training_rows
from model.walk_forward import _metrics, _paired_differences


def replay(folder: Path, start: date, end: date):
    """Use only prior calendar days and compare all variants on identical fixtures."""
    calibration = _archived_calibration()
    asset = _load_asset()
    if not calibration or not asset:
        raise ValueError("Incompatible frozen models")
    if not max(calibration["cutoff"].date(), date.fromisoformat(asset["selection_end"][:10])) <= start <= end:
        raise ValueError("Choose a period after calibration and model selection")
    history = defaultdict(list)
    hashes = {}
    seen = set()
    for path in sorted(folder.glob("*.csv")):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("Div") in TOP_FIVE_LEAGUES:
                    history[row["Div"]].append(row)
    rows, skipped = prepare_completed_training_rows({lg: [items] for lg, items in history.items()}, TOP_FIVE_LEAGUES)
    engine = Engine(matrix_n=asset["matrix_n"])
    prior, paired = [], defaultdict(list)
    eligible = 0
    for stamp, batch in groupby(rows, key=lambda r: r["match_date"]):
        day = stamp.date()
        if day > end:
            break
        games = list(batch)
        for game in games:
            key = day, game["league"], game["home"], game["away"]
            if key in seen:
                raise ValueError(f"Duplicate fixture {key}")
            seen.add(key)
        if day >= start:
            joint = JointPoisson(prior, as_of=day, divisions=TOP_FIVE_LEAGUES)
            eligible += len(games)
            for game in games:
                lg, home, away = game["league"], game["home"], game["away"]
                prediction = engine.predict(home, away, lg, match_date=stamp)
                cat = challenger_forecast(prediction, lg, matrix_n=engine.matrix_n)
                poisson = joint.predict(lg, home, away)
                prices = {k: game["row"].get("B365" + k) for k in OUTCOMES}
                market = proportional_devig(prices, OUTCOMES, bookmaker_by_pick=dict.fromkeys(OUTCOMES, "Bet365"))
                if not cat or not poisson or not market:
                    continue
                raw = [prediction[k] for k in ("p1", "x", "p2")]
                base = dict(zip(OUTCOMES, raw))
                coefficients = calibration["by_league"].get(lg, calibration["pooled"])
                calibrated = calibrated_probabilities(np.asarray([raw]), coefficients)[0]
                variants = {
                    "base": base, "joint_poisson": poisson, "catboost": cat["probabilities"],
                    "calibrated": dict(zip(OUTCOMES, calibrated)), "market": market,
                    "value_blend": _blend(base, market),
                }
                h, a = game["home_goals"], game["away_goals"]
                result = "H" if h > a else "A" if h < a else "D"
                for name, probabilities in variants.items():
                    paired[name].append((probabilities, result, day.isoformat()))
        engine.learn_batch(games)
        prior.extend(game["row"] for game in games)
    if not paired:
        raise ValueError("No complete pairs in period")
    scores = {}
    for name, records in paired.items():
        metrics = _metrics(records, bootstrap_samples=0)
        scores[name] = {k: metrics[k] for k in ("n", "accuracy", "brier", "log_loss", "cluster_count")}
        if name != "market":
            scores[name]["vs_market"] = _paired_differences(records, paired["market"])
    return {"start": str(start), "end": str(end), "eligible": eligible, "skipped": skipped,
            "source": "https://www.football-data.co.uk/data.php", "odds_timing": "unknown",
            "diagnostic_only": True, "sha256": hashes, "scores": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    args = parser.parse_args()
    print(json.dumps(replay(args.folder, args.start, args.end), indent=2))
