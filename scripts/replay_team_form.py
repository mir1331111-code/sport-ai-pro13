"""Replay first views on a local database with its original historical import."""

import json
from storage.sqlite_session import sqlite_session
from collections import defaultdict
from copy import deepcopy
from datetime import datetime
from math import comb

import numpy as np

from config import DB_FILE
from model.display_audit import BASE_VERSION, board_rows
from model.forecast_ledger import OUTCOMES, ForecastLedger, _probabilities
from model.forecast_quality import verified_forecast
from model.independent_forecasts import _fixture_identity
from model.team_form import build_form, extend_archive, predict_form, recent_results
from storage.user_datasets import load_user_dataset


def _observations(ledger, market):
    if market:
        from model.prematch_benchmark import pooled_prematch_cohort, prematch_cohorts

        snapshots = ledger.market_snapshot_rows(model_version=BASE_VERSION)
        cohorts = prematch_cohorts(snapshots, provider_time_only=True)
        for row in pooled_prematch_cohort(cohorts):
            yield (
                (row["fixture_id"], row["kickoff_at"]),
                datetime.fromisoformat(row["recorded_at"]),
                row["market"],
            )
        return
    for entry in board_rows(ledger, version=BASE_VERSION):
        variants = json.loads(entry["payload"])["variants"]
        yield (
            (entry["fixture_id"], entry["kickoff_at"]),
            datetime.fromisoformat(entry["shown_at"]),
            (_probabilities(variants["display"]) if "base" in variants else None),
        )


def replay(path, now, *, market=False):
    archive = load_user_dataset("custom_historical_match_rows", db_path=path)
    if not archive:
        return []
    ledger = ForecastLedger(path)
    rows = ledger.rows(model_version=BASE_VERSION, settled_only=True)
    by_id = {(r["fixture_id"], r["kickoff_at"]): r for r in rows}
    with sqlite_session(path) as conn:
        imported = datetime.fromisoformat(
            conn.execute(
                "SELECT updated_at FROM user_datasets WHERE dataset_key=?",
                ("custom_historical_match_rows",),
            ).fetchone()[0]
        )
    groups = defaultdict(list)
    seen = set()
    for key, shown, prediction in _observations(ledger, market):
        if key in seen:
            continue
        seen.add(key)
        row = by_id.get(key)
        times = verified_forecast(row) if row else None
        if (
            not times
            or not imported <= shown
            or not times[2] <= shown < times[1] < times[3] <= now
        ):
            continue
        if prediction:
            groups[shown.astimezone(now.tzinfo).date()].append((row, prediction))
    if not groups:
        return []
    # The static state can be shared only when every result predates the first view by two days.
    from model.training import _parse_match_date

    cutoff = max(
        (d.toordinal() for r in archive if (d := _parse_match_date(r.get("Date")))),
        default=0,
    )
    state, aliases = build_form(archive, min(groups))
    output = []
    for day, pairs in sorted(groups.items()):
        results = tuple(
            recent_results(rows, datetime.combine(day, datetime.min.time(), now.tzinfo))
        )
        if cutoff >= min(groups).toordinal() - 1:
            history = build_form(archive, day, results)
        else:
            current = deepcopy(state)
            extend_archive(current, aliases, results, cutoff)
            history = current, aliases
        games = []
        for row, _ in pairs:
            home, away = row["home_team"], row["away_team"]
            identity = row["fixture_id"].split(":")
            if len(identity) != 3 or identity[0] != "ind" or not home or not away:
                games.append((None, None, None, None, None))
                continue
            stamp = identity[1]
            division = next(
                (
                    div
                    for div in history[0].league
                    if (
                        _fixture_identity(
                            {
                                "match": f"{home} vs {away}",
                                "date_iso": stamp,
                                "div": div,
                            }
                        )
                        or (None,)
                    )[0]
                    == row["fixture_id"]
                ),
                None,
            )
            games.append((_parse_match_date(stamp), division, None, home, away))
        for (row, shown), form in zip(pairs, predict_form(history, games, day)):
            if form:
                output.append((shown, form, row["result"]))
    return output


def report(rows, *, market=False):
    if not rows:
        print("No matching observations after the archive import.")
        return
    y = np.array([OUTCOMES.index(r[2]) for r in rows])
    hits = []
    for i, name in enumerate(("market" if market else "display", "form")):
        p = np.array([[r[i][k] for k in OUTCOMES] for r in rows])
        correct = p.argmax(1) == y
        hits.append(correct)
        print(
            name,
            len(y),
            correct.sum(),
            correct.mean(),
            np.square(p - np.eye(3)[y]).sum(1).mean(),
            -np.log(np.maximum(1e-15, p[np.arange(len(y)), y])).mean(),
        )
    n = int(sum(hits[0] != hits[1]))
    k = int(min(sum(hits[0] & ~hits[1]), sum(hits[1] & ~hits[0])))
    print(
        "Paired exact McNemar p",
        min(1, 2 * sum(comb(n, j) for j in range(k + 1)) / 2**n),
    )


if __name__ == "__main__":
    import argparse
    from zoneinfo import ZoneInfo

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=DB_FILE)
    parser.add_argument("--timezone", required=True)
    parser.add_argument(
        "--market",
        action="store_true",
        help="Compare the latest verified pre-match odds instead of first views",
    )
    args = parser.parse_args()
    report(
        replay(args.db, datetime.now(ZoneInfo(args.timezone)), market=args.market),
        market=args.market,
    )
