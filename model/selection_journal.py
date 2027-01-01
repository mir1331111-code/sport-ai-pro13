"""Append-only prospective trial. Never amend the forecast ledger or portfolio."""
from __future__ import annotations

from datetime import datetime, timezone
import json

from betting.market_consensus import bookmaker_lines, fresh_quote
from data.fixture_time import fixture_kickoff_local
from model.paper_edge import freeze
from model.consensus_selection import (
    BASE, VERSION, LOOKBACK, WINDOW, Calibration, decide, observation, saved_observation,
)
from model.forecast_quality import verified_forecast
from model.independent_forecasts import _fixture_identity, _market_snapshot_line, _observed_time


def _utcnow():
    return datetime.now(timezone.utc)


def _live_item(card, row, at, timezone_name, update):
    if (card.get("model_support_status") != "team_supported" or card.get("model_history_stale")
            or row.get("result") is not None):
        return None
    kickoff = fixture_kickoff_local(card, timezone_name=timezone_name)
    identity = _fixture_identity(card)
    ready = _observed_time(row.get("forecast_at"))
    if not (identity and identity[0] == row["fixture_id"] and ready and kickoff
            and kickoff == _observed_time(row["kickoff_at"]) and at < kickoff <= at + LOOKBACK):
        return None
    choices = [card]
    if update and update["kickoff"] == kickoff:
        choices.append({**card, **update["fields"]})
    valid = []
    for candidate in choices:
        receipt = _observed_time((candidate.get("odds_received_at_by_pick") or {}).get("П1"))
        if not receipt:
            continue
        line = _market_snapshot_line(candidate, ready, at, reuse_baseline=ready <= receipt)
        item = observation(row, line, at) if line else None
        if item:
            valid.append(item)
    return max(valid, key=lambda x: x["received"], default=None)


def _opening(item):
    return {"received": item["received"].isoformat(), "provider": item["provider"],
            "lines": [{"bookmaker": line["bookmaker"], "odds": line["odds"]} for line in item["lines"]]}


def _reference(row):
    payload = json.loads(row["payload"])
    return dict(fixture_id=row["fixture_id"], kickoff=_observed_time(row["kickoff_at"]),
                at=_observed_time(row["recorded_at"]), received=_observed_time(payload["received"]),
                provider=payload.get("provider"), lines=bookmaker_lines(payload["lines"]))


def record(ledger, cards, *, rows=None, updates=None, timezone_name=None, clock=_utcnow):
    """Score only current lines. An earlier scan can supply a reference, never a backdated pick."""
    if not cards:
        return 0
    rows = ledger.rows(model_version=BASE) if rows is None else rows
    forecasts = {row["fixture_id"]: row for row in rows if row.get("model_version") == BASE}
    if not forecasts:
        return 0
    now = clock().astimezone(timezone.utc)
    with ledger._connect() as conn:
        saved = conn.execute(
            "SELECT * FROM consensus_trials WHERE version=? AND kickoff_at>?", (VERSION, now.isoformat())
        ).fetchall()
    decisions = {r["fixture_id"] for r in saved if r["stage"] == "decision"}
    references = {r["fixture_id"]: _reference(r) for r in saved if r["stage"] == "opening"}
    pending = {}
    for card in cards:
        if not isinstance(card, dict):
            continue
        identity = _fixture_identity(card)
        if not identity or identity[0] in decisions or identity[0] not in forecasts:
            continue
        key = identity[0]
        if key in references and (references[key]["kickoff"] != _observed_time(forecasts[key]["kickoff_at"])
                                  or references[key]["kickoff"] - now > WINDOW):
            continue
        item = _live_item(card, forecasts[key], now, timezone_name, (updates or {}).get(key))
        if item and (key not in pending or item["received"] > pending[key]["received"]):
            pending[key] = item
    if not pending:
        return 0

    # A previous scan outside the selection window may predate the first dashboard visit.
    if any(item["kickoff"] - now <= WINDOW for item in pending.values()):
        for snap in ledger.market_snapshot_rows(model_version=BASE, recorded_since=now - LOOKBACK):
            key = snap["fixture_id"]
            if key not in pending:
                continue
            earlier = saved_observation(forecasts[key], snap)
            if (earlier and earlier["kickoff"] - earlier["at"] > WINDOW and earlier["at"] < now
                    and (key not in references or earlier["at"] < references[key]["at"])):
                references[key] = earlier

    calibration = Calibration(rows, {(i["league"], i["division"]) for i in pending.values()})
    prepared = []
    for key, item in pending.items():
        opening = item["kickoff"] - now > WINDOW
        payload = _opening(item) if opening else decide(item, references.get(key), calibration)
        if not opening:
            payload["edge_trial"] = freeze(payload)
        prepared.append((item, "opening" if opening else "decision",
                         json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))))

    written = 0
    with ledger._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        for item, stage, payload in prepared:
            # Training, rendering or another writer can take us across kickoff.
            stamp = clock().astimezone(timezone.utc)
            if not (now <= stamp < item["kickoff"] and fresh_quote(item["received"], stamp, item["provider"])):
                continue
            if (item["kickoff"] - stamp > WINDOW) != (stage == "opening"):
                continue
            cur = conn.execute("""
                INSERT INTO consensus_trials(version,fixture_id,forecast_key,kickoff_at,stage,recorded_at,payload)
                SELECT ?,fixture_id,forecast_key,kickoff_at,?,?,? FROM forecasts
                WHERE forecast_key=? AND fixture_id=? AND model_version=? AND kickoff_at=?
                    AND timing_verified=1 AND result IS NULL AND created_at<=?
                ON CONFLICT(version,fixture_id,stage) DO NOTHING
            """, (VERSION, stage, stamp.isoformat(), payload, item["forecast_key"], item["fixture_id"],
                  BASE, item["kickoff"].isoformat(), stamp.isoformat()))
            if stage == "decision":
                written += cur.rowcount
    return written


def decisions(ledger, rows, *, now):
    """Join verified FT scores to original decisions, excluding shifted kickoffs."""
    forecasts = {row["forecast_key"]: row for row in rows if row.get("model_version") == BASE}
    with ledger._connect() as conn:
        saved = conn.execute("""
            SELECT * FROM consensus_trials WHERE version=? AND stage='decision' ORDER BY kickoff_at
        """, (VERSION,)).fetchall()
    entries = []
    for row in saved:
        base = forecasts.get(row["forecast_key"])
        kickoff, at = _observed_time(row["kickoff_at"]), _observed_time(row["recorded_at"])
        created = _observed_time((base or {}).get("created_at"))
        ready = _observed_time((base or {}).get("forecast_at"))
        if not (base and base.get("timing_verified") and base["fixture_id"] == row["fixture_id"]
                and kickoff and kickoff == _observed_time(base["kickoff_at"]) and at and at <= now
                and kickoff - WINDOW <= at < kickoff and ready and created and ready <= created <= at):
            continue
        payload = json.loads(row["payload"])
        if (payload.get("base") != base.get("probabilities")
                or not fresh_quote(payload["received"], at, payload.get("provider"))):
            continue
        verified = verified_forecast(base)
        result = base["result"] if verified and verified[3] <= now else None
        entries.append(dict(payload, fixture_id=row["fixture_id"], kickoff=kickoff, recorded=at, result=result,
                            match=f"{base['home_team']} — {base['away_team']}", league=base.get("league")))
    return entries
