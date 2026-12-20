"""Refresh dated pre-match lines against original forecasts, without a model run."""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone

from betting.market_consensus import QUOTE_MAX_AGE
from config import APP_VERSION
from data.fixture_time import fixture_kickoff_local
from data.sstats import sstats_timed_1x2
from model.forecast_ledger import OUTCOMES
from model.holdout import TOP_FIVE_LEAGUES
from model.independent_forecasts import _market_snapshot_line, _observed_time
from model.prematch_selection import verified_selection_line


MODEL_VERSION = f"main-model-v{APP_VERSION}"
REFRESH_SOURCE = "prematch_refresh"
REFRESH_HORIZON = timedelta(minutes=90)
RETRY_AFTER = timedelta(minutes=15)
PICKS = ("П1", "X", "П2")
PROVIDER_BLOCKS = {"HTTP 401", "HTTP 403", "HTTP 429"}


def _utcnow():
    return datetime.now(timezone.utc)


def _quote_fields(prices, books, diagnostics, quote_at, provider_at):
    return {
        "market_odds": prices, "bookmaker_by_pick": books, "one_x_two_diagnostics": diagnostics,
        "odds_source": "sstats", "odds_provider_updated_at": provider_at,
        "odds_received_at_by_pick": dict.fromkeys(PICKS, quote_at),
        "market_odds_source_by_pick": dict.fromkeys(PICKS, "sstats"),
    }


def recent_refreshes(ledger, now):
    """Load current saved updates for other sessions and after a process restart."""
    updates = {}
    for row in ledger.market_snapshot_rows(model_version=MODEL_VERSION, recorded_since=now - QUOTE_MAX_AGE):
        try:
            context = json.loads(row["market_context_json"] or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(context, dict) or context.get("source") != REFRESH_SOURCE:
            continue
        kickoff, provider, received = (_observed_time(value) for value in (
            row["kickoff_at"], context.get("provider_updated_at"), row["odds_received_at"],
        ))
        if not (provider and received and kickoff and provider <= received <= now < kickoff
                and now - provider <= QUOTE_MAX_AGE):
            continue
        previous = updates.get(row["fixture_id"])
        if previous and (provider, received) <= previous["rank"]:
            continue
        odds = json.loads(row["odds_json"])
        fields = _quote_fields(
            dict(zip(PICKS, (odds[key] for key in OUTCOMES))),
            dict.fromkeys(PICKS, row["bookmaker"]),
            {"status": "confirmed", "complete_lines": [
                {"bookmaker": line["bookmaker"], "quotes": {
                    pick: line["odds"].get(outcome) for pick, outcome in zip(PICKS, OUTCOMES)
                }} for line in context["lines"]
            ]},
            received.isoformat(), provider.isoformat(),
        )
        updates[row["fixture_id"]] = {
            "kickoff": kickoff, "rank": (provider, received), "fields": fields,
            "model_at": _observed_time(row["model_at"]),
        }
    return updates


def refresh_market_lines(ledger, cards, api_key, attempts, *, now, limit=4, clock=_utcnow, fetch=sstats_timed_1x2):
    """Check a bounded batch ordered by oldest attempt, then upcoming kickoff."""
    existing = {
        row["forecast_key"]: row for row in ledger.rows(model_version=MODEL_VERSION, kickoff_after=now)
    }
    status = Counter()
    details = []
    fixtures, seen = [], set()

    def note(card, kickoff, reason):
        status[reason] += 1
        details.append({
            "match": str(card.get("match_ru") or card.get("match") or
                         f"{card.get('home_team') or '—'} — {card.get('away_team') or '—'}"),
            "kickoff": kickoff.astimezone(now.tzinfo).strftime("%d.%m %H:%M"),
            "reason": reason,
        })

    for card in cards:
        kickoff = fixture_kickoff_local(card)
        if card.get("div") not in TOP_FIVE_LEAGUES or not kickoff or not now < kickoff <= now + REFRESH_HORIZON:
            continue
        event_id = str(card.get("sstats_event_id") or (card.get("api_context") or {}).get("sstats_event_id") or "")
        if not re.fullmatch(r"[a-zA-Z0-9]{8}", event_id):
            note(card, kickoff, "no_fixture")
            continue
        key = card.get("main_forecast_key") or f"{card.get('forecast_fixture_id')}|{MODEL_VERSION}"
        baseline = existing.get(key)
        model_at = _observed_time((baseline or {}).get("forecast_at"))
        saved = _observed_time((baseline or {}).get("created_at"))
        if not (baseline and baseline["timing_verified"] and baseline["result"] is None
                and _observed_time(baseline["kickoff_at"]) == kickoff and model_at and saved
                and model_at <= saved <= now):
            note(card, kickoff, "no_baseline")
            continue
        last_attempt = attempts.get(event_id, now - RETRY_AFTER)
        if event_id in seen:
            continue
        seen.add(event_id)
        if now - last_attempt < RETRY_AFTER:
            note(card, kickoff, "cooldown")
            continue
        fixtures.append((last_attempt, kickoff, event_id, card, baseline, model_at, saved))

    pending = []
    latest = recent_refreshes(ledger, now) if fixtures else {}
    checked = 0
    paused = False
    for _, kickoff, event_id, card, baseline, model_at, saved in sorted(fixtures, key=lambda row: row[:3]):
        if paused or checked >= limit:
            note(card, kickoff, "queued")
            continue
        if clock() >= kickoff:
            note(card, kickoff, "started")
            continue
        attempts[event_id] = clock()
        checked += 1
        quote, outcome = fetch(
            event_id, api_key, reference_lines=(card.get("one_x_two_diagnostics") or {}).get("complete_lines") or (),
        )
        if not quote:
            note(card, kickoff, outcome)
            paused = outcome in PROVIDER_BLOCKS
            continue
        observed = clock()
        provider, received = (_observed_time(quote.get(name)) for name in (
            "odds_provider_updated_at", "odds_received_at",
        ))
        if not (provider and received and saved <= received <= observed < kickoff and provider <= received):
            note(card, kickoff, "timing")
            continue
        if observed - provider > QUOTE_MAX_AGE:
            note(card, kickoff, "stale")
            continue
        previous = latest.get(baseline["fixture_id"])
        if previous and provider <= previous["rank"][0]:
            note(card, kickoff, "unchanged")
            continue
        candidate = {**card, **_quote_fields(
            {pick: quote[pick] for pick in PICKS}, quote["bookmaker_by_pick"], quote["one_x_two_diagnostics"],
            received.isoformat(), provider.isoformat(),
        )}
        line = _market_snapshot_line(candidate, model_at, observed, reuse_baseline=True)
        context = (line or {}).get("market_context")
        if not context:
            note(card, kickoff, "incomplete")
            continue
        context["source"] = REFRESH_SOURCE
        validated = verified_selection_line(
            context=context, bookmaker=line["bookmaker"], odds=line["odds"], kickoff=kickoff,
            observed_at=observed, provider_updated_at=provider,
        )
        note(card, kickoff, "verified" if validated else "no_validated_book")
        pending.append({
            **line, "forecast_key": baseline["forecast_key"], "scan_run_id": card.get("scan_run_id"),
            "kickoff_at": kickoff, "model_at": model_at, "recorded_at": observed,
            "probabilities": baseline["probabilities"],
        })
    return {
        "checked": checked, "stored": ledger.record_market_snapshots(pending), "status": dict(status),
        "matches": sorted(details, key=lambda row: row["kickoff"]),
    }


def active_value_cards(cards, now, db_path):
    """Hide expired and superseded recommendations without rewriting archived scans."""
    from betting.market_consensus import fresh_card_price
    from model.forecast_ledger import ForecastLedger
    import sqlite3

    try:
        updates = recent_refreshes(ForecastLedger(db_path), now)
    except (OSError, sqlite3.Error, TypeError, ValueError):
        updates = None

    def current(card, best):
        if not isinstance(best, (list, tuple)) or len(best) < 3:
            return False
        pick = best[1]
        kickoff = fixture_kickoff_local(card)
        if not kickoff or kickoff <= now or not fresh_card_price(card, pick, now):
            return False
        if pick not in PICKS:
            return True
        if updates is None or (card.get("market_odds") or {}).get(pick) != best[2]:
            return False
        update = updates.get(card.get("forecast_fixture_id") or card.get("fixture_id"))
        return not newer_line(card, update, kickoff)

    active = []
    for card in cards:
        if not isinstance(card, dict):
            continue
        kept = {family: item for family, item in (card.get("best_by_market") or {}).items()
                if isinstance(item, dict) and current(card, item.get("best"))}
        view = {**card, "best_by_market": kept}
        if not current(card, card.get("best")):
            view.update(best=None, verdict={})
        active.append(view)
    return active


def newer_line(card, update, kickoff):
    if not update or update["kickoff"] != kickoff:
        return False
    provider = _observed_time(card.get("odds_provider_updated_at"))
    receipt = _observed_time((card.get("odds_received_at_by_pick") or {}).get("П1"))
    return provider is None or update["rank"] > (provider, receipt or provider)
