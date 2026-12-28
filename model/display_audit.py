"""Immutable 1X2 display snapshots and comparisons on the same fixtures."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math

from betting.market_consensus import fresh_quote
from betting.market_math import proportional_devig
from config import APP_VERSION
from model.error_learner import POOLED_CALIBRATION_METHOD
from model.forecast_ledger import OUTCOMES, _odds, _probabilities, _timestamp
from model.forecast_quality import verified_forecast
from model.independent_forecasts import _observed_time, structured_ai_probabilities
from model.prematch_challenger import archived_challenger_probabilities
from model.team_ratings import saved_rating
from model.paired_forecast import paired_forecast

BASE_VERSION = f"main-model-v{APP_VERSION}"
PICKS = dict(zip(OUTCOMES, ("П1", "X", "П2")))
NAMES = {
    "base": "Базовая модель", "display": "Прогноз на экране", "market": "Рынок без маржи",
    "paired": "Базовая модель и Пуассон · 50/50", "joint": "Joint Poisson", "catboost": "CatBoost", "calibrated": "Модель с поправкой",
    "form_v1": "Форма команд", "form_mix_v1": "Форма и база · 50/50",
    "ai": "Независимый ИИ", "rating": "Рейтинг команд · прошлые линии",
}


def display_source(fixture):
    if fixture.get("display_source"):
        return fixture["display_source"]
    if fixture["market_only"]:
        return "market"
    if fixture.get("forecast_model_weight") is not None:
        return "blend"
    if fixture.get("context_adjusted"):
        return "context"
    return "base"


def _snapshot(fixture, now):
    card = fixture["card"]
    variants = {"display": _probabilities({k: fixture["forecast"][pick] for k, pick in PICKS.items()})}
    model_at = _observed_time(card.get("model_forecast_at"))
    if model_at and model_at <= now:
        decision = card.get("learning_decision") or {}
        calibrated = (decision.get("correction_enabled")
                      and (decision.get("learning_report") or {}).get("method") == POOLED_CALIBRATION_METHOD)
        for name, value in (
            ("base", fixture.get("model_for_audit")),
            ("joint", card.get("joint_poisson_forecast")),
            ("rating", saved_rating(card)),
            ("paired", paired_forecast(card, fixture.get("model_for_audit"))),
            ("catboost", archived_challenger_probabilities(card.get("challenger_forecast"))),
            ("calibrated", decision.get("probabilities") if calibrated else None),
        ):
            if value:
                variants[name] = _probabilities(value)
    if fixture.get("form_v1") and "base" in variants:
        form = variants["form_v1"] = _probabilities(fixture["form_v1"])
        variants["form_mix_v1"] = {k: (form[k] + variants["base"][k]) / 2 for k in OUTCOMES}
    ai_at = _observed_time(card.get("ai_forecast_at"))
    if ai_at and ai_at <= now:
        ai = structured_ai_probabilities(card)
        if ai:
            variants["ai"] = _probabilities(ai)
    data = {"source": display_source(fixture), "variants": variants, "scan": card.get("scan_run_id"),
            "model_at": model_at.isoformat() if model_at else None,
            "ai_model": card.get("deep_analysis_model") if "ai" in variants else None}
    if "form_v1" in variants:
        data["form_source"] = fixture.get("form_source", "archive")
    # ROI uses exactly one dated bookmaker triplet, shared by every forecast.
    receipt, updated = fixture.get("quote_at"), fixture.get("provider_at")
    if updated and receipt and fresh_quote(receipt, now, updated) and fixture.get("verified_quotes"):
        line = fixture["verified_quotes"]
        prices = {k: line[pick]["odds"] for k, pick in PICKS.items()}
        books = {k: line[pick]["bookmaker"] for k, pick in PICKS.items()}
        market = proportional_devig(prices, OUTCOMES, bookmaker_by_pick=books)
        if market:
            variants["market"] = market
            data.update(odds=prices, bookmaker=books["H"], received_at=receipt.isoformat(),
                        provider_at=updated.isoformat())
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def record_board(ledger, fixtures, *, now=None):
    """Freeze the rendered list, not the unfiltered slate. Duplicate reruns are harmless."""
    with ledger._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        stamp = now or datetime.now(timezone.utc)
        entries = []
        for identity, fixture in fixtures.items():
            kickoff = fixture["kickoff"]
            if kickoff <= stamp:
                continue
            card = fixture["card"]
            key = card.get("forecast_fixture_id") or card.get("fixture_id") or identity
            try:
                payload = _snapshot(fixture, stamp)
            except (KeyError, TypeError, ValueError):
                continue
            entries.append((key, _timestamp(kickoff), BASE_VERSION, _timestamp(stamp), payload))
        return conn.executemany(
            """INSERT INTO board_forecasts(fixture_id,kickoff_at,model_version,shown_at,payload)
               VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING""", entries,
        ).rowcount


def board_rows(ledger, *, version=None):
    with ledger._connect() as conn:
        query = "SELECT * FROM board_forecasts"
        if version:
            query += " WHERE model_version=?"
        rows = conn.execute(query + " ORDER BY shown_at,id", (version,) if version else ())
        return [dict(row) for row in rows]


def compare_board(ledger, names, *, now=None):
    """Freeze first view, or first view of Form when that specific model is evaluated."""
    now = now or datetime.now(timezone.utc)
    results = {(row["fixture_id"], row["kickoff_at"]): row
               for row in ledger.rows(model_version=BASE_VERSION, settled_only=True)}
    cohort, seen = [], set()
    form_comparison = bool({"form_v1", "form_mix_v1"}.intersection(names))
    observed = 0
    for entry in board_rows(ledger, version=BASE_VERSION):
        identity = entry["fixture_id"], entry["kickoff_at"]
        if identity in seen:
            continue
        try:
            payload = json.loads(entry["payload"])
            if form_comparison and "form_v1" not in payload["variants"]:
                continue
        except (ValueError, KeyError, TypeError):
            seen.add(identity)
            continue
        # Freeze before checking any other source, price or outcome. A later
        # refresh must not replace the first prediction with a better one.
        seen.add(identity)
        row = results.get(identity)
        verified = verified_forecast(row) if row else None
        shown = _observed_time(entry["shown_at"])
        kickoff = _observed_time(entry["kickoff_at"])
        if not shown or not kickoff or shown > now or shown >= kickoff:
            continue
        try:
            variants = {name: _probabilities(payload["variants"][name]) for name in names}
            odds = _odds(payload.get("odds"))
            if not (odds and set(odds) == set(OUTCOMES) and payload.get("provider_at")
                    and fresh_quote(payload.get("received_at"), shown, payload["provider_at"])):
                if "market" in variants:
                    continue
                odds = None
        except (TypeError, ValueError, KeyError, AttributeError):
            continue
        observed += 1
        if verified and verified[2] <= shown < verified[1] < verified[3] <= now:
            cohort.append((variants, row["result"], odds))
    scores = []
    for name in names:
        hits, brier, loss, pnl, priced = 0, 0., 0., 0., 0
        for variants, result, odds in cohort:
            p = variants[name]
            pick = max(OUTCOMES, key=p.get)
            hits += int(pick == result)
            brier += sum((p[k] - (k == result)) ** 2 for k in OUTCOMES)
            loss -= math.log(max(p[result], 1e-15))
            if odds:
                priced += 1
                pnl += odds[pick] * (pick == result) - 1
        n = len(cohort)
        scores.append(dict(name=name, n=n, observed=observed, accuracy=hits / n if n else None,
                           brier=brier / n if n else None, log_loss=loss / n if n else None,
                           priced=priced, roi=pnl / priced if priced else None))
    return scores
