"""Blind LLM forecasts and paired, leakage-safe evaluation against the main model."""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import sqlite3
from pathlib import Path
from typing import Any

from betting.market_consensus import QUOTE_MAX_AGE, VALIDATED_BOOK_RULE, bookmaker_lines
from betting.market_math import proportional_devig
from config import APP_VERSION, DB_FILE, LLM_PROVIDERS, normalize_llm_provider
from data.fixture_merge import is_sstats_market_source
from data.fixture_time import app_timezone, fixture_kickoff_local
from model.forecast_ledger import ForecastLedger, MarketForecastLedger, OUTCOMES
from model.error_learner import OnlineErrorLearner
from model.learning_service import ForecastLearningService, production_forecast_learning
from model.temporal import weighted_mean


def _mean(values: list[Any]) -> float | None:
    clean = []
    for value in values:
        try:
            number = float(value)
            if math.isfinite(number):
                clean.append(number)
        except (TypeError, ValueError):
            continue
    return sum(clean) / len(clean) if clean else None


def _matching_team_state(engine: Any, team: str, division: str) -> dict[str, Any]:
    """Resolve normalized names through a per-engine, per-division lookup index.

    The model state is stable after chronological training. Previously every
    independent dossier scanned every team again for each fixture; building the
    index once reduces repeated lookup work from O(fixtures × teams) to
    O(teams + fixtures).
    """
    from data.team_names import normalize_team
    from model.engine import _norm, _team_state_key

    teams = getattr(engine, "st", {})
    if not hasattr(teams, "items"):
        return {}
    wanted = normalize_team(team) or _norm(team)
    if not wanted:
        return {}
    direct_key = _team_state_key(division, team)

    signature = (
        id(teams),
        len(teams) if hasattr(teams, "__len__") else None,
        int(getattr(engine, "trained_n", 0) or 0),
    )
    cached = getattr(engine, "_independent_team_state_index", None)
    if not isinstance(cached, dict):
        cached = {}
        try:
            setattr(engine, "_independent_team_state_index", cached)
        except Exception:
            cached = {}

    entry = cached.get(division)
    if isinstance(entry, tuple) and len(entry) == 2 and entry[0] == signature:
        return entry[1].get(wanted, {})

    index: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
    history_fields = (
        "hs", "hc", "as", "ac", "hs_xg", "as_xg", "hs_pxg", "as_pxg",
    )
    for key, state in teams.items():
        if not isinstance(state, dict):
            continue
        if isinstance(key, tuple) and len(key) == 2:
            state_division, state_team = key
        else:
            state_division, state_team = "G", key
        if str(state_division or "G").strip().upper() != division:
            continue
        normalized = normalize_team(state_team) or _norm(state_team)
        if not normalized:
            continue
        history_count = sum(len(state.get(field) or []) for field in history_fields)
        # Preserve the old direct-key tie-break: if two spellings normalize to
        # the same club and have equal history, prefer the requested exact key.
        rank = (history_count, int(key == direct_key))
        previous = index.get(normalized)
        if previous is None or rank > previous[0]:
            index[normalized] = (rank, state)

    resolved = {name: value[1] for name, value in index.items()}
    if cached is not None:
        cached[division] = (signature, resolved)
    return resolved.get(wanted, {})


def _history_day(value: Any) -> date | None:
    """Parse an observation day without guessing when the source date is absent."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(raw[:10])
        except ValueError:
            return None


def _history_series(
    state: dict,
    value_key: str,
    date_key: str,
    *,
    limit: int | None = None,
    match_date: datetime | date | str | None = None,
) -> tuple[list[float], list[str | None]]:
    """Return aligned observations, excluding the target day and future dates."""
    values = list(state.get(value_key) or [])
    dates = list(state.get(date_key) or [])
    cutoff = _history_day(match_date)
    pairs = []
    for index, raw_value in enumerate(values):
        try:
            number = float(raw_value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(number):
            continue
        stamp = dates[index] if index < len(dates) else None
        observed_day = _history_day(stamp)
        if cutoff is not None and (
            observed_day is None or observed_day >= cutoff
        ):
            continue
        pairs.append((
            number,
            observed_day.isoformat() if observed_day is not None else None,
        ))
    if limit is not None:
        pairs = pairs[-max(1, int(limit)):]
    return [item[0] for item in pairs], [item[1] for item in pairs]


def _history_mean(
    state: dict,
    value_key: str,
    date_key: str,
    *,
    limit: int | None = None,
    match_date: datetime | date | str | None = None,
    half_life_days: float = 180.0,
) -> tuple[float | None, int]:
    values, dates = _history_series(
        state, value_key, date_key, limit=limit, match_date=match_date,
    )
    if not values:
        return None, 0
    # Keep historical callers without an as-of date backward-compatible. The
    # production scanner always supplies match_date and therefore gets the
    # same dated exponential weighting as the core forecast engine.
    if match_date is None or any(stamp is None for stamp in dates):
        return _mean(values), len(values)
    result = weighted_mean(
        values, dates, match_date,
        default=0.0, half_life_days=half_life_days,
    )
    return (result if math.isfinite(result) else None), len(values)


def historical_features(
    engine: Any,
    home: str,
    away: str,
    limit: int = 8,
    league: str = "G",
    match_date: datetime | date | str | None = None,
) -> dict[str, Any]:
    """Build independent observed-goal features using only pre-match dated history.

    With an as-of date, this mirrors the core engine's temporal half-life and
    excludes every observation from the target calendar day or later. Legacy
    offline callers that omit the date retain their unweighted behavior.
    """
    teams = getattr(engine, "st", {})
    division = str(league or "G").strip().upper() or "G"
    home_stats = _matching_team_state(engine, home, division)
    away_stats = _matching_team_state(engine, away, division)
    half_life = float(getattr(engine, "half_life_days", 180.0) or 180.0)

    home_scored, home_n = _history_mean(
        home_stats, "hs", "hs_dates", limit=limit,
        match_date=match_date, half_life_days=half_life,
    )
    home_conceded, home_conceded_n = _history_mean(
        home_stats, "hc", "hc_dates", limit=limit,
        match_date=match_date, half_life_days=half_life,
    )
    away_scored, away_n = _history_mean(
        away_stats, "as", "as_dates", limit=limit,
        match_date=match_date, half_life_days=half_life,
    )
    away_conceded, away_conceded_n = _history_mean(
        away_stats, "ac", "ac_dates", limit=limit,
        match_date=match_date, half_life_days=half_life,
    )

    # Recent form averages intentionally use only the latest limit observations.
    # History eligibility is a separate signal: report every available pre-match
    # venue observation (Engine retains up to 12). Otherwise, an average window
    # of 8 makes a 10-game approval threshold impossible to satisfy.
    home_scored_all, _ = _history_series(
        home_stats, "hs", "hs_dates", match_date=match_date,
    )
    home_conceded_all, _ = _history_series(
        home_stats, "hc", "hc_dates", match_date=match_date,
    )
    away_scored_all, _ = _history_series(
        away_stats, "as", "as_dates", match_date=match_date,
    )
    away_conceded_all, _ = _history_series(
        away_stats, "ac", "ac_dates", match_date=match_date,
    )
    lambda_home = (
        (home_scored + away_conceded) / 2
        if home_scored is not None and away_conceded is not None else None
    )
    lambda_away = (
        (away_scored + home_conceded) / 2
        if away_scored is not None and home_conceded is not None else None
    )
    lambda_total = (
        lambda_home + lambda_away
        if lambda_home is not None and lambda_away is not None else None
    )
    over_25 = None
    if lambda_total is not None and math.isfinite(lambda_total) and lambda_total >= 0:
        over_25 = 1 - math.exp(-lambda_total) * (
            1 + lambda_total + lambda_total**2 / 2
        )
    return {
        "home_scored_at_home_avg": home_scored,
        "home_conceded_at_home_avg": home_conceded,
        "away_scored_away_avg": away_scored,
        "away_conceded_away_avg": away_conceded,
        "home_home_sample": min(len(home_scored_all), len(home_conceded_all)),
        "away_away_sample": min(len(away_scored_all), len(away_conceded_all)),
        "sample_limit": limit,
        "as_of_date": (
            _history_day(match_date).isoformat()
            if match_date is not None and _history_day(match_date) is not None
            else None
        ),
        "simple_baseline_lambda_home": lambda_home,
        "simple_baseline_lambda_away": lambda_away,
        "simple_baseline_lambda_total": lambda_total,
        "simple_baseline_over_25": over_25,
    }


def historical_xg_features(
    engine: Any,
    home: str,
    away: str,
    league: str = "G",
    match_date: datetime | date | str | None = None,
) -> dict[str, Any]:
    """Return pre-match, time-weighted provider/proxy xG and xGA separately.

    Every target-day or future observation is excluded. Provider xG remains
    separate from the aggregate-shot proxy and is never merged into that stream.
    """
    teams = getattr(engine, "st", {})
    division = str(league or "G").strip().upper() or "G"
    home_state = _matching_team_state(engine, home, division)
    away_state = _matching_team_state(engine, away, division)
    half_life = float(getattr(engine, "half_life_days", 180.0) or 180.0)

    result: dict[str, Any] = {}
    streams = (
        ("provider", home_state, "hs_xg", "hs_xga", "hs_xg_dates", "hs_xga_dates",
         away_state, "as_xg", "as_xga", "as_xg_dates", "as_xga_dates"),
        ("proxy", home_state, "hs_pxg", "hs_pxga", "hs_pxg_dates", "hs_pxga_dates",
         away_state, "as_pxg", "as_pxga", "as_pxg_dates", "as_pxga_dates"),
    )
    for (
        label, h_state, h_for_key, h_against_key, h_for_dates, h_against_dates,
        a_state, a_for_key, a_against_key, a_for_dates, a_against_dates,
    ) in streams:
        home_for, home_n = _history_mean(
            h_state, h_for_key, h_for_dates, match_date=match_date,
            half_life_days=half_life,
        )
        home_against, home_against_n = _history_mean(
            h_state, h_against_key, h_against_dates, match_date=match_date,
            half_life_days=half_life,
        )
        away_for, away_n = _history_mean(
            a_state, a_for_key, a_for_dates, match_date=match_date,
            half_life_days=half_life,
        )
        away_against, away_against_n = _history_mean(
            a_state, a_against_key, a_against_dates, match_date=match_date,
            half_life_days=half_life,
        )
        result[label] = {
            "home_xg_for_avg": home_for,
            "home_xga_avg": home_against,
            "away_xg_for_avg": away_for,
            "away_xga_avg": away_against,
            "home_xg_samples": home_n,
            "home_xga_samples": home_against_n,
            "away_xg_samples": away_n,
            "away_xga_samples": away_against_n,
        }
    result["source_priority"] = "provider_then_proxy"
    result["as_of_date"] = (
        _history_day(match_date).isoformat()
        if match_date is not None and _history_day(match_date) is not None
        else None
    )
    return result


def _valid_probabilities(values: dict[str, Any]) -> dict[str, float] | None:
    try:
        result = {key: float(values[key]) for key in OUTCOMES}
    except (TypeError, ValueError, KeyError):
        return None
    if any(not math.isfinite(v) or v < 0 or v > 1 for v in result.values()):
        return None
    total = sum(result.values())
    if total <= 0:
        return None
    # Keep the exact vector seen by the calibration preview when the only
    # discrepancy is floating-point summation at machine precision.
    if abs(total - 1.0) <= 1e-15:
        return result
    return {key: value / total for key, value in result.items()}


def parse_llm_probabilities(opinion: str) -> dict[str, float] | None:
    """Read only the validated percentage line emitted by llm.analyst."""
    if not isinstance(opinion, str):
        return None
    match = re.search(
        r"Оценка ИИ:\s*П1\s+(\d+(?:\.\d+)?)%\s*[·|]\s*X\s+"
        r"(\d+(?:\.\d+)?)%\s*[·|]\s*П2\s+(\d+(?:\.\d+)?)%",
        opinion,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    try:
        values = {"H": float(match.group(1)) / 100.0,
                  "D": float(match.group(2)) / 100.0,
                  "A": float(match.group(3)) / 100.0}
    except (TypeError, ValueError):
        return None
    return _valid_probabilities(values)


def structured_ai_probabilities(card: dict) -> dict[str, float] | None:
    """Prefer the validated structured LLM result; keep text parsing for old records."""
    analysis = card.get("deep_analysis") if isinstance(card, dict) else None
    raw = analysis.get("probabilities") if isinstance(analysis, dict) else None
    if isinstance(raw, dict):
        try:
            values = {key: float(raw[label]) for key, label in (
                ("H", "П1"), ("D", "X"), ("A", "П2"),
            )}
        except (TypeError, ValueError, KeyError):
            return None
        if any(not math.isfinite(value) or value < 0 or value > 100 for value in values.values()):
            return None
        if max(values.values(), default=0.0) > 1.0:
            values = {key: value / 100.0 for key, value in values.items()}
        return _valid_probabilities(values)
    return parse_llm_probabilities(str(card.get("llm_opinion") or ""))


def build_ai_crosscheck(card: dict, analysis: dict | None = None) -> dict[str, Any]:
    """Compare the independent AI opinion with model/Value picks without changing stakes."""
    if not isinstance(card, dict):
        return {"status": "invalid_card"}
    analysis = analysis if isinstance(analysis, dict) else (
        card.get("deep_analysis") if isinstance(card.get("deep_analysis"), dict) else {}
    )
    ai_probs = structured_ai_probabilities({**card, "deep_analysis": analysis})
    main_probs = _main_probabilities(card)
    if ai_probs is None:
        return {
            "status": "missing_ai_probability",
            "message": "Независимый AI не вернул проверенное распределение 1X2.",
        }
    if main_probs is None:
        return {
            "status": "missing_main_probability",
            "message": "Основная модель не имеет поддержанного распределения 1X2 для сверки.",
        }
    labels = {"H": "П1", "D": "X", "A": "П2"}
    main_pick = max(("H", "D", "A"), key=lambda key: main_probs[key])
    ai_pick = max(("H", "D", "A"), key=lambda key: ai_probs[key])
    winner = (card.get("best_by_market") or {}).get("winner")
    winner_best = winner.get("best") if isinstance(winner, dict) else None
    winner_verdict = winner.get("verdict") if isinstance(winner, dict) else {}
    value_pick = (
        str(winner_best[1]).strip()
        if isinstance(winner_best, (tuple, list)) and len(winner_best) >= 3
        else ""
    )
    value_odds = None
    if value_pick in {"П1", "X", "П2"}:
        try:
            value_odds = float(winner_best[2])
        except (TypeError, ValueError):
            value_odds = None
    return {
        "status": "agreement" if main_pick == ai_pick else "disagreement",
        "provider": str(card.get("deep_analysis_provider") or ""),
        "model": str(card.get("deep_analysis_model") or ""),
        "data_quality": str(analysis.get("data_quality") or "low"),
        "main_pick": labels[main_pick],
        "ai_pick": labels[ai_pick],
        "agreement": main_pick == ai_pick,
        "main_probabilities": {labels[key]: round(value * 100.0, 1) for key, value in main_probs.items()},
        "ai_probabilities": {labels[key]: round(value * 100.0, 1) for key, value in ai_probs.items()},
        "probability_delta_pp": {
            labels[key]: round((ai_probs[key] - main_probs[key]) * 100.0, 1)
            for key in ("H", "D", "A")
        },
        "validated_value_pick": value_pick if value_pick in {"П1", "X", "П2"} else None,
        "validated_value_odds": value_odds,
        "ai_agrees_with_value_pick": (
            labels[ai_pick] == value_pick
            if value_pick in {"П1", "X", "П2"} else None
        ),
        "value_passed": bool(
            isinstance(winner_verdict, dict) and winner_verdict.get("value_passed")
        ),
        "decision_role": "diagnostic_only_not_used_to_change_probability_ev_edge_or_stake",
    }


def _team_key(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-zа-яё0-9]+", " ", text).strip()


def _fixture_identity(card: dict) -> tuple[str, str, str, str] | None:
    date_iso = str(card.get("date_iso") or "")[:10]
    try:
        datetime.strptime(date_iso, "%Y-%m-%d")
    except ValueError:
        return None
    match = str(card.get("match") or "")
    if " vs " in match:
        home, away = match.split(" vs ", 1)
    else:
        match_ru = str(card.get("match_ru") or "")
        parts = match_ru.split(" — ")
        if len(parts) != 2:
            return None
        home, away = parts
    home, away = home.strip(), away.strip()
    if not home or not away:
        return None
    league = str(card.get("div") or card.get("league") or "")
    digest = hashlib.sha256(
        f"{date_iso}|{league}|{_team_key(home)}|{_team_key(away)}".encode("utf-8")
    ).hexdigest()[:24]
    # Embedding the local fixture date keeps result lookup correct after UTC conversion.
    return f"ind:{date_iso}:{digest}", home, away, date_iso


def _odds_from_card(card: dict) -> dict[str, float] | None:
    source = card.get("market_odds")
    if not isinstance(source, dict):
        return None
    result = {}
    for src, dst in (("П1", "H"), ("X", "D"), ("П2", "A")):
        try:
            price = float(source[src])
        except (TypeError, ValueError, KeyError):
            continue
        if math.isfinite(price) and price > 1:
            result[dst] = price
    return result or None


def _main_probabilities(card: dict) -> dict[str, float] | None:
    if card.get("model_support_status") in {"prior_only", "league_only"}:
        return None
    raw_model = card.get("raw_model_probabilities")
    if isinstance(raw_model, dict):
        return _valid_probabilities(raw_model)
    try:
        raw = {"H": float(card["p1"]), "D": float(card["px"]), "A": float(card["p2"])}
    except (KeyError, TypeError, ValueError):
        return None
    return _valid_probabilities(raw)


def _observed_time(value: object) -> datetime | None:
    if not value:
        return None
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return stamp.astimezone(timezone.utc) if stamp.utcoffset() is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def _market_snapshot_line(
    card: dict, model_at: datetime, recorded_at: datetime, *, reuse_baseline=False,
) -> dict | None:
    diagnostics = card.get("one_x_two_diagnostics")
    if not (
        isinstance(diagnostics, dict) and diagnostics.get("status") == "confirmed"
        and is_sstats_market_source(card.get("odds_source"))
    ):
        return None
    picks = ("П1", "X", "П2")
    prices = card.get("market_odds") or {}
    books = card.get("bookmaker_by_pick") or {}
    if proportional_devig(prices, picks, bookmaker_by_pick=books) is None:
        return None
    quote_times = card.get("odds_received_at_by_pick") or {}
    stamps = {_observed_time(quote_times.get(pick)) for pick in picks}
    if len(stamps) != 1 or None in stamps:
        return None
    quote_at = stamps.pop()
    if not timedelta(0) <= recorded_at - quote_at <= QUOTE_MAX_AGE:
        return None
    if (model_at > quote_at if reuse_baseline else abs(model_at - quote_at) > QUOTE_MAX_AGE):
        return None
    updated_raw = card.get("odds_provider_updated_at")
    provider_at = _observed_time(updated_raw)
    if updated_raw and (
        provider_at is None or provider_at > quote_at or recorded_at - provider_at > QUOTE_MAX_AGE
    ):
        return None
    book = str(books["П1"]).strip()
    odds = {outcome: float(prices[pick]) for outcome, pick in zip(OUTCOMES, picks)}
    diagnostic_lines = diagnostics.get("complete_lines")
    lines = bookmaker_lines([
        {
            "bookmaker": item.get("bookmaker"),
            "odds": {outcome: item["quotes"].get(pick) for outcome, pick in zip(OUTCOMES, picks)},
        }
        for item in diagnostic_lines[:12]
        if isinstance(item, dict) and isinstance(item.get("quotes"), dict)
    ]) if isinstance(diagnostic_lines, list) else []
    # All lines in a comparison came from the response that supplied the displayed triplet.
    same_response = any(
        item["odds"] == odds and item["bookmaker"].casefold() == " ".join(book.split()).casefold()
        for item in lines
    )
    return {
        "bookmaker": book, "odds": odds, "odds_received_at": quote_at,
        "market_context": {
            "division": str(card.get("div") or "").strip(),
            "selection_rule": VALIDATED_BOOK_RULE,
            "lines": [{"bookmaker": item["bookmaker"], "odds": item["odds"]} for item in lines],
            **({"provider_updated_at": provider_at.isoformat()} if provider_at else {}),
        } if same_response else None,
    }


def _ai_forecast_record(card, *, provider, model, ready_at, probabilities, odds_received_at,
                        legacy_timing=False, **common):
    provider = normalize_llm_provider(card.get("deep_analysis_provider") or provider)
    configured_model = str(LLM_PROVIDERS[provider].get("model") or "")
    model = str(card.get("deep_analysis_model") or model or "").strip()
    if model != configured_model:
        model = configured_model
    slug = re.sub(r"[^a-z0-9]+", "-", f"{provider}-{model}".casefold()).strip("-")[:80]
    version = f"independent-llm-{slug or 'configured-model'}"
    key = f"{common['fixture_id']}|{version}"
    card["ai_forecast_key"] = key
    return {
        "forecast_key": key, "model_version": version, "probabilities": probabilities,
        "forecast_at": ready_at, "timing_verified": not legacy_timing,
        "entry_odds": _odds_from_card(card) if odds_received_at or legacy_timing else None,
        "odds_source": str(card.get("odds_source") or "") or None,
        "odds_received_at": odds_received_at, **common,
    }


def record_independent_ai_forecasts(cards, *, db_path=DB_FILE, now=None) -> int:
    """Append manual pre-match AI forecasts without replaying the scanner or learner."""
    ledger = ForecastLedger(db_path)
    existing = ledger.keys()
    live = now is None
    now = now or datetime.now(timezone.utc)
    pending = []
    for card in cards:
        identity = _fixture_identity(card)
        kickoff = fixture_kickoff_local(card)
        ready_at = _observed_time(card.get("ai_forecast_at"))
        probs = structured_ai_probabilities(card)
        if not (identity and kickoff and ready_at and ready_at <= now < kickoff and probs):
            continue
        fixture_id, home, away, _ = identity
        quote_at = _observed_time((card.get("odds_received_at_by_pick") or {}).get("П1"))
        record = _ai_forecast_record(
            card, provider="", model="", ready_at=ready_at, probabilities=probs,
            odds_received_at=quote_at if quote_at and quote_at <= ready_at else None,
            fixture_id=fixture_id, home_team=home, away_team=away, kickoff_at=kickoff,
            league=str(card.get("league") or card.get("div") or ""), scan_run_id=card.get("scan_run_id"),
        )
        if record["forecast_key"] not in existing:
            pending.append(record)
            existing.add(record["forecast_key"])
    return len(ledger.record_predictions_batch(pending, live=live))


def record_scan_forecasts(
    cards: list[dict], *, provider: str = "", model: str = "",
    db_path: str | Path = DB_FILE, timezone_name: str | None = None,
    now: datetime | None = None, scan_run_id: str | None = None,
) -> dict[str, int]:
    """Save one immutable pre-kickoff forecast per fixture/model; repeated scans are safe."""
    from model.joint_poisson import JOINT_POISSON_VERSION
    from model.team_ratings import VERSION as RATING_VERSION, saved_rating
    from model.selective_ensemble import VERSION as ENSEMBLE_VERSION, selective_ensemble

    stats = {
        "main_recorded": 0, "ai_recorded": 0, "market_recorded": 0,
        "joint_poisson_recorded": 0, "rating_recorded": 0, "selective_ensemble_recorded": 0,
        "market_snapshots_recorded": 0, "market_snapshot_errors": 0,
        "learning_recorded": 0, "learning_promoted": 0, "learning_errors": 0,
        "prior_only_skipped": 0, "unsupported_history_skipped": 0,
        "skipped_no_time": 0, "skipped_started": 0, "skipped_timing": 0, "invalid": 0,
    }
    # Canonicalize card identity before touching SQLite. If persistence is
    # temporarily unavailable, the in-memory bet still carries the same fixture
    # ID the forecast ledger would have assigned.
    for card in cards or []:
        if not isinstance(card, dict):
            continue
        identity = _fixture_identity(card)
        if identity is None:
            continue
        fixture_id, _home, _away, _date_iso = identity
        provider_fixture_id = str(card.get("fixture_id") or "").strip()
        if provider_fixture_id and provider_fixture_id != fixture_id:
            card.setdefault("provider_fixture_id", provider_fixture_id)
        card["fixture_id"] = fixture_id
        card["forecast_fixture_id"] = fixture_id
        if scan_run_id:
            card["scan_run_id"] = str(scan_run_id)

    ledger = ForecastLedger(db_path)
    market_ledger = MarketForecastLedger(db_path)
    # Read only idempotency keys. Decoding every historical JSON forecast row
    # on every scan was unnecessary and increasingly expensive as the ledger grew.
    existing = ledger.keys()
    existing_market = market_ledger.keys()
    pending_main: list[dict[str, Any]] = []
    pending_joint_poisson: list[dict[str, Any]] = []
    pending_ratings = []
    pending_ensembles = []
    learning_previews = {}
    pending_ai: list[dict[str, Any]] = []
    pending_market: list[dict[str, Any]] = []
    pending_snapshots: list[dict[str, Any]] = []
    legacy_clock = now is not None
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    now = now.astimezone(timezone.utc)
    main_version = f"main-model-v{APP_VERSION}"

    for card in cards or []:
        if not isinstance(card, dict):
            continue
        identity = _fixture_identity(card)
        if identity is None:
            stats["invalid"] += 1
            continue
        fixture_id, home, away, date_iso = identity
        kickoff = fixture_kickoff_local(card, timezone_name=timezone_name)
        if kickoff is None:
            stats["skipped_no_time"] += 1
            continue
        main_at = _observed_time(card.get("model_forecast_at"))
        ai_at = _observed_time(card.get("ai_forecast_at"))
        market_at = _observed_time(card.get("market_forecast_at"))
        legacy_timing = legacy_clock and not any(
            field in card for field in ("model_forecast_at", "ai_forecast_at", "market_forecast_at")
        )
        if kickoff <= now:
            stats["skipped_started"] += 1
            continue

        def pre_match(observed_at):
            ready_at = observed_at or (now if legacy_timing else None)
            if ready_at is None or not ready_at <= now or ready_at >= kickoff:
                stats["skipped_timing"] += 1
                return None
            return ready_at

        quote_times = card.get("odds_received_at_by_pick") or {}
        winner_quote_at = _observed_time(quote_times.get("П1"))
        if winner_quote_at is None or winner_quote_at >= kickoff or winner_quote_at > now:
            winner_quote_at = None
        prices = _odds_from_card(card)
        league = str(card.get("league") or card.get("div") or "")
        if card.get("model_support_status") == "prior_only":
            stats["prior_only_skipped"] += 1
        if card.get("model_support_status") in {"prior_only", "league_only"}:
            stats["unsupported_history_skipped"] += 1
        main_probs = _main_probabilities(card)
        common = dict(
            fixture_id=fixture_id, home_team=home, away_team=away,
            kickoff_at=kickoff, league=league,
            scan_run_id=scan_run_id,
        )
        main_ready = pre_match(main_at) if main_probs is not None else None
        if main_ready is not None:
            key = f"{fixture_id}|{main_version}"
            card["main_forecast_key"] = key
            if key not in existing:
                if isinstance(card.get("learning_decision"), dict):
                    learning_previews[key] = card["learning_decision"]
                pending_main.append({
                    "forecast_key": key,
                    "model_version": main_version,
                    "probabilities": main_probs,
                    "challenger": card.get("challenger_forecast") if main_at is not None else None,
                    "xg_used": bool(card.get("xg_used")),
                    "forecast_at": main_ready,
                    "timing_verified": main_at is not None,
                    "entry_odds": prices if winner_quote_at or legacy_timing else None,
                    "odds_source": str(card.get("odds_source") or "") or None,
                    "odds_received_at": winner_quote_at,
                    **common,
                })
                existing.add(key)
                for version, field, candidate, pending in (
                    (JOINT_POISSON_VERSION, "joint_poisson_forecast_key",
                     _valid_probabilities(card.get("joint_poisson_forecast")), pending_joint_poisson),
                    (RATING_VERSION, "rating_forecast_key", saved_rating(card), pending_ratings),
                    (ENSEMBLE_VERSION, "selective_ensemble_forecast_key",
                     selective_ensemble(card, main_probs), pending_ensembles),
                ):
                    candidate_key = f"{fixture_id}|{version}"
                    if candidate is None or main_at is None or now >= kickoff or candidate_key in existing:
                        continue
                    card[field] = candidate_key
                    pending.append({
                        "forecast_key": candidate_key, "model_version": version, "probabilities": candidate,
                        "forecast_at": main_at, "timing_verified": True, "xg_used": False, **common,
                    })
                    existing.add(candidate_key)
            if main_at is not None and now < kickoff:
                line = _market_snapshot_line(card, main_at, now)
                if line is not None:
                    pending_snapshots.append({
                        "forecast_key": key, "scan_run_id": scan_run_id,
                        "kickoff_at": kickoff, "model_at": main_at,
                        "probabilities": main_probs, **line,
                    })

        ai_probs = structured_ai_probabilities(card)
        ai_ready = pre_match(ai_at) if ai_probs is not None else None
        if ai_ready is not None:
            record = _ai_forecast_record(
                card, provider=provider, model=model, ready_at=ai_ready, probabilities=ai_probs,
                odds_received_at=winner_quote_at, legacy_timing=legacy_timing, **common,
            )
            key = record["forecast_key"]
            if key not in existing:
                pending_ai.append(record)
                existing.add(key)

        # Keep one immutable audit row for every independently selected market,
        # not just the global best pick for the fixture.
        recommendations = card.get("best_by_market")
        if isinstance(recommendations, dict) and recommendations:
            keys_by_market = card.setdefault("market_forecast_keys", {})
            for family, recommendation in recommendations.items():
                if not isinstance(recommendation, dict):
                    continue
                best = recommendation.get("best")
                if not isinstance(best, (tuple, list)) or len(best) < 5:
                    continue
                try:
                    market, selection = str(best[0]).upper().strip(), str(best[1]).strip()
                    price, probability = float(best[2]), float(best[4])
                    ready = pre_match(market_at)
                    quote_at = _observed_time(quote_times.get(selection))
                    if ready is None or (not legacy_timing and (quote_at is None or quote_at > ready)):
                        continue
                    # One immutable recommendation per fixture, model version and market family.
                    # Including scan time here would create duplicate settled rows on every rerun.
                    key = (
                        f"{fixture_id}|{main_version}|market|"
                        f"{str(family).casefold()}"
                    )
                    keys_by_market[str(family)] = key
                    if key not in existing_market:
                        pending_market.append({
                            "forecast_key": key,
                            "fixture_id": fixture_id,
                            "home_team": home,
                            "away_team": away,
                            "league": league,
                            "model_version": main_version,
                            "market": market,
                            "selection": selection,
                            "probability": probability,
                            "entry_odds": price,
                            "forecast_at": ready,
                            "odds_received_at": quote_at,
                            "kickoff_at": kickoff,
                            "odds_source": str(
                                card.get("market_odds_source_by_pick", {}).get(selection)
                                or card.get("best_odds_source") or card.get("odds_source") or ""
                            ) or None,
                            "unit_stake": 1.0,
                            "scan_run_id": scan_run_id,
                        })
                        existing_market.add(key)
                    # Preserve the legacy scalar key only for the global best pick.
                    global_best = card.get("best")
                    if (
                        isinstance(global_best, (tuple, list)) and len(global_best) >= 2
                        and str(global_best[1]).strip() == selection
                    ):
                        card["market_forecast_key"] = key
                except (ValueError, TypeError, IndexError):
                    stats["invalid"] += 1
        else:
            # Backward compatibility for older saved scan cards and callers.
            best = card.get("best")
            if isinstance(best, (tuple, list)) and len(best) >= 5:
                try:
                    market, selection = str(best[0]).upper().strip(), str(best[1]).strip()
                    price, probability = float(best[2]), float(best[4])
                    ready = pre_match(market_at)
                    quote_at = _observed_time(quote_times.get(selection))
                    if ready is None or (not legacy_timing and (quote_at is None or quote_at > ready)):
                        continue
                    # Backward-compatible single-pick path also needs a stable idempotency key.
                    key = f"{fixture_id}|{main_version}|market|legacy_best"
                    card["market_forecast_key"] = key
                    if key not in existing_market:
                        pending_market.append({
                            "forecast_key": key,
                            "fixture_id": fixture_id,
                            "home_team": home,
                            "away_team": away,
                            "league": league,
                            "model_version": main_version,
                            "market": market,
                            "selection": selection,
                            "probability": probability,
                            "entry_odds": price,
                            "forecast_at": ready,
                            "odds_received_at": quote_at,
                            "kickoff_at": kickoff,
                            "odds_source": str(
                                card.get("best_odds_source") or card.get("odds_source") or ""
                            ) or None,
                            "unit_stake": 1.0,
                            "scan_run_id": scan_run_id,
                        })
                        existing_market.add(key)
                except (ValueError, TypeError, IndexError):
                    stats["invalid"] += 1

    def _flush_batch(
        pending: list[dict[str, Any]],
        batch_writer,
        counter: str,
    ) -> None:
        if not pending:
            return
        try:
            inserted = batch_writer(pending, live=not legacy_clock)
            stats[counter] += len(inserted)
            stats["skipped_started"] += len(pending) - len(inserted)
        except (ValueError, TypeError):
            # Preserve per-record error accounting if one malformed legacy card
            # prevents a whole batch from passing its immutable-payload checks.
            for record in pending:
                try:
                    if batch_writer([record], live=not legacy_clock):
                        stats[counter] += 1
                    else:
                        stats["skipped_started"] += 1
                except (ValueError, TypeError):
                    stats["invalid"] += 1

    _flush_batch(
        pending_main, ledger.record_predictions_batch,
        "main_recorded",
    )
    _flush_batch(
        pending_joint_poisson, ledger.record_predictions_batch,
        "joint_poisson_recorded",
    )
    _flush_batch(pending_ratings, ledger.record_predictions_batch, "rating_recorded")
    _flush_batch(pending_ensembles, ledger.record_predictions_batch, "selective_ensemble_recorded")
    recorded_at = now if legacy_clock else datetime.now(timezone.utc)
    snapshots = [
        dict(record, recorded_at=recorded_at) for record in pending_snapshots
        if recorded_at < record["kickoff_at"]
        and recorded_at - (
            _observed_time((record.get("market_context") or {}).get("provider_updated_at"))
            or record["odds_received_at"]
        ) <= QUOTE_MAX_AGE
    ]
    try:
        stats["market_snapshots_recorded"] = ledger.record_market_snapshots(snapshots)
    except (sqlite3.Error, ValueError):
        stats["market_snapshot_errors"] = len(snapshots)
    _flush_batch(
        pending_ai, ledger.record_predictions_batch,
        "ai_recorded",
    )
    _flush_batch(
        pending_market, market_ledger.record_recommendations_batch,
        "market_recorded",
    )

    # Keep calibration history isolated to the primary model. LLM forecasts
    # have separate ledger rows and never enter the primary model's training bins.
    if learning_previews or (pending_main and legacy_clock):
        try:
            learning = production_forecast_learning(ledger) if learning_previews else ForecastLearningService(
                ledger, OnlineErrorLearner(ledger, model_version_prefix=main_version),
            )
        except Exception:
            stats["learning_errors"] += len(pending_main)
            learning = None
        if learning is not None:
            for record in pending_main:
                preview = learning_previews.get(record["forecast_key"])
                if preview is None and (learning_previews or not legacy_clock):
                    continue
                try:
                    decision = learning.record_pre_match_preview(record["forecast_key"], preview) if preview else learning.forecast(
                        forecast_key=record["forecast_key"],
                        fixture_id=record["fixture_id"],
                        home_team=record["home_team"],
                        away_team=record["away_team"],
                        model_version=record["model_version"],
                        probabilities=record["probabilities"],
                        forecast_at=record["forecast_at"],
                        kickoff_at=record["kickoff_at"],
                        league=record.get("league"),
                        entry_odds=record.get("entry_odds"),
                        odds_source=record.get("odds_source"),
                    )
                    stats["learning_recorded"] += 1
                    stats["learning_promoted"] += int(bool(decision.get("correction_enabled")))
                except Exception:
                    # Calibration audit failures never break raw forecast persistence.
                    stats["learning_errors"] += 1
    if not legacy_clock:
        try:
            from model.selection_journal import record as record_selection
            stats["consensus_decisions"] = record_selection(ledger, cards, timezone_name=timezone_name)
        except (sqlite3.Error, TypeError, ValueError, KeyError, ArithmeticError):
            stats["consensus_errors"] = 1
    # Research-only observations, distinct from recommendation/portfolio rows.
    # This optional audit must never invalidate the primary scan snapshots.
    try:
        from model.market_observation import record as record_market_observations
        stats["research_market_recorded"] = record_market_observations(
            cards, db_path, now=now if legacy_clock else None, timezone_name=timezone_name,
        )
    except (ValueError, TypeError, sqlite3.Error):
        stats["research_market_errors"] = 1
    return stats


def _load_result_lookup_state(db_path: str | Path) -> dict[str, dict[str, str]]:
    """Load retry deadlines and last-attempt timestamps for each fixture."""
    if str(db_path) == ":memory:":
        return {}
    with sqlite3.connect(str(db_path), timeout=15) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS forecast_result_checks (
                fixture_id TEXT PRIMARY KEY,
                checked_at TEXT NOT NULL,
                retry_after TEXT NOT NULL,
                last_status TEXT
            )"""
        )
        rows = conn.execute(
            "SELECT fixture_id, checked_at, retry_after, last_status "
            "FROM forecast_result_checks"
        ).fetchall()
    return {
        str(fixture_id): {
            "checked_at": str(checked_at or ""),
            "retry_after": str(retry_after or ""),
            "last_status": str(last_status or ""),
        }
        for fixture_id, checked_at, retry_after, last_status in rows
    }


def _save_result_lookup_state(
    db_path: str | Path, fixture_id: str, now: datetime,
    retry_after: datetime, status: str,
) -> None:
    """Persist a bounded retry schedule for this fixture's score lookup."""
    if str(db_path) == ":memory:":
        return
    with sqlite3.connect(str(db_path), timeout=15) as conn:
        conn.execute(
            """INSERT INTO forecast_result_checks
                (fixture_id, checked_at, retry_after, last_status)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(fixture_id) DO UPDATE SET
                checked_at=excluded.checked_at,
                retry_after=excluded.retry_after,
                last_status=excluded.last_status""",
            (fixture_id, now.isoformat(), retry_after.isoformat(), status),
        )


def _sstats_fixture_ids(db_path: str | Path) -> dict[str, str]:
    """Recover unambiguous provider IDs from the existing scan registry."""
    with sqlite3.connect(str(db_path), timeout=15) as conn:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='scan_run_fixtures'"
        ).fetchone():
            return {}
        rows = conn.execute(
            """SELECT fixture_id, MIN(provider_fixture_id) FROM scan_run_fixtures
               WHERE provider_fixture_id LIKE 'sstats:%'
               GROUP BY fixture_id HAVING COUNT(DISTINCT provider_fixture_id)=1"""
        ).fetchall()
    return {fixture_id: game_id[7:] for fixture_id, game_id in rows if game_id[7:].isdigit()}


def settle_due_forecasts(
    *, db_path: str | Path = DB_FILE, timezone_name: str | None = None,
    now: datetime | None = None, max_fixtures: int = 20,
    max_age_days: int = 365, token: str | None = None,
    sstats_api_key: str | None = None, force: bool = False,
    max_sstats_days: int = 0,
) -> dict[str, Any]:
    """Settle verified FT scores, including a bounded historical backlog.

    Wait 2h15 after kickoff. Daily SStats indexes cover all eligible fixtures on
    the selected days. The per-fixture budget only applies to slower lookups.
    Manual checks can advance retry deadlines subject to a minimum cooldown.
    """
    ledger = ForecastLedger(db_path)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    now_utc = now.astimezone(timezone.utc)
    local_today = now_utc.astimezone(app_timezone(timezone_name)).date()
    token = str(token or "").strip()
    sstats_api_key = str(sstats_api_key or "").strip()
    max_age_days = max(0, int(max_age_days))
    max_sstats_days = max(0, int(max_sstats_days)) if sstats_api_key else 0
    max_fixtures = max(0, int(max_fixtures))
    grace = timedelta(hours=2, minutes=15)
    missing_retry = timedelta(hours=6)
    force_retry_cooldown = timedelta(minutes=10)
    non_ft_retry = timedelta(days=1)
    lookup_state = _load_result_lookup_state(db_path)

    ledger_rows = ledger.rows()
    pending_forecast_rows = [
        row for row in ledger_rows if row.get("result") is None
    ]
    pending_forecasts = len(pending_forecast_rows)
    groups: dict[str, list[dict]] = defaultdict(list)
    age_limited_fixture_ids: set[str] = set()
    pending_unique_fixture_ids: set[str] = set()
    not_due_grace_fixture_ids: set[str] = set()
    invalid_fixture_ids = 0
    future_fixtures = 0
    for row in pending_forecast_rows:
        fixture_id = str(row.get("fixture_id") or "")
        if fixture_id:
            pending_unique_fixture_ids.add(fixture_id)
        if not row.get("kickoff_at"):
            invalid_fixture_ids += 1
            continue
        try:
            kickoff = datetime.fromisoformat(
                str(row["kickoff_at"]).replace("Z", "+00:00")
            )
            if kickoff.tzinfo is None:
                invalid_fixture_ids += 1
                continue
            if kickoff.astimezone(timezone.utc) + grace > now_utc:
                if fixture_id:
                    not_due_grace_fixture_ids.add(fixture_id)
                continue
            parts = fixture_id.split(":", 2)
            if len(parts) < 3 or parts[0] != "ind":
                invalid_fixture_ids += 1
                continue
            date_iso = parts[1]
            date_obj = datetime.strptime(date_iso, "%Y-%m-%d").date()
            age = (local_today - date_obj).days
            if age < 0:
                future_fixtures += 1
                continue
            if age > max_age_days:
                age_limited_fixture_ids.add(fixture_id)
                continue
            groups[fixture_id].append(row)
        except (ValueError, TypeError):
            invalid_fixture_ids += 1

    def lookup_order(pair):
        fixture_id, rows = pair
        kickoff = min(datetime.fromisoformat(row["kickoff_at"]) for row in rows)
        return lookup_state.get(fixture_id, {}).get("checked_at", ""), -kickoff.timestamp()

    fixtures = sorted(groups.items(), key=lookup_order)
    market_ledger = MarketForecastLedger(db_path)
    market_rows = market_ledger.rows()
    pending_market_rows = [
        row for row in market_rows
        if row.get("result_status") is None
        and str(row.get("market") or "").upper() != "STAT"
    ]
    stat_market_pending = sum(
        row.get("result_status") is None
        and str(row.get("market") or "").upper() == "STAT"
        for row in market_rows
    )
    market_groups: dict[str, list[dict]] = defaultdict(list)
    market_age_limited_fixtures = set()
    for row in pending_market_rows:
        if not row.get("kickoff_at"):
            continue
        try:
            kickoff = datetime.fromisoformat(
                str(row["kickoff_at"]).replace("Z", "+00:00")
            )
            if kickoff.tzinfo is None or kickoff.astimezone(timezone.utc) + grace > now_utc:
                continue
            fixture_id = str(row.get("fixture_id") or "")
            parts = fixture_id.split(":", 2)
            if len(parts) < 3 or parts[0] != "ind":
                continue
            date_obj = datetime.strptime(parts[1], "%Y-%m-%d").date()
            age = (local_today - date_obj).days
            if age < 0 or age > max_age_days:
                if age > max_age_days:
                    market_age_limited_fixtures.add(fixture_id)
                continue
            market_groups[fixture_id].append(row)
        except (ValueError, TypeError):
            continue

    looked_up = settled = errors = 0
    market_checked = market_settled = 0
    retry_deferred_fixtures = not_found_fixtures = non_ft_fixtures = 0
    limit_deferred_fixtures = 0
    source_counts: dict[str, int] = defaultdict(int)
    sstats_lookups = 0
    slow_lookups = bulk_checked = bulk_matched = 0
    day_indexes = {}
    sstats_day_errors = 0
    score_cache: dict[tuple[str, datetime | None], dict | None] = {}
    if fixtures or market_groups:
        from data.scores import find_match_score
        from data.sstats import sstats_completed_result_index, sstats_game_result, sstats_match_result
        from data.team_names import normalize_team

        provider_ids = _sstats_fixture_ids(db_path) if max_sstats_days else {}

        def remember_retry(fixture_id, delay, status):
            deadline = now_utc + delay
            _save_result_lookup_state(db_path, fixture_id, now_utc, deadline, status)
            lookup_state[fixture_id] = {"checked_at": now_utc.isoformat(),
                                        "retry_after": deadline.isoformat(), "last_status": status}

        def _score_for_fixture(fixture_id: str, sample: dict, date_iso: str):
            nonlocal looked_up, errors, retry_deferred_fixtures
            nonlocal not_found_fixtures, non_ft_fixtures, limit_deferred_fixtures
            nonlocal sstats_lookups, slow_lookups, bulk_checked, bulk_matched, sstats_day_errors
            kickoff = _observed_time(sample.get("kickoff_at"))
            cache_key = (fixture_id, kickoff)
            if cache_key in score_cache:
                return score_cache[cache_key]
            retry_info = lookup_state.get(fixture_id) or {}
            retry_at = _observed_time(retry_info.get("retry_after"))
            checked_at = _observed_time(retry_info.get("checked_at"))
            retry_status = retry_info.get("last_status")
            # Old versions wrote a year-long retry before persisting a confirmed score.
            deferred = bool(retry_at and retry_at > now_utc and retry_status not in {"FT", "AET"}
                            and (not force or (checked_at and checked_at + force_retry_cooldown > now_utc)))
            home_team = str(sample["home_team"])
            away_team = str(sample["away_team"])
            provider_id = provider_ids.get(fixture_id)
            score = None
            kickoff_mismatch = False
            # Old misses can be recovered by the new daily query without a per-game request.
            if (not deferred or retry_status == "NOT_FOUND") and date_iso not in day_indexes:
                if len(day_indexes) < max_sstats_days and not sstats_day_errors:
                    day_indexes[date_iso] = sstats_completed_result_index(date_iso, sstats_api_key)
                    sstats_day_errors += int(day_indexes[date_iso] is None)
            index = day_indexes.get(date_iso)
            if index is not None:
                bulk_checked += 1
                if provider_id:
                    score = index["by_id"].get(provider_id)
                else:
                    score = index["by_teams"].get((normalize_team(home_team), normalize_team(away_team)))
                result_kickoff = _observed_time((score or {}).get("kickoff_at"))
                if result_kickoff is not None and result_kickoff != kickoff:
                    score = None
                    kickoff_mismatch = True
                bulk_matched += int(score is not None)
            if score is None and deferred:
                retry_deferred_fixtures += 1
                if index is not None:
                    looked_up += 1
                    not_found_fixtures += 1
                    if retry_status == "NOT_FOUND":
                        remember_retry(fixture_id, retry_at - now_utc, "BULK_NOT_FOUND")
                score_cache[cache_key] = None
                return None
            if score is None and not kickoff_mismatch:
                if slow_lookups >= max_fixtures:
                    if index is None:
                        limit_deferred_fixtures += 1
                    else:
                        looked_up += 1
                        not_found_fixtures += 1
                        remember_retry(fixture_id, timedelta(minutes=30), "BULK_NOT_FOUND")
                    score_cache[cache_key] = None
                    return None
                slow_lookups += 1
                if sstats_api_key and (not max_sstats_days or (provider_id and not sstats_day_errors)):
                    sstats_lookups += 1
                    try:
                        if provider_id:
                            score = sstats_game_result(provider_id, sstats_api_key)
                        else:
                            score = sstats_match_result(date_iso, home_team, away_team, sstats_api_key)
                    except Exception:
                        errors += 1
                    result_kickoff = _observed_time((score or {}).get("kickoff_at"))
                    if result_kickoff != kickoff and (provider_id or result_kickoff is not None):
                        score = None
                        kickoff_mismatch = result_kickoff is not None
            if score is None and not kickoff_mismatch:
                try:
                    score = find_match_score(
                        home_team, away_team, date_iso,
                        token=token or None,
                    )
                except Exception:
                    errors += 1
                    score = None
            looked_up += 1
            status = str((score or {}).get("status") or "").upper()
            if score:
                source_name = str(score.get("source") or "unknown").strip().casefold()
                source_counts[source_name] += 1
            regulation_ft = bool(
                status == "AET" and (score or {}).get("regulation_time") is True
            )
            settleable_score = status == "FT" or regulation_ft
            if score is None:
                not_found_fixtures += 1
            elif not settleable_score:
                non_ft_fixtures += 1
            if not settleable_score:
                missing_status = "BULK_NOT_FOUND" if index is not None else "NOT_FOUND"
                remember_retry(
                    fixture_id, non_ft_retry if score else missing_retry,
                    status or ("KICKOFF_MISMATCH" if kickoff_mismatch else missing_status),
                )
            score_cache[cache_key] = score
            return score

        for fixture_id, rows in fixtures:
            sample = rows[0]
            date_iso = fixture_id.split(":", 2)[1]
            score = _score_for_fixture(fixture_id, sample, date_iso)
            if not score:
                continue
            score_status = str(score.get("status") or "").upper()
            if score_status != "FT" and not (
                score_status == "AET" and score.get("regulation_time") is True
            ):
                continue
            try:
                home_score, away_score = int(score["home"]), int(score["away"])
                result = "H" if home_score > away_score else "A" if home_score < away_score else "D"
                result_kickoff = _observed_time(score.get("kickoff_at"))
                for row in rows:
                    if result_kickoff is not None and result_kickoff != _observed_time(row["kickoff_at"]):
                        continue
                    if row.get("result") is None:
                        ledger.settle(
                            str(row["forecast_key"]), result,
                            home_score=home_score, away_score=away_score,
                            settled_at=now_utc, closing_odds_source=str(score.get("source") or ""),
                        )
                        settled += 1
            except (KeyError, TypeError, ValueError):
                errors += 1

        for fixture_id, rows in sorted(
            market_groups.items(),
            key=lookup_order,
        ):
            sample = rows[0]
            market_checked += 1
            score = _score_for_fixture(
                fixture_id, sample, fixture_id.split(":", 2)[1],
            )
            if not score:
                continue
            score_status = str(score.get("status") or "").upper()
            if score_status != "FT" and not (
                score_status == "AET" and score.get("regulation_time") is True
            ):
                continue
            try:
                hg, ag = int(score["home"]), int(score["away"])
                result_kickoff = _observed_time(score.get("kickoff_at"))
                from betting.settlement import determine_outcome
                for row in rows:
                    if result_kickoff is not None and result_kickoff != _observed_time(row["kickoff_at"]):
                        continue
                    outcome, _reason = determine_outcome(
                        str(row["market"]), str(row["selection"]), hg, ag
                    )
                    if outcome is not None:
                        market_ledger.settle(
                            str(row["forecast_key"]), outcome, result_score=f"{hg}:{ag}",
                            settlement_source=str(score.get("source") or "verified_ft_score"),
                            settled_at=now_utc,
                        )
                        market_settled += 1
            except (KeyError, TypeError, ValueError):
                errors += 1

    # Re-read the ledger after settlement so the UI can distinguish the
    # queue size at the beginning of this run from fixtures still awaiting a
    # verified result afterwards.
    remaining_fixture_ids: set[str] = set()
    for row in ledger.rows():
        if row.get("result") is not None or not row.get("kickoff_at"):
            continue
        try:
            kickoff = datetime.fromisoformat(
                str(row["kickoff_at"]).replace("Z", "+00:00")
            )
            if kickoff.tzinfo is None or kickoff.astimezone(timezone.utc) + grace > now_utc:
                continue
            fixture_id = str(row.get("fixture_id") or "")
            parts = fixture_id.split(":", 2)
            if len(parts) < 3 or parts[0] != "ind":
                continue
            fixture_date = datetime.strptime(parts[1], "%Y-%m-%d").date()
            age = (local_today - fixture_date).days
            if 0 <= age <= max_age_days:
                remaining_fixture_ids.add(fixture_id)
        except (TypeError, ValueError):
            continue

    # Stats (unlike score markets) require the exact verified SStats game ID.
    # Keep a small separate budget and persistent retry interval.
    research_stats_settled = 0
    if sstats_api_key:
        try:
            from model.market_observation import settle_stat_observations
            research_stats_settled = settle_stat_observations(
                db_path, sstats_api_key, now=now_utc, limit=min(max_fixtures, 4),
            )
        except (ValueError, TypeError, sqlite3.Error):
            errors += 1
    return {
        "research_stats_settled": research_stats_settled,
        "fixtures_checked": looked_up,
        "forecasts_settled": settled,
        "pending_forecasts": max(0, pending_forecasts - settled),
        "pending_unique_fixtures": len(pending_unique_fixture_ids),
        "not_due_grace_fixtures": len(not_due_grace_fixture_ids),
        "eligible_fixtures": len(fixtures),
        "eligible_fixtures_remaining": len(remaining_fixture_ids),
        "age_limited_fixtures": len(age_limited_fixture_ids),
        "invalid_fixture_ids": invalid_fixture_ids,
        "future_fixtures": future_fixtures,
        "retry_deferred_fixtures": retry_deferred_fixtures,
        "lookup_limit_deferred_fixtures": limit_deferred_fixtures,
        "not_found_fixtures": not_found_fixtures,
        "non_ft_fixtures": non_ft_fixtures,
        "sstats_lookups": sstats_lookups,
        "sstats_days_checked": len(day_indexes),
        "sstats_day_errors": sstats_day_errors,
        "sstats_bulk_checked": bulk_checked,
        "sstats_bulk_matched": bulk_matched,
        "individual_lookups": slow_lookups,
        "result_sources": dict(source_counts),
        "market_pending_fixtures": len(market_groups),
        "market_age_limited_fixtures": len(market_age_limited_fixtures),
        "stat_market_pending": stat_market_pending,
        "market_fixtures_checked": market_checked,
        "market_forecasts_settled": market_settled,
        "errors": errors,
    }


def _metrics(rows: list[dict]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "accuracy": None, "brier": None, "log_loss": None}
    briers, losses, correct = [], [], 0
    for row in rows:
        probs = row["probabilities"]
        actual = row["result"]
        briers.append(sum((float(probs[key]) - float(key == actual)) ** 2 for key in OUTCOMES))
        losses.append(-math.log(max(float(probs[actual]), 1e-15)))
        prediction = max(OUTCOMES, key=lambda key: probs[key])
        correct += int(prediction == actual)
    n = len(rows)
    return {"n": n, "accuracy": correct / n, "brier": sum(briers) / n,
            "log_loss": sum(losses) / n}


def _pearson_correlation(left: list[float], right: list[float]) -> float | None:
    """Pearson correlation between paired per-fixture error contributions."""
    if len(left) != len(right) or len(left) < 3:
        return None
    mean_left = sum(left) / len(left)
    mean_right = sum(right) / len(right)
    centered_left = [value - mean_left for value in left]
    centered_right = [value - mean_right for value in right]
    variance_left = sum(value * value for value in centered_left)
    variance_right = sum(value * value for value in centered_right)
    denominator = math.sqrt(variance_left * variance_right)
    if denominator <= 1e-15:
        return None
    value = sum(a * b for a, b in zip(centered_left, centered_right)) / denominator
    return max(-1.0, min(1.0, value))


def compare_forecast_rows(rows: list[dict], *, verified_timing_only: bool = False) -> dict[str, Any]:
    """Compare LLM and main model only on identical fixtures settled by a verified score."""
    main = [r for r in rows if str(r.get("model_version") or "").startswith("main-model-")]
    ai = [r for r in rows if str(r.get("model_version") or "").startswith("independent-llm-")]
    settled_main = [r for r in main if r.get("result") in OUTCOMES]
    settled_ai = [r for r in ai if r.get("result") in OUTCOMES]
    from model.forecast_quality import verified_forecast
    unverified_timing = sum(not verified_forecast(row) for row in [*settled_main, *settled_ai])
    if verified_timing_only:
        settled_main = [r for r in settled_main if verified_forecast(r)]
        settled_ai = [r for r in settled_ai if verified_forecast(r)]
    main_by_fixture: dict[str, list[dict]] = defaultdict(list)
    for row in settled_main:
        main_by_fixture[str(row.get("fixture_id") or "")].append(row)

    versions = sorted({str(r["model_version"]) for r in ai})
    model_reports = []
    for version in versions:
        pairs = []
        for ai_row in settled_ai:
            if ai_row.get("model_version") != version:
                continue
            candidates = main_by_fixture.get(str(ai_row.get("fixture_id") or ""), [])
            if not candidates:
                continue
            # If a deployment recorded multiple releases for a fixture, pair with the
            # forecast closest in time, rather than silently pairing unrelated dates.
            ai_at = str(ai_row.get("forecast_at") or "")
            main_row = min(candidates, key=lambda r: abs(
                _timestamp_distance(ai_at, str(r.get("forecast_at") or ""))
            ))
            if verified_timing_only and any(
                main_row[k] != ai_row[k] for k in ("kickoff_at", "result", "home_score", "away_score")
            ):
                continue
            pairs.append((main_row, ai_row))
        main_metrics = _metrics([p[0] for p in pairs])
        ai_metrics = _metrics([p[1] for p in pairs])
        reports = []
        main_log_losses, ai_log_losses = [], []
        main_brier_losses, ai_brier_losses = [], []
        for main_row, ai_row in sorted(pairs, key=lambda p: str(p[1].get("kickoff_at") or ""), reverse=True):
            main_probs = main_row["probabilities"]
            ai_probs = ai_row["probabilities"]
            actual = str(ai_row.get("result") or "")
            if actual in OUTCOMES:
                main_log_losses.append(-math.log(max(float(main_probs[actual]), 1e-15)))
                ai_log_losses.append(-math.log(max(float(ai_probs[actual]), 1e-15)))
                main_brier_losses.append(sum(
                    (float(main_probs[key]) - float(key == actual)) ** 2 for key in OUTCOMES
                ))
                ai_brier_losses.append(sum(
                    (float(ai_probs[key]) - float(key == actual)) ** 2 for key in OUTCOMES
                ))
            mp, ap = main_row["probabilities"], ai_row["probabilities"]
            m_pick = max(OUTCOMES, key=lambda k: mp[k])
            a_pick = max(OUTCOMES, key=lambda k: ap[k])
            reports.append({
                "date": str(ai_row.get("fixture_id") or "").split(":", 2)[1:2][0]
                        if ":" in str(ai_row.get("fixture_id") or "") else "",
                "home": ai_row.get("home_team", ""), "away": ai_row.get("away_team", ""),
                "result": ai_row.get("result", ""),
                "main_pick": m_pick, "ai_pick": a_pick,
                "main_correct": m_pick == ai_row.get("result"),
                "ai_correct": a_pick == ai_row.get("result"),
                "main_probs": mp, "ai_probs": ap,
            })
        model_reports.append({
            "model_version": version, "n": len(pairs),
            "main": main_metrics, "ai": ai_metrics,
            "accuracy_delta": (
                ai_metrics["accuracy"] - main_metrics["accuracy"]
                if pairs else None
            ),
            "brier_delta": (
                ai_metrics["brier"] - main_metrics["brier"] if pairs else None
            ),
            "log_loss_delta": (
                ai_metrics["log_loss"] - main_metrics["log_loss"] if pairs else None
            ),
            "error_correlation": {
                "n": len(main_log_losses),
                "log_loss": _pearson_correlation(main_log_losses, ai_log_losses),
                "brier": _pearson_correlation(main_brier_losses, ai_brier_losses),
                "interpretation": (
                    "Correlation of per-fixture error contributions; high positive values "
                    "mean the systems tend to make mistakes on the same fixtures. This is "
                    "a diagnostic, not an ensemble or proof of independence."
                ),
            },
            "recent_pairs": reports[:30],
        })
    model_reports.sort(key=lambda x: (x["n"], x["model_version"]), reverse=True)
    return {
        "main_forecasts": len(main), "ai_forecasts": len(ai),
        "settled_unverified_timing": unverified_timing,
        "main_settled": len(settled_main), "ai_settled": len(settled_ai),
        "models": model_reports,
        "ai_metrics_by_version": [
            {"model_version": version, "recorded": sum(row["model_version"] == version for row in ai),
             **_metrics([row for row in settled_ai if row["model_version"] == version])}
            for version in versions
        ],
        "best_paired": model_reports[0] if model_reports else None,
        "paired_n": max((report["n"] for report in model_reports), default=0),
        "unsettled_due": sum(
            1 for r in rows
            if r.get("result") is None and r.get("kickoff_at")
            and str(r.get("model_version") or "").startswith(("main-model-", "independent-llm-"))
            and _is_kickoff_due(r.get("kickoff_at"))
        ),
    }


def _is_kickoff_due(value: Any) -> bool:
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            return False
        return stamp.astimezone(timezone.utc) <= datetime.now(timezone.utc)
    except (ValueError, TypeError):
        return False


def _timestamp_distance(left: str, right: str) -> float:
    try:
        a = datetime.fromisoformat(left.replace("Z", "+00:00"))
        b = datetime.fromisoformat(right.replace("Z", "+00:00"))
        return abs((a - b).total_seconds())
    except (ValueError, TypeError):
        return float("inf")


def comparison_report(db_path: str | Path = DB_FILE) -> dict[str, Any]:
    ledger = ForecastLedger(db_path)
    return compare_forecast_rows(ledger.rows(), verified_timing_only=True)
