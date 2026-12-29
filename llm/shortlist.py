from __future__ import annotations

import math
import re
from typing import Any

from betting.market_ranking import is_strong_model_1x2
from betting.risk import MIN_BET_ODDS
from data.fixture_time import fixture_kickoff_local
from llm.analyst import has_sufficient_history

MAX_TOP_MATCHES = 7
MIN_TOP_PROBABILITY = 0.65
MIN_TOP_TEAM_HISTORY = 5

def _number(value: object) -> float | None:
    try:
        number = float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _complete_1x2_prices(card: dict) -> bool:
    """Require an SStats fixture ID and three real prices; this is not a Value gate."""
    if card.get("sstats_game_id") in (None, ""):
        return False
    prices = card.get("market_odds") or {}
    source = str(card.get("odds_source") or "").strip().casefold()
    if source in {"", "no_market", "model_only", "unknown"}:
        return False
    for key in ("П1", "X", "П2"):
        price = _number(prices.get(key))
        if price is None or not 1.01 < price <= 100:
            return False
    # The shortlist may be researched across markets, but it must contain at
    # least one real quote at the user's 1.70 floor before it can be promoted.
    quote_groups = (
        prices,
        card.get("total_market_odds") or {},
        card.get("btts_market_odds") or {},
        card.get("stat_market_odds") or {},
        card.get("asian_handicap_market_odds") or {},
    )
    return any(
        (price := _number(value)) is not None and MIN_BET_ODDS <= price <= 100
        for group in quote_groups
        if isinstance(group, dict)
        for value in group.values()
    )


def _candidate_identity(card: dict) -> str:
    fixture_id = str(card.get("fixture_id") or "").strip()
    if fixture_id:
        return fixture_id
    home, away = _split_teams(card)
    return "|".join((
        str(card.get("date_iso") or "")[:10],
        home.casefold(), away.casefold(),
    ))


def _candidate_evidence(card: dict) -> tuple:
    features = card.get("independent_features") or {}
    features = features if isinstance(features, dict) else {}
    home_n = int(_number(features.get("home_home_sample")) or 0)
    away_n = int(_number(features.get("away_away_sample")) or 0)
    markets = features.get("markets") or {}
    markets = markets if isinstance(markets, dict) else {}
    market_count = sum(
        1 for name in ("corners", "cards")
        if isinstance(markets.get(name), dict)
        and int(_number(markets[name].get("history_matches")) or 0) >= 5
    )
    xg_history = features.get("xg_history") or {}
    xg_samples = 0
    if isinstance(xg_history, dict):
        for source in ("provider", "proxy"):
            block = xg_history.get(source) or {}
            if isinstance(block, dict):
                xg_samples += sum(
                    int(_number(block.get(key)) or 0)
                    for key in (
                        "home_xg_samples", "home_xga_samples",
                        "away_xg_samples", "away_xga_samples",
                    )
                )
    context = card.get("deep_analysis_context") or card.get("api_context") or {}
    if not isinstance(context, dict):
        context = {}
    lineup = context.get("lineup") or {}
    lineup_count = sum(
        bool((lineup.get(side) or {}).get("confirmed"))
        for side in ("home", "away")
        if isinstance(lineup.get(side), dict)
    ) if isinstance(lineup, dict) else 0
    referee = context.get("referee") or {}
    referee_confirmed = int(
        isinstance(referee, dict) and bool(referee.get("is_confirmed") and referee.get("name"))
    )
    return (
        min(home_n, away_n),
        home_n + away_n,
        market_count,
        xg_samples,
        lineup_count + referee_confirmed,
    )


def top_match_shortlist_diagnostics(
    cards: object,
    *,
    min_team_history: int = MIN_TOP_TEAM_HISTORY,
) -> dict[str, Any]:
    """Explain shortlist coverage, including missing team history per competition."""
    rows = [card for card in cards if isinstance(card, dict)] if isinstance(cards, list) else []
    minimum = max(1, int(min_team_history))
    result: dict[str, Any] = {
        "fixtures": len(rows),
        "enough_venue_history": 0,
        "insufficient_venue_history": 0,
        "missing_goal_features": 0,
        "zero_home_history": 0,
        "zero_away_history": 0,
        "with_goal_market_history": 0,
        "with_corners_history": 0,
        "with_cards_history": 0,
        "with_xg_history": 0,
        "eligible": 0,
        "division_coverage": {},
    }
    divisions: dict[str, dict[str, Any]] = {}
    for card in rows:
        features = card.get("independent_features") or {}
        features = features if isinstance(features, dict) else {}
        home_n = max(0, int(_number(features.get("home_home_sample")) or 0))
        away_n = max(0, int(_number(features.get("away_away_sample")) or 0))
        division = str(card.get("div") or "UNKNOWN").strip().upper()
        league = str(card.get("league") or division).strip()
        bucket = divisions.setdefault(division, {
            "code": division, "league": league, "fixtures": 0, "eligible": 0,
            "max_home_sample": 0, "max_away_sample": 0,
            "zero_home_history": 0, "zero_away_history": 0,
        })
        bucket["fixtures"] += 1
        bucket["max_home_sample"] = max(bucket["max_home_sample"], home_n)
        bucket["max_away_sample"] = max(bucket["max_away_sample"], away_n)
        if home_n == 0:
            result["zero_home_history"] += 1
            bucket["zero_home_history"] += 1
        if away_n == 0:
            result["zero_away_history"] += 1
            bucket["zero_away_history"] += 1

        enough_venue = min(home_n, away_n) >= minimum
        if not enough_venue:
            result["insufficient_venue_history"] += 1
        if not has_sufficient_history(features):
            result["missing_goal_features"] += 1
            continue
        if not enough_venue:
            continue

        result["enough_venue_history"] += 1
        bucket["eligible"] += 1
        markets = features.get("markets") or {}
        if isinstance(markets, dict):
            if min(home_n, away_n) >= minimum:
                result["with_goal_market_history"] += 1
            for market in ("corners", "cards"):
                item = markets.get(market)
                if isinstance(item, dict) and int(_number(item.get("history_matches")) or 0) >= 5:
                    result[f"with_{market}_history"] += 1
        xg = features.get("xg_history") or {}
        if isinstance(xg, dict) and any(
            int(_number((xg.get(source) or {}).get(key)) or 0) >= 5
            for source in ("provider", "proxy")
            for key in ("home_xg_samples", "away_xg_samples")
            if isinstance(xg.get(source), dict)
        ):
            result["with_xg_history"] += 1
        result["eligible"] += 1

    result["division_coverage"] = sorted(
        divisions.values(),
        key=lambda item: (-item["fixtures"], -item["eligible"], item["code"]),
    )
    return result


def select_top_matches(
    cards: object,
    *,
    limit: int = MAX_TOP_MATCHES,
    min_team_history: int = MIN_TOP_TEAM_HISTORY,
    allow_low_history: bool = False,
    prioritize_dashboard_top: bool = False,
) -> list[dict]:
    """Select evidence-rich fixtures, optionally retaining low-history matches for cautious AI review.

    The default remains strict for callers that require a statistically supported
    shortlist. The scanner may opt into low-history fallback so an independent AI
    can explain uncertainty instead of silently skipping every fixture. Such
    fallback dossiers are quality-capped to low and never bypass betting gates.
    Dashboard callers may move strong fixtures to the front, earliest kickoff first.
    """
    try:
        max_items = min(MAX_TOP_MATCHES, max(0, int(limit)))
    except (TypeError, ValueError):
        max_items = MAX_TOP_MATCHES
    if max_items <= 0 or not isinstance(cards, list):
        return []

    unique: dict[str, dict] = {}
    history_ready_by_identity: dict[str, bool] = {}
    for card in cards:
        if not isinstance(card, dict):
            continue
        home, away = _split_teams(card)
        if not home or not away or home == "Команда не указана" or away == "Команда не указана":
            continue
        if not str(card.get("fixture_id") or card.get("sstats_game_id") or "").strip() and not str(card.get("date_iso") or "").strip():
            continue
        features = card.get("independent_features") or {}
        features = features if isinstance(features, dict) else {}
        home_n = max(0, int(_number(features.get("home_home_sample")) or 0))
        away_n = max(0, int(_number(features.get("away_away_sample")) or 0))
        history_ready = (
            has_sufficient_history(features)
            and min(home_n, away_n) >= int(min_team_history)
        )
        if not history_ready and not allow_low_history:
            continue
        identity = _candidate_identity(card)
        if not identity or identity == "||":
            continue
        previous = unique.get(identity)
        previous_ready = history_ready_by_identity.get(identity, False)
        if previous is None or (
            history_ready, _candidate_evidence(card)
        ) > (
            previous_ready, _candidate_evidence(previous)
        ):
            unique[identity] = card
            history_ready_by_identity[identity] = history_ready

    def ranking_key(card):
        strong = prioritize_dashboard_top and is_strong_model_1x2(card)
        kickoff = fixture_kickoff_local(card) if strong else None
        return (
            strong,
            -kickoff.timestamp() if kickoff else float("-inf"),
            history_ready_by_identity.get(_candidate_identity(card), False),
            _candidate_evidence(card),
            str(card.get("date_iso") or ""),
            _candidate_identity(card),
        )

    ranked = sorted(unique.values(), key=ranking_key, reverse=True)
    result = []
    for card in ranked[:max_items]:
        features = card.get("independent_features") or {}
        features = features if isinstance(features, dict) else {}
        home_n = max(0, int(_number(features.get("home_home_sample")) or 0))
        away_n = max(0, int(_number(features.get("away_away_sample")) or 0))
        history_ready = history_ready_by_identity.get(_candidate_identity(card), False)
        result.append({
            "card": card,
            "sample_games": min(home_n, away_n),
            "home_sample_games": home_n,
            "away_sample_games": away_n,
            "evidence_score": _candidate_evidence(card),
            "history_ready": history_ready,
            "history_status": "sufficient" if history_ready else "insufficient",
            "label": (
                "достаточная независимая история" if history_ready
                else "ознакомительный AI-разбор · история ограничена"
            ),
        })
    return result


def _split_teams(card: dict) -> tuple[str, str]:
    home = str(card.get("home_team") or card.get("HomeTeam") or "").strip()
    away = str(card.get("away_team") or card.get("AwayTeam") or "").strip()
    if home and away:
        return home, away
    match = str(card.get("match") or "")
    if " vs " in match.casefold():
        parts = re.split(r"\s+vs\s+", match, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            return parts[0].strip(), parts[1].strip()
    match_ru = str(card.get("match_ru") or "")
    if " — " in match_ru:
        parts = match_ru.split(" — ", 1)
        return parts[0].strip(), parts[1].strip()
    return "Команда не указана", "Команда не указана"
