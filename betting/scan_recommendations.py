"""Scanner Value decisions, context rechecks and virtual portfolio candidates."""
from __future__ import annotations

import copy
from datetime import datetime
import re

from betting.best_picks import best_value_market, best_value_markets
from betting.market_math import proportional_devig
from betting.risk import (
    KELLY_FRACTION, MIN_BET_ODDS, MAX_MARKET_STAKE_PCT,
    MAX_MATCH_EXPOSURE_PCT, MAX_DAILY_EXPOSURE_PCT,
)
from config import STRONG_FORECAST_MIN_PROB
from data.context_data import fixture_row_key
from data.fixture_time import app_timezone
from data.sources import parse_date
from model.context_model import assess_context_quality


AUTO_PORTFOLIO_MIN_PROB = STRONG_FORECAST_MIN_PROB  # Shared 65% gate; separate from Value proof.


def _secondary_market_gate_passed(card: object) -> bool:
    """Secondary-market promotion requires the explicit fixed 1X2 holdout PASS."""
    return bool(
        isinstance(card, dict)
        and card.get("fixed_holdout_1x2_passed") is True
    )


def _recheck_value_after_priority_context(
    card, refreshed_context, *, bank=None, context_store=None,
):
    """Re-run the exact original Value gates after a fresh SStats-only context update.

    Only the SStats context snapshot can unlock this path. LLM/browser-search
    text is intentionally never accepted as official XI/referee proof.
    """
    if not isinstance(card, dict) or not isinstance(refreshed_context, dict):
        return {"updated": False, "reason": "no_priority_context"}
    if str(refreshed_context.get("provider") or "").casefold() != "sstats":
        return {"updated": False, "reason": "untrusted_context_provider"}

    from llm.deep_analysis import merge_context_snapshots

    old_context = card.get("api_context")
    old_context = old_context if isinstance(old_context, dict) else {}
    merged = merge_context_snapshots(old_context, refreshed_context)
    old_quality = card.get("context_quality")
    old_quality = old_quality if isinstance(old_quality, dict) else assess_context_quality(old_context)
    new_quality = assess_context_quality(merged)

    # Save the freshest verified provider snapshot for downstream dossier,
    # training snapshots, Dashboard and later scans.
    card["api_context"] = merged
    card["context_quality"] = new_quality
    if isinstance(card.get("verdict"), dict):
        card["verdict"]["context_quality"] = new_quality

    try:
        kickoff_at = str(merged.get("kickoff_at") or card.get("kickoff_utc") or "")
        observed_at = str(merged.get("timestamp") or "")
        stable_id = "|".join(fixture_row_key(
            str(card.get("home_team") or ""),
            str(card.get("away_team") or ""),
            str(card.get("date_iso") or "")[:10],
        ))
        if context_store is not None and stable_id:
            context_store.record_snapshot(
                fixture_id=stable_id,
                kickoff_at=kickoff_at,
                observed_at=observed_at,
                context=merged,
                data_source="sstats-priority",
            )
    except Exception:
        # The live card remains usable even if optional context persistence fails.
        pass

    payload = card.get("_value_recheck")
    payload = payload if isinstance(payload, dict) else None
    if not payload:
        return {
            "updated": True,
            "old_eligible": bool(old_quality.get("strong_value_eligible")),
            "new_eligible": bool(new_quality.get("strong_value_eligible")),
            "rechecked": False,
            "reason": "no_saved_value_inputs",
        }

    model_history_ready = bool(payload.get("model_bet_history_ready"))
    old_eligible = bool(old_quality.get("strong_value_eligible") and model_history_ready)
    new_eligible = bool(new_quality.get("strong_value_eligible") and model_history_ready)
    if not new_eligible:
        return {
            "updated": True,
            "old_eligible": old_eligible,
            "new_eligible": False,
            "rechecked": False,
            "reason": "official_XI_referee_or_team_history_not_complete",
        }

    # Do not change probabilities or market prices here. Only re-run the same
    # original EV/Edge/Kelly selectors with the newly confirmed SStats context.
    verdict_base = payload.get("base_verdict")
    candidate_rows = payload.get("candidate_rows")
    selection_odds = payload.get("selection_odds")
    bookmaker_by_pick = payload.get("bookmaker_by_pick")
    market_validation_by_pick = payload.get("market_validation_by_pick")
    if not isinstance(verdict_base, dict) or not isinstance(candidate_rows, list):
        return {
            "updated": True, "old_eligible": old_eligible,
            "new_eligible": True, "rechecked": False,
            "reason": "saved_value_inputs_invalid",
        }

    bank_value = payload.get("bank") if bank is None else bank
    kelly_fraction = float(payload.get("kelly_frac") or 0.25)
    min_probability = float(payload.get("min_prob") or 0.0)
    min_edge = max(float(payload.get("min_edge") or 0.05), 0.05)
    min_ev = max(float(payload.get("min_ev") or 0.05), 0.05)
    best_by_market = best_value_markets(
        copy.deepcopy(verdict_base),
        candidate_rows,
        selection_odds,
        float(bank_value or 0.0),
        kelly_fraction,
        min_probability,
        min_edge=min_edge,
        min_ev=min_ev,
        bookmaker_by_pick=bookmaker_by_pick,
        market_validation_by_pick=market_validation_by_pick,
        context_qualified=True,
    )
    chosen_verdict, best = best_value_market(
        copy.deepcopy(verdict_base),
        candidate_rows,
        selection_odds,
        float(bank_value or 0.0),
        kelly_fraction,
        min_probability,
        min_edge=min_edge,
        min_ev=min_ev,
        bookmaker_by_pick=bookmaker_by_pick,
        market_validation_by_pick=market_validation_by_pick,
        context_qualified=True,
    )

    card["best_by_market"] = best_by_market
    card["best"] = best
    if best is not None and isinstance(chosen_verdict, dict):
        card["verdict"] = chosen_verdict
        sources = payload.get("market_source_by_pick")
        sources = sources if isinstance(sources, dict) else {}
        card["best_odds_source"] = str(sources.get(best[1]) or "sstats")
    else:
        rejected = copy.deepcopy(verdict_base)
        rejected.update({
            "context_quality": new_quality,
            "real_odds": False,
            "odd": None,
            "ev": None,
            "edge": None,
            "stake": 0.0,
            "is_bet": False,
            "value_passed": False,
        })
        card["verdict"] = rejected
        card["best"] = None
        card["best_odds_source"] = "no_market"

    # Inputs are a one-shot snapshot, not part of the permanent forecast card.
    card.pop("_value_recheck", None)
    return {
        "updated": True,
        "old_eligible": old_eligible,
        "new_eligible": True,
        "rechecked": True,
        "approved": best is not None,
        "best": best,
        "reason": "value_gates_rechecked_with_priority_SStats_context",
    }


MAX_STAKE_PCT = MAX_DAILY_EXPOSURE_PCT  # Legacy name; enforced in betting.risk.
def _portfolio_auto_recommendation(card: object, market_family: str | None = None) -> dict | None:
    """Return one conservative virtual-portfolio candidate for a fixture.

    1X2 requires a complete, named single-bookmaker 1X2 line. Goals O/U is
    allowed only on 2.5 and only after the separate paired bookmaker benchmark
    passed. BTTS, corners and cards remain forecast-only until separately
    validated against an untouched market benchmark.
    """
    if not isinstance(card, dict):
        return None
    # Legacy cached cards without a confirmed XI and referee are never
    # grandfathered into the portfolio after the context gate is introduced.
    if not bool((card.get("context_quality") or {}).get("strong_value_eligible")):
        return None
    recommendations = card.get("best_by_market") or {}
    books = card.get("bookmaker_by_pick") or {}
    candidates = []

    eligible_families = (
        ("winner", "goals") if _secondary_market_gate_passed(card) else ("winner",)
    )
    if market_family is not None and market_family not in eligible_families:
        return None
    families = (market_family,) if market_family else eligible_families
    for family in families:
        recommendation = recommendations.get(family)
        if not isinstance(recommendation, dict):
            continue
        best = recommendation.get("best")
        verdict = recommendation.get("verdict")
        if (
            not isinstance(best, (tuple, list))
            or len(best) < 6
            or not isinstance(verdict, dict)
            or not verdict.get("real_odds")
            or not verdict.get("value_passed")
            or not verdict.get("is_bet")
        ):
            continue

        market_code = str(best[0] or "").upper()
        pick = str(best[1] or "")
        if not pick or not str(books.get(pick) or "").strip():
            continue

        if family == "winner":
            if market_code != "1X2":
                continue
            coherent_line = proportional_devig(
                card.get("market_odds") or {},
                ("П1", "X", "П2"),
                bookmaker_by_pick=books,
            )
            if coherent_line is None:
                continue
        else:
            if market_code != "OU" or not bool(card.get("total_market_validation")):
                continue
            line_match = re.fullmatch(r"Т[БМ]\s+(\d+(?:[.,]\d+)?)", pick, re.I)
            if not line_match:
                continue
            try:
                line = float(line_match.group(1).replace(",", "."))
            except ValueError:
                continue
            if abs(line - 2.5) > 1e-9:
                continue
            coherent_line = proportional_devig(
                card.get("total_market_odds") or {},
                ("ТБ 2.5", "ТМ 2.5"),
                bookmaker_by_pick=books,
            )
            if coherent_line is None:
                continue

        try:
            odd, ev, probability, stake = map(
                float, (best[2], best[3], best[4], best[5])
            )
            edge_value = float(verdict.get("edge"))
        except (TypeError, ValueError):
            continue
        if (
            odd < MIN_BET_ODDS
            or not 0.0 < probability < 1.0
            or ev < 0.05
            or edge_value < 0.05
            or stake <= 0.0
        ):
            continue
        candidates.append({
            "family": family,
            "best": best,
            "verdict": verdict,
            "score": float(recommendation.get("score") or 0.0),
        })

    return max(candidates, key=lambda item: item["score"]) if candidates else None


def _is_actionable_recommendation(card: object) -> bool:
    """True only for a conservatively eligible, fully priced portfolio candidate."""
    if not isinstance(card, dict):
        return False
    choice = _portfolio_auto_recommendation(card)
    if not isinstance(choice, dict):
        return False
    verdict = choice.get("verdict") or {}
    best = choice.get("best")
    if not isinstance(best, (tuple, list)) or len(best) < 6:
        return False
    try:
        odd, ev, probability, stake = map(float, (best[2], best[3], best[4], best[5]))
        edge_value = float(verdict.get("edge"))
    except (TypeError, ValueError):
        return False
    return (
        bool(verdict.get("real_odds"))
        and bool(verdict.get("value_passed"))
        and bool(verdict.get("is_bet"))
        and odd >= MIN_BET_ODDS
        and 0.0 < probability < 1.0
        and ev >= 0.05
        and edge_value >= 0.05
        and stake > 0.0
    )


def _qualified_bet_cards(cards: object) -> list[dict]:
    """Build one conservative 1X2 pick per fixture before Model Lab promotion.

    Validated O/U 2.5 may join only after the fixed 1X2 holdout gate is PASS.
    BTTS/corners/cards remain forecast-only.
    """
    if not isinstance(cards, list):
        return []
    qualified = []
    for card in cards:
        choice = _portfolio_auto_recommendation(card)
        if not choice or not _is_actionable_recommendation(card):
            continue
        item = dict(card)
        item["best"] = choice["best"]
        item["verdict"] = choice["verdict"]
        pick = str(choice["best"][1])
        item["best_odds_source"] = (
            (card.get("market_odds_source_by_pick") or {}).get(pick)
            or card.get("best_odds_source")
            or card.get("odds_source", "unknown")
        )
        qualified.append(item)
    return qualified


def portfolio_candidates(cards, min_prob, scan_run_id):
    """Produce intents only. SQLite rechecks timing, risk and duplicates under lock."""
    candidates = []
    for card in cards:
        # Add each independently validated family; size_bet applies the
        # combined match and daily caps across the same scan batch.
        for family_candidate in ("winner", "goals"):
            portfolio_choice = _portfolio_auto_recommendation(
                card, market_family=family_candidate
            )
            if portfolio_choice is None or not (card.get("market_forecast_keys") or {}).get(family_candidate):
                continue
            verdict_card = portfolio_choice["verdict"]
            best_card = portfolio_choice["best"]
            pick = str(best_card[1])
            market_code = str(best_card[0]).upper()
            market_family = portfolio_choice["family"]
            try:
                odds_value = float(best_card[2])
                probability = float(verdict_card.get("prob") or 0.0)
                ev_value = float(verdict_card.get("ev") or 0.0)
            except (TypeError, ValueError, IndexError):
                continue
            if probability < max(float(min_prob), AUTO_PORTFOLIO_MIN_PROB):
                continue
            new_bet = {
                "match": card.get("match", ""),
                "match_ru": card.get("match_ru", card.get("match", "")),
                "div": card.get("div", ""),
                "league": card.get("league", ""),
                "market": market_code,
                "pick": pick,
                "odds": odds_value,
                "odds_received_at": (card.get("odds_received_at_by_pick") or {}).get(pick),
                "odds_provider_updated_at": card.get("odds_provider_updated_at") if pick in ("П1", "X", "П2") else None,
                "time": card.get("time"),
                "prob": probability,
                "model_prob": verdict_card.get("model_prob"),
                "market_implied_raw": verdict_card.get("market_implied_raw"),
                "probability_method": verdict_card.get("probability_method", "market_blend_0.4_model_delta"),
                "status": "pending",
                "strat": "scanner_auto_" + market_code.casefold(),
                "odds_source": (
                    (card.get("market_odds_source_by_pick") or {}).get(pick)
                    or card.get("best_odds_source")
                    or card.get("odds_source", "unknown")
                ),
                "mode": "real",
                "date": (parse_date(card.get("date_iso", "")) or datetime.now()).strftime("%d.%m.%Y"),
                "date_iso": card.get("date_iso"),
                "match_time": card.get("time", ""),
                "kickoff_utc": card.get("kickoff_utc") or None,
                "date_time": datetime.now(app_timezone()).strftime("%Y-%m-%d %H:%M"),
                "fixture_id": card.get("fixture_id"),
                "scan_run_id": card.get("scan_run_id") or scan_run_id,
                "forecast_key": card.get("main_forecast_key"),
                "sstats_game_id": card.get("sstats_game_id"),
                "market_forecast_key": (
                    (card.get("market_forecast_keys") or {}).get(market_family)
                    or (
                        card.get("market_forecast_key")
                        if card.get("best") and str(card["best"][1]) == pick
                        else None
                    )
                ),
                "score": None,
                "ev": ev_value,
                "kelly_fraction": KELLY_FRACTION,
                "risk_policy": {
                    "max_market_pct": MAX_MARKET_STAKE_PCT,
                    "max_match_pct": MAX_MATCH_EXPOSURE_PCT,
                    "max_daily_pct": MAX_DAILY_EXPOSURE_PCT,
                },
            }
            candidates.append(new_bet)
    return candidates
