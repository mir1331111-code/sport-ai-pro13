"""Neural Terminal overview dashboard for NEURO BET PRO."""
from __future__ import annotations

import html
from hashlib import sha256
import json
import math
from datetime import datetime, timedelta
from pathlib import Path
import re
import sqlite3
from threading import Lock
import unicodedata

import streamlit as st

from betting.ranking import model_favorite, rank_best_fixtures
from betting.event_shortlist import (
    build_high_probability_market_events,
    _market_quote as _event_market_quote,
    _source as _event_market_source,
)
from betting.gate_report import (
    classify_card, near_misses, render_gate_details_html,
    render_near_misses_html, render_status_legend,
)
from betting.market_ranking import is_strong_model_1x2, market_forecast_summary, rank_market_forecasts
from betting.market_consensus import QUOTE_MAX_AGE, fresh_card_price, fresh_quote, bookmaker_lines, market_consensus
from betting.market_math import PRODUCTION_MODEL_WEIGHT, blend_probability, proportional_devig
from data import board_odds
from data.context_data import fixture_row_key
from data.fixture_merge import is_sstats_market_source
from data.fixture_time import app_timezone, fixture_kickoff_local
from data.sources import espn_matches
from storage.scan_state import load_scan_schedule_snapshot, schedule_preview_rows
from config import (
    APP_VERSION, DB_FILE, DEFAULT_SCAN_HORIZON_DAYS, LLM_PROVIDERS, MIN_FAVORITE_HISTORY,
    STRONG_FORECAST_MIN_PROB, BEST_BOARD_MIN_ODDS,
)
from betting.risk import MIN_BET_ODDS
from ui.cards import _LEAGUE_FLAGS
from ui import selection_report
from model import selection_journal
from model.forecast_ledger import ForecastLedger
from model.error_learner import POOLED_CALIBRATION_METHOD
from model.forecast_quality import (
    FAVORITE_RELIABILITY_MIN, favorite_bucket, match_league_reliability, verified_forecast, verified_results,
)
from model.holdout import TOP_FIVE_LEAGUES
from model.independent_forecasts import (
    _main_probabilities, _market_snapshot_line, _observed_time, _valid_probabilities,
    compare_forecast_rows, structured_ai_probabilities,
)
from model.opponent_form import live_opponent_form
from model.prematch_challenger import display_model_weight
from model.display_audit import record_board, display_source, compare_board
from model.team_ratings import saved_rating
from model.paired_forecast import paired_forecast, agreed_favorite, agreement_summary
from model.joint_poisson import JOINT_POISSON_VERSION
from model.prematch_refresh import PICKS as MARKET_PICKS, PROVIDER_BLOCKS, recent_refreshes, refresh_market_lines, newer_line
from model.prematch_selection import (
    SELECTION_LABEL, TOP_MARKET_LABEL, TOP_MARKET_PROBABILITY, qualifying_favorite, verified_selection_line,
)
from model.historical_match_stats import poisson_over_probability
from storage.context_store import ContextStore


OUTCOMES = ("H", "D", "A")
OUTCOME_LABELS = {"H": "П1", "D": "X", "A": "П2"}

DASHBOARD_PERIOD_OPTIONS = (
    "Сегодня",
    "Ближайшие 24 часа",
    "Весь горизонт сканирования",
)
DASHBOARD_DEFAULT_PERIOD = "Весь горизонт сканирования"
DASHBOARD_FORECAST_VISIBLE_LIMIT = 50
STRONG_EVENT_MIN_EDGE = 0.05
STRONG_EVENT_MIN_EV = 0.05


def dashboard_strong_events(
    cards,
    *,
    min_probability=STRONG_FORECAST_MIN_PROB,
    min_odds=MIN_BET_ODDS,
    min_team_history=MIN_FAVORITE_HISTORY,
    min_edge=STRONG_EVENT_MIN_EDGE,
    min_ev=STRONG_EVENT_MIN_EV,
):
    """Collect only independently validated, executable strong market signals.

    The scanner's best_by_market selector has already enforced exact coherent
    same-bookmaker lines and market walk-forward validation. This final
    dashboard gate applies the user-facing probability/price/value floor.
    """
    if not isinstance(cards, list):
        return []
    selected = {}
    for card in cards:
        if not isinstance(card, dict):
            continue
        context = card.get("context_quality")
        if not isinstance(context, dict) or not context.get("strong_value_eligible"):
            continue
        features = card.get("independent_features")
        features = features if isinstance(features, dict) else {}
        home_n = num(features.get("home_home_sample"))
        away_n = num(features.get("away_away_sample"))
        if home_n is None or away_n is None:
            continue
        if min(home_n, away_n) < min_team_history:
            continue
        recommendations = card.get("best_by_market")
        if not isinstance(recommendations, dict):
            continue
        for family, recommendation in recommendations.items():
            if not isinstance(recommendation, dict):
                continue
            verdict = recommendation.get("verdict")
            best = recommendation.get("best")
            if not isinstance(verdict, dict) or not isinstance(best, (tuple, list)) or len(best) < 6:
                continue
            try:
                pick = str(best[1])
                odds = float(best[2])
                ev = float(verdict.get("ev"))
                edge = float(verdict.get("edge"))
                probability = float(verdict.get("prob"))
                stake = float(verdict.get("stake"))
            except (TypeError, ValueError, OverflowError):
                continue
            if not all(math.isfinite(value) for value in (odds, ev, edge, probability, stake)):
                continue
            if (
                not verdict.get("real_odds")
                or not verdict.get("value_passed")
                or not verdict.get("is_bet")
                or odds < min_odds
                or probability < min_probability
                or ev < min_ev
                or edge < min_edge
                or stake <= 0
            ):
                continue
            # Every actionable recommendation must carry explicit SStats
            # quote provenance; a fair/model price is never an executable odd.
            sources = card.get("market_odds_source_by_pick")
            source = str((sources or {}).get(pick) or "").casefold() if isinstance(sources, dict) else ""
            if "sstats" not in source:
                continue
            fixture_id = str(card.get("fixture_id") or "")
            fixture_key = fixture_id or "|".join((
                str(card.get("date_iso") or ""),
                str(card.get("home_team") or ""),
                str(card.get("away_team") or ""),
            ))
            key = (fixture_key, str(family))
            item = {
                "card": card,
                "family": str(family),
                "pick": pick,
                "odds": odds,
                "probability": probability,
                "ev": ev,
                "edge": edge,
                "stake": stake,
                "home_sample": int(home_n),
                "away_sample": int(away_n),
                "bookmaker": str((card.get("bookmaker_by_pick") or {}).get(pick) or ""),
            }
            previous = selected.get(key)
            if previous is None or (
                item["probability"], item["ev"], item["edge"]
            ) > (
                previous["probability"], previous["ev"], previous["edge"]
            ):
                selected[key] = item
    return sorted(
        selected.values(),
        key=lambda item: (
            item["probability"], item["ev"], item["edge"], -item["odds"]
        ),
        reverse=True,
    )


def dashboard_all_market_candidates(
    cards, *, min_probability=STRONG_FORECAST_MIN_PROB,
    min_odds=MIN_BET_ODDS, limit=30,
):
    """Return only benchmark-validated cross-market Value selections."""
    return build_high_probability_market_events(
        cards,
        min_probability=min_probability,
        min_odds=min_odds,
        limit=limit,
    )


def all_market_candidates_html(events):
    """Render only benchmark-validated cross-market Value selections."""
    events = [
        item for item in (events or [])
        if isinstance(item, dict) and bool(item.get("value_verified"))
    ]
    if not events:
        return (
            "<div class='neo-empty-cell'>"
            "Пока нет исходов, прошедших независимую проверку именно этого рынка, "
            "подтверждение линии одного букмекера и все Value-гейты. "
            "Непроверенные вероятности не выдаются за рекомендации."
            "</div>"
        )
    rows = []
    verified = len(events)
    for item in events:
        probability = num(item.get("probability"))
        odds = num(item.get("odds"))
        if probability is None or odds is None:
            continue
        status = "<span class='neo-bet-status approved'>ПРОВЕРЕННЫЙ VALUE</span>"
        sample = (
            f"{int(item.get('history_matches') or 0)} матчей лиги"
            if int(item.get("history_matches") or 0) > 0
            else f"история команд {int(item.get('team_samples') or 0)}"
        )
        rows.append(
            "<tr>"
            f"<td>{esc(item.get('date') or '—')} {esc(item.get('time') or '')}</td>"
            f"<td>{esc(item.get('league') or '—')}</td>"
            f"<td><b>{esc(item.get('match') or '—')}</b></td>"
            f"<td>{esc(item.get('family_label') or '—')}</td>"
            f"<td><b>{esc(item.get('pick') or '—')}</b></td>"
            f"<td><b>{probability:.1%}</b></td>"
            f"<td><b>{odds:.2f}</b></td>"
            f"<td>{esc(item.get('bookmaker') or '—')}</td>"
            f"<td>{status}</td>"
            f"<td>{esc(sample)}</td>"
            "</tr>"
        )
    return (
        "<div class='neo-table-scroll'><table class='neo-match-table'>"
        "<thead><tr><th>Время</th><th>Лига</th><th>Матч</th><th>Рынок</th>"
        "<th>Исход</th><th>Вероятность</th><th>Коэф.</th><th>Букмекер</th>"
        "<th>Статус</th><th>История</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
        f"<div class='neo-table-footer'>Показано {len(rows)} проверенных сигналов. "
        f"Проверенных Value-сигналов: {verified}. Независимый benchmark, "
        "полная линия одного букмекера, EV/Edge и проверка Kelly пройдены.</div>"
    )


def strong_events_html(events):
    """Render the actionable strong-event shortlist with transparent metrics."""
    if not events:
        return (
            "<div class='neo-empty-cell'>"
            "Пока нет событий, одновременно прошедших все фильтры: "
            f"вероятность ≥{STRONG_FORECAST_MIN_PROB:.0%}, коэффициент ≥{MIN_BET_ODDS:.2f}, "
            "EV ≥5%, Edge ≥5%, история обеих команд ≥10 и проверенная линия SStats. "
            "Неподходящие матчи не добавляются искусственно."
            "</div>"
        )
    rows = []
    for item in events:
        card = item["card"]
        rows.append(
            "<tr>"
            f"<td>{esc(card.get('date') or card.get('date_iso') or '—')}</td>"
            f"<td>{esc(card.get('league') or card.get('div') or '—')}</td>"
            f"<td>{esc(match_name(card))}</td>"
            f"<td><b>{esc(item['pick'])}</b></td>"
            f"<td><b>{item['odds']:.2f}</b></td>"
            f"<td>{item['probability']:.1%}</td>"
            f"<td>{item['ev']:+.1%}</td>"
            f"<td>{item['edge']:+.1%}</td>"
            f"<td>{item['home_sample']}/{item['away_sample']}</td>"
            "</tr>"
        )
    return (
        "<div class='neo-table-scroll'><table class='neo-match-table'>"
        "<thead><tr><th>Время</th><th>Лига</th><th>Матч</th><th>Событие</th>"
        "<th>Коэф.</th><th>Вероятность</th><th>EV</th><th>Edge</th>"
        "<th>История Д/Г</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def best_matches_html(items):
    """Render the highest-quality team-supported forecasts independently of bet approval."""
    if not items:
        return (
            "<div class='neo-empty-cell'>"
            "В выбранном периоде нет матчей, одновременно имеющих подтверждённую "
            f"историю дом/выезд не менее {MIN_FAVORITE_HISTORY} игр и фаворита от 52%. "
            "Слабые и prior-only прогнозы в этот рейтинг не добавляются."
            "</div>"
        )
    rows = []
    for number, item in enumerate(items, start=1):
        card = item.get("card") if isinstance(item, dict) else {}
        card = card if isinstance(card, dict) else {}
        calibration = (
            f"Да · n={int(item.get('calibration_matches') or 0)}"
            if item.get("calibration_ready")
            else "нет · сырая вероятность"
        )
        probability = num(item.get("probability"))
        margin = num(item.get("probability_margin"))
        quality = num(item.get("quality_score"))
        probability_text = f"{probability:.1%}" if probability is not None else "—"
        margin_text = f"{margin:.1%}" if margin is not None else "—"
        quality_text = f"{quality:.0f}/100" if quality is not None else "—"
        rows.append(
            "<tr>"
            f"<td>{number}</td>"
            f"<td>{esc(card.get('date') or card.get('date_iso') or '—')} "
            f"{esc(card.get('time') or '')}</td>"
            f"<td>{esc(card.get('league') or card.get('div') or '—')}</td>"
            f"<td><b>{esc(match_name(card))}</b></td>"
            f"<td><b>{esc(item.get('label') or item.get('pick') or '—')}</b></td>"
            f"<td>{probability_text}</td>"
            f"<td>{margin_text}</td>"
            f"<td>{int(item.get('home_sample') or 0)}/"
            f"{int(item.get('away_sample') or 0)}</td>"
            f"<td>{quality_text}</td>"
            f"<td>{esc(calibration)}</td>"
            "</tr>"
        )
    return (
        "<div class='neo-table-scroll'><table class='neo-match-table'>"
        "<thead><tr><th>№</th><th>Время</th><th>Лига</th><th>Матч</th>"
        "<th>Наиболее вероятный исход</th><th>Вероятность</th><th>Отрыв от 2-го</th>"
        "<th>История Д/Г</th><th>Качество</th><th>Калибровка</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def esc(value):
    return html.escape(str(value or ""), quote=True)


def num(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def favorite(card):
    try:
        return model_favorite(card)
    except Exception:
        return None


def ai_provider_label(data):
    provider = str((data.get("meta") or {}).get("llm_provider") or "Groq GPT-OSS 120B")
    base = str(LLM_PROVIDERS.get(provider, {}).get("base") or "").casefold()
    if "api.x.ai" in base:
        return "Grok"
    if "groq" in base:
        return "Groq"
    if "generativelanguage.googleapis.com" in base:
        return "Gemini"
    return provider.split(" (", 1)[0] or "AI"


def has_prices(card):
    prices = card.get("market_odds") or {}
    return (
        isinstance(prices, dict)
        and str(card.get("odds_source") or "").casefold() not in {"", "no_market", "model_only"}
        and all(1.01 < (num(prices.get(k)) or 0) <= 100 for k in ("П1", "X", "П2"))
    )

def dashboard_bet_approved(card):
    """Only admit a match to the dashboard bet list after every gate passes."""
    if not isinstance(card, dict) or card.get("_daily_strict_eligible") is not True:
        return False
    verdict = card.get("verdict") if isinstance(card.get("verdict"), dict) else {}
    pick = str(verdict.get("pick") or "").strip()
    return bool(
        has_prices(card)
        and verdict.get("real_odds")
        and verdict.get("value_passed")
        and verdict.get("is_bet")
        and pick in {"П1", "X", "П2"}
    )


def _provider_is_grok(provider):
    name = str(provider or "").strip()
    details = LLM_PROVIDERS.get(name, {})
    base = str(details.get("base") or "").casefold()
    return "api.x.ai" in base or "grok" in name.casefold()


def _probability_health_note(cards):
    """Detect a repeated probability vector that usually signals prior-only forecasts."""
    counts = {}
    valid = 0
    for card in cards or []:
        values = [num(card.get(key)) for key in ("p1", "px", "p2")]
        if any(value is None or not 0 <= value <= 1 for value in values):
            continue
        if not 0.90 <= sum(values) <= 1.10:
            continue
        valid += 1
        signature = tuple(round(value, 3) for value in values)
        counts[signature] = counts.get(signature, 0) + 1
    if valid < 5 or not counts:
        return ""
    signature, repeated = max(counts.items(), key=lambda item: item[1])
    if repeated < max(5, math.ceil(valid * 0.60)):
        return ""
    return (
        f"⚠️ Повторяется один и тот же вектор 1X2 у {repeated} из {valid} матчей "
        f"(П1 {signature[0]:.0%} · X {signature[1]:.0%} · П2 {signature[2]:.0%}). "
        "Это похоже на прогноз по нейтральным priors при недостатке истории команд. "
        "Такие матчи не должны попадать в список допущенных ставок."
    )


def _grok_panel(cards, meta):
    """Render independent AI analyses only when they match the currently selected provider."""
    meta = meta if isinstance(meta, dict) else {}
    selected_provider = str(meta.get("llm_provider") or "Groq GPT-OSS 120B")
    selected_is_grok = _provider_is_grok(selected_provider)
    selected_label = ai_provider_label({"meta": {"llm_provider": selected_provider}})
    rows = []
    for card in cards or []:
        if not isinstance(card, dict):
            continue
        analysis = card.get("deep_analysis")
        analysis = analysis if isinstance(analysis, dict) else {}
        analysis_provider = str(card.get("deep_analysis_provider") or "")
        matching_analysis = bool(analysis and analysis_provider == selected_provider)
        grok_comment = str(card.get("grok_comment") or "").strip()
        legacy_grok_comment = bool(selected_is_grok and grok_comment)
        if not matching_analysis and not legacy_grok_comment:
            continue
        title = match_name(card)
        body = []
        if matching_analysis:
            probabilities = analysis.get("probabilities")
            probabilities = probabilities if isinstance(probabilities, dict) else {}
            values = {key: num(probabilities.get(key)) for key in ("П1", "X", "П2")}
            if all(value is not None and 0 <= value <= 100 for value in values.values()):
                total = sum(values.values())
                if total > 0 and abs(total - 100) <= 5:
                    body.append(
                        "<div class='neo-grok-probs'>"
                        + "".join(
                            f"<span>{key}<b>{value:.1f}%</b></span>"
                            for key, value in values.items()
                        )
                        + "</div>"
                    )
            independent_pick = str(analysis.get("independent_pick") or "").strip()
            model_prediction = favorite(card) or {}
            model_pick = str(model_prediction.get("pick") or "")
            if independent_pick in {"П1", "X", "П2"}:
                comparison = (
                    "совпадает с основной моделью"
                    if independent_pick == model_pick
                    else f"расходится с основной моделью ({model_pick or 'нет прогноза'})"
                )
                body.append(
                    f"<div class='neo-grok-meta'>AI · {esc(analysis_provider)}: "
                    f"<b>{esc(independent_pick)}</b> · {esc(comparison)} · "
                    f"модель {esc(card.get('deep_analysis_model') or 'не указана')}</div>"
                )
            crosscheck = card.get("ai_crosscheck")
            if isinstance(crosscheck, dict):
                value_pick = str(crosscheck.get("validated_value_pick") or "")
                value_odds = num(crosscheck.get("validated_value_odds"))
                value_text = (
                    f"Проверенный Value-селектор: {esc(value_pick)} @ {value_odds:.2f}. "
                    if value_pick in {"П1", "X", "П2"} and value_odds is not None
                    else "Проверенный 1X2 Value-сигнал отсутствует. "
                )
                ai_value_state = (
                    "AI совпадает с Value-выбором."
                    if crosscheck.get("ai_agrees_with_value_pick") is True
                    else "AI расходится с Value-выбором."
                    if crosscheck.get("ai_agrees_with_value_pick") is False
                    else "AI не сравнивался с 1X2 Value-выбором."
                )
                body.append(
                    f"<div class='neo-grok-meta'>{value_text}{esc(ai_value_state)} "
                    "Диагностика не меняет вероятность, EV, Edge или размер ставки.</div>"
                )
            for field, label in (
                ("lineup_assessment", "Составы"),
                ("injury_assessment", "Травмы / дисквалификации"),
                ("referee_assessment", "Судья"),
                ("form_assessment", "Форма"),
            ):
                detail = str(analysis.get(field) or "").strip()
                if detail:
                    body.append(
                        f"<p class='neo-grok-copy'><b>{esc(label)}:</b> {esc(detail)}</p>"
                    )
            assessment = str(
                analysis.get("match_assessment") or analysis.get("opinion") or ""
            ).strip()
            if assessment:
                body.append(f"<p class='neo-grok-copy'>{esc(assessment)}</p>")
            risks = str(analysis.get("risks") or "").strip()
            if risks:
                body.append(f"<p class='neo-grok-risk'><b>Риски:</b> {esc(risks)}</p>")
            quality = str(analysis.get("data_quality") or "").strip()
            if quality:
                body.append(f"<small class='neo-grok-meta'>Качество данных: {esc(quality)}</small>")
        if legacy_grok_comment:
            bookmaker = str(card.get("grok_bookmaker") or "источник не указан")
            body.append(
                f"<p class='neo-grok-copy'>{esc(grok_comment)}</p>"
                f"<small class='neo-grok-meta'>Источник: {esc(bookmaker)}</small>"
            )
        rows.append(
            "<article class='neo-grok-row'><div class='neo-grok-match'>"
            + esc(title) + "</div>" + "".join(body) + "</article>"
        )
        if len(rows) >= 4:
            break

    if not rows:
        if selected_is_grok:
            message = (
                "Выбран Grok (x.ai), но сохранённого разбора пока нет. "
                "Укажите действующий XAI_API_KEY, проверьте подключение и обновите TOP MATCHES."
            )
        else:
            message = (
                f"Выбран {selected_label} · модель "
                f"{LLM_PROVIDERS.get(selected_provider, {}).get('model') or 'не указана'}. "
                "После успешной проверки API запустите обновление SStats-досье и TOP MATCHES."
            )
        content = (
            "<div class='neo-grok-empty'><b>Независимый AI-разбор пока не сохранён</b>"
            f"<span>{esc(message)}</span></div>"
        )
    else:
        content = "".join(rows)
    return (
        "<section class='neo-panel neo-grok-panel'>"
        "<div class='neo-panel-heading'><div>"
        f"<span class='neo-panel-kicker'>INDEPENDENT AI · {esc(selected_label)}</span>"
        "<h3>Независимый AI-анализ</h3></div>"
        f"<span class='neo-count-pill'>{len(rows)} разборов</span></div>"
        + content + "</section>"
    )


def context_summary(card):
    context = card.get("api_context")
    if not isinstance(context, dict) or not context:
        context = card.get("deep_analysis_context")
    context = context if isinstance(context, dict) else {}
    lineup = context.get("lineup") if isinstance(context.get("lineup"), dict) else {}
    home = lineup.get("home") if isinstance(lineup.get("home"), dict) else {}
    away = lineup.get("away") if isinstance(lineup.get("away"), dict) else {}
    referee = context.get("referee") if isinstance(context.get("referee"), dict) else {}
    return {
        "xi": bool(home.get("confirmed") and away.get("confirmed")),
        "referee": bool(referee.get("is_confirmed") and referee.get("name")),
        "injuries": bool(context.get("injuries_is_confirmed")),
    }


def match_name(card):
    return str(card.get("match_ru") or card.get("match") or (
        f"{card.get('home_team') or 'Хозяева'} — {card.get('away_team') or 'Гости'}"
    )).replace(" vs ", " — ")


def _rolling_series(values, window=12):
    values = [float(value) for value in values if num(value) is not None]
    if len(values) < 2:
        return []
    result = []
    for index in range(len(values)):
        sample = values[max(0, index - window + 1):index + 1]
        result.append(sum(sample) / len(sample))
    return result


def _forecast_metrics(rows, *, now=None):
    settled = sorted(verified_results(rows, now=now), key=lambda row: row["forecast_at"])
    if not settled:
        return {
            "n": 0, "brier": None, "log_loss": None, "accuracy": None,
            "market_delta_brier": None, "market_n": 0,
            "brier_series": [], "log_loss_series": [], "accuracy_series": [],
        }

    briers, losses, correct = [], [], 0
    market_differences = []
    brier_values, loss_values, accuracy_values = [], [], []
    for row in settled:
        probabilities = row["probabilities"]
        actual = row["result"]
        row_brier = sum(
            (float(probabilities[key]) - float(key == actual)) ** 2
            for key in OUTCOMES
        )
        row_loss = -math.log(max(float(probabilities[actual]), 1e-15))
        briers.append(row_brier)
        losses.append(row_loss)
        predicted = max(OUTCOMES, key=lambda key: float(probabilities[key]))
        correct += int(predicted == actual)
        brier_values.append(row_brier)
        loss_values.append(row_loss)
        accuracy_values.append(float(predicted == actual))

        prices = row.get("entry_odds")
        receipt = _observed_time(row.get("odds_received_at"))
        saved = _observed_time(row.get("created_at"))
        if receipt and saved and receipt <= saved <= receipt + QUOTE_MAX_AGE and isinstance(prices, dict) and all(
            num(prices.get(key)) and num(prices.get(key)) > 1 for key in OUTCOMES
        ):
            implied = {key: 1.0 / float(prices[key]) for key in OUTCOMES}
            total = sum(implied.values())
            market = {key: implied[key] / total for key in OUTCOMES}
            market_brier = sum(
                (market[key] - float(key == actual)) ** 2 for key in OUTCOMES
            )
            market_differences.append(row_brier - market_brier)

    n = len(settled)
    return {
        "n": n,
        "brier": sum(briers) / n,
        "log_loss": sum(losses) / n,
        "accuracy": correct / n,
        "market_delta_brier": (
            sum(market_differences) / len(market_differences)
            if market_differences else None
        ),
        "market_n": len(market_differences),
        "brier_series": _rolling_series(brier_values),
        "log_loss_series": _rolling_series(loss_values),
        "accuracy_series": _rolling_series(accuracy_values),
    }

def _ai_comparison_html(report):
    """Show paired settled results for the main model and each independent AI version."""
    report = report if isinstance(report, dict) else {}
    models = [
        item for item in (report.get("models") or [])
        if isinstance(item, dict) and int(item.get("n") or 0) > 0
    ]
    if not report.get("ai_forecasts"):
        detail = "Независимые AI-прогнозы ещё не попали в журнал. Выполни скан с успешным TOP MATCHES."
    elif not models:
        detail = (
            "AI-прогнозы уже записываются отдельно, но пока нет матчей с подтверждённым FT, "
            "которые присутствуют одновременно в журнале основной модели и AI."
        )
    else:
        detail = (
            "Сравнение только на одинаковых матчах с подтверждённым результатом FT. "
            "Brier и Log Loss: меньше — лучше. Это диагностическая оценка, не автоматическое "
            "смешивание вероятностей и не разрешение на ставку."
        )
    rows = []
    for item in sorted(
        models,
        key=lambda value: (
            int(value.get("n") or 0),
            str(value.get("model_version") or ""),
        ),
        reverse=True,
    )[:5]:
        main = item.get("main") or {}
        ai = item.get("ai") or {}
        metric_values = (
            num(main.get("brier")),
            num(ai.get("brier")),
            num(item.get("brier_delta")),
            num(item.get("log_loss_delta")),
            num(item.get("accuracy_delta")),
        )
        formats = (".4f", ".4f", "+.4f", "+.4f", "+.1%")
        cells = "".join(
            f"<td>{format(value, spec) if value is not None else '—'}</td>"
            for value, spec in zip(metric_values, formats)
        )
        rows.append(
            "<tr>"
            f"<td>{esc(item.get('model_version') or 'AI')}</td>"
            f"<td>{int(item.get('n') or 0)}</td>"
            + cells
            + "</tr>"
        )
    table = (
        "<div class='neo-table-scroll'><table class='neo-match-table'>"
        "<thead><tr><th>AI-версия</th><th>Парных FT</th><th>Brier · модель</th>"
        "<th>Brier · AI</th><th>Δ Brier</th><th>Δ Log Loss</th><th>Δ Accuracy</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table></div>"
        if rows else
        "<div class='neo-chart-empty'><strong>Пока нет парных результатов</strong>"
        f"<span>{esc(detail)}</span></div>"
    )
    return (
        "<section class='neo-panel neo-ai-comparison-panel'>"
        "<div class='neo-panel-heading'><div>"
        "<span class='neo-panel-kicker'>MODEL ↔ AI · VERIFIED FT COMPARISON</span>"
        "<h3>Сверка основной модели и независимого AI</h3>"
        "</div>"
        f"<span class='neo-count-pill'>{int(report.get('paired_n') or 0)} парных матчей</span></div>"
        f"<div class='neo-ranking-disclaimer'>{esc(detail)}</div>"
        + table
        + "</section>"
    )


def _ledger_snapshot():
    try:
        ledger = ForecastLedger(DB_FILE)
        all_rows = ledger.rows()
        main_history = [
            row for row in all_rows
            if str(row.get("model_version") or "").startswith("main-model-")
        ]
        active_version = f"main-model-v{APP_VERSION}"
        active_rows = [
            row for row in main_history
            if str(row.get("model_version") or "") == active_version
        ]
        settled = [row for row in active_rows if row.get("result") in OUTCOMES]
        metrics = _forecast_metrics(active_rows)
        reliability = ledger.reliability_bins(verified_only=True,
            bins=10, model_version=active_version
        )
        ai_comparison = compare_forecast_rows(all_rows, verified_timing_only=True)
        return {
            "ok": True,
            "rows": active_rows,
            "all_rows": main_history,
            "comparison_rows": all_rows,
            "ai_comparison": ai_comparison,
            "active_version": active_version,
            "settled": settled,
            "pending": max(0, len(active_rows) - len(settled)),
            "metrics": metrics,
            "reliability": reliability,
        }
    except Exception as exc:
        return {
            "ok": False, "error": type(exc).__name__, "rows": [],
            "settled": [], "pending": 0,
            "metrics": _forecast_metrics([]), "reliability": {"rows": [], "n": 0},
        }


def _reliability_svg(report):
    """Pooled one-vs-rest reliability bars, built only from settled 1X2 rows."""
    source_rows = report.get("rows") or []
    bins = 10
    buckets = [
        {"n": 0, "probability_sum": 0.0, "observed_sum": 0.0}
        for _ in range(bins)
    ]
    for row in source_rows:
        probability = num(row.get("mean_probability"))
        observed = num(row.get("observed_frequency"))
        n = int(row.get("n", 0) or 0)
        index = int(row.get("bin_index", -1))
        if probability is None or observed is None or n <= 0 or not 0 <= index < bins:
            continue
        bucket = buckets[index]
        bucket["n"] += n
        bucket["probability_sum"] += probability * n
        bucket["observed_sum"] += observed * n

    width, height = 420, 238
    left, right, top, bottom = 40, 400, 16, 190
    plot_w, plot_h = right - left, bottom - top
    grid = []
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = bottom - tick * plot_h
        x = left + tick * plot_w
        grid.append(
            f"<line x1='{left}' y1='{y:.1f}' x2='{right}' y2='{y:.1f}' class='neo-gridline'/>"
            f"<line x1='{x:.1f}' y1='{top}' x2='{x:.1f}' y2='{bottom}' class='neo-gridline'/>"
            f"<text x='{left-8}' y='{y+4:.1f}' text-anchor='end' class='neo-axis'>{tick:.2f}</text>"
            f"<text x='{x:.1f}' y='{bottom+18}' text-anchor='middle' class='neo-axis'>{tick:.1f}</text>"
        )

    bar_width = plot_w / bins * 0.58
    bars = []
    for index, bucket in enumerate(buckets):
        n = bucket["n"]
        if n < 5:
            continue
        mean_probability = bucket["probability_sum"] / n
        observed = bucket["observed_sum"] / n
        x_center = left + (index + 0.5) * plot_w / bins
        bar_height = max(0.0, min(1.0, observed)) * plot_h
        y = bottom - bar_height
        title = (
            f"Бин {index + 1}: прогноз {mean_probability:.1%}, "
            f"факт {observed:.1%}, наблюдений {n}"
        )
        bars.append(
            f"<rect x='{x_center - bar_width/2:.1f}' y='{y:.1f}' "
            f"width='{bar_width:.1f}' height='{bar_height:.1f}' rx='3' "
            f"class='neo-calibration-bar'><title>{esc(title)}</title></rect>"
        )

    paths = (
        f"<line x1='{left}' y1='{bottom}' x2='{right}' y2='{top}' class='neo-ideal'/>"
    )
    legend = (
        "<div class='neo-chart-legend'>"
        "<span><i style='background:#35d39a'></i>Фактическая частота</span>"
        "<span><i class='neo-ideal-key'></i>Идеальная калибровка</span>"
        "</div>"
    )
    return (
        "<div class='neo-chart-wrap'>"
        f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='Калибровка вероятностей по бинам'>"
        + "".join(grid) + paths + "".join(bars)
        + f"<text x='{(left+right)/2}' y='{height-4}' text-anchor='middle' class='neo-axis-title'>Средняя прогнозная вероятность</text>"
        + f"<text x='10' y='{(top+bottom)/2}' text-anchor='middle' transform='rotate(-90 10 {(top+bottom)/2})' class='neo-axis-title'>Фактическая частота</text>"
        + "</svg>" + legend + "</div>"
    )

def _team_badge_html(name, url="", size=24):
    safe_url = _https_image_url(url)
    initial = esc((str(name or "?").strip()[:1] or "?").upper())
    inner = initial
    if safe_url:
        inner += (
            f"<img src='{esc(safe_url)}' alt='{esc(name)}' loading='lazy' "
            "decoding='async' referrerpolicy='no-referrer' "
            "onerror=\"this.style.display='none'\"/>"
        )
    return (
        f"<span class='neo-team-badge' style='--badge-size:{int(size)}px' "
        f"aria-label='{esc(name)}'>{inner}</span>"
    )


def _https_image_url(value):
    """Normalize safe provider image URLs, including legacy HTTP and // URLs."""
    source = str(value or "").strip()
    if source.startswith("//"):
        return "https:" + source
    if source.casefold().startswith("http://"):
        return "https://" + source[7:]
    if source.casefold().startswith("https://"):
        return source
    return ""


def _forecast_rejection_reason(card):
    """Explain why a visible forecast is not an approved bet."""
    reasons = []
    if card.get("model_support_status") in {"prior_only", "league_only"}:
        return (
            "нет истории завершённых матчей по этому турниру: показанный общий prior "
            "не является прогнозом по данным команд"
        )
    selection_note = str(card.get("_daily_selection_note") or "").strip()
    if selection_note:
        selection_note = selection_note.replace("Ознакомительный прогноз · ", "", 1)
        if selection_note and selection_note not in reasons:
            reasons.append(selection_note)

    context = card.get("context_quality")
    context = context if isinstance(context, dict) else {}
    if not context.get("strong_value_eligible"):
        reason = str(context.get("reason") or "").strip()
        if reason and reason not in reasons:
            reasons.append(reason)

    verdict = card.get("verdict")
    verdict = verdict if isinstance(verdict, dict) else {}
    verdict_reasons = verdict.get("reasons")
    if isinstance(verdict_reasons, list):
        for item in verdict_reasons:
            text = str(item or "").strip()
            if text and ("Strong/Value" in text or "Value" in text or "Kelly" in text):
                if text not in reasons:
                    reasons.append(text)

    if not has_prices(card):
        reasons.append("нет полной подтверждённой линии П1/X/П2 одного букмекера")
    elif not verdict.get("real_odds"):
        reasons.append("рыночная линия не подтверждена для расчёта Value")
    elif not verdict.get("value_passed"):
        reasons.append("не пройдены Value / Edge / EV")
    elif not verdict.get("is_bet"):
        reasons.append("ставка не прошла итоговый допуск / Kelly")

    # Keep a concise explanation in the narrow table cell.
    return "; ".join(dict.fromkeys(reasons)) or "прогноз информационный; допуска к ставке нет"


def _match_table_row(card, *, preview_only=False):
    unsupported = card.get("model_support_status") in {"prior_only", "league_only"}
    prediction = {} if unsupported else (favorite(card) or {})
    values = []
    for key in ("p1", "px", "p2"):
        value = None if unsupported else num(card.get(key))
        values.append(
            f"<span class='neo-prob-pill'>{f'{value:.0%}' if value is not None and 0 <= value <= 1 else '—'}</span>"
        )

    odds = card.get("market_odds") or {}
    odds_cells = []
    for key in ("П1", "X", "П2"):
        price = num(odds.get(key)) if has_prices(card) else None
        odds_cells.append(
            f"<td class='neo-odds'>{f'{price:.2f}' if price is not None else '—'}</td>"
        )

    pick = "НЕТ ПРОГНОЗА · НЕТ ИСТОРИИ КОМАНД" if unsupported else str(prediction.get("pick") or "—")
    probability = None if unsupported else num(prediction.get("probability"))
    pick_text = f"{pick} · {probability:.0%}" if probability is not None else pick
    verdict = card.get("verdict") if isinstance(card.get("verdict"), dict) else {}
    value_passed = bool(
        not preview_only and verdict.get("real_odds")
        and verdict.get("value_passed") and verdict.get("is_bet")
    )
    has_confirmed_line = has_prices(card)
    if preview_only:
        reason_text = _forecast_rejection_reason(card)
        bet_status_html = (
            "<small class='neo-bet-status blocked'>ПРОГНОЗ · НЕ ДОПУЩЕН К СТАВКЕ</small>"
            f"<small class='neo-pick-note provisional'>{esc(reason_text)}</small>"
        )
    elif value_passed and verdict.get("is_bet"):
        bet_status_html = (
            "<small class='neo-bet-status approved'>VALUE · СТАВКА ДОПУЩЕНА</small>"
        )
    elif has_confirmed_line:
        bet_status_html = (
            "<small class='neo-bet-status blocked'>НЕ ДОПУЩЕНО К СТАВКЕ · "
            "строгий Value-фильтр не пройден</small>"
        )
    else:
        bet_status_html = (
            "<small class='neo-bet-status forecast-only'>ТОЛЬКО ПРОГНОЗ · "
            "нет подтверждённой полной линии 1X2</small>"
        )
    strict_daily = card.get("_daily_strict_eligible")
    daily_note = str(card.get("_daily_selection_note") or "").strip()
    quality_score = num(card.get("_daily_quality_score"))
    score_html = (
        f"<small class='neo-pick-note rank-score'>БАЛЛ СОРТИРОВКИ · {quality_score:.0f}/100</small>"
        if quality_score is not None else ""
    )
    if strict_daily is True:
        selection_html = (
            "<small class='neo-pick-note proven'>ИСТОРИЯ И ФАВОРИТ ПОДТВЕРЖДЕНЫ</small>"
            + score_html
        )
    elif strict_daily is False:
        note_text = daily_note.replace("Ознакомительный прогноз · ", "", 1)
        sample_text = (
            f"Дом/гость: {int(card.get('_daily_home_sample') or 0)}/"
            f"{int(card.get('_daily_away_sample') or 0)}"
        )
        selection_html = (
            f"<small class='neo-pick-note provisional'>ОЗНАКОМИТЕЛЬНО · "
            f"{esc(note_text or 'ограниченная доказательная база')} · "
            f"{esc(sample_text)}</small>"
            + score_html
        )
    else:
        selection_html = score_html

    league = str(card.get("league") or card.get("div") or "Футбол")
    league_code = str(card.get("div") or "")
    league_logo = str(card.get("league_badge") or "")
    safe_league_logo = _https_image_url(league_logo)
    league_mark = (
        f"<img src='{esc(safe_league_logo)}' alt='' loading='lazy' decoding='async' "
        "referrerpolicy='no-referrer' onerror=\"this.style.display='none'\"/>"
        if safe_league_logo
        else f"<span class='neo-league-flag'>{esc(_LEAGUE_FLAGS.get(league_code, '⚽'))}</span>"
    )
    time_text = str(card.get("time") or "").strip()
    date_text = str(card.get("date") or card.get("date_iso") or "").strip()
    if time_text and time_text in date_text:
        kickoff_text = date_text
    else:
        kickoff_text = " · ".join(part for part in (time_text, date_text) if part)

    home_name = str(card.get("home_team") or "Хозяева")
    away_name = str(card.get("away_team") or "Гости")
    chosen = card.get("best")
    market_code = (
        str(chosen[0]).upper()
        if isinstance(chosen, (tuple, list)) and chosen else ""
    )
    gate_family = "goals" if market_code == "OU" else "winner"
    gate_status, gate_results = classify_card(card, gate_family)
    gate_details = render_gate_details_html(gate_status, gate_results)
    return (
        "<tr>"
        f"<td class='neo-time'>{esc(kickoff_text or '—')}</td>"
        f"<td><span class='neo-league'>{league_mark}{esc(league)}</span></td>"
        "<td class='neo-fixture'><div class='neo-fixture-line'>"
        "<span class='neo-team'>"
        + _team_badge_html(home_name, card.get("home_badge"), 21)
        + f"<b>{esc(home_name)}</b></span><span class='neo-vs'>—</span>"
        "<span class='neo-team'>"
        + _team_badge_html(away_name, card.get("away_badge"), 21)
        + f"<b>{esc(away_name)}</b></span>"
        "</div></td>"
        + "".join(f"<td class='neo-prob'>{value}</td>" for value in values)
        + "".join(odds_cells)
        + f"<td class='neo-pick-cell'><span class='neo-pick {'value' if value_passed else ''}'>{esc(pick_text)}</span>{bet_status_html}{selection_html}{gate_details}</td>"
        + "</tr>"
    )


def _sparkline_svg(values, color="#39d49b"):
    cleaned = [num(value) for value in (values or [])]
    cleaned = [value for value in cleaned if value is not None]
    if len(cleaned) < 2:
        return ""
    width, height, pad = 118, 34, 3
    low, high = min(cleaned), max(cleaned)
    span = high - low or max(abs(high) * 0.08, 0.01)
    points = []
    for index, value in enumerate(cleaned):
        x = pad + index * (width - pad * 2) / (len(cleaned) - 1)
        y = height - pad - ((value - low) / span) * (height - pad * 2)
        points.append((x, y))
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    area = (
        f"M {points[0][0]:.1f},{height-pad:.1f} "
        + " ".join(f"L {x:.1f},{y:.1f}" for x, y in points)
        + f" L {points[-1][0]:.1f},{height-pad:.1f} Z"
    )
    return (
        f"<svg class='neo-sparkline' viewBox='0 0 {width} {height}' "
        "preserveAspectRatio='none' aria-hidden='true'>"
        f"<path d='{area}' fill='{color}' opacity='.12'/>"
        f"<polyline points='{line}' fill='none' stroke='{color}' "
        "stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'/>"
        "</svg>"
    )


def _kpi(label, value, note="", tone="", series=None, color="#39d49b"):
    sparkline = _sparkline_svg(series, color=color)
    trend_ready = len([item for item in (series or []) if num(item) is not None]) >= 2
    if not sparkline:
        sparkline = (
            "<div class='neo-spark-empty' aria-label='Недостаточно истории для динамики'>"
            "<span>НЕТ ИСТОРИИ</span><b>—</b></div>"
        )
    status = "" if trend_ready else (
        "НЕТ ОБОРОТА" if "ROI" in str(label).upper() else "НЕТ ВЫБОРКИ"
    )
    status_html = (
        f"<span class='neo-kpi-status'>{esc(status)}</span>"
        if status else "<span class='neo-kpi-mark' aria-hidden='true'></span>"
    )
    return (
        f"<div class='neo-kpi {esc(tone)}'>"
        "<div class='neo-kpi-label-row'>"
        f"<div class='neo-kpi-label'>{esc(label)}</div>"
        + status_html
        + "</div>"
        "<div class='neo-kpi-main'>"
        f"<div class='neo-kpi-value'>{esc(value)}</div>"
        f"<div class='neo-kpi-spark'>{sparkline}</div>"
        "</div>"
        f"<div class='neo-kpi-note'>{esc(note)}</div>"
        "</div>"
    )


def _quality_panel(cards):
    total = len(cards)
    summaries = [context_summary(card) for card in cards]
    metrics = [
        ("Коэффициенты 1X2", sum(has_prices(card) for card in cards)),
        ("Подтверждённые составы XI", sum(item["xi"] for item in summaries)),
        ("Назначенный судья", sum(item["referee"] for item in summaries)),
        ("Подтверждённый фид травм", sum(item["injuries"] for item in summaries)),
    ]
    tracked = len(metrics) * total
    quality_count = sum(count for _label, count in metrics)
    quality_pct = (quality_count / tracked * 100) if tracked else None
    quality_text = f"{quality_pct:.0f}%" if quality_pct is not None else "—"
    circumference = 2 * math.pi * 39
    dash = circumference * quality_pct / 100 if quality_pct is not None else 0
    gauge = (
        "<svg class='neo-gauge-svg' viewBox='0 0 100 100' role='img' "
        f"aria-label='Покрытие проверяемых источников {esc(quality_text)}'>"
        f"<circle cx='50' cy='50' r='39' fill='none' stroke='#263d39' stroke-width='8'/>"
        f"<circle cx='50' cy='50' r='39' fill='none' stroke='#39d49b' stroke-width='8' "
        f"stroke-linecap='round' stroke-dasharray='{dash:.1f} {circumference:.1f}' "
        "transform='rotate(-90 50 50)'/>"
        "</svg>"
    )
    rows = []
    for label, count in metrics:
        pct = count / max(1, total) * 100
        rows.append(
            "<div class='neo-quality-row'>"
            f"<div><span>{esc(label)}</span><b>{count}/{total}</b></div>"
            f"<div class='neo-progress'><i style='width:{pct:.1f}%'></i></div>"
            "</div>"
        )
    return (
        "<section class='neo-panel neo-bottom-panel'>"
        "<div class='neo-panel-heading'><div><span class='neo-panel-kicker'>DATA QUALITY</span>"
        "<h3>Качество данных</h3></div><span class='neo-panel-icon'>◈</span></div>"
        "<div class='neo-quality-layout'><div class='neo-gauge'>"
        + gauge
        + f"<div class='neo-gauge-center'><strong>{esc(quality_text)}</strong><span>КАЧЕСТВО</span></div>"
        "</div><div class='neo-quality-list'>"
        + "".join(rows)
        + "</div></div>"
        "<p class='neo-panel-footnote'>Доля подтверждённых полей в четырёх проверках по матчам текущего скана; это не вероятность исхода и не оценка уверенности модели.</p>"
        "</section>"
    )

def _backup_panel():
    backup = st.session_state.get("_sqlite_backup_status") or {}
    checked = st.session_state.get("_sqlite_remote_status_check") or {}
    restore = st.session_state.get("_sqlite_restore_status") or {}
    ok = bool(backup.get("ok") or checked.get("ok"))
    restored = bool(restore.get("restored"))
    error = backup.get("state") == "backup_error" or restore.get("state") == "restore_error"
    if ok:
        state, state_class = "ПОДТВЕРЖДЕНО", "ok"
        detail = str(
            backup.get("message") or checked.get("message")
            or "Удалённая зашифрованная копия доступна."
        )
        last_time = backup.get("backup_at") or backup.get("checked_at") or checked.get("checked_at")
    elif restored:
        state, state_class = "ВОССТАНОВЛЕНО", "ok"
        detail = str(restore.get("message") or "SQLite успешно восстановлена.")
        last_time = restore.get("checked_at")
    elif error:
        state, state_class = "ОШИБКА", "error"
        detail = str(backup.get("message") or restore.get("message") or "Не удалось проверить резервную копию.")
        last_time = backup.get("checked_at") or restore.get("checked_at")
    else:
        state, state_class = "ОЖИДАЕТ ПРОВЕРКИ", "pending"
        detail = "После первого успешного сохранения здесь появится подтверждённое состояние копии."
        last_time = None
    time_text = str(last_time or "—").replace("T", " ").replace("+00:00", " UTC")
    return (
        "<section class='neo-panel neo-bottom-panel'>"
        "<div class='neo-panel-heading'><div><span class='neo-panel-kicker'>REMOTE STORAGE</span>"
        "<h3>Резервное копирование</h3></div><span class='neo-panel-icon'>⌁</span></div>"
        f"<div class='neo-status-line'><span class='neo-status-dot {state_class}'></span>"
        f"<b>{esc(state)}</b><span>GitHub Secret Gist</span></div>"
        f"<div class='neo-backup-time'>Последняя отметка <b>{esc(time_text)}</b></div>"
        f"<p class='neo-backup-detail'>{esc(detail)}</p>"
        "<div class='neo-panel-footnote'>Проверка статуса и ручное сохранение доступны в разделе «Настройки и обслуживание» слева.</div>"
        "</section>"
    )


def _history_panel(snapshot, roi, profit, turnover):
    rows = snapshot.get("rows") or []
    all_rows = snapshot.get("all_rows") or rows
    settled = snapshot.get("settled") or []
    dates = [str(row.get("forecast_at") or "")[:10] for row in all_rows if row.get("forecast_at")]
    first_date = min(dates) if dates else "—"
    last_date = max(dates) if dates else "—"
    leagues = len({str(row.get("league") or "").strip() for row in rows if str(row.get("league") or "").strip()})
    xg_rows = [row for row in rows if row.get("xg_used") is not None]
    xg_used = sum(bool(row.get("xg_used")) for row in xg_rows)
    xg_text = f"{xg_used}/{len(xg_rows)}" if xg_rows else "—"
    metrics = snapshot.get("metrics") or {}
    brier_text = f"{metrics['brier']:.4f}" if metrics.get("brier") is not None else "—"
    log_text = f"{metrics['log_loss']:.4f}" if metrics.get("log_loss") is not None else "—"
    roi_text = f"{roi:+.1f}%" if turnover > 0 else "—"
    profit_text = f"{profit:+.2f}" if turnover > 0 else "—"
    return (
        "<section class='neo-panel neo-bottom-panel'>"
        "<div class='neo-panel-heading'><div><span class='neo-panel-kicker'>HISTORY & COVERAGE</span>"
        "<h3>История и покрытие</h3></div><span class='neo-panel-icon'>▤</span></div>"
        "<div class='neo-history-row'><span>Прогнозов основной модели · все версии</span><b>"
        f"{len(all_rows):,}</b></div>"
        "<div class='neo-history-row'><span>Прогнозов текущей версии</span><b>"
        f"{len(rows):,}</b></div>"
        "<div class='neo-history-row'><span>Подтверждено FT · текущая версия</span><b>"
        f"{len(settled):,}</b></div>"
        "<div class='neo-history-row'><span>Ожидают результата</span><b>"
        f"{snapshot.get('pending', 0):,}</b></div>"
        "<div class='neo-history-row'><span>Покрытие турниров</span><b>"
        f"{leagues}</b></div>"
        "<div class='neo-history-row'><span>xG реально использован</span><b>"
        f"{esc(xg_text)}</b></div>"
        "<div class='neo-history-divider'></div>"
        "<div class='neo-history-foot'>"
        f"<span>Период {esc(first_date)} — {esc(last_date)}</span>"
        f"<span>Brier {esc(brier_text)} · Log Loss {esc(log_text)}</span>"
        f"<span>ROI виртуального портфеля {esc(roi_text)} · прибыль {esc(profit_text)}</span>"
        "<b class='neo-baseline-note'>Baseline: отдельный эталонный снимок ещё не зафиксирован</b>"
        "</div></section>"
    )


_DASHBOARD_STATUS_PRIORITY = {
    "approved": 3,
    "forecast": 2,
    "near_strong": 1,
    "provisional": 0,
    "background": -1,
}
_DASHBOARD_STATUS_LABELS = {
    "approved": "Одобрено к ставке",
    "forecast": "Сильный прогноз — не ставка",
    "near_strong": "Почти сильный прогноз",
    "provisional": "Предварительный прогноз — недостаточно истории",
    "background": "Фоновый прогноз — ниже порога",
}
_DASHBOARD_STATUS_HINTS = {
    "approved": "Все проверки прогноза, контекста, рынка, линии и EV/Edge/Kelly пройдены.",
    "forecast": "Истории и вероятности достаточно, но один или несколько Value-гейтов не пройдены.",
    "near_strong": "Истории достаточно, но вероятность немного ниже сильного порога.",
    "provisional": "Прогноз сохранён, но выборка команд или поддержка модели пока недостаточны. Это не рекомендация.",
    "background": "Вероятность ниже даже порога почти сильного прогноза. Это информационная оценка, не рекомендация.",
}
_DASHBOARD_FAMILIES = ("winner", "goals", "btts", "corners", "cards")
_DASHBOARD_FAMILY_LABELS = {
    "winner": "Исход 1X2",
    "goals": "Тотал голов",
    "btts": "Обе забьют",
    "corners": "Угловые",
    "cards": "Карточки",
}


def _dashboard_real_1x2_quotes(card):
    """Return only provider-backed 1X2 prices; never derive a bookmaker price."""
    if not isinstance(card, dict):
        return []
    prices = card.get("market_odds")
    prices = prices if isinstance(prices, dict) else {}
    sources = card.get("market_odds_source_by_pick")
    sources = sources if isinstance(sources, dict) else {}
    bookmakers = card.get("bookmaker_by_pick")
    bookmakers = bookmakers if isinstance(bookmakers, dict) else {}
    fallback_source = str(card.get("odds_source") or "").strip()
    result = []
    for pick in ("П1", "X", "П2"):
        price = num(prices.get(pick))
        source = str(sources.get(pick) or fallback_source).strip()
        if (
            price is None or not 1.0 < price <= 100.0
            or source.casefold() in {"", "model_only", "no_market", "unknown"}
        ):
            continue
        result.append({
            "pick": pick,
            "odds": price,
            "bookmaker": str(bookmakers.get(pick) or "").strip(),
            "source": source,
        })
    return result


def _dashboard_market_quotes(card, family):
    """Return every real provider quote for one market family, with book/source provenance."""
    if not isinstance(card, dict):
        return []
    fields = {
        "winner": ("market_odds", "odds_source"),
        "handicap": ("asian_handicap_market_odds", "asian_handicap_odds_source"),
        "goals": ("total_market_odds", "total_odds_source"),
        "btts": ("btts_market_odds", "btts_odds_source"),
        "corners": ("stat_market_odds", "extra_market_source"),
        "cards": ("stat_market_odds", "extra_market_source"),
    }
    spec = fields.get(str(family or ""))
    if not spec:
        return []
    price_map = card.get(spec[0])
    if not isinstance(price_map, dict):
        return []
    fallback_source = str(card.get(spec[1]) or "").strip()
    source_map = card.get("market_odds_source_by_pick")
    source_map = source_map if isinstance(source_map, dict) else {}
    books = card.get("bookmaker_by_pick")
    books = books if isinstance(books, dict) else {}
    result = []
    for raw_pick, raw_price in price_map.items():
        pick = str(raw_pick or "").strip()
        if family == "corners" and not pick.startswith("Угл "):
            continue
        if family == "cards" and not pick.startswith("Карты "):
            continue
        price = num(raw_price)
        source = str(source_map.get(pick) or fallback_source).strip()
        if (
            price is None or not 1.01 < price <= 100.0
            or source.casefold() in {"", "model_only", "no_market", "unknown"}
        ):
            continue
        result.append({
            "pick": pick,
            "odds": price,
            "bookmaker": str(books.get(pick) or "").strip(),
            "source": source,
        })
    result.sort(key=lambda item: (item["pick"], item["bookmaker"], item["odds"]))
    return result


def _dashboard_ai_details(card):
    """Compact per-fixture AI/context evidence, available on demand."""
    analysis = card.get("deep_analysis")
    analysis = analysis if isinstance(analysis, dict) else {}
    provider = str(card.get("deep_analysis_provider") or "").strip()
    model = str(card.get("deep_analysis_model") or "").strip()
    if not analysis:
        return (
            "<span class='neo-ai-status'>AI: анализ для этого матча не сохранён</span>"
            if not provider else
            f"<span class='neo-ai-status'>AI: {esc(provider)} · нет сохранённого разбора</span>"
        )

    parts = []
    probabilities = analysis.get("probabilities")
    if isinstance(probabilities, dict):
        normalized = []
        for label in ("П1", "X", "П2"):
            value = num(probabilities.get(label))
            if value is not None and 0 <= value <= 100:
                normalized.append(f"{label} {value:.0f}%")
        if normalized:
            parts.append("Вероятности AI: " + " · ".join(normalized))
    independent_pick = str(analysis.get("independent_pick") or "").strip()
    if independent_pick:
        parts.append(f"Выбор AI: {independent_pick}")
    for field, label in (
        ("lineup_assessment", "Составы"),
        ("injury_assessment", "Травмы / дисквалификации"),
        ("referee_assessment", "Судья"),
        ("form_assessment", "Форма"),
        ("match_assessment", "Анализ матча"),
        ("risks", "Риски"),
        ("data_quality", "Качество данных"),
    ):
        value = str(analysis.get(field) or "").strip()
        if value:
            parts.append(f"<b>{esc(label)}:</b> {esc(value)}")
    if not parts:
        parts.append("AI вернул пустой или неполный разбор.")
    heading = " · ".join(part for part in (provider, model) if part) or "Независимый AI"
    return (
        "<details class='neo-ai-details'><summary>"
        f"AI / составы / риски · {esc(heading)}</summary>"
        "<div>" + "<br>".join(parts) + "</div></details>"
    )


def _dashboard_fixture_html(card):
    """Render team crests and competition marker in the compact match cell."""
    home = str(card.get("home_team") or "Хозяева")
    away = str(card.get("away_team") or "Гости")
    league = str(card.get("league") or card.get("div") or "Футбол")
    code = str(card.get("div") or "").strip()
    league_logo = _https_image_url(card.get("league_badge"))
    if league_logo:
        league_marker = (
            f"<img class='neo-dashboard-league-logo' src='{esc(league_logo)}' "
            "alt='' loading='lazy' referrerpolicy='no-referrer' "
            "onerror=\"this.style.display='none'\"/>"
        )
    else:
        league_marker = f"<span class='neo-dashboard-league-flag'>{esc(_LEAGUE_FLAGS.get(code, '⚽'))}</span>"
    return (
        "<div class='neo-dashboard-fixture'>"
        f"<small>{league_marker}{esc(league)}</small>"
        "<div class='neo-fixture-line'>"
        f"<span class='neo-team'>{_team_badge_html(home, card.get('home_badge'), 22)}<b>{esc(home)}</b></span>"
        "<span class='neo-vs'>—</span>"
        f"<span class='neo-team'>{_team_badge_html(away, card.get('away_badge'), 22)}<b>{esc(away)}</b></span>"
        "</div></div>"
    )


def _dashboard_fixture_identity(card):
    """Stable identity for one scheduled fixture across its market families."""
    card = card if isinstance(card, dict) else {}
    identity = str(card.get("fixture_id") or "").strip()
    if not identity:
        identity = "|".join((
            str(card.get("date_iso") or card.get("date") or "")[:10],
            str(card.get("home_team") or card.get("home") or "").casefold(),
            str(card.get("away_team") or card.get("away") or "").casefold(),
        ))
    if not identity.strip("|"):
        identity = match_name(card).casefold()
    return identity


def dashboard_unique_fixture_count(items):
    """Count unique fixtures in a list that may contain multiple market signals per match."""
    return len({
        _dashboard_fixture_identity(item.get("card"))
        for item in (items or [])
        if isinstance(item, dict) and isinstance(item.get("card"), dict)
    })


def dashboard_recommendation_groups(
    cards, *, now=None, period_end=None, selected_league=None, approved_only=False,
):
    """Return each fixture's best signal per market family, with independent status gates.

    Probabilities from different event families (e.g. 1X2 and O/U 2.5) are
    not directly comparable. Keep one row per fixture/family rather than
    allowing a high-probability total to hide its separate 1X2 forecast.
    """
    now = now or datetime.now(app_timezone())
    candidates = {}
    for card in cards if isinstance(cards, list) else []:
        if not isinstance(card, dict):
            continue
        league = str(card.get("league") or card.get("div") or "").strip()
        if selected_league and selected_league != "Все турниры" and league != selected_league:
            continue
        kickoff = fixture_kickoff_local(card)
        if kickoff is None or kickoff <= now:
            continue
        if period_end is not None and kickoff >= period_end:
            continue

        for family in _DASHBOARD_FAMILIES:
            ranked = rank_market_forecasts([card], family, limit=1)
            if not ranked:
                continue
            status, gates = classify_card(card, family)
            if status not in _DASHBOARD_STATUS_PRIORITY or (approved_only and status != "approved"):
                continue

            summary = ranked[0]
            probability = num(summary.get("probability"))
            if probability is None:
                continue
            recommendation = (card.get("best_by_market") or {}).get(family)
            recommendation = recommendation if isinstance(recommendation, dict) else {}
            best = recommendation.get("best")
            best = best if isinstance(best, (tuple, list)) else None
            verdict = recommendation.get("verdict")
            verdict = verdict if isinstance(verdict, dict) else {}

            # For approved picks use the exact price that passed Value/Kelly.
            # For forecast-only statuses show the real current quote for the
            # model-selected outcome, even though Value gates did not pass.
            pick = str(summary.get("pick") or "—")
            probability_for_display = probability
            odds = _event_market_quote(card, family, pick)
            odds_source = str(_event_market_source(card, family) or "").strip()
            if odds_source.casefold() in {"", "model_only", "no_market", "unknown"}:
                odds = None
                odds_source = ""
            if (
                status == "approved"
                and verdict.get("real_odds")
                and verdict.get("value_passed")
                and verdict.get("is_bet")
                and best
                and len(best) >= 6
            ):
                verified_pick = str(best[1] or "").strip()
                verified_price = num(best[2])
                verified_probability = num(verdict.get("prob"))
                if verified_pick:
                    pick = verified_pick
                if verified_price is not None and verified_price > 1:
                    odds = verified_price
                if verified_probability is not None and 0 < verified_probability < 1:
                    probability_for_display = verified_probability
                odds_source = odds_source or "Подтверждённая линия"

            bookmaker = str(
                (card.get("bookmaker_by_pick") or {}).get(pick) or ""
            ).strip()
            if status == "approved" and not odds_source and odds is not None:
                odds_source = "Подтверждённая линия"

            if approved_only:
                # The exact approved selection must be strong, not merely another
                # outcome from the same market's model summary.
                if (
                    not best or len(best) < 6
                    or not (verdict.get("real_odds") and verdict.get("value_passed")
                            and verdict.get("is_bet"))
                    or not str(best[1] or "").strip()
                    or not MIN_BET_ODDS <= (num(best[2]) or 0.0) <= 100.0
                    or not STRONG_FORECAST_MIN_PROB <= (num(verdict.get("prob")) or 0.0) < 1.0
                ):
                    continue

            # Dashboard is a priced-fixtures view, not a model-only catalogue.
            # Hide the entire market row when its exact pick has no real quote.
            if odds is None or odds <= 1.0 or odds > 100.0:
                continue
            if not odds_source or odds_source.casefold() in {
                "model_only", "no_market", "unknown", "none",
            }:
                continue

            failed = [gate.name for gate in gates if not gate.passed]
            if status == "forecast":
                reason = "Не пройдены: " + ", ".join(failed[:3]) if failed else (
                    "Не все Value-гейты подтверждены."
                )
            elif status == "near_strong":
                gap = max(0.0, float(STRONG_FORECAST_MIN_PROB) - probability)
                reason = (
                    f"До порога {STRONG_FORECAST_MIN_PROB:.0%} не хватает "
                    f"{gap:.1%}."
                )
            elif status == "provisional":
                support = str(card.get("model_support_status") or "не указан")
                reason = (
                    f"Недостаточно истории: дома {int(summary.get('home_team_sample') or 0)}/"
                    f"{MIN_FAVORITE_HISTORY}, в гостях "
                    f"{int(summary.get('away_team_sample') or 0)}/{MIN_FAVORITE_HISTORY}; "
                    f"поддержка модели: {support}. Ставка заблокирована."
                )
            elif status == "background":
                threshold = float(STRONG_FORECAST_MIN_PROB) * 0.9
                reason = (
                    f"Вероятность {probability:.1%} ниже порога почти сильного прогноза "
                    f"{threshold:.1%}. Оставлено только для ознакомления."
                )
            else:
                reason = "Все обязательные проверки пройдены."

            fixture_key = _dashboard_fixture_identity(card)

            item = {
                "card": card,
                "kickoff": kickoff,
                "status": status,
                "family": family,
                "family_label": _DASHBOARD_FAMILY_LABELS.get(family, family),
                "pick": pick,
                "probability": probability_for_display,
                "home_sample": int(summary.get("home_team_sample") or 0),
                "away_sample": int(summary.get("away_team_sample") or 0),
                "odds": odds,
                "market_quotes": [] if approved_only else _dashboard_market_quotes(card, family),
                "one_x_two_quotes": [] if approved_only else _dashboard_real_1x2_quotes(card),
                "probabilities_1x2": {
                    "П1": num(card.get("p1")),
                    "X": num(card.get("px")),
                    "П2": num(card.get("p2")),
                },
                "ev": num(verdict.get("ev")) if status == "approved" else None,
                "edge": num(verdict.get("edge")) if status == "approved" else None,
                "stake": num(verdict.get("stake")) if status == "approved" else None,
                "bookmaker": bookmaker,
                "odds_source": odds_source,
                "reason": reason,
            }
            # Deduplicate only within the same fixture and market family.
            # A 72% total and a 68% home win are different events, not competing
            # versions of one prediction; retain both independent signals.
            rank = (
                _DASHBOARD_STATUS_PRIORITY[status],
                probability_for_display,
                float(item.get("ev") or 0.0),
                item["home_sample"] + item["away_sample"],
            )
            candidate_key = (fixture_key, family)
            previous = candidates.get(candidate_key)
            if previous is None or rank > previous["_rank"]:
                item["_rank"] = rank
                candidates[candidate_key] = item

    groups = {status: [] for status in _DASHBOARD_STATUS_PRIORITY}
    for item in candidates.values():
        item.pop("_rank", None)
        groups[item["status"]].append(item)
    for status in groups:
        groups[status].sort(key=lambda item: (
            item["kickoff"], -item["probability"], item["family_label"],
        ))
    return groups


def recommendation_group_html(status, items):
    """Render one compact recommendation table with full prices and AI evidence."""
    if status not in _DASHBOARD_STATUS_LABELS:
        return ""
    items = [item for item in (items or []) if isinstance(item, dict)]
    label = _DASHBOARD_STATUS_LABELS[status]
    hint = _DASHBOARD_STATUS_HINTS[status]
    if not items:
        empty = {
            "approved": "Сейчас нет матчей, прошедших все проверки.",
            "forecast": "Сейчас нет сильных прогнозов, заблокированных Value-гейтами.",
            "near_strong": "Сейчас нет прогнозов рядом с сильным порогом.",
            "provisional": "Нет предварительных прогнозов с неполной историей.",
            "background": "Нет фоновых прогнозов ниже почти сильного порога.",
        }[status]
        body = f"<div class='neo-empty-cell'>{esc(empty)}</div>"
    else:
        rows = []
        for item in items:
            kickoff = item.get("kickoff")
            time_text = (
                kickoff.strftime("%d.%m %H:%M")
                if isinstance(kickoff, datetime) else "—"
            )
            card = item.get("card") if isinstance(item.get("card"), dict) else {}
            odds = num(item.get("odds"))
            selected_price = (
                f"{esc(str(item.get('pick') or ''))} @ {odds:.2f}"
                if odds is not None else "нет подтверждённой цены"
            )
            selected_book = str(item.get("bookmaker") or "").strip()
            selected_source = str(item.get("odds_source") or "").strip()
            selected_quote_source = " · ".join(
                value for value in (selected_book, selected_source) if value
            )
            if status == "approved":
                ev = num(item.get("ev"))
                edge = num(item.get("edge"))
                stake = num(item.get("stake"))
                details = []
                if ev is not None:
                    details.append(f"EV {ev:+.1%}")
                if edge is not None:
                    details.append(f"Edge {edge:+.1%}")
                if stake is not None:
                    details.append(f"Kelly {stake:.2f}")
                gate_text = " · ".join(details) or "Все Value-гейты пройдены"
            else:
                gate_text = str(item.get("reason") or "")

            probabilities = item.get("probabilities_1x2")
            probabilities = probabilities if isinstance(probabilities, dict) else {}
            prob_text = " · ".join(
                f"{pick} {value:.0%}"
                for pick in ("П1", "X", "П2")
                if (value := num(probabilities.get(pick))) is not None
                and 0 <= value <= 1
            ) or "—"

            quote_rows = []
            for quote in item.get("one_x_two_quotes") or []:
                if not isinstance(quote, dict):
                    continue
                price = num(quote.get("odds"))
                if price is None:
                    continue
                pick = str(quote.get("pick") or "")
                book = str(quote.get("bookmaker") or "").strip()
                source = str(quote.get("source") or "").strip()
                quote_rows.append(
                    f"{esc(pick)} <b>{price:.2f}</b>"
                    + (f" <small>{esc(book)}</small>" if book else "")
                    + (f" <small>{esc(source)}</small>" if source else "")
                )
            one_x_two_text = (
                "<div class='neo-dashboard-odds-list'>"
                + "<br>".join(quote_rows)
                + "</div>"
                if quote_rows else
                "<span class='neo-ai-status'>Нет реальных котировок 1X2</span>"
            )
            market_quote_rows = []
            for quote in item.get("market_quotes") or []:
                price = num(quote.get("odds"))
                if price is None:
                    continue
                book = str(quote.get("bookmaker") or "").strip()
                source = str(quote.get("source") or "").strip()
                provenance = " · ".join(value for value in (book, source) if value)
                market_quote_rows.append(
                    f"{esc(quote.get('pick') or '')} <b>{price:.2f}</b>"
                    + (f" <small>{esc(provenance)}</small>" if provenance else "")
                )
            market_quotes_text = (
                "<div class='neo-dashboard-odds-list'>"
                + "<br>".join(market_quote_rows)
                + "</div>"
                if market_quote_rows else
                "<span class='neo-ai-status'>Нет подтверждённых котировок этого рынка</span>"
            )
            family_probability = num(item.get("probability"))
            probability_text = (
                f"Рынок: <b>{family_probability:.1%}</b>"
                if family_probability is not None else "Рынок: —"
            ) + f"<br><small>1X2: {esc(prob_text)}</small>"
            history_text = (
                f"{int(item.get('home_sample') or 0)}/"
                f"{int(item.get('away_sample') or 0)}"
            )
            ai_html = _dashboard_ai_details(card)
            rows.append(
                "<tr>"
                f"<td class='neo-time'>{esc(time_text)}</td>"
                f"<td>{_dashboard_fixture_html(card)}</td>"
                f"<td>{esc(item.get('family_label') or '—')}<br><b>{esc(item.get('pick') or '—')}</b></td>"
                f"<td>{probability_text}</td>"
                f"<td>{one_x_two_text}</td>"
                f"<td>{market_quotes_text}<small>Цена выбранного рынка: <b>{selected_price}</b> {esc(selected_quote_source)}</small></td>"
                f"<td>{esc(history_text)}</td>"
                f"<td>{esc(gate_text)}<br>{ai_html}</td>"
                "</tr>"
            )
        body = (
            "<div class='neo-table-scroll'><table class='neo-match-table neo-recommendation-table'>"
            "<thead><tr><th>Время</th><th>Матч / турнир</th><th>Рынок / выбор</th>"
            "<th>Вероятность выбранного рынка / 1X2</th><th>Реальные коэффициенты 1X2</th>"
            "<th>Все котировки выбранного рынка</th><th>История Д/Г</th><th>Допуск / AI</th></tr></thead>"
            "<tbody>" + "".join(rows) + "</tbody></table></div>"
        )
    return (
        "<section class='neo-panel neo-matches-panel'>"
        "<div class='neo-panel-heading'><div>"
        f"<h3>{esc(label)}</h3><div class='neo-ranking-disclaimer'>{esc(hint)}</div>"
        "</div>"
        f"<span class='neo-count-pill'>Сигналов: {len(items)} · "
        f"Матчей: {dashboard_unique_fixture_count(items)}</span></div>"
        + body
        + "</section>"
    )


def _dashboard_latest_ai_status(report):
    """Return the latest explicit TOP MATCHES status from the last scanner run."""
    if not isinstance(report, list):
        return ""
    for line in reversed(report):
        value = str(line or "").strip()
        token = "TOP MATCHES · AI STATUS:"
        if token in value:
            return value.split(token, 1)[1].strip()
    return ""


def dashboard_schedule_diagnostics(
    cards, *, now=None, period_end=None, selected_league=None,
):
    """Explain which saved fixtures are visible to the selected dashboard window."""
    now = now or datetime.now(app_timezone())
    result = {
        "total": 0,
        "in_period": 0,
        "missing_kickoff": 0,
        "already_started": 0,
        "outside_period": 0,
        "valid_1x2": 0,
        "upcoming_1x2": 0,
        "winner_validation_deferred": 0,
        "context_confirmed": 0,
    }
    seen = set()
    for card in cards if isinstance(cards, list) else []:
        if not isinstance(card, dict):
            continue
        league = str(card.get("league") or card.get("div") or "").strip()
        if selected_league and selected_league != "Все турниры" and league != selected_league:
            continue
        identity = _dashboard_fixture_identity(card)
        if identity in seen:
            continue
        seen.add(identity)
        result["total"] += 1

        probabilities = [num(card.get(key)) for key in ("p1", "px", "p2")]
        valid_1x2 = (
            all(value is not None and 0 <= value <= 1 for value in probabilities)
            and 0.90 <= sum(probabilities) <= 1.10
        )
        if valid_1x2:
            result["valid_1x2"] += 1

        kickoff = fixture_kickoff_local(card)
        if kickoff is None:
            result["missing_kickoff"] += 1
        elif kickoff <= now:
            result["already_started"] += 1
        elif period_end is not None and kickoff >= period_end:
            result["outside_period"] += 1
        else:
            result["in_period"] += 1
            if valid_1x2:
                result["upcoming_1x2"] += 1
                validation = card.get("winner_market_validation_report")
                if isinstance(validation, dict) and validation.get("state") == "deferred":
                    result["winner_validation_deferred"] += 1
                context = card.get("context_quality")
                if isinstance(context, dict) and context.get("strong_value_eligible") is True:
                    result["context_confirmed"] += 1
    return result


def dashboard_needs_fresh_schedule(schedule):
    """Tell the user when the dashboard only contains already-started fixtures."""
    if not isinstance(schedule, dict):
        return False
    try:
        total = int(schedule.get("total") or 0)
        in_period = int(schedule.get("in_period") or 0)
        already_started = int(schedule.get("already_started") or 0)
    except (TypeError, ValueError, OverflowError):
        return False
    return total > 0 and in_period == 0 and already_started == total


def dashboard_primary_statuses_to_render(groups):
    """Return only non-empty recommendation categories for the main dashboard.

    Empty approved/strong panels consume most of the first screen when every
    fixture is correctly held in the forecast-only categories. Those empty
    panels should not hide the available informational forecasts.
    """
    if not isinstance(groups, dict):
        return ()
    return tuple(
        status for status in ("approved", "forecast", "near_strong")
        if groups.get(status)
    )


def dashboard_model_coverage_diagnostics(cards):
    """Explain why saved forecasts are still provisional or background.

    This is a read-only diagnostic. It does not change forecast labels, minimum
    history, probability thresholds, bookmaker validation or betting gates.
    """
    support_counts = {
        "team_supported": 0,
        "league_only": 0,
        "prior_only": 0,
        "partial_history": 0,
        "unknown": 0,
    }
    result = {
        "total": 0,
        "support_counts": support_counts,
        "sufficient_team_history": 0,
        "strong_1x2_forecasts": 0,
        "below_strong_probability": 0,
        "insufficient_history": 0,
        "examples": [],
    }
    for card in cards if isinstance(cards, list) else []:
        if not isinstance(card, dict):
            continue
        result["total"] += 1
        support = str(card.get("model_support_status") or "unknown").strip().casefold()
        if support not in support_counts:
            support = "unknown"
        support_counts[support] += 1

        features = card.get("independent_features")
        features = features if isinstance(features, dict) else {}
        home_sample = num(features.get("home_home_sample")) or 0
        away_sample = num(features.get("away_away_sample")) or 0
        history_ok = (
            home_sample >= MIN_FAVORITE_HISTORY
            and away_sample >= MIN_FAVORITE_HISTORY
        )
        if history_ok:
            result["sufficient_team_history"] += 1
        else:
            result["insufficient_history"] += 1

        summary = market_forecast_summary(card, "winner")
        probability = num(summary.get("probability")) if summary else None
        strong = bool(
            support == "team_supported"
            and history_ok
            and probability is not None
            and probability >= STRONG_FORECAST_MIN_PROB
        )
        if strong:
            result["strong_1x2_forecasts"] += 1
        elif history_ok and probability is not None:
            result["below_strong_probability"] += 1

        if (
            len(result["examples"]) < 6
            and (support != "team_supported" or not history_ok)
        ):
            result["examples"].append({
                "match": match_name(card),
                "league": str(card.get("league") or card.get("div") or "Лига не указана"),
                "support": support,
                "home_sample": int(home_sample),
                "away_sample": int(away_sample),
            })
    return result


def _focus_fixtures(cards, now, refreshes=None):
    """Prepare upcoming 1X2 forecasts independently of match context and Value."""
    picks = tuple(OUTCOME_LABELS.values())
    fixtures = {}
    for card in cards:
        kickoff = fixture_kickoff_local(card, timezone_name=getattr(now.tzinfo, "key", None))
        if kickoff is None or kickoff <= now:
            continue
        original_card = card
        update = (refreshes or {}).get(card.get("forecast_fixture_id") or card.get("fixture_id"))
        use_refresh = newer_line(card, update, kickoff)
        if use_refresh:
            card = {**card, **update["fields"]}
        model = None
        if card.get("model_support_status") not in {"prior_only", "league_only"} and model_favorite(card):
            values = [float(card[key]) for key in ("p1", "px", "p2")]
            model = {pick: value / sum(values) for pick, value in zip(picks, values)}
        quotes = {
            quote["pick"]: quote for quote in _dashboard_real_1x2_quotes(card)
            if is_sstats_market_source(quote["source"])
        }
        market = proportional_devig(
            {pick: quote["odds"] for pick, quote in quotes.items()}, picks,
            bookmaker_by_pick={pick: quote["bookmaker"] for pick, quote in quotes.items()},
        )
        if model is None and market is None:
            continue
        use_market = market is not None and (model is None or card.get("model_support_status") == "prior_only")
        forecast = market if use_market else model
        weight = None
        quote_at = _observed_time((card.get("odds_received_at_by_pick") or {}).get("П1"))
        provider_at = _observed_time(card.get("odds_provider_updated_at"))
        valid_provider_time = provider_at is not None and quote_at is not None and provider_at <= quote_at <= now
        age_stamp = provider_at if valid_provider_time else quote_at
        quote_age = now - age_stamp if age_stamp and age_stamp <= now else None
        model_at = update["model_at"] if use_refresh else _observed_time(card.get("model_forecast_at"))
        raw_model = _main_probabilities(card)
        current_calculated = quote_at if use_market else _observed_time(card.get("model_forecast_at"))
        context_pair = card.get("context_forecasts") or {}
        context_stamp = _observed_time((card.get("api_context") or {}).get("timestamp"))
        adjusted = (
            _valid_probabilities(context_pair.get("Context"))
            if not use_market and raw_model and context_pair.get("adjustment_applied")
            and context_stamp and context_stamp <= now < kickoff else None
        )
        if adjusted:
            model = forecast = {OUTCOME_LABELS[key]: adjusted[key] for key in OUTCOMES}
            current_calculated = max(filter(None, (current_calculated, context_stamp)))
        line = _market_snapshot_line(
            card, model_at, now, reuse_baseline=bool(use_refresh),
        ) if market and model_at and model_at <= now else None
        context = (line or {}).get("market_context")
        consensus = market_consensus(bookmaker_lines(context["lines"])) if context else None
        verified_forecast = None
        verified_quotes = None
        selection_summary = None
        verified_until = None
        if line and context and raw_model is not None:
            verified = verified_selection_line(
                context=context, bookmaker=line["bookmaker"], odds=line["odds"],
                kickoff=kickoff, observed_at=now, provider_updated_at=provider_at,
            )
            if verified:
                eligible_market = verified["probabilities"]
                verified_forecast = {OUTCOME_LABELS[key]: value for key, value in eligible_market.items()}
                verified_quotes = {pick: {
                    "odds": verified["odds"][outcome], "bookmaker": verified["bookmaker"], "source": "sstats",
                } for pick, outcome in zip(MARKET_PICKS, OUTCOMES)}
                verified_until = min(kickoff, provider_at + QUOTE_MAX_AGE)
                if qualifying_favorite(eligible_market):
                    selection_summary = _board_favorite(verified_forecast)
        if market and model and line and card.get("model_support_status") == "team_supported":
            validated_weight = display_model_weight(card.get("div"), card.get("model_matrix_n"))
            if validated_weight is not None and raw_model:
                model = {OUTCOME_LABELS[key]: (adjusted or raw_model)[key] for key in OUTCOMES}
                weight = validated_weight
                forecast = {pick: blend_probability(model[pick], market[pick], weight) for pick in picks}
                current_calculated = max(filter(None, (current_calculated, quote_at)))
        fresh_picks = {pick for pick in quotes if fresh_card_price(card, pick, now)}
        if (not market or len(fresh_picks) != 3 or
                len({(card.get("odds_received_at_by_pick") or {}).get(p) for p in picks}) != 1 or
                not .85 <= sum(1 / q["odds"] for q in quotes.values()) <= 1.35):
            fresh_picks = set()
        expires = min((
            (provider_at or _observed_time(card["odds_received_at_by_pick"][pick])) + QUOTE_MAX_AGE
            for pick in fresh_picks
        ), default=None)
        fixture = {
            "card": original_card, "refreshed": bool(use_refresh), "kickoff": kickoff, "model": model, "quotes": quotes, "market": market,
            "forecast": forecast, "market_only": use_market, "forecast_model_weight": weight,
            "quote_age": quote_age, "provider_at": provider_at, "consensus": consensus, "provider_time_verified": valid_provider_time,
            "fresh_quote_picks": fresh_picks, "price_expires": expires,
            "model_for_audit": raw_model, "calculated_at": current_calculated, "quote_at": quote_at,
            "context_adjusted": bool(adjusted), "context_model_used": adjusted,
            "verified_forecast": verified_forecast, "selection_summary": selection_summary,
            "verified_until": verified_until, "verified_quotes": verified_quotes,
            "quote_diagnostics": card.get("one_x_two_diagnostics") or {},
        }
        fixtures.setdefault(_dashboard_fixture_identity(card), fixture)

    return dict(sorted(fixtures.items(), key=lambda item: item[1]["kickoff"]))


def _board_value_signals(fixtures, now):
    ready = [fixture["card"] for fixture in fixtures.values()
             if not fixture["market_only"] and not fixture.get("refreshed")]
    approved = dashboard_recommendation_groups(ready, now=now, approved_only=True)["approved"]
    signals = {}
    for item in approved:
        key = _dashboard_fixture_identity(item["card"])
        pick = item["pick"]
        quote = fixtures[key]["quotes"].get(pick)
        if (item["family"] == "winner" and item["ev"] is not None and quote
                and quote["odds"] == item["odds"] and fresh_card_price(item["card"], pick, now)):
            signals[key] = item
    return signals


def _board_ai_pick(card):
    probabilities = structured_ai_probabilities(card)
    if not probabilities:
        return None
    leader = max(OUTCOMES, key=probabilities.get)
    return OUTCOME_LABELS[leader], f"{probabilities[leader]:.1%}".replace(".", ",")


def _board_favorite(probabilities):
    winner = max(probabilities, key=probabilities.get)
    return f"{winner} · {probabilities[winner]:.1%}".replace(".", ",")


def _as_market_forecast(fixture):
    return {
        **fixture, "forecast": fixture["verified_forecast"], "market_only": True, "forecast_model_weight": None,
        "market": fixture["verified_forecast"], "quotes": fixture["verified_quotes"],
        "context_adjusted": False, "calculated_at": fixture["quote_at"],
        "context_model_used": None,
        "selected_market_forecast": bool(fixture["selection_summary"]),
    }


def _preferred_board_forecast(fixture, now):
    """Choose the audited display forecast without changing the model ledger."""
    if fixture["verified_forecast"]:
        return {**_as_market_forecast(fixture), "display_source": "market"}
    card = fixture["card"]
    model_at = _observed_time(card.get("model_forecast_at"))
    if (
        fixture["market_only"] or fixture["context_adjusted"]
        or card.get("model_support_status") != "team_supported"
        or not model_at or not model_at <= now < fixture["kickoff"]
    ):
        return fixture
    learned = card.get("learning_decision") or {}
    report = learned.get("learning_report") or {}
    if learned.get("correction_enabled") and report.get("method") == POOLED_CALIBRATION_METHOD:
        calibrated = _valid_probabilities(learned.get("probabilities"))
        if calibrated:
            return {
                **fixture, "forecast": {OUTCOME_LABELS[key]: calibrated[key] for key in OUTCOMES},
                "forecast_model_weight": None, "display_source": "calibrated", "calculated_at": model_at,
            }
    # Only replace a plain model estimate. Existing context, validated blends,
    # promoted calibrations and current verified lines keep their own policies.
    rating = saved_rating(card)
    if rating and fixture.get("forecast_model_weight") is None:
        return {
            **fixture, "forecast": {OUTCOME_LABELS[key]: rating[key] for key in OUTCOMES},
            "display_source": "rating", "calculated_at": model_at,
        }
    paired = paired_forecast(card, fixture.get("model_for_audit"))
    if paired and fixture.get("forecast_model_weight") is None:
        return {
            **fixture, "forecast": {OUTCOME_LABELS[key]: paired[key] for key in OUTCOMES},
            "display_source": "paired", "calculated_at": model_at,
        }
    return fixture


def _search_fixtures(fixtures, query):
    def normalized(value):
        return "".join(
            char for char in unicodedata.normalize("NFKD", str(value).casefold())
            if not unicodedata.combining(char)
        )

    terms = re.findall(r"[^\W_]+", normalized(query))
    if not terms:
        return fixtures
    result = {}
    for key, fixture in fixtures.items():
        card = fixture["card"]
        names = normalized(" ".join(str(card.get(field) or "") for field in (
            "home_team", "away_team", "match_ru", "match",
        )))
        if all(term in names for term in terms):
            result[key] = fixture
    return result


def _board_rows(fixtures, value_signals, now):
    rows = []
    for key, fixture in fixtures.items():
        card = fixture["card"]
        league = str(card.get("league") or card.get("div") or "—")
        flag = _LEAGUE_FLAGS.get(card.get("div"), "")
        ai_pick = _board_ai_pick(card)
        kickoff = fixture["kickoff"].astimezone(now.tzinfo)
        pick = max(fixture["forecast"], key=fixture["forecast"].get)
        fresh = fixture.get("fresh_quote_picks", ())
        quote = fixture["quotes"].get(pick) if pick in fresh else None
        rows.append({
            "Начало": kickoff.strftime("%H:%M" if kickoff.date() == now.date() else "%d.%m %H:%M"),
            "Матч": match_name(card),
            "Прогноз": _board_favorite(fixture["forecast"]),
            "Форма": _board_favorite({OUTCOME_LABELS[k]: p for k, p in fixture["form_v1"].items()})
            if fixture.get("form_v1") else "—",
            "Источник": {"market": "Рынок" if len(fresh) == 3 else "Архив линии", "calibrated": "Калибровка", "rating": "Рейтинг", "paired": "Две модели",
                         "context": "Контекст", "blend": "Смесь", "base": "Модель"}[display_source(fixture)],
            "Коэф.": quote["odds"] if quote else None,
            "Букмекер": quote["bookmaker"] if quote else "—",
            "Получено": _quote_time(fixture.get("quote_at"), now) if quote else "—",
            "Линия 1X2": " / ".join(
                f'{fixture["quotes"][pick]["odds"]:.2f}' if pick in fresh and pick in fixture["quotes"] else "—"
                for pick in OUTCOME_LABELS.values()
            ),
            SELECTION_LABEL: fixture["selection_summary"] or "—",
            **fixture["forecast"],
            "Прогноз ИИ": " · ".join(ai_pick) if ai_pick else "—",
            "Value": value_signals.get(key, {}).get("ev"),
            "Исход Value": value_signals.get(key, {}).get("pick"),
            "Лига": f"{flag} {league}".strip(),
        })
    return rows


def _select_board_match(fixtures, value_signals, now):
    keys = list(fixtures)
    previous = st.session_state.get("mc_selected_fixture")
    default_row = keys.index(previous) if previous in fixtures else 0
    # Row positions are scoped to this exact list. Kickoff, filters or a new
    # scan can remove rows without redirecting the selection to another match.
    list_id = sha256(json.dumps(keys).encode()).hexdigest()[:16]
    event = st.dataframe(
        _board_rows(fixtures, value_signals, now),
        key=f"mc_match_rows_{list_id}",
        width="stretch",
        hide_index=True,
        height=min(510, (len(keys) + 1) * 36 + 4),
        row_height=36,
        placeholder="—",
        on_select="rerun",
        selection_mode="single-row-required",
        selection_default={"selection": {"rows": [default_row]}},
        alt="Расписание и прогнозы. Выберите строку, чтобы открыть карточку матча.",
        column_order=("Начало", "Матч", "Прогноз", "Коэф.", "Линия 1X2", "Форма", "Источник",
                      "Букмекер", "Получено", "Исход Value", "Value", "Прогноз ИИ", "Лига"),
        column_config={
            "Начало": st.column_config.TextColumn(width=72),
            "Источник": st.column_config.TextColumn(width=85),
            "Форма": st.column_config.TextColumn(
                width=94, help="Тестовый прогноз CatBoost по предыдущим играм команд. Не используется для ставок.",
            ),
            "Матч": st.column_config.TextColumn(width=224),
            "Прогноз": st.column_config.TextColumn(
                width=90, help="Наиболее вероятный исход 1X2 в выбранной группе.",
            ),
            "Коэф.": st.column_config.NumberColumn(
                width=60, format="%.2f", help="Последняя доступная котировка SStats на исход из столбца «Прогноз».",
            ),
            "Линия 1X2": st.column_config.TextColumn(width=125, help="Коэффициенты П1 / X / П2."),
            SELECTION_LABEL: st.column_config.TextColumn(
                width=108, help="Исход и вероятность по свежей линии букмекера без маржи.",
            ),
            **{pick: st.column_config.NumberColumn(format="percent", width=62)
               for pick in OUTCOME_LABELS.values()},
            "Прогноз ИИ": st.column_config.TextColumn(
                width=91, help="Наиболее вероятный исход 1X2 по сохранённому независимому разбору ИИ.",
            ),
            "Исход Value": st.column_config.TextColumn(width=90),
            "Value": st.column_config.NumberColumn(
                format="percent", width=53, help="Ожидаемая доходность только для подтверждённых исходов 1X2.",
            ),
            "Лига": st.column_config.TextColumn(width=114),
        },
    )
    index = (event.selection.rows or [default_row])[0]
    selected = keys[index] if 0 <= index < len(keys) else keys[default_row]
    st.session_state["mc_selected_fixture"] = selected
    return selected


def _daily_model_accuracy(rows, now):
    """Count verified fixtures by local kickoff date over the last seven calendar days."""
    by_day = {now.date() - timedelta(days=offset): [0, 0] for offset in range(6, -1, -1)}
    seen = set()
    for row in rows:
        fixture_id = row.get("fixture_id")
        if not fixture_id or fixture_id in seen:
            continue
        verified = verified_forecast(row)
        if verified is None:
            continue
        probabilities, kickoff, _, settled = verified
        day = kickoff.astimezone(now.tzinfo).date()
        if day not in by_day or settled > now:
            continue
        seen.add(fixture_id)
        by_day[day][0] += int(max(OUTCOMES, key=probabilities.__getitem__) == row["result"])
        by_day[day][1] += 1
    return by_day


def _overview_metrics(rows, now):
    metrics = _forecast_metrics(rows, now=now)
    brier = metrics["brier"]
    loss = metrics["log_loss"]
    accuracy = metrics["accuracy"]
    delta = metrics["market_delta_brier"]
    items = (
        ("◎", "Точность модели 1X2", f"{accuracy:.1%}" if accuracy is not None else "—", ""),
        ("▤", "Прогнозов в журнале", f"{len(rows):,}".replace(",", " "), ""),
        ("✓", "С результатом FT", f'{metrics["n"]:,}'.replace(",", " "), ""),
        ("▥", "Brier", f"{brier:.3f}" if brier is not None else "—", ""),
        ("◫", "Log Loss", f"{loss:.3f}" if loss is not None else "—", ""),
        ("⇄", "Δ Brier к рынку", f"{delta:+.3f}" if delta is not None else "—",
         "mc-positive" if delta is not None and delta < 0 else ""),
    )
    cards = "<div class='mc-metrics'>" + "".join(
        f"<article><span aria-hidden='true'>{icon}</span><div><small>{label}</small>"
        f"<strong class='{tone}'>{value}</strong></div></article>"
        for icon, label, value, tone in items
    ) + "</div>"
    daily = _daily_model_accuracy(rows, now)
    trend = "<p class='mc-muted'>За последние 7 дней пока нет подтверждённых результатов 1X2.</p>"
    if any(count for _, count in daily.values()):
        bars = []
        for day, (hits, count) in daily.items():
            rate = hits / count if count else 0
            bars.append(
                f"<div class='mc-accuracy-day{' mc-accuracy-today' if day == now.date() else ''}'>"
                f"<b>{f'{rate:.0%}' if count else '—'}</b>"
                f"<span class='mc-accuracy-track' aria-hidden='true'><i style='--pct:{rate:.2%}'></i></span>"
                f"<time datetime='{day.isoformat()}'>{day:%d.%m}</time>"
                f"<small>{f'{hits}/{count}' if count else '—'}</small></div>"
            )
        trend = (
            "<p class='mc-muted'>Последние 7 дней · попадания / подтверждённые результаты 1X2</p>"
            f"<div class='mc-accuracy-chart'>{''.join(bars)}</div>"
        )
    return (
        "<div class='mc-performance-shell'>"
        "<section class='mc-performance' aria-labelledby='mc-performance-title'>"
        "<h2 id='mc-performance-title'>Статистика прогнозов <small>Базовая модель · за всё время</small></h2>"
        f"{cards}<details class='mc-performance-trend' open><summary>Точность по дням</summary>"
        f"{trend}</details></section></div>"
    )


def _overview_panel(area, title, body):
    return f"<section class='mc-panel mc-{area}'><h2>{title}</h2>{body}</section>"


def _overview_goals(card, home, away):
    home_mean, away_mean = num(card.get("lam_h")), num(card.get("lam_a"))
    if home_mean is None or away_mean is None or min(home_mean, away_mean) < 0:
        empty = "<p class='mc-muted'>Оценок голов пока нет.</p>"
        return _overview_panel("goals", "Ожидаемые голы", empty), _overview_panel("distribution", "Распределение голов", empty)
    max_mean = max(home_mean, away_mean, 1)
    bars = "".join(
        f"<div class='mc-goal-row'><span>{esc(team)}</span><b>{mean:.2f}</b></div>"
        f"<div class='mc-track'><i style='width:{mean / max_mean * 100:.2f}%'></i></div>"
        for team, mean in ((home, home_mean), (away, away_mean))
    )
    diff = home_mean - away_mean
    goals = _overview_panel(
        "goals", "Ожидаемые голы",
        bars + f"<div class='mc-goal-delta'><span>Разница</span><strong>{diff:+.2f}</strong></div>",
    )
    mean = home_mean + away_mean
    probabilities = [math.exp(-mean)]
    for goals_count in range(1, 5):
        probabilities.append(probabilities[-1] * mean / goals_count)
    tail = poisson_over_probability(mean, 4.5) if mean else 0
    probabilities.append(tail)
    distribution = "".join(
        f"<div title='{probability:.1%}'><span>{probability:.0%}</span>"
        f"<i style='--height:{probability / max(probabilities) * 55:.2f}px'></i>"
        f"<b>{label}</b></div>"
        for label, probability in zip(("0", "1", "2", "3", "4", "5+"), probabilities)
    )
    return goals, _overview_panel(
        "distribution", "Распределение голов",
        f"<div class='mc-bars' aria-label='Вероятность числа голов'>{distribution}</div>"
        f"<small class='mc-muted'>Пуассон · λ = {mean:.2f}</small>",
    )


def _overview_context(fixture):
    card = fixture["card"]
    api = card.get("api_context")
    if not isinstance(api, dict) or not api:
        api = card.get("deep_analysis_context")
    api = api if isinstance(api, dict) else {}
    summary = context_summary(card)
    referee = api.get("referee")
    referee = referee if isinstance(referee, dict) else {}
    injuries = api.get("injuries")
    injuries = injuries if isinstance(injuries, list) and api.get("injuries_is_confirmed") else []
    injuries = [*injuries, *(api.get("lineup_absences") or [])]
    absence_rows = []
    seen_players = set()
    for item in injuries:
        if not isinstance(item, dict) or not item.get("player_name"):
            continue
        name = str(item["player_name"])
        if name.casefold() in seen_players:
            continue
        seen_players.add(name.casefold())
        status = {"doubtful": "Под вопросом", "missing": "Отсутствует"}.get(item.get("type"))
        detail = " · ".join(str(part) for part in (status, item.get("reason") or item.get("team_name")) if part)
        absence_rows.append(f"<li><span>{esc(name)}</span><small>{esc(detail)}</small></li>")
    absent = "".join(absence_rows[:3])
    official = api.get("lineup") or {}
    predicted = api.get("predicted_lineup") or {}
    team_lineups = []
    source_names = {"sstats": "SStats", "sstats-flashscore": "Flashscore / SStats", "football-data.org": "football-data.org"}
    for side, label in (("home", "Хозяева"), ("away", "Гости")):
        confirmed = (official.get(side) or {}).get("confirmed")
        lineup = (official if confirmed else predicted).get(side) or {}
        names = lineup.get("starting_xi") or []
        if not names:
            continue
        source = source_names.get(lineup.get("source"), "")
        status = "Подтверждённый" if confirmed else "Ожидаемый"
        formation = f" · {esc(lineup['formation'])}" if lineup.get("formation") else ""
        stamp = _observed_time(lineup.get("source_updated_at") if not confirmed else lineup.get("timestamp"))
        source_label = f"{source} · {stamp.astimezone(app_timezone()):%d.%m %H:%M}" if source and stamp else source
        team_lineups.append(
            f"<details class='mc-lineup'><summary>{label} · {status} ({len(names)}){formation}</summary>"
            f"<p>{esc(', '.join(str(name) for name in names))}</p>"
            f"<p class='mc-muted'>{esc(source_label)}</p></details>"
        )
    quote_at = fixture.get("quote_at")
    quote_status = (
        quote_at.astimezone(fixture["kickoff"].tzinfo).strftime("%d.%m %H:%M")
        if quote_at else "Время неизвестно"
    ) if fixture["quotes"] else "Нет котировок"
    return _overview_panel(
        "context", "Данные матча",
        "<dl class='mc-list'>"
        f"<div><dt>Коэффициенты</dt><dd>{quote_status}</dd></div>"
        f"<div><dt>Стартовые составы</dt><dd>{'Подтверждены' if summary['xi'] else 'Нет подтверждения'}</dd></div>"
        f"<div><dt>Травмы</dt><dd>{'Есть сведения' if summary['injuries'] or absent else 'Нет сведений'}</dd></div>"
        f"<div><dt>Судья</dt><dd>{esc(referee.get('name') or 'Нет подтверждения') if summary['referee'] else 'Нет подтверждения'}</dd></div>"
        "</dl>"
        + "".join(team_lineups)
        + (f"<ul class='mc-absent'>{absent}</ul>" if absent else ""),
    )


def _overview_market(fixture):
    market, model, quotes = (fixture[key] for key in ("market", "model", "quotes"))
    shown_weight = fixture.get("forecast_model_weight")
    consensus = fixture.get("consensus")
    quote_age = fixture.get("quote_age")
    blend = None
    if market and model and not fixture["market_only"] and len(fixture.get("fresh_quote_picks", ())) == 3 and quote_age is not None and quote_age <= QUOTE_MAX_AGE:
        blend = fixture["forecast"] if shown_weight is not None else {
            pick: blend_probability(model[pick], market[pick]) for pick in market
        }
    bookmaker = quotes["П1"]["bookmaker"] if market else ""
    comparison_header = "<th title='Вероятность без маржи букмекера'>Рынок</th>" if market else ""
    if blend:
        comparison_header += "<th>Смесь</th>"
    if consensus:
        comparison_header += "<th title='Медиана вероятностей без маржи'>Консенсус</th>"
    rows = []
    for key, pick in OUTCOME_LABELS.items():
        quote = quotes.get(pick)
        odds = f"{quote['odds']:.2f}" if quote else "—"
        if quote and quote["bookmaker"] and not bookmaker:
            odds += f"<small>{esc(quote['bookmaker'])}</small>"
        market_cell = f"<td>{market[pick]:.1%}</td>" if market else ""
        blend_cell = f"<td><strong>{blend[pick]:.1%}</strong></td>" if blend else ""
        consensus_cell = f"<td>{consensus['probabilities'][key]:.1%}</td>" if consensus else ""
        rows.append(f"<tr><th scope='row'>{pick}</th><td>{odds}</td>{market_cell}{blend_cell}{consensus_cell}</tr>")
    note = f"<p class='mc-muted'>Линия {esc(bookmaker)} · SStats</p>" if bookmaker else ""
    if quotes:
        if quote_age is None:
            age_label = "Время получения линии неизвестно"
        else:
            minutes = int(quote_age.total_seconds() // 60)
            clock_label = "Сохранено SStats" if fixture.get("provider_time_verified") else "Получено приложением"
            age_label = f"{clock_label} {minutes} мин назад"
            if quote_age > QUOTE_MAX_AGE:
                age_label += " · снимок устарел"
        note += f"<p class='mc-muted'>{age_label}</p>"
    if consensus:
        spread = 100 * consensus["spread"]
        note += f"<p class='mc-muted'>Консенсус · букмекеров {consensus['books']} · разброс до {spread:.1f} п.п.</p>"
    if blend:
        weight = shown_weight if shown_weight is not None else PRODUCTION_MODEL_WEIGHT
        note += f"<p class='mc-muted'>Смесь · модель {weight:.0%} / рынок {1 - weight:.0%}</p>"
    body = (
        "<table class='mc-market-table'><thead><tr><th>Исход</th><th>Коэф.</th>"
        f"{comparison_header}</tr></thead><tbody>{''.join(rows)}</tbody></table>{note}"
        if quotes else _missing_market_quotes(fixture)
    )
    return _overview_panel("market", "Рынок 1X2", body)


def _missing_market_quotes(fixture):
    diagnostics = fixture.get("quote_diagnostics") or {}
    reason = diagnostics.get("reason")
    if not reason:
        reason = "Котировки на матч ещё не получены."
    body = f"<p class='mc-muted'>{esc(reason)}</p>"
    if diagnostics.get("status") != "partial":
        return body
    rows = []
    for book in diagnostics.get("quotes_by_bookmaker") or []:
        if not isinstance(book, dict) or not book.get("bookmaker") or book["bookmaker"] == "Букмекер не указан":
            continue
        prices = book.get("quotes") or {}
        values = [num(prices.get(pick)) for pick in OUTCOME_LABELS.values()]
        if any(value is not None and 1 < value <= 100 for value in values):
            cells = "".join(
                f"<td>{value:.2f}</td>" if value is not None and 1 < value <= 100 else "<td>—</td>"
                for value in values
            )
            rows.append(f"<tr><th scope='row'>{esc(book['bookmaker'])}</th>{cells}</tr>")
    return body + (
        "<table class='mc-market-table'><caption>Частичные котировки SStats</caption>"
        "<thead><tr><th>Букмекер</th><th>П1</th><th>X</th><th>П2</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
        if rows else ""
    )


def _forecast_times(first_rows, fixture):
    card, kickoff = fixture["card"], fixture["kickoff"]
    fixture_id = card.get("forecast_fixture_id") or card.get("fixture_id")
    for row in first_rows:
        if not fixture_id or row.get("fixture_id") != fixture_id or not row.get("timing_verified"):
            continue
        first = _observed_time(row.get("forecast_at"))
        saved = _observed_time(row.get("created_at"))
        probabilities = _valid_probabilities(row.get("probabilities"))
        if probabilities and first and saved and first <= saved < kickoff == _observed_time(row.get("kickoff_at")):
            return probabilities, first
    return None, None


def _overview_history(row_data, fixture):
    current = fixture["forecast"]
    first, first_at = _forecast_times(row_data, fixture)
    current_at = fixture.get("calculated_at")
    timezone = fixture["kickoff"].tzinfo
    history = []
    for outcome, pick in OUTCOME_LABELS.items():
        opening = first[outcome] if first else None
        delta = (current[pick] - opening) * 100 if opening is not None else None
        history.append(
            f"<tr><th scope='row'>{pick}</th><td>{f'{opening:.1%}' if opening is not None else '—'}</td>"
            f"<td><strong>{current[pick]:.1%}</strong></td>"
            f"<td>{f'{delta:+.1f} п.п.' if delta is not None else '—'}</td></tr>"
        )
    markup = (
        "<table class='mc-market-table'><thead><tr><th>Исход</th><th title='Первый прогноз модели'>Первый</th>"
        f"<th title='Текущая оценка'>Текущий</th><th>Изменение</th></tr></thead><tbody>{''.join(history)}</tbody></table>"
    )
    time_labels = []
    for title, stamp in (("Первый", first_at), ("Текущий", current_at)):
        if stamp:
            time_labels.append(f"{title} · {stamp.astimezone(timezone):%d.%m %H:%M %Z}")
    if time_labels:
        markup += f"<p class='mc-muted'>{' · '.join(time_labels)}</p>"
    if first and fixture.get("display_source"):
        source = {"base": "базовая модель", "rating": "рейтинг команд", "paired": "две модели", "calibrated": "модель с поправкой", "market": "проверенная линия"}[
            fixture["display_source"]
        ]
        markup += f"<p class='mc-muted'>Первый прогноз базовой модели · текущая оценка — {source}.</p>"
    if first is None:
        markup += "<p class='mc-muted'>Первый прогноз появится после записи в журнал.</p>"

    card = fixture["card"]
    api = card.get("api_context") or {}
    summary = context_summary(card)
    updates = []
    for title, stamp in (
        ("Составы подтверждены", _observed_time((api.get("lineup") or {}).get("timestamp")) if summary["xi"] else None),
        ("Получены сведения о травмах", _observed_time(api.get("injuries_timestamp")) if api.get("injuries_is_confirmed") else None),
        ("Получены коэффициенты", fixture.get("quote_at") if fixture["quotes"] else None),
    ):
        if stamp and stamp < fixture["kickoff"] and (first_at is None or stamp > first_at):
            updates.append((stamp, title))
    if updates:
        markup += "<dl class='mc-list'>" + "".join(
            f"<div><dt>{title}</dt><dd>{stamp.astimezone(timezone):%d.%m %H:%M}</dd></div>"
            for stamp, title in sorted(updates)
        ) + "</dl>"
        if not fixture["market_only"] and not fixture.get("context_adjusted") and (summary["xi"] or summary["injuries"]):
            markup += "<p class='mc-muted'>Составы и травмы пока используются для проверки влияния на точность.</p>"
    return _overview_panel("history", "Динамика прогноза", markup)


def _overview_reliability(fixture, ledger_rows, league):
    if fixture.get("display_source") == "paired":
        return (
            "<div class='mc-verdict mc-evidence'><span>Половину веса получает базовая модель, "
            "половину — модель Пуассона с учётом силы соперников. "
            "Коэффициенты текущего матча в расчёт не входят.</span></div>"
        )
    if fixture.get("display_source") == "rating":
        return (
            "<div class='mc-verdict mc-evidence'><span>Рейтинг учитывает силу соперников "
            "и давность прошлых матчей. Линия текущей игры в расчёт не входит.</span></div>"
        )
    model = fixture.get("model_for_audit")
    if not model:
        return ""
    outcome = max(OUTCOMES, key=model.__getitem__)
    probability = model[outcome]
    low = favorite_bucket(probability)
    lower = round(low * 100)
    upper = 100 if lower == 90 else lower + 9
    bucket = match_league_reliability(
        ledger_rows, division=fixture["card"].get("div"), league=league, probability=probability,
    )
    estimate = f"{OUTCOME_LABELS[outcome]} · {probability:.1%}"
    if bucket is None:
        summary = "Пока нет подтверждённых исходов FT"
    else:
        summary = f"{bucket['hits']} из {bucket['settled']} · {bucket['accuracy']:.1%}"
        if bucket["settled"] < FAVORITE_RELIABILITY_MIN:
            summary += " · малая выборка"
    return (
        "<div class='mc-verdict mc-evidence'>"
        f"<span>Попадания модели в лиге · {lower}–{upper}%<small>Оценка модели {estimate}</small></span>"
        f"<b>{summary}</b></div>"
    )


def _overview_match(fixture, ledger_rows, value_signal=None, *, form=None):
    card = fixture["card"]
    names = match_name(card).split(" — ", 1)
    home = names[0] if len(names) == 2 else str(card.get("home_team") or "Хозяева")
    away = names[1] if len(names) == 2 else str(card.get("away_team") or "Гости")
    league = str(card.get("league") or card.get("div") or "Турнир не указан")
    kickoff = fixture["kickoff"]
    forecast = fixture["forecast"]
    leader = max(forecast, key=forecast.get)
    picks = {"П1": "Победа хозяев", "X": "Ничья", "П2": "Победа гостей"}
    prices = fixture["quotes"]
    fresh = fixture.get("fresh_quote_picks", ())
    kind = (
        "Оценка по рынку · архивная линия" if fixture["market_only"] and len(fresh) != 3 else
        "Линия без маржи · отбор 75%" if fixture.get("selected_market_forecast") else
        "Проверенная линия без маржи" if fixture.get("display_source") == "market" else
        "Базовая модель и Пуассон · 50/50" if fixture.get("display_source") == "paired" else
        "Рейтинг команд по линиям прошлых матчей" if fixture.get("display_source") == "rating" else
        "Модель с поправкой" if fixture.get("display_source") == "calibrated" else
        "Оценка по рынку" if fixture["market_only"] else
        "С составами и линией" if fixture.get("context_adjusted") and fixture.get("forecast_model_weight") is not None else
        "С подтверждённым контекстом" if fixture.get("context_adjusted") else
        "С учётом линии букмекера" if fixture.get("forecast_model_weight") is not None else
        "Оценка по общим средним" if card.get("model_support_status") == "prior_only" else
        "Модельный прогноз"
    )
    featured = "".join(
        f"<article class='{'mc-leader' if pick == leader else ''}'><span>{pick} · {label}</span>"
        f"<strong>{forecast[pick]:.1%}</strong><small>"
        + (f"Коэф. {prices[pick]['odds']:.2f}" + ("" if pick in fresh else " · архив")
           if pick in prices else "Коэф. —") + "</small></article>"
        for pick, label in picks.items()
    )
    updated = fixture.get("calculated_at")
    stamp = ""
    if updated:
        local = updated.astimezone(kickoff.tzinfo)
        stamp = f"<time class='mc-match-updated' datetime='{esc(local.isoformat())}'>Обновлено {local:%d.%m %H:%M}</time>"
    hero = (
        "<section class='mc-panel mc-hero'><header class='mc-match-head'><div>"
        f"<p class='mc-match-meta'>{esc(league)} · <time datetime='{esc(kickoff.isoformat())}'>{kickoff:%d.%m · %H:%M}</time></p>"
        f"<h2>{esc(home)} — {esc(away)}</h2></div>{stamp}</header>"
        f"<div class='mc-forecast'><h3>Прогноз 1X2 <small>{kind}</small></h3>"
        f"<div class='mc-picks'>{featured}</div>{_overview_reliability(fixture, ledger_rows, league)}</div></section>"
    )
    additional = ""
    if fixture.get("selection_summary"):
        book = fixture["verified_quotes"]["П1"]["bookmaker"]
        additional += (
            f"<div class='mc-verdict'><span>{SELECTION_LABEL} · линия без маржи · {esc(book)}</span>"
            f"<b>{fixture['selection_summary']}</b></div>"
        )
    if fixture.get("model_for_audit") and fixture.get("market") and fixture.get("quote_age") is not None:
        raw = fixture["model_for_audit"]
        market = fixture["market"]
        if len(fresh) == 3 and fixture["quote_age"] <= QUOTE_MAX_AGE:
            additional += (
                f"<div class='mc-verdict'><span>{leader} · модель / рынок без маржи / итог</span>"
                f"<b>{raw[next(k for k, v in OUTCOME_LABELS.items() if v == leader)]:.1%} / "
                f"{market[leader]:.1%} / {forecast[leader]:.1%}</b></div>"
            )
    if fixture.get("forecast_model_weight") is not None:
        independent = " · ".join(f"{pick} {fixture['model'][pick]:.1%}" for pick in picks)
        label = "Прогноз с контекстом без рынка" if fixture.get("context_adjusted") else "Прогноз модели без рынка"
        additional += f"<div class='mc-verdict'><span>{label}</span><b>{independent}</b></div>"
    elif fixture.get("display_source") not in (None, "base") and fixture.get("model_for_audit"):
        base = " · ".join(
            f"{OUTCOME_LABELS[outcome]} {fixture['model_for_audit'][outcome]:.1%}" for outcome in OUTCOMES
        )
        additional += f"<div class='mc-verdict'><span>Базовая модель 1X2</span><b>{base}</b></div>"
    if fixture.get("form_v1") and fixture.get("model_for_audit"):
        form_line = " · ".join(f"{OUTCOME_LABELS[k]} {fixture['form_v1'][k]:.1%}" for k in OUTCOMES)
        source = "сезонная история" if fixture.get("form_source") == "seasonal" else "архив и журнал"
        additional += f"<div class='mc-verdict'><span>Форма команд · тест · {source}</span><b>{form_line}</b></div>"
        mix = " · ".join(
            f"{OUTCOME_LABELS[k]} {(fixture['form_v1'][k] + fixture['model_for_audit'][k]) / 2:.1%}"
            for k in OUTCOMES
        )
        additional += f"<div class='mc-verdict'><span>Форма и база 50/50 · тест</span><b>{mix}</b></div>"
    ai_pick = _board_ai_pick(card)
    if ai_pick:
        label, probability = ai_pick
        analysis = card.get("deep_analysis")
        notes = str(analysis.get("match_assessment") or "").strip() if isinstance(analysis, dict) else ""
        explanation = f"<p>{esc(notes)}</p>" if notes else ""
        additional += (
            "<section class='mc-independent' aria-label='Независимый ИИ'>"
            f"<div><span>Независимый ИИ</span><b>{label} · {probability}</b></div>"
            f"<strong>{picks[label]}</strong>{explanation}</section>"
        )
    else:
        additional += (
            "<div class='mc-verdict mc-ai-empty'><span>Независимый ИИ</span>"
            "<span>Разбор пока отсутствует</span></div>"
        )
    if value_signal:
        additional += (
            "<div class='mc-verdict'><span>Подтверждённый Value</span>"
            f"<b>{esc(value_signal['pick'])} · {value_signal['odds']:.2f} · EV {value_signal['ev']:+.1%}</b></div>"
        )
    quality = context_summary(card)
    support = {
        "team_supported": "История обеих команд",
        "league_only": "История лиги",
        "partial_history": "Частичная история команд",
        "prior_only": "Средние по футболу",
    }.get(card.get("model_support_status"), "Поддержка модели не указана")
    if card.get("last_league_result"):
        support += " · по " + esc(str(card["last_league_result"]))
    if card.get("model_history_stale"):
        support = "Устаревшие данные · " + support
    goals, distribution = _overview_goals(card, home, away)
    details = _overview_panel(
        "details", "Основа прогноза",
        "<dl class='mc-list'>"
        f"<div><dt>История модели</dt><dd>{support}</dd></div>"
        f"<div><dt>Калибровка</dt><dd>{'Применена' if card.get('probability_calibrated') else 'Нет подтверждения'}</dd></div>"
        f"<div><dt>Контекст 1X2</dt><dd>{'Составы и судья известны' if quality['xi'] and quality['referee'] else 'Расчёт доступен без составов и судьи'}</dd></div>"
        "</dl>",
    )
    features = card.get("independent_features")
    features = features if isinstance(features, dict) else {}
    samples = (
        ("Хозяева дома", num(card.get("home_venue_history_matches", features.get("home_home_sample")))),
        ("Гости на выезде", num(card.get("away_venue_history_matches", features.get("away_away_sample")))),
    )
    history_text = "<dl class='mc-list'>" + "".join(
        f"<div><dt>{label}</dt><dd>{int(value) if value is not None else '—'}</dd></div>"
        for label, value in samples
    ) + "</dl>"
    if card.get("fh") or card.get("fa"):
        history_text += (
            "<dl class='mc-list'>"
            f"<div><dt>Форма · {esc(home)}</dt><dd>{esc(card.get('fh') or '—')}</dd></div>"
            f"<div><dt>Форма · {esc(away)}</dt><dd>{esc(card.get('fa') or '—')}</dd></div></dl>"
        )
    if form:
        form_rows = "".join(
            f"<div><dt>{esc(team)}</dt><dd>{form[side]['residual'] * 100:+.1f} п.п. · {form[side]['n']} игр</dd></div>"
            for side, team in (("home", home), ("away", away))
        )
        history_text += (
            "<h3 class='mc-form-title'>Форма с учётом соперников</h3>"
            f"<dl class='mc-list'>{form_rows}</dl>"
            "<p class='mc-muted'>Результат относительно ожиданий Elo · справочно</p>"
        )
    history = _overview_panel("sample", "История команд", history_text)
    return (
        "<div class='mc-grid'>" + hero + _overview_history(ledger_rows, fixture)
        + _overview_context(fixture) + f"<div class='mc-additional'>{additional}</div>"
        + _overview_market(fixture) + goals + details + history + distribution + "</div>"
    )


@st.fragment(run_every="5m")
def _render_live_match(fixture, ledger_rows, value_signal, board_refresh_at):
    from llm.deep_analysis import merge_context_snapshots
    from ui.tabs.scanner import apply_prematch_context, refresh_prematch_card

    now = datetime.now(app_timezone())
    kickoff = fixture["kickoff"]
    if kickoff <= now or (board_refresh_at is not None and board_refresh_at < now):
        st.rerun()
    card = fixture["card"]
    key = fixture_row_key(card.get("home_team"), card.get("away_team"), card.get("date_iso"))
    if all(key):
        try:
            old = card.get("api_context") or {}
            existing = _observed_time(old.get("timestamp"))
            for row in reversed(ContextStore(DB_FILE).snapshots("|".join(key))):
                stamp = _observed_time(row["observed_at"])
                if (stamp and stamp <= now and (existing is None or stamp > existing)
                        and _observed_time(row["kickoff_at"]) == kickoff):
                    apply_prematch_context(card, merge_context_snapshots(old, row["payload"]))
                    break
        except (OSError, sqlite3.Error, TypeError, ValueError):
            pass
    refresh_prematch_card(card, kickoff, now)
    context_pair = card.get("context_forecasts") or {}
    actual_context = _valid_probabilities(context_pair.get("Context")) if context_pair.get("adjustment_applied") else None
    if fixture.get("display_source") != "base" and not fixture["market_only"] and fixture.get("model_for_audit") and actual_context != fixture.get("context_model_used"):
        # A newly validated adjustment needs to reach the table as well as the card.
        context_at = _observed_time((card.get("api_context") or {}).get("timestamp"))
        if context_at and context_at <= datetime.now(app_timezone()) < kickoff:
            st.rerun()
    form = None
    if card.get("div") in TOP_FIVE_LEAGUES and card.get("home_team") and card.get("away_team"):
        form_state = live_opponent_form(ledger_rows, now)
        form = form_state.matchup(card["home_team"], card["away_team"], card["div"], kickoff.date())
    st.html(_overview_match(fixture, ledger_rows, value_signal, form=form))


@st.cache_resource
def _market_refresh_state():
    return Lock(), {}


def _attach_visible_board_odds(fixture, snapshot, now):
    """Display a provider response without replacing the forecast or the Value inputs."""
    if not isinstance(snapshot, dict) or (fixture.get("fresh_quote_picks") and fixture.get("verified_forecast")):
        return fixture
    receipt = _observed_time(snapshot.get("odds_received_at"))
    provider = snapshot.get("odds_provider_updated_at")
    if not receipt or not fresh_quote(receipt, now, provider) or now >= fixture["kickoff"]:
        return fixture
    if fixture.get("quote_at") and receipt <= fixture["quote_at"]:
        return fixture
    diagnostics = snapshot.get("one_x_two_diagnostics") or {}
    updated = {**fixture, "quote_diagnostics": diagnostics}
    if diagnostics.get("status") != "confirmed":
        return fixture if fixture["quotes"] else updated
    prices = {pick: snapshot.get(pick) for pick in OUTCOME_LABELS.values()}
    books = snapshot.get("bookmaker_by_pick") or {}
    market = proportional_devig(prices, tuple(prices), bookmaker_by_pick=books)
    if market is None or not .85 <= sum(1 / float(v) for v in prices.values()) <= 1.35:
        return fixture if fixture["quotes"] else updated
    quotes = _dashboard_real_1x2_quotes({
        "market_odds": prices, "bookmaker_by_pick": books, "odds_source": "sstats",
    })
    if len(quotes) != 3:
        return fixture
    stamp = _observed_time(provider) or receipt
    # A display-only price refresh must not carry over an old market, EV or benchmark.
    updated.update(quotes={quote["pick"]: quote for quote in quotes},
                   quote_at=receipt, quote_age=now - stamp, provider_at=_observed_time(provider),
                   provider_time_verified=bool(provider), fresh_quote_picks=set(prices),
                   price_expires=stamp + QUOTE_MAX_AGE, market=market, refreshed=True,
                   verified_quotes=None, verified_forecast=None, verified_until=None,
                   selection_summary=None, consensus=None)
    if fixture["market_only"]:
        updated.update(forecast=market, calculated_at=receipt)
    return updated


@st.cache_resource(max_entries=16, ttl=6 * 3600)
def _price_board(account_digest):
    return board_odds.PriceBoard()


@st.fragment(run_every="20s")
def _watch_prices(board, revision, rendered_at):
    # Publish partial batches without rerunning the whole dashboard on every request.
    now = datetime.now(app_timezone())
    with board.lock:
        changed = board.revision != revision
    if (changed and now - rendered_at >= timedelta(seconds=10)) or now - rendered_at >= timedelta(minutes=2):
        st.rerun()


def _board_prices(cards, now, *, watch=True):
    from ui.tabs.scanner import _runtime_secret, _runtime_int

    keys, upcoming = board_odds.schedule(cards, now)
    if not keys:
        return cards, {}, ("Нет ID SStats для получения коэффициентов." if upcoming else "")
    api_key = _runtime_secret("sstats_api_key_input", "SSTATS_API_KEY", "sstats_api_key")
    if not api_key:
        return cards, {}, "Обновление коэффициентов отключено. Подключите SStats в настройках."
    limit = _runtime_int("sstats_board_max", "SSTATS_BOARD_MAX", default=300)
    if not limit:
        return cards, {}, "Автообновление коэффициентов отключено в настройках."
    board = _price_board(sha256(api_key.encode()).hexdigest())
    if not st.session_state.get("_scan_in_progress"):
        board.start(keys, api_key, now, limit, clock=lambda: datetime.now(now.tzinfo))
    current = datetime.now(now.tzinfo)
    snapshots, revision, running, block, errors = board.read(keys, current)
    if watch:
        _watch_prices(board, revision, current)
    status = "Обновляем коэффициенты" if running else "Коэффициенты SStats"
    checked = len(snapshots) + sum(errors.values())
    status += f" · проверено {min(checked, len(keys))} из {len(keys)}"
    if upcoming > len(keys):
        status += f" · без однозначного ID {upcoming - len(keys)}"
    empty = sum(not snap.get("bookmaker_by_pick") for snap in snapshots.values())
    if empty:
        status += f" · без подтверждённых цен {empty}"
    fallback = sum(bool(snap.get("_dated_fallback")) for snap in snapshots.values())
    if fallback:
        status += f" · из резервного запроса 1X2 {fallback}"
    if errors:
        messages = {"EmptyResponse": "в ответе нет данных", "InvalidPayload": "неизвестный формат",
                    "ValueError": "ответ отклонён", "Timeout": "тайм-аут", "ConnectionError": "нет связи"}
        status += " · " + ", ".join(f"{messages.get(k, k)} ({v})" for k, v in errors.items())
    if block:
        status += f" · пауза ({block})"
    views = []
    for card in cards:
        kickoff = fixture_kickoff_local(card)
        key = board_odds.identity(card, kickoff)
        views.append(board_odds.display_card(card, snapshots.get(key), current, kickoff))
    return views, snapshots, status


def _apply_board_prices(fixtures, views, snapshots, now):
    # Preserve the forecast inputs. Only newly covered market-only matches
    # need to enter the fixture list for the first time.
    extra = []
    for view in views:
        key = _dashboard_fixture_identity(view)
        fixture = fixtures.get(key)
        if not fixture:
            if view.get("_display_1x2"):
                extra.append(view)
            continue
        identity = board_odds.identity(fixture["card"], fixture["kickoff"])
        if identity != board_odds.identity(view, fixture_kickoff_local(view)):
            continue
        updated = _attach_visible_board_odds(fixture, snapshots.get(identity), now)
        fixtures[key] = {**updated, "price_card": view}
    for key, fixture in _focus_fixtures(extra, now).items():
        fixtures[key] = {**fixture, "refreshed": True}
    return dict(sorted(fixtures.items(), key=lambda item: item[1]["kickoff"]))


@st.fragment(run_every="5m")
def refresh_live_data():
    from ui.tabs.scanner import _runtime_secret, refresh_prematch_card

    now = datetime.now(app_timezone())
    key = _runtime_secret("sstats_api_key_input", "SSTATS_API_KEY", "sstats_api_key")
    if not key:
        st.session_state["_prematch_refresh_report"] = {"status": {"not_configured": 1}, "at": now.isoformat()}
        return
    lock, states = _market_refresh_state()
    if not lock.acquire(blocking=False):
        return
    refresh_board = False
    try:
        state = states.setdefault(sha256(key.encode()).hexdigest(), {"attempts": {}, "context_attempts": {}})
        if state.get("next_at", now) > now:
            if state.get("report"):
                st.session_state["_prematch_refresh_report"] = state["report"]
            revision = state.get("revision")
            if revision and revision != st.session_state.get("_prematch_board_revision"):
                st.session_state["_prematch_board_revision"] = revision
                st.rerun()
            return
        state["next_at"] = now + timedelta(minutes=5)
        cards = [card for card in (st.session_state.get("data") or {}).get("cards", []) if isinstance(card, dict)]
        for attempts_key in ("attempts", "context_attempts"):
            state[attempts_key] = {event: stamp for event, stamp in state[attempts_key].items()
                                   if now - stamp < timedelta(hours=4)}
        report = refresh_market_lines(ForecastLedger(DB_FILE), cards, key, state["attempts"], now=now)
        if PROVIDER_BLOCKS.intersection(report["status"]):
            state["next_at"] = now + timedelta(minutes=30)
        else:
            # Collect one extra team's match context per wave, even when the
            # user has another match open. Per-match backoff also applies here.
            due = []
            for card in cards:
                if not card.get("best_by_market"):
                    continue
                kickoff = fixture_kickoff_local(card)
                event_id = card.get("sstats_event_id") or card.get("sstats_game_id")
                if not kickoff or not event_id or not timedelta(0) < kickoff - now <= timedelta(minutes=75):
                    continue
                context = card.get("api_context") or {}
                if (context.get("lineup") or {}).get("is_confirmed") and context.get("injuries_is_confirmed"):
                    continue
                attempted = state["context_attempts"].get(str(event_id), now - timedelta(minutes=20))
                if now - attempted >= timedelta(minutes=20):
                    needs_odds_link = card.get("div") in TOP_FIVE_LEAGUES and not card.get("sstats_event_id")
                    due.append((not needs_odds_link, attempted, kickoff, str(event_id), card))
            if due:
                _, _, kickoff, event_id, card = min(due, key=lambda match: match[:4])
                state["context_attempts"][event_id] = now
                refresh_board = bool(refresh_prematch_card(card, kickoff, datetime.now(app_timezone())))
        state["report"] = st.session_state["_prematch_refresh_report"] = {**report, "at": now.isoformat()}
        if report["stored"]:
            state["revision"] = now
            st.session_state["_prematch_board_revision"] = now
            refresh_board = True
    except (OSError, sqlite3.Error, TypeError, ValueError):
        st.session_state["_prematch_refresh_report"] = {"status": {"storage_error": 1}, "at": now.isoformat()}
        return
    finally:
        lock.release()
    if refresh_board:
        st.rerun()


def _request_dashboard_scan():
    """Only an explicit click starts the scanner, once, on the next rerun."""
    st.session_state["scanner_horizon_days_v6"] = DEFAULT_SCAN_HORIZON_DAYS
    st.session_state["_scanner_autostart_next"] = True
    st.session_state["_pending_terminal_navigation_v16"] = "🏟 Сканер матчей"


@st.cache_data(ttl=120, max_entries=8, show_spinner=False)
def _public_schedule(day):
    results = []
    matches = espn_matches(1, start_date=day, preview=True, request_results=results)
    return matches, bool(results and all(results))


def _preview_schedule(cards, now, *, saved_only=False):
    """Offer fixtures without creating model results, odds or portfolio entries."""
    saved = []
    for card in cards:
        kickoff = fixture_kickoff_local(card, timezone_name=getattr(now.tzinfo, "key", None))
        if kickoff and kickoff > now:
            saved.append((kickoff, match_name(card), card.get("league") or card.get("div") or ""))
    if saved or saved_only:
        return sorted(saved), "Карточки последнего скана"
    try:
        snapshot = load_scan_schedule_snapshot()
        pending = schedule_preview_rows(snapshot, now=now)
        if pending:
            return [(kickoff, f"{row['home']} — {row['away']}", row["league"])
                    for kickoff, row in pending], "Сохранённое расписание"
    except (OSError, sqlite3.Error, TypeError, KeyError, ValueError):
        pass

    # Recheck kickoff after reading the cache. An old fixture must never return
    # to the upcoming list just because the cache is still valid.
    for offset in range(2):
        matches, ok = _public_schedule(now.date() + timedelta(days=offset))
        items = []
        for row in matches:
            kickoff = fixture_kickoff_local(row, timezone_name=getattr(now.tzinfo, "key", None))
            if kickoff and kickoff > now and (kickoff.date() - now.date()).days in (0, 1):
                items.append((kickoff, f"{row['HomeTeam']} — {row['AwayTeam']}", row.get("League") or ""))
        if items or not ok:
            return sorted(items), "ESPN" if items else None
    return [], "ESPN"


@st.fragment(run_every="5m")
def _schedule_preview(cards, *, saved_only=False):
    now = datetime.now(app_timezone())
    with st.spinner("Проверяю расписание…"):
        items, source = _preview_schedule(cards, now, saved_only=saved_only)
    if items:
        st.subheader(f"Ближайшие матчи · {len(items)}")
        st.caption(f"{source} · время {now:%Z} · расписание без прогнозов и ставок")
        st.dataframe([{"Начало": kickoff.strftime("%d.%m %H:%M"), "Матч": match,
                       "Турнир": league if league != "Soccer" else "—"}
                      for kickoff, match, league in items],
                     hide_index=True, width="stretch", height=min(460, 40 + 36 * len(items)))
    elif saved_only:
        st.caption("Все игры этой группы уже начались.")
    elif source:
        st.info("В ближайшем расписании ESPN пока нет игр с подтверждённым временем начала.")
    else:
        st.warning("Не удалось получить расписание ESPN. Сканер также проверит другие источники.")


@st.cache_resource(max_entries=1, show_spinner=False)
def _form_history(db_path, digest, day, results):
    # The cache key changes on import, restore or local midnight.
    from storage.user_datasets import iter_user_dataset
    from model.team_form import build_form

    rows = iter_user_dataset("custom_historical_match_rows", db_path=db_path, expected_digest=digest)
    return build_form(rows, day, results)


def _form_predictions(games, now, ledger_rows):
    if not games:
        return []
    try:
        from model.team_form import predict_form, recent_results
        with sqlite3.connect(DB_FILE) as conn:
            row = conn.execute("SELECT sha256 FROM user_datasets WHERE dataset_key=?",
                               ("custom_historical_match_rows",)).fetchone()
        if row:
            history = _form_history(DB_FILE, row[0], now.date(), tuple(recent_results(ledger_rows, now)))
            return predict_form(history, games, now.date())
    except (sqlite3.Error, OSError, TypeError, KeyError, ValueError, OverflowError):
        # The independent estimate is optional. Leave the primary board usable.
        pass
    return [None] * len(games)


def _attach_form(fixture, estimate, now):
    from model.team_form import VERSION

    card = fixture["card"]
    if estimate:
        fixture.update(form_v1=estimate, form_source="archive")
        return
    ready = _observed_time(card.get("model_forecast_at"))
    if (card.get("seasonal_form_version") == VERSION and ready
            and ready <= now < fixture["kickoff"] and not card.get("model_history_stale")
            and card.get("model_support_status") == "team_supported"):
        fallback = _valid_probabilities(card.get("seasonal_form"))
        if fallback:
            fixture.update(form_v1=fallback, form_source="seasonal")


def _form_preview(now, ledger_rows=()):
    try:
        snapshot = load_scan_schedule_snapshot()
        pending = schedule_preview_rows(snapshot, now=now)
    except (sqlite3.Error, OSError, KeyError, TypeError, ValueError):
        return
    _render_form_preview(pending, now, ledger_rows)


def _render_form_preview(pending, now, ledger_rows):
    games = [(kickoff.date(), row.get("div"), row.get("league"), row.get("home"), row.get("away"))
             for kickoff, row in pending]
    probabilities = _form_predictions(games, now, ledger_rows)
    ready = datetime.now(now.tzinfo)
    rows = [
        {"Начало": kickoff.strftime("%d.%m %H:%M"), "Матч": f"{row['home']} — {row['away']}",
         "Турнир": row.get("league"), "Прогноз": OUTCOME_LABELS[max(p, key=p.get)],
         **{label: f"{p[key]:.1%}" for key, label in OUTCOME_LABELS.items()}}
        for (kickoff, row), p in zip(pending, probabilities) if p and kickoff > ready
    ]
    if rows:
        st.subheader(f"Прогноз по форме команд · {len(rows)} из {len(pending)}")
        st.caption(f"Предварительный расчёт на {ready:%d.%m %H:%M} по сохранённому расписанию. "
                   "Без котировок, записи в основной журнал и добавления ставок.")
        st.dataframe(rows, hide_index=True, width="stretch", height=min(460, 40 + 36 * len(rows)))


def _show_board_accuracy(ledger, now):
    try:
        base, shown = compare_board(ledger, ["base", "display"], now=now)
        if shown["n"]:
            st.caption(f"Первый показ на карточках · {shown['accuracy']:.2%} верно. "
                       f"Базовая модель на тех же {shown['n']} матчах · {base['accuracy']:.2%}. "
                       "В сводке выше учтён весь журнал базовой модели.")
        shown, form, mix = compare_board(ledger, ["display", "form_v1", "form_mix_v1"], now=now)
        if mix["observed"]:
            status = (f"Первый показ «Формы» · записано до начала {mix['observed']} · "
                      f"подтверждено результатов {mix['n']}")
            if mix["n"]:
                status += (f" · карточки {shown['accuracy']:.2%} · форма {form['accuracy']:.2%} · "
                           f"форма с базовой моделью {mix['accuracy']:.2%}")
            st.caption(status)
    except (sqlite3.Error, OSError, ValueError, TypeError):
        st.caption("Сравнение с первым показом временно недоступно.")


def _empty_dashboard(data, cards, now, ledger_rows=()):
    counts = dashboard_schedule_diagnostics(cards, now=now)
    if dashboard_needs_fresh_schedule(counts):
        st.info(f"Все матчи прошлого скана уже начались или завершились. Всего в скане — {counts['total']}.")
    elif counts["total"]:
        st.info(f"В скане {counts['total']} матчей. Уже начались — {counts['already_started']}, "
                f"без времени начала — {counts['missing_kickoff']}, впереди без прогноза — {counts['in_period']}.")
    else:
        st.info("Сохранённых прогнозов на ближайшие матчи пока нет.")
    completed = _observed_time((data.get("scan_meta") or {}).get("scan_completed_at"))
    if completed and not data.get("scan_failure"):
        st.caption(f"Последнее обновление прогноза · {completed.astimezone(now.tzinfo):%d.%m.%Y %H:%M %Z}")
    st.button("Обновить матчи и прогнозы", key="mc_scan_now", type="primary",
              on_click=_request_dashboard_scan, disabled=bool(st.session_state.get("_scan_in_progress")))
    st.caption(f"Скан на {DEFAULT_SCAN_HORIZON_DAYS} дня с настроенными API. Автодобавление в портфель отключено.")
    _form_preview(now, ledger_rows)
    _schedule_preview(cards)


def _render_match_other_markets(fixture, now):
    """Show independent secondary-model estimates in the analyst view only."""
    from model.market_observation import LABELS, observations
    card = fixture.get("price_card") or fixture.get("card") or {}
    estimates = observations(card, recorded_at=now)
    with st.expander("Другие события этого матча · модельные оценки"):
        if not estimates:
            st.caption("Недостаточно проверенной истории для дополнительных рынков.")
            return
        body = []
        for r in estimates:
            family, pick, probability, odds = r[3], r[6], r[7], r[8]
            body.append(f"<tr><td>{esc(LABELS[family])}</td><td>{esc(pick)}</td>"
                        f"<td>{probability:.1%}</td>"
                        f"<td>{odds:.2f} · {esc(r[10])}</td></tr>" if odds is not None else
                        f"<tr><td>{esc(LABELS[family])}</td><td>{esc(pick)}</td>"
                        f"<td>{probability:.1%}</td><td>—</td></tr>")
        st.html("<div class='neo-table-scroll'><table class='neo-match-table'>"
                "<thead><tr><th>Рынок</th><th>Модельный исход</th>"
                "<th>Вероятность</th><th>Свежая котировка</th></tr></thead>"
                "<tbody>"+"".join(body)+"</tbody></table></div>")
        st.caption("Независимые оценочные вероятности. Достоверная точность проверяется "
                   "отдельно по завершённым матчам; это не рекомендация к ставке.")


MARKET_TABS = {
    "winner": "Исходы 1X2", "goals": "Тоталы", "btts": "Обе забьют",
    "handicap": "Форы", "corners": "Угловые", "cards": "Карточки",
}


def _secondary_market_groups(cards, now, *, best_only=False):
    """Separate evidence-based estimates from approved, current market selections."""
    from model.market_observation import FAMILIES, PRICE_FIELDS, observations
    groups = {family: {} for family in FAMILIES}
    for card in cards:
        kickoff = fixture_kickoff_local(card)
        if kickoff is None or kickoff <= now:
            continue
        if best_only:
            if not card.get("best_by_market"):
                continue
            for event in dashboard_all_market_candidates([card]):
                family, pick = event.get("family"), event.get("pick")
                if family not in groups or not event.get("value_verified"):
                    continue
                price_field, source_field = PRICE_FIELDS[family]
                price = num((card.get(price_field) or {}).get(pick))
                source = (card.get("market_odds_source_by_pick") or {}).get(pick) or card.get(source_field)
                bookmaker = (card.get("bookmaker_by_pick") or {}).get(pick)
                if (price is None or price != num(event.get("odds"))
                        or price < max(BEST_BOARD_MIN_ODDS, MIN_BET_ODDS)
                        or not is_sstats_market_source(source) or not bookmaker
                        or not fresh_card_price(card, pick, now)):
                    continue
                key = event["fixture_id"]
                previous = groups[family].get(key)
                if previous is None or event["probability"] > previous["probability"]:
                    groups[family][key] = event
        else:
            for row in observations(card, recorded_at=now):
                fixture, _, _, family, model_at, _, pick, probability, odds = row[:9]
                item = {"fixture_id": fixture, "family": family, "pick": pick,
                        "probability": probability, "odds": odds, "model_at": model_at,
                        "bookmaker": row[10], "quote_at": row[9],
                        "date": kickoff.astimezone(now.tzinfo).strftime("%d.%m %H:%M"),
                        "league": card.get("league") or card.get("div") or "—",
                        "match": match_name(card)}
                previous = groups[family].get(fixture)
                if previous is None or model_at > previous["model_at"]:
                    groups[family][fixture] = item
    return {family: sorted(items.values(), key=lambda event:
            (-event["probability"], event["date"], event["match"]))
            for family, items in groups.items()}


def _quote_time(stamp, now):
    received = _observed_time(stamp)
    return received.astimezone(now.tzinfo).strftime("%H:%M") if received else "—"


def _live_lines(cards, now):
    """Include actual alternative lines even if a model targets another total."""
    lines = {}
    counts = dict.fromkeys(MARKET_TABS, 0)
    for card in cards:
        kickoff = fixture_kickoff_local(card)
        if not kickoff or kickoff <= now:
            continue
        rows = []
        for family, label in MARKET_TABS.items():
            quotes = [q for q in _dashboard_market_quotes(card, family)
                      if q["bookmaker"] and is_sstats_market_source(q["source"])
                      and fresh_card_price(card, q["pick"], now)]
            times = card.get("odds_received_at_by_pick") or {}
            if family == "winner":
                prices = {q["pick"]: q["odds"] for q in quotes}
                books = {q["pick"]: q["bookmaker"] for q in quotes}
                if (proportional_devig(prices, MARKET_PICKS, bookmaker_by_pick=books) is None
                        or len({times.get(p) for p in MARKET_PICKS}) != 1
                        or not .85 <= sum(1 / v for v in prices.values()) <= 1.35):
                    continue
                quotes.sort(key=lambda q: MARKET_PICKS.index(q["pick"]))
            if quotes:
                counts[family] += 1
            for q in quotes:
                rows.append({"Рынок": label, "Исход": q["pick"], "Коэф.": q["odds"],
                             "Букмекер": q["bookmaker"], "Получено": _quote_time(times.get(q["pick"]), now)})
        if rows:
            key = _dashboard_fixture_identity(card)
            lines[key] = (kickoff, match_name(card), card.get("league") or "—", rows)
    return lines, counts


def _render_lines(cards, now):
    lines, counts = _live_lines(cards, now)
    st.caption("Матчей со свежей линией " + str(len(lines)) + " · " +
               " · ".join(f"{MARKET_TABS[k]} {v}" for k, v in counts.items()))
    if not lines:
        st.info("Свежих котировок с указанным букмекером пока нет.")
        return
    names = {key: f"{kickoff:%d.%m %H:%M} · {teams} · {league}" for key, (kickoff, teams, league, _) in
             sorted(lines.items(), key=lambda x: x[1][0])}
    selected = st.selectbox("Матч с коэффициентами", list(names), format_func=names.get, key="mc_price_game")
    st.dataframe(lines[selected][3], width="stretch", hide_index=True,
                 column_config={"Коэф.": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Линии на весь матч за последние 30 минут. У каждого исхода указан свой букмекер. "
               "Здесь доступны также линии без модельного прогноза.")


@st.fragment(run_every="30s")
def scanner_prices(cards):
    # The scanner's audited decisions continue to use only the saved scan.
    views, _, status = _board_prices(cards, datetime.now(app_timezone()), watch=False)
    if status:
        st.caption(status)
    _render_lines(views, datetime.now(app_timezone()))


def _render_market_navigation(cards, now, *, best_only, trials=None, ledger=None, ledger_rows=()):
    groups = _secondary_market_groups(cards, now, best_only=best_only)
    tabs = MARKET_TABS if best_only else {
        "winner": MARKET_TABS["winner"], "trial": "Отбор 1X2", **MARKET_TABS, "lines": "Все линии",
    }
    family = st.segmented_control(
        "Рынок", tuple(tabs), default="winner", required=True,
        key="mc_best_market" if best_only else "mc_match_market",
        format_func=lambda key: tabs[key] + (f" ({len(groups[key])})" if key in groups else ""),
    )
    if family == "winner":
        return False
    if family == "trial":
        if trials is None:
            st.warning("Новый журнал отбора временно недоступен.")
        else:
            if ledger:
                from model import trial_prices
                try:
                    trial_prices.enrich(ledger, trials, now)
                    st.caption(trial_prices.health(DB_FILE))
                except (sqlite3.Error, TypeError, KeyError, ValueError):
                    st.warning("Снимки линии временно недоступны.")
            selection_report.render(trials, now)
            if ledger:
                try:
                    selection_report.historical_report(ledger, ledger_rows, trials)
                except (sqlite3.Error, TypeError, ValueError, KeyError, ArithmeticError):
                    st.warning("Архивные коэффициенты временно недоступны.")
        return True
    if family == "lines":
        _render_lines(cards, now)
        return True
    events = groups[family]
    if best_only:
        st.caption("Только подтверждённые отбором события, с текущей точной котировкой. "
                   "Модельные оценки без подтверждения доступны в разделе «Матчи».")
        if family == "handicap":
            st.info("Форы: отдельная проверка ещё не подтверждена; проверенных событий пока нет.")
        else:
            st.html(all_market_candidates_html(events[:DASHBOARD_FORECAST_VISIBLE_LIMIT]))
    else:
        if st.toggle("Все коэффициенты рынка, включая другие линии", key=f"mc_all_prices_{family}"):
            lines, counts = _live_lines(cards, now)
            rows = [
                {"Начало": kickoff.strftime("%d.%m %H:%M"), "Матч": match, **quote, "Лига": league}
                for kickoff, match, league, quotes in sorted(lines.values(), key=lambda row: row[0])
                for quote in quotes if quote["Рынок"] == MARKET_TABS[family]
            ]
            st.caption(f"Матчей с ценами {counts[family]} · исходов {len(rows)} · полное время матча")
            if rows:
                st.dataframe(rows, hide_index=True, width="stretch",
                             column_config={"Коэф.": st.column_config.NumberColumn(format="%.2f")})
            else:
                st.info("У букмекеров пока нет свежей подтверждённой линии на этот рынок.")
            return True
        st.caption("Предматчевые оценки модели по всему горизонту скана. "
                   "Вероятность не является измеренной точностью. — означает, что свежей точной котировки нет. "
                   "Это аналитика, не рекомендации к ставке.")
        if events:
            priced = [r for r in events if r["odds"] is not None]
            only = st.checkbox(f"Только с коэффициентом ({len(priced)} из {len(events)})",
                               key=f"mc_priced_{family}")
            events = priced if only else events
            if not events:
                st.info("На точную линию прогноза цены нет. Другие варианты доступны во вкладке «Все линии».")
                return True
            st.dataframe([{"Время": r["date"], "Матч": r["match"],
                           "Исход": r["pick"], "Вероятность": r["probability"],
                           "Свежий коэф.": r["odds"], "Букмекер": r["bookmaker"] or "—",
                           "Получено": _quote_time(r["quote_at"], now), "Лига": r["league"]} for r in events],
                         hide_index=True, width="stretch",
                         column_config={"Вероятность": st.column_config.NumberColumn(format="percent"),
                                        "Свежий коэф.": st.column_config.NumberColumn(format="%.2f")})
        else:
            st.info("Нет ещё не начавшихся матчей с достаточной историей для этого рынка. "
                    "Данные обновятся при очередном скане.")
    return True


def _render_other_market_audit(cards, ledger_rows, now, *, best_only):
    """Expose the actual status of distinct markets, never fabricate a signal."""
    if best_only:
        return
    from model.market_observation import LABELS, report

    with st.expander("Тоталы, форы, угловые, карточки · независимая проверка"):
        try:
            records = report(DB_FILE, ledger_rows, now=now)
        except (sqlite3.Error, OSError, TypeError, ValueError):
            st.caption("Отдельный журнал рынков временно недоступен.")
            return
        st.caption("Фиксированные линии и первая запись до начала матча. "
                   "Строгий отбор — уверенность от 65%, свежая точная котировка от 1,50. "
                   "Это исследование, а не рекомендации или ставки.")
        if not any(r["observed"] for r in records):
            st.info("Новый журнал пуст. Первые наблюдения появятся после следующего скана.")
        else:
            body = []
            for r in records:
                hit_rate = f"{r['strict_hits']/r['strict_settled']:.1%}" if r["strict_settled"] else "—"
                interval = (
                    f"{r['strict_interval'][0]:.1%}–{r['strict_interval'][1]:.1%}"
                    if r["strict_interval"] else "—"
                )
                body.append(
                    f"<tr><td>{esc(LABELS[r['family']])}</td><td>{r['observed']}</td>"
                    f"<td>{r['hits']}/{r['settled']}</td><td>{r['strict']}</td>"
                    f"<td>{r['strict_hits']}/{r['strict_settled']}</td>"
                    f"<td>{hit_rate}</td><td>{r['strict_days']}</td><td>{interval}</td></tr>"
                )
            st.html("<div class='neo-table-scroll'><table class='neo-match-table'>"
                    "<thead><tr><th>Рынок</th><th>Наблюдений</th><th>Верно/FT</th>"
                    "<th>Строгих</th><th>Верно/FT строгих</th>"
                    "<th>Точность</th><th>Дней</th><th>95% интервал</th></tr></thead>"
                    "<tbody>" + "".join(body) + "</tbody></table></div>")
        st.caption("До 200 завершённых строгих наблюдений за 20 игровых дней "
                   "устойчивые 70% не оцениваются. Неполные результаты не засчитываются.")


def render(matrix_n=12, *, best_only=False):
    data = st.session_state.get("data") or {}
    cards = [card for card in (data.get("cards") or []) if isinstance(card, dict)]
    now = datetime.now(app_timezone())
    ledger = None
    ledger_rows, updates = [], {}
    try:
        ledger = ForecastLedger(DB_FILE)
        ledger_rows = ledger.rows(model_version=f"main-model-v{APP_VERSION}")
        updates = recent_refreshes(ledger, now)
    except (OSError, TypeError, ValueError, sqlite3.Error):
        pass
    views, snapshots, price_status = _board_prices(cards, now)
    now = datetime.now(app_timezone())
    fixtures = _focus_fixtures(cards, now, updates)
    if snapshots:
        fixtures = _apply_board_prices(fixtures, views, snapshots, now)
    refresh_quote_expires = min((item["rank"][0] + QUOTE_MAX_AGE for item in updates.values()), default=None)

    st.html(Path(__file__).with_name("dashboard_overview.css"))
    title = "Лучшие прогнозы" if best_only else "Матчи и прогнозы"
    st.html(f"<header class='mc-dashboard-title'><h1>{title}</h1></header>")
    trials = None
    if ledger and ledger_rows:
        try:
            selection_journal.record(ledger, views, rows=ledger_rows, updates=updates)
            now = datetime.now(app_timezone())
            if not best_only:
                trials = selection_journal.decisions(ledger, ledger_rows, now=now)
        except (sqlite3.Error, TypeError, ValueError, KeyError, ArithmeticError):
            st.warning("Проверка отбора 1X2 временно недоступна. Базовые прогнозы сохранены.")
    if not best_only:
        st.html(_overview_metrics(ledger_rows, now))
        if ledger and ledger_rows:
            selection_report.baseline_summary(ledger_rows, now)
            _show_board_accuracy(ledger, now)
    _render_other_market_audit(cards, ledger_rows, now, best_only=best_only)
    scan_failure = data.get("scan_failure")
    if isinstance(scan_failure, dict):
        st.warning(str(scan_failure.get("message") or "Последний скан прерван."))
        previous = _observed_time((data.get("scan_meta") or {}).get("scan_completed_at"))
        if previous:
            st.caption(f"Показаны данные от {previous.astimezone(now.tzinfo):%d.%m.%Y %H:%M %Z}")
    if price_status:
        st.caption(price_status)
    if _render_market_navigation(cards if best_only else views, now, best_only=best_only,
                                 trials=trials, ledger=ledger, ledger_rows=ledger_rows):
        return
    if fixtures:
        games = [(f["kickoff"].date(), c.get("div"), c.get("league"), c.get("home_team"), c.get("away_team"))
                 for f in fixtures.values() for c in [f["card"]]]
        for fixture, p in zip(fixtures.values(), _form_predictions(games, now, ledger_rows)):
            _attach_form(fixture, p, now)
        now = datetime.now(app_timezone())
        fixtures = {key: f for key, f in fixtures.items() if f["kickoff"] > now}
    if fixtures:
        _render_schedule(fixtures, ledger_rows, now, refresh_quote_expires, best_only=best_only)
        if not best_only:
            upcoming = [card for card in cards if _dashboard_fixture_identity(card) not in fixtures
                        and (kickoff := fixture_kickoff_local(card)) and kickoff > now]
            if upcoming:
                with st.expander(f"Без основного прогноза · {len(upcoming)}"):
                    pending = [
                        (fixture_kickoff_local(card), {"home": card["home_team"], "away": card["away_team"],
                                                       "league": card.get("league"), "div": card.get("div")})
                        for card in upcoming if card.get("home_team") and card.get("away_team")
                    ]
                    _render_form_preview(pending, now, ledger_rows)
                    _schedule_preview(upcoming, saved_only=True)
    elif best_only:
        st.info("Пока нет текущих проверенных прогнозов для этой витрины. "
                "Предварительные оценки без котировок доступны в разделе «Матчи».")
    else:
        _empty_dashboard(data, cards, now, ledger_rows)


def _best_board_price_ok(fixture):
    """Price floor only for the exact displayed outcome, never another pick."""
    forecast = fixture.get("forecast") or {}
    if not forecast:
        return False
    pick = max(forecast, key=forecast.get)
    quote = (fixture.get("quotes") or {}).get(pick) or {}
    price = num(quote.get("odds"))
    return bool(price is not None and BEST_BOARD_MIN_ODDS <= price <= 100
                and is_sstats_market_source(quote.get("source"))
                and pick in fixture.get("fresh_quote_picks", ()))


def _render_schedule(fixtures, ledger_rows, now, refresh_quote_expires, *, best_only=False):
    value_signals = _board_value_signals(fixtures, now)
    preferred = {key: _preferred_board_forecast(fixture, now) for key, fixture in fixtures.items()}
    today, tomorrow = {}, {}
    next_day = now.date() + timedelta(days=1)
    for key, fixture in preferred.items():
        day = fixture["kickoff"].astimezone(now.tzinfo).date()
        if day == now.date():
            today[key] = fixture
        elif day == next_day:
            tomorrow[key] = fixture
    selection = {key: fixture for key, fixture in preferred.items() if fixture["selection_summary"]}
    selection = dict(sorted(selection.items(), key=lambda item: (
        item[1]["kickoff"].astimezone(now.tzinfo).date(),
        -max(item[1]["verified_forecast"].values()),
        item[1]["kickoff"],
    )))
    selection_expires_at = min((fixture["verified_until"] for fixture in preferred.values()
                                if fixture["verified_until"]), default=None)
    market_top = {
        key: fixture for key, fixture in preferred.items()
        if fixture["verified_forecast"] and max(fixture["verified_forecast"].values()) >= TOP_MARKET_PROBABILITY
    }
    top = {}
    for key, fixture in fixtures.items():
        raw = fixture.get("model_for_audit")
        if not raw or not is_strong_model_1x2(fixture["card"]) or max(raw.values()) < STRONG_FORECAST_MIN_PROB:
            continue
        top[key] = {
            **fixture, "forecast": {OUTCOME_LABELS[k]: raw[k] for k in OUTCOMES},
            "market_only": False, "display_source": "base", "forecast_model_weight": None,
            "context_adjusted": False, "context_model_used": None,
            "calculated_at": _observed_time(fixture["card"].get("model_forecast_at")),
        }
    top = dict(sorted(top.items(), key=lambda pair: -max(pair[1]["forecast"].values())))
    agreement_label = "Согласие 65%+"
    agreement = {
        key: item for key, item in preferred.items()
        if item.get("display_source") == "paired"
        and agreed_favorite(item["model_for_audit"], item["card"].get("joint_poisson_forecast"))
    }
    agreement = dict(sorted(agreement.items(), key=lambda pair: -max(pair[1]["forecast"].values())))
    ranked = {
        agreement_label: agreement,
        "Топ": top, TOP_MARKET_LABEL: market_top, SELECTION_LABEL: selection,
        "Value 1X2": {key: fixtures[key] for key in value_signals},
    }
    if best_only:
        ranked = {name: {key: item for key, item in ranked[name].items() if _best_board_price_ok(item)}
                  for name in (agreement_label, "Топ", "Value 1X2")}
        st.caption(f"Только проверенные свежие коэффициенты от {BEST_BOARD_MIN_ODDS:.2f} на показанный исход.")
    categories = ranked if best_only else {
        "Сегодня": today, "Завтра": tomorrow,
        "С коэффициентами": {key: fixture for key, fixture in preferred.items() if fixture.get("fresh_quote_picks")},
        **ranked, "Все": preferred,
    }
    default = next((name for name, items in ranked.items() if items), "Топ") if best_only else (
        "Сегодня" if today else "Все"
    )
    with st.container(key="mc_workspace"):
        match_list, details = st.columns(2, gap="small")
        with match_list, st.container(key="mc_board_list", border=True):
            st.html("<h2 class='mc-board-title'>Расписание</h2>")
            category = st.segmented_control(
                "Группа матчей", tuple(categories), default=default,
                required=True, key="mc_best_filter" if best_only else "mc_match_filter", label_visibility="collapsed",
                format_func=lambda label: f"{'Топ модели' if label == 'Топ' else label} ({len(categories[label])})",
            )
            query = st.text_input(
                "Поиск по команде", key="mc_match_search", type="search",
                placeholder="Поиск по команде", icon=":material/search:",
                label_visibility="collapsed", live=True,
            )
            visible = _search_fixtures(categories[category], query)
            shown_signals = {
                key: item for key, item in value_signals.items() if key in visible
                and not visible[key]["market_only"]
                and item["pick"] == max(visible[key]["forecast"], key=visible[key]["forecast"].get)
                and (visible[key]["quotes"].get(item["pick"]) or {}).get("odds") == item["odds"]
            }
            if category == "Value 1X2":
                shown_signals = {key: value_signals[key] for key in visible}
            if category == agreement_label:
                st.caption("Базовая модель и Пуассон выбрали один исход. У каждой модели от 60%, "
                           "в среднем от 65%. Это порог отбора, а не гарантия попадания.")
                try:
                    other = ForecastLedger(DB_FILE).rows(model_version=JOINT_POISSON_VERSION, settled_only=True)
                    hits, selected_count, total = agreement_summary(ledger_rows, other, now)
                    if total and selected_count:
                        st.caption(
                            f"Проверка правила на истории · {hits} из {selected_count} верно "
                            f"({hits / selected_count:.1%}). Отобрано {selected_count} из {total} пар "
                            f"({selected_count / total:.1%}). Включены все пары до фильтров показа."
                        )
                except (OSError, sqlite3.Error):
                    st.caption("История сравнений временно недоступна.")
            elif category == SELECTION_LABEL:
                st.caption("Пять ведущих лиг · свежая линия без маржи от 75%")
                if not selection:
                    st.info("Сейчас нет проверенных линий с вероятностью от 75%.")
                    return
            elif category == "Топ":
                st.caption(f"Базовая модель от {STRONG_FORECAST_MIN_PROB:.0%} · подтверждена история обеих команд")
            elif category == TOP_MARKET_LABEL:
                st.caption("Фавориты по свежей линии одного букмекера без маржи · пять ведущих лиг")
            elif category == "С коэффициентами":
                st.caption("Коэффициент выбранного исхода рядом с прогнозом. Полная линия — в карточке матча.")
            elif category == "Сегодня" and not today:
                st.info(f"На {now:%d.%m} в расписании больше нет предстоящих матчей с прогнозом. Ближайшие игры есть в разделе «Все».")
                return
            if not visible:
                st.info("В этой группе нет матчей по запросу." if query else "В этой группе пока нет матчей.")
                return
            selected = _select_board_match(
                visible, shown_signals, now,
            )
            try:
                record_board(ForecastLedger(DB_FILE), visible)
            except (OSError, sqlite3.Error):
                st.warning("Не удалось сохранить показанные прогнозы для сравнения.")
        with details:
            first_visible_kickoff = min(fixture["kickoff"] for fixture in visible.values())
            signal_expiry = min((
                visible[key]["quote_at"] + QUOTE_MAX_AGE for key in shown_signals if visible[key]["quote_at"]
            ), default=None)
            price_expiry = min((f["price_expires"] for f in visible.values()
                                if f.get("price_expires")), default=None)
            board_refresh_at = min(filter(None, (
                price_expiry, first_visible_kickoff, selection_expires_at, refresh_quote_expires, signal_expiry,
            )), default=None)
            _render_live_match(visible[selected], ledger_rows, shown_signals.get(selected), board_refresh_at)
            if not best_only:
                _render_match_other_markets(visible[selected], now)
