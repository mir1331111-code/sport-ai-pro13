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
from storage.sqlite_session import sqlite_session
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
from ui import selection_report, comparison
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



from ui.tabs.dashboard_metrics import (
    OUTCOMES, OUTCOME_LABELS, _ai_comparison_html, _backup_panel, _forecast_metrics,
    _forecast_rejection_reason, _grok_panel, _history_panel, _https_image_url, _kpi,
    _ledger_snapshot, _match_table_row, _probability_health_note, _provider_is_grok,
    _quality_panel, _reliability_svg, _rolling_series, _sparkline_svg, _team_badge_html,
    ai_provider_label, context_summary, dashboard_bet_approved, esc, favorite, has_prices,
    match_name, num
)
from ui.tabs.dashboard_recommendations import (
    STRONG_EVENT_MIN_EDGE, STRONG_EVENT_MIN_EV, _DASHBOARD_FAMILIES, _DASHBOARD_FAMILY_LABELS,
    _DASHBOARD_STATUS_HINTS, _DASHBOARD_STATUS_LABELS, _DASHBOARD_STATUS_PRIORITY,
    _dashboard_ai_details, _dashboard_fixture_html, _dashboard_fixture_identity,
    _dashboard_latest_ai_status, _dashboard_market_quotes, _dashboard_real_1x2_quotes,
    all_market_candidates_html, best_matches_html, dashboard_all_market_candidates,
    dashboard_model_coverage_diagnostics, dashboard_needs_fresh_schedule,
    dashboard_primary_statuses_to_render, dashboard_recommendation_groups,
    dashboard_schedule_diagnostics, dashboard_strong_events, dashboard_unique_fixture_count,
    recommendation_group_html, strong_events_html
)
from ui.tabs.dashboard_overview import (
    _board_ai_pick, _daily_model_accuracy, _forecast_times, _missing_market_quotes,
    _overview_context, _overview_goals, _overview_history, _overview_market, _overview_match,
    _overview_metrics, _overview_panel, _overview_reliability
)

DASHBOARD_PERIOD_OPTIONS = (
    "Сегодня",
    "Ближайшие 24 часа",
    "Весь горизонт сканирования",
)
DASHBOARD_DEFAULT_PERIOD = "Весь горизонт сканирования"
DASHBOARD_FORECAST_VISIBLE_LIMIT = 50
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
                         "context": "Контекст", "blend": "Смесь", "base": "База при записи" if fixture.get("frozen_base") else "Модель"}[display_source(fixture)],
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


def _select_board_match(fixtures, value_signals, now, *, rows=None):
    keys = list(fixtures)
    previous = st.session_state.get("mc_selected_fixture")
    default_row = keys.index(previous) if previous in fixtures else 0
    # Row positions are scoped to this exact list. Kickoff, filters or a new
    # scan can remove rows without redirecting the selection to another match.
    list_id = sha256(json.dumps(keys).encode()).hexdigest()[:16]
    event = st.dataframe(
        rows if rows is not None else _board_rows(fixtures, value_signals, now),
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
    if not st.session_state.get("_guest_mode"):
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
        with sqlite_session(DB_FILE) as conn:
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
            st.caption(f"Первая запись в полной таблице матчей · {shown['accuracy']:.2%} верно. "
                       f"Базовая модель на тех же {shown['n']} матчах · {base['accuracy']:.2%}. "
                       "В сводке выше учтён весь журнал базовой модели.")
        shown, form, mix = compare_board(ledger, ["display", "form_v1", "form_mix_v1"], now=now)
        if mix["observed"]:
            status = (f"«Форма» в полной таблице · записано до начала {mix['observed']} · "
                      f"подтверждено результатов {mix['n']}")
            if mix["n"]:
                status += (f" · карточки {shown['accuracy']:.2%} · форма {form['accuracy']:.2%} · "
                           f"форма с базовой моделью {mix['accuracy']:.2%}")
            st.caption(status)
    except (sqlite3.Error, OSError, ValueError, TypeError):
        st.caption("Сравнение с первой записью временно недоступно.")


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
    if st.session_state.get("_guest_mode"):
        return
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
        label_visibility="collapsed", format_func=lambda key: tabs[key] + (f" ({len(groups[key])})" if key in groups else ""),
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
    title = "Лучшие прогнозы" if best_only else "Сравнение прогнозов"
    st.html(f"<header class='mc-dashboard-title' aria-label='Матчи и прогнозы'><h1>{title}</h1>"
            f"<time>{now:%d.%m.%Y · %H:%M %Z}</time></header>")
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
        metrics = _forecast_metrics(ledger_rows, now=now)
        if metrics["n"]:
            st.caption(f"Базовая модель 1X2 · за всё время · точность {metrics['accuracy']:.1%} "
                       f"· подтверждено матчей {metrics['n']} · Brier {metrics['brier']:.3f}")
        with st.expander("Статистика прогнозов и качество данных"):
            st.html(_overview_metrics(ledger_rows, now, metrics=metrics))
            if ledger and ledger_rows:
                selection_report.baseline_summary(ledger_rows, now)
                _show_board_accuracy(ledger, now)
            _render_other_market_audit(cards, ledger_rows, now, best_only=False)
            if price_status:
                st.caption(price_status)
    scan_failure = data.get("scan_failure")
    if isinstance(scan_failure, dict):
        st.warning(str(scan_failure.get("message") or "Последний скан прерван."))
        previous = _observed_time((data.get("scan_meta") or {}).get("scan_completed_at"))
        if previous:
            st.caption(f"Показаны данные от {previous.astimezone(now.tzinfo):%d.%m.%Y %H:%M %Z}")
    if price_status and best_only:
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


@st.dialog("Разбор матча", width="large")
def _match_dialog(fixture, ledger_rows, signal, best_only):
    now = datetime.now(app_timezone())
    if fixture["kickoff"] <= now or (fixture.get("price_expires") and fixture["price_expires"] <= now):
        st.info("Данные изменились. Закройте окно и обновите список.")
        return
    st.html(_overview_match(fixture, ledger_rows, signal))
    if not best_only:
        _render_match_other_markets(fixture, now)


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
        selection_report.BASE_GROUP: selection_report.confident_forecasts(fixtures, ledger_rows, now),
        "С коэффициентами": {key: fixture for key, fixture in preferred.items() if fixture.get("fresh_quote_picks")},
        **ranked, "Все": preferred,
    }
    default = next((name for name, items in ranked.items() if items), "Топ") if best_only else (
        "Сегодня" if today else "Все"
    )
    with st.container(key="mc_workspace"):
        with st.container(key="mc_board_list", gap="small"):
            filter_key = "mc_best_filter" if best_only else "mc_match_filter"
            active = st.session_state.get(filter_key) or default
            with st.container(horizontal=True, gap="small", key="comparison_search", vertical_alignment="center"):
                with st.popover(active, icon=":material/tune:", width="content"):
                    st.html(f"<h2 class='mc-board-title'>Расписание · {len(preferred)}</h2>")
                    category = st.segmented_control(
                        "Группа матчей", tuple(categories), default=default,
                        required=True, key=filter_key, label_visibility="collapsed",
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
            if category == selection_report.BASE_GROUP:
                st.caption("Первый прогноз из журнала 1X2 на все дни скана. Коэффициенты текущие. "
                           "Фильтр по вероятности не проверяет прибыльность.")
                selection_report.baseline_summary(ledger_rows, now)
                shown_signals = {}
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
            rows = _board_rows(visible, shown_signals, now)
            requested = comparison.render(visible, rows, now, best_only)
            if requested is not None:
                _match_dialog(visible[requested], ledger_rows, shown_signals.get(requested), best_only)
            with st.expander("Подробная таблица · все коэффициенты и прогнозы ИИ"):
                selected = _select_board_match(visible, shown_signals, now, rows=rows)
            try:
                if category != selection_report.BASE_GROUP:
                    record_board(ForecastLedger(DB_FILE), visible)
            except (OSError, sqlite3.Error):
                st.warning("Не удалось сохранить показанные прогнозы для сравнения.")
        with st.expander("Анализ выбранной строки таблицы"):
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
