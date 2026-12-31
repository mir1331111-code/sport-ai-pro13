"""ui/tabs/scanner.py — Сканер с ручным вводом кэфов."""
from __future__ import annotations
import os
import re
import csv
import io
import html
import math
import time
import copy
from collections import Counter
import uuid
import sqlite3
from datetime import datetime, timedelta, timezone

import streamlit as st
from ui import scan_runtime

from config import (
    APP_VERSION, APP_BUILD_ID, LLM_PROVIDERS, DEFAULT_SCAN_HORIZON_DAYS, MAX_SCAN_HORIZON_DAYS,
    DIV_NAMES, DB_FILE,
    STRONG_FORECAST_MIN_PROB, MIN_RECOMMENDED_MATCHES,
    MAX_RECOMMENDED_MATCHES, MIN_FAVORITE_HISTORY, llm_provider_key_config, normalize_llm_provider,
)
from storage import maintenance, usage
from functools import partial as bind
from storage import user_datasets
from storage.secret_store import load_local_secrets
from storage.scan_state import (
    load_scan_schedule_snapshot, publish_scan_results, save_scan_schedule, schedule_preview_rows,
)
from model.scan_ledger import COMPLETED_SCAN_DETAILS_LIMIT, ScanLedger
from data.sources import (fdorg_matches,
                          parse_date, tsdb_matches, espn_matches,
                          sstats_upcoming_matches, sstats_historical_matches_for_fixtures,
                          sstats_odds_fixture,
                          footballapi_xg_history, team_badge_url_by_id)
from data.fixture_merge import enforce_sstats_market_card, is_sstats_market_source
from data.scan_schedule import ScheduleUnavailable, load_scan_schedule, _scan_fixture_window
from betting.scan_recommendations import (
    _is_actionable_recommendation, _qualified_bet_cards, _portfolio_auto_recommendation,
    _secondary_market_gate_passed, _recheck_value_after_priority_context, portfolio_candidates,
    AUTO_PORTFOLIO_MIN_PROB,
)
from data.prematch_context import context_fixture_row, enrich_match_context, has_match_context
from data.team_names import normalize_team
from data.fixture_time import app_timezone, fixture_kickoff_local
from data.context_data import (
    fixture_row_key,
)
from data.context_history import parse_context_csv
from data.history_import import parse_historical_matches_csv
from model.context_model import (
    assess_context_quality, context_probabilities, walk_forward_context_ablation,
)
from model.forecast_ledger import ForecastLedger
from model.prematch_challenger import challenger_forecast
from model.team_ratings import VERSION as RATING_VERSION
from model.scan_prediction import (
    comparison_models, latest_league_dates, predict_fixture, rating_prediction, stale_history,
)
from model.prematch_refresh import active_value_cards
from model.learning_service import production_forecast_learning
from model.market_models import (
    asian_handicap_probabilities,
    adjust_corners_for_game_state,
)
from storage.context_store import ContextStore
from model.market_forecasts import count_over_probability, is_half_line
from betting.verdict import build_verdict
from betting.best_picks import best_value_market, best_value_markets
from betting.ranking import (
    favorite_display, model_favorite, rank_best_fixtures,
    rank_model_favorites_with_minimum,
)
from betting.market_ranking import market_forecast_summary, rank_market_forecasts
from betting.event_shortlist import build_best_market_events, build_market_coverage
from betting.kelly import market_type
from betting.risk import (
    KELLY_FRACTION, MIN_BET_ODDS, MAX_MARKET_STAKE_PCT,
    MAX_MATCH_EXPOSURE_PCT, MAX_DAILY_EXPOSURE_PCT, size_bet,
)
from betting.market_consensus import QUOTE_MAX_AGE, fresh_card_price
from betting.market_math import proportional_devig
from data.sstats import sstats_timed_1x2
from llm.analyst import LLMRateLimitError
from llm.deep_analysis import (
    MAX_TOP_MATCHES, build_match_dossier, analyze_top_matches,
    analysis_with_market_percentages, format_top_match_opinion, merge_context_snapshots, saved_top_match_opinion,
    select_top_matches, top_match_shortlist_diagnostics, last_top_matches_status,
)
from model.independent_forecasts import (
    historical_features, historical_xg_features, record_independent_ai_forecasts,
    record_scan_forecasts, parse_llm_probabilities, build_ai_crosscheck,
    _fixture_identity as forecast_fixture_identity, _main_probabilities, _observed_time,
)
from ui.cards import (translate_team,
                      parse_card_date, day_label, render_fixture_header)
from ui.scanner_engine import _load_engine

from ui.tabs.scan_manual import (
    _print_log, _render_context_comparison, _render_manual_odds_block, _stat_market_lines
)
from ui.tabs.scan_helpers import (
    attach_team_badges,
    MARKET_FORECAST_DISPLAY_LIMIT, _attach_top_analysis, _backup_imported_archive,
    _checkpoint_scan, _download_saved_dataset, _failed_scan_state, _historical_rows_csv,
    _merge_sstats_historical_rows, _provider_api_key, _provider_display_name,
    _repeated_probability_vector_diagnostic, _runtime_int, _runtime_secret,
    _scan_snapshot_metadata, _show_schedule_preview, apply_prematch_context,
    refresh_prematch_card, render_ai_refresh
)
from ui.tabs.scan_results import render_results
from ui.tabs.scan_analysis import analyze_shortlist
from ui.tabs.scan_controls import render_controls


def render(min_prob, kelly_frac, matrix_n, min_edge=0.03):
    return render_controls(min_prob, kelly_frac, matrix_n, min_edge, _run_scan)


def _run_scan(D, days, min_prob, kelly_frac, matrix_n, min_edge, auto_add, schedule_preview, custom_historical_rows):
    """Run a requested scan independently of Streamlit control rendering."""
    state = scan_runtime.state()
    automatic = scan_runtime.scheduled()
    state["_scan_in_progress"] = True
    explicit_history_refresh = bool(
        state.pop("_scanner_force_history_refresh_next", False)
    )
    explicit_team_history_refresh = bool(
        state.pop("_scanner_team_history_refresh_next", False)
    )
    logs = []
    try:
        loader_ph = None if automatic else st.empty()
        log_ph = None if automatic else st.empty()

        def update_loader(text, pct, logs=None):
            if automatic:
                return
            loader_ph.markdown(
                f"<div class='nbr-loader'><div class='nbr-ring'></div>"
                f"<div class='nbr-text'><b>{html.escape(str(text))}</b>"
                f"<div class='nbr-bar'><div class='nbr-bar-fill' "
                f"style='width:{pct*100:.0f}%'></div></div></div></div>",
                unsafe_allow_html=True)
            if logs:
                log_ph.markdown(
                    "<div style='color:#8b93a7;font-size:.8rem;"
                    "background:rgba(10,14,24,.6);padding:10px;"
                    "border-radius:10px;max-height:180px;overflow-y:auto'>"
                    + "<br>".join(html.escape(str(line)) for line in logs[-12:]) + "</div>",
                    unsafe_allow_html=True)

        scan_timezone = app_timezone()
        scan_now = datetime.now(scan_timezone)
        scan_run_id = uuid.uuid4().hex
        today_date = scan_now.date()
        scan_ledger = ScanLedger(DB_FILE)
        scan_ledger.start_run(
            scan_run_id,
            started_at=scan_now.isoformat(),
            timezone_name=getattr(scan_timezone, "key", "UTC"),
            horizon_days=int(days),
            date_from=today_date.isoformat(),
            date_to_inclusive=(today_date + timedelta(days=int(days) - 1)).isoformat(),
        )
        state["_active_scan_run_id"] = scan_run_id
        saved_fixture_snapshots = 0
        logs = [
            f"📦 Сборка {APP_BUILD_ID} · " + (
                "ручной запуск полного market benchmark."
                if explicit_history_refresh else
                "обновление истории команд без market benchmark."
                if explicit_team_history_refresh else
                "обычный скан: полный market benchmark пропущен."
            ),
            (
                f"🕒 Окно текущего запуска: {today_date.isoformat()} — "
                f"{(today_date + timedelta(days=int(days) - 1)).isoformat()} · "
                f"часовой пояс {getattr(scan_timezone, 'key', str(scan_timezone))}."
            ),
        ]

        token = _runtime_secret("fdorg_token_input", "FDORG_TOKEN", "fdorg_token")
        sstats_key = _runtime_secret("sstats_api_key_input", "SSTATS_API_KEY", "sstats_api_key")
        footballapi_key = _runtime_secret(
            "footballapi_key_input", "FOOTBALLAPI_KEY", "footballapi_key"
        )
        schedule = load_scan_schedule(
            days, logs, scan_now=scan_now, sstats_key=sstats_key, fdorg_token=token,
            sstats_matches=sstats_upcoming_matches, tsdb_matches=tsdb_matches,
            espn_matches=espn_matches, fdorg_matches=fdorg_matches,
        )
        source_counts = schedule.source_counts
        unique_fixture_count = len(schedule.rows)
        scan_fixtures, date_filter_counts = _scan_fixture_window(schedule.rows, scan_now, days)
        rows = [row for row, *_ in scan_fixtures]
        schedule.require_coverage(rows)
        try:
            live_schedule = save_scan_schedule(scan_run_id, datetime.now(scan_timezone), scan_fixtures)
            if not automatic:
                _show_schedule_preview(schedule_preview, live_schedule)
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            logs.append(f"Расписание промежуточного этапа не сохранено: {type(exc).__name__}.")

        attach_team_badges(rows, logs, team_badge_url_by_id)

        # SStats rows carry their own game IDs and bookmaker prices. When SStats
        # is unavailable, public feeds are schedule-only and every price-like
        # field is stripped before the scanner can evaluate a market.

        logs.append(
            f"🔀 Объединение расписаний: получено {schedule.source_rows} строк, "
            f"после дедупликации {unique_fixture_count} уникальных матчей."
        )
        logs.append(f"📡 Матчи для анализа из футбольных источников: {len(rows)}")
        if not rows:
            logs.append("ℹ️ Подтверждённое расписание: в этом окне предстоящих матчей нет.")

        scan_divisions = list(dict.fromkeys(
            str(item.get("Div") or "").strip()
            for item in rows
            if isinstance(item, dict) and str(item.get("Div") or "").strip()
        ))
        # The current slate can contain new leagues or expired provider caches.
        # Neither invalidates a fitted model. Fetch training data only when the
        # operator asks for an update. _load_engine handles a genuine cold start.
        refresh_history = explicit_history_refresh or explicit_team_history_refresh
        footballapi_xg_rows = None
        if refresh_history:
            if explicit_history_refresh:
                logs.append(
                    "🔄 Запрошено полное обновление архивов и market benchmark: "
                    "обновляю сезонную историю, SStats, xG и затем пересчитаю walk-forward."
                )
                update_loader("📈 Обновляю исторические xG-данные...", 0.16, logs)
                footballapi_xg_rows = footballapi_xg_history(
                    footballapi_key, logs, force_refresh=True,
                )
            else:
                logs.append(
                    "📚 Запрошено адресное обновление истории команд текущих лиг. "
                    "Рыночная проверка запускается отдельной кнопкой."
                )

            history_league_limit = _runtime_int(
                "sstats_history_max_leagues", "SSTATS_HISTORY_MAX_LEAGUES",
                default=30, minimum=1,
            )
            update_loader("📚 Обновляю архивы завершённых матчей SStats текущих лиг...", 0.18, logs)
            sstats_history_rows = []
            if sstats_key and rows:
                try:
                    # sstats_historical_matches_for_fixtures resolves missing IDs
                    # from the exact Leagues catalogue before applying this limit.
                    # Do not cap it by the IDs present in the initial fixture payload.
                    sstats_history_rows = sstats_historical_matches_for_fixtures(
                        rows, sstats_key, years_back=5,
                        max_leagues=history_league_limit, logs=logs,
                        force_refresh=True,
                    )
                except Exception as exc:
                    logs.append(
                        f"⚠️ SStats historical archive: {type(exc).__name__}; "
                        "без проверенных результатов дополнительная история не добавлена."
                    )

            if sstats_history_rows:
                try:
                    merged_history, merge_stats = _merge_sstats_historical_rows(
                        custom_historical_rows, sstats_history_rows,
                    )
                    custom_historical_rows = merged_history
                    if (merge_stats["added"] or merge_stats["enriched"]
                            or state.get("_custom_historical_match_rows")):
                        state["_custom_historical_match_rows"] = merged_history
                        saved_history = user_datasets.save_user_dataset(
                            "custom_historical_match_rows", merged_history,
                        )
                        state["_custom_historical_match_sha256"] = saved_history["sha256"]
                        state.pop("_custom_historical_match_rows", None)
                        logs.append(
                            "💾 Постоянный архив SStats FT сохранён в SQLite: "
                            f"{saved_history['row_count']} строк всего, "
                            f"новых {merge_stats['added']}, обогащено {merge_stats['enriched']}, "
                            f"дубликатов {merge_stats['duplicates']}, конфликтов счёта "
                            f"{merge_stats['conflicts']}. Данные войдут в зашифрованный SQLite backup."
                        )
                    else:
                        logs.append(
                            "ℹ️ SStats FT история уже полностью есть в постоянном архиве; "
                            f"новых строк нет, дубликатов {merge_stats['duplicates']}."
                        )
                except Exception as persist_exc:
                    logs.append(
                        "⚠️ SStats FT история доступна для текущего обучения, но не сохранена "
                        f"в SQLite ({type(persist_exc).__name__}: {str(persist_exc)[:140]}). "
                        "При замене контейнера эти новые строки придётся загрузить повторно."
                    )
            elif explicit_team_history_refresh:
                logs.append(
                    "⚠️ Адресная история SStats не вернула завершённых матчей для текущих лиг. "
                    "Проверьте строки SStats LeagueId в журнале; прогнозы останутся предварительными."
                )
        update_loader("🧠 Загрузка обученной модели...", 0.20, logs)
        engine = _load_engine(
            matrix_n, logs, update_loader,
            footballapi_key=footballapi_key,
            footballapi_xg_rows=footballapi_xg_rows,
            custom_historical_rows=custom_historical_rows,
            refresh_history=refresh_history,
            force_source_refresh=explicit_history_refresh,
            extra_divisions=scan_divisions,
            run_market_validation=explicit_history_refresh,
        )
        context_by_fixture = {}
        context_store = None
        if sstats_key or token:
            try:
                context_store = ContextStore(DB_FILE)
            except Exception as exc:
                logs.append(f"⚠️ Context DB недоступна ({type(exc).__name__}); live-скан продолжается.")
            try:
                context_by_fixture, context_logs = enrich_match_context(
                    rows, sstats_key, token, now=datetime.now(scan_timezone),
                )
                logs.extend(context_logs)
            except Exception as exc:
                logs.append(f"⚠️ SStats context: {type(exc).__name__}; Base-прогнозы сохраняются.")
        else:
            logs.append(
                "🔒 Источники предматчевого контекста не настроены; доступен базовый прогноз."
            )

        from model.holdout import TOP_FIVE_LEAGUES, load_fixed_holdout_gate_status
        fixed_holdout_gate = load_fixed_holdout_gate_status(engine=engine)
        if fixed_holdout_gate["passed"]:
            logs.append(
                "✅ Fixed Holdout Model Lab v1: PASS — вторичные рынки могут "
                "использовать только собственные отдельные benchmark/value-гейты."
            )
        else:
            logs.append(
                "🔒 Fixed Holdout Model Lab v1 ещё не PASS: O/U остаётся forecast-only; "
                "автопортфель ограничен рынком 1X2."
            )

        update_loader("🧠 Анализ матчей...", 0.80, logs)
        last_results = latest_league_dates(engine, scan_divisions)
        joint_poisson, ratings = comparison_models(
            engine, custom_historical_rows, as_of=scan_now.date(), divisions=set(scan_divisions),
        )
        scan_learning_service = None
        try:
            scan_forecast_ledger = ForecastLedger(DB_FILE)
            saved_forecast_keys = scan_forecast_ledger.keys()
            candidate_learning = production_forecast_learning(scan_forecast_ledger)
            frozen_previews = candidate_learning.served_previews()
            scan_learning_service = candidate_learning
        except Exception as learning_exc:
            logs.append(
                f"ℹ️ Онлайн-калибровка недоступна ({type(learning_exc).__name__}); "
                "сканирование продолжится с исходными вероятностями."
            )
        cards = []
        matches_with_best = 0
        xg_used_count = 0
        # Games/list compact 1X2 can be empty even when Odds/{gameId} has a
        # complete bookmaker line. Fetch details for the whole normal daily slate
        # with an environment/Secrets override, including zero to disable.
        sstats_detail_calls = 0
        timed_odds_calls = timed_odds_used = 0
        timed_odds_status = Counter()
        odds_access_blocked = False
        timed_odds_limit = _runtime_int(
            "sstats_timed_odds_max_per_scan", "SSTATS_TIMED_ODDS_MAX_PER_SCAN",
            default=24, minimum=0,
        )
        SSTATS_DETAIL_MAX_PER_SCAN = _runtime_int(
            "sstats_detail_max_per_scan",
            "SSTATS_DETAIL_MAX_PER_SCAN",
            default=300,
            minimum=0,
        )

        funnel_counts = {"model": 0, "market_req": 0, "market_got": 0,
                          "bet": 0, "watch": 0, "skip": 0,
                          "model_only": 0, "estimated": 0, "real": 0,
                          "prior_only": 0, "league_only": 0,
                          "partial_history": 0, "team_supported": 0}
        support_by_division = {}
        support_examples = []
        logs.append(
            "🎯 Источник букмекерских коэффициентов: SStats Games/list, Odds/{gameId} и Ls/GameOdds."
        )

        # Reserve early positions in the existing quote budget for validated leagues.
        scan_fixtures = sorted(scan_fixtures, key=lambda fixture: not (
            fixture[0].get("Div") in TOP_FIVE_LEAGUES and fixture[2] is not None
            and timedelta(0) < fixture[2] - scan_now <= timedelta(hours=48)
        ))
        from model.team_form import VERSION as form_version, seasonal_estimates
        try:
            seasonal_form = seasonal_estimates(
                getattr(engine, "comparison_rows", None), scan_fixtures, scan_now.date(),
            )
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError, AttributeError) as exc:
            logs.append(f"Дополнительная оценка формы недоступна ({type(exc).__name__}).")
            seasonal_form = [None] * len(scan_fixtures)
        for match_idx, (r, d, kickoff_local, kickoff_time_text) in enumerate(scan_fixtures, 1):
            if match_idx == 1 or match_idx % 5 == 0:
                update_loader(
                    f"🧠 Анализ матчей... {match_idx}/{len(scan_fixtures)}",
                    min(0.88, 0.80 + 0.08 * match_idx / max(1, len(scan_fixtures))),
                    logs,
                )
            h_en = str(r.get("HomeTeam") or "").strip()
            a_en = str(r.get("AwayTeam") or "").strip()
            h_ru = translate_team(h_en)
            a_ru = translate_team(a_en)
            lg = r.get("Div") or "G"

            funnel_counts["model"] += 1

            try:
                P, joint_forecast = predict_fixture(engine, joint_poisson, h_en, a_en, lg, d)
            except Exception:
                funnel_counts["skip"] += 1
                continue
            rating = rating_prediction(ratings, P, lg, h_en, a_en, as_of=scan_now.date())
            model_forecast_at = datetime.now(scan_timezone)
            if kickoff_local is not None and kickoff_local <= model_forecast_at:
                date_filter_counts["past_kickoff"] += 1
                continue
            if P.get("xg_used"):
                xg_used_count += 1

            # Keep the untouched base probabilities for the audit ledger.
            # The calibrator only changes the served probability vector, and
            # only after the chronological shadow gate has passed.
            raw_model_probabilities = {
                "H": float(P["p1"]), "D": float(P["x"]), "A": float(P["p2"]),
            }
            P_decision = dict(P)
            model_support_status = str(P.get("model_support_status") or "unknown")
            if model_support_status == "prior_only":
                funnel_counts["prior_only"] = funnel_counts.get("prior_only", 0) + 1
            elif model_support_status == "league_only":
                funnel_counts["league_only"] = funnel_counts.get("league_only", 0) + 1
            elif model_support_status == "team_supported":
                funnel_counts["team_supported"] = funnel_counts.get("team_supported", 0) + 1
            else:
                funnel_counts["partial_history"] = funnel_counts.get("partial_history", 0) + 1
            # A generic 1.5/1.2 goals prior plus a fixed home Elo bonus is not a
            # match-specific forecast. Keep it visible as a coverage diagnostic,
            # but do not let online correction, market selection or the ledger
            # turn it into an apparently informed P1/X/P2 pick.
            last_result = last_results.get(lg)
            history_stale = stale_history(last_result, scan_now.date())
            model_bet_history_ready = bool(
                not history_stale and model_support_status == "team_supported"
                and int(P.get("league_history_matches") or 0) >= 20
                and int(P.get("home_venue_history_matches") or 0) >= MIN_FAVORITE_HISTORY
                and int(P.get("away_venue_history_matches") or 0) >= MIN_FAVORITE_HISTORY
            )
            division_support = support_by_division.setdefault(
                str(lg), {"league": str(r.get("League") or lg), "fixtures": 0,
                          "prior_only": 0, "league_only": 0,
                          "partial_history": 0, "team_supported": 0},
            )
            division_support["fixtures"] += 1
            division_support[model_support_status if model_support_status in {
                "prior_only", "league_only", "partial_history", "team_supported"
            } else "partial_history"] += 1
            if not model_bet_history_ready and len(support_examples) < 20:
                support_examples.append({
                    "division": str(lg),
                    "league": str(r.get("League") or lg),
                    "home": h_en,
                    "away": a_en,
                    "status": model_support_status,
                    "league_matches": int(P.get("league_history_matches") or 0),
                    "home_matches": int(P.get("home_team_history_matches") or 0),
                    "away_matches": int(P.get("away_team_history_matches") or 0),
                    "home_venue": int(P.get("home_venue_history_matches") or 0),
                    "away_venue": int(P.get("away_venue_history_matches") or 0),
                })
            learning_preview = None
            if scan_learning_service is not None and model_support_status == "team_supported" and kickoff_local:
                try:
                    identity = forecast_fixture_identity({
                        "date_iso": d.isoformat()[:10], "div": lg, "match": f"{h_en} vs {a_en}",
                    })
                    if identity:
                        forecast_key = f"{identity[0]}|main-model-v{APP_VERSION}"
                        if forecast_key not in saved_forecast_keys:
                            learning_preview = scan_learning_service.preview(
                                raw_model_probabilities, as_of=scan_now,
                                league=str(r.get("League") or lg),
                            )
                        elif (frozen := frozen_previews.get(forecast_key)) and (
                            frozen["kickoff_at"] == kickoff_local and frozen["raw_probabilities"] == raw_model_probabilities
                        ):
                            learning_preview = {key: value for key, value in frozen.items() if key != "kickoff_at"}
                    if learning_preview:
                        served = learning_preview["probabilities"]
                        P_decision["p1"] = float(served["H"])
                        P_decision["x"] = float(served["D"])
                        P_decision["p2"] = float(served["A"])
                except Exception as learning_exc:
                    logs.append(
                        f"ℹ️ Калибровка {h_ru} — {a_ru} пропущена "
                        f"({type(learning_exc).__name__}); использованы исходные вероятности."
                    )

            fh = engine.form_str(h_en, lg)
            fa = engine.form_str(a_en, lg)
            verdict, rows_, _ = build_verdict(
                P_decision, min_prob, D["bank"], kelly_frac,
                h_ru, a_ru, fh, fa, P_decision.get("h2h_n", 0))

            api_context = context_by_fixture.get(
                fixture_row_key(h_en, a_en, d.strftime("%Y-%m-%d")), {}
            )
            if context_store is not None and has_match_context(api_context):
                try:
                    stable_context_key = fixture_row_key(
                        h_en, a_en, d.strftime("%Y-%m-%d")
                    )
                    context_store.record_snapshot(
                        fixture_id="|".join(stable_context_key),
                        kickoff_at=(
                            kickoff_local.isoformat()
                            if kickoff_local else str(api_context.get("kickoff_at") or "")
                        ),
                        observed_at=str(api_context.get("timestamp") or ""),
                        context=api_context,
                        data_source=api_context["provider"],
                    )
                except (TypeError, ValueError, OSError, sqlite3.Error) as exc:
                    logs.append(f"⚠️ Context snapshot не сохранён: {type(exc).__name__}")
            context_quality = assess_context_quality(api_context)
            context_forecasts = context_probabilities(
                {"H": P_decision["p1"], "D": P_decision["x"], "A": P_decision["p2"]},
                api_context,
                model=state.get("_context_blender"),
            )
            verdict["context_quality"] = context_quality
            if not context_quality["strong_value_eligible"] and verdict.get("is_action"):
                verdict["is_action"] = False
                verdict["strong_blocked"] = True
                verdict["confidence"] = (
                    "низкая" if context_quality["level"] == "Low" else "средняя"
                )
                verdict["conf_color"] = (
                    "#f87171" if context_quality["level"] == "Low" else "#fbbf24"
                )
                verdict.setdefault("reasons", []).append(
                    "Strong/Value заблокированы: " + context_quality["reason"]
                )

            best = None
            market_odds = dict(r.get("market_odds") or {})
            quote_received_at = {
                pick: r.get("odds_received_at")
                for field in ("market_odds", "total_market_odds", "btts_market_odds",
                              "stat_market_odds", "asian_handicap_market_odds")
                for pick in (r.get(field) or {})
            }
            odds_source = str(r.get("odds_source") or ("sstats" if market_odds else "no_market"))
            bookmaker_by_pick = dict(r.get("bookmaker_by_pick") or {})
            one_x_two_diagnostics = dict(r.get("one_x_two_diagnostics") or {})
            odds_provider_updated_at = None
            if market_odds and odds_source in {"", "no_market", "model_only"}:
                odds_source = "sstats"
            total_market_odds = dict(r.get("total_market_odds") or {})
            total_market_book_count = dict(r.get("total_market_book_count") or {})
            total_market_confirmed = dict(r.get("total_market_confirmed") or {})
            btts_market_odds = dict(r.get("btts_market_odds") or {})
            stat_market_odds = dict(r.get("stat_market_odds") or {})
            asian_handicap_market_odds = dict(r.get("asian_handicap_market_odds") or {})
            handicap_odds_source = str(r.get("extra_market_source") or "") if asian_handicap_market_odds else ""
            total_odds_source = str(
                r.get("total_odds_source") or ("sstats" if total_market_odds else "no_market")
            )
            btts_odds_source = str(
                r.get("btts_odds_source") or ("sstats" if btts_market_odds else "no_market")
            )
            extra_market_source = str(r.get("extra_market_source") or "")
            # Keep secondary-market quotes from verified providers and imported CSV/JSON.
            # Only accept prices explicitly attached to this fixture and market/line.
            api_market_data = None

            # Fetch real 1X2 odds for every displayed fixture, not only when
            # the model already crosses the probability threshold. The strict
            # value gates below decide whether a bet is eligible; odds display
            # and source diagnostics must not depend on model confidence.
            if rows_ is not None:
                try:
                    candidates = []

                    # Detailed SStats bookmaker markets for a bounded shortlist of fixtures.
                    # Do not gate API lookup on model probability: that previously meant
                    # zero real prices were fetched whenever every team probability was < 58%.
                    # The model/value filters decide whether a bet is eligible only AFTER
                    # verified market odds have been fetched.
                    sstats_game_id = r.get("sstats_game_id")
                    if (
                        sstats_key and sstats_game_id not in (None, "")
                        and not odds_access_blocked and sstats_detail_calls < SSTATS_DETAIL_MAX_PER_SCAN
                    ):
                        # Keep the funnel's market-request counter in sync with
                        # the detailed SStats lookup attempts shown in diagnostics.
                        funnel_counts["market_req"] += 1
                        log_start = len(logs)
                        detailed = sstats_odds_fixture(sstats_game_id, sstats_key, logs)
                        if not detailed and any(code in entry for entry in logs[log_start:]
                                                for code in ("HTTP 401", "HTTP 403", "HTTP 429")):
                            odds_access_blocked = True
                            logs.append("SStats приостановил доступ. Оставшиеся запросы цен пропущены.")
                        sstats_detail_calls += 1
                        if isinstance(detailed, dict):
                            detailed_1x2 = {
                                key: detailed[key]
                                for key in ("П1", "X", "П2")
                                if detailed.get(key) is not None
                            }
                            detailed_bookmakers = detailed.get("bookmaker_by_pick") or {}
                            detailed_diagnostic = detailed.get("one_x_two_diagnostics") or {}
                            compact_at = _observed_time(quote_received_at.get("П1"))
                            detailed_at = _observed_time(detailed.get("odds_received_at"))
                            current_is_newer = (
                                one_x_two_diagnostics.get("status") == "confirmed" and compact_at is not None
                                and (detailed_at is None or compact_at > detailed_at)
                            )
                            # Never maximize each outcome independently: that would
                            # stitch prices from different books into a fake 1X2 line.
                            # Replace compact quotes only with one confirmed named line.
                            if (
                                detailed_diagnostic.get("status") == "confirmed"
                                and not current_is_newer
                                and all(key in detailed_1x2 for key in ("П1", "X", "П2"))
                                and all(detailed_bookmakers.get(key) for key in ("П1", "X", "П2"))
                                and len({
                                    str(detailed_bookmakers.get(key)).strip().casefold()
                                    for key in ("П1", "X", "П2")
                                }) == 1
                            ):
                                market_odds = {
                                    key: float(detailed_1x2[key])
                                    for key in ("П1", "X", "П2")
                                }
                                quote_received_at.update(dict.fromkeys(
                                    market_odds, detailed.get("odds_received_at")
                                ))
                                selected_book = str(detailed_bookmakers["П1"]).strip()
                                bookmaker_by_pick.update(dict.fromkeys(market_odds, selected_book))
                                odds_source = "sstats"
                                one_x_two_diagnostics = detailed_diagnostic
                                candidates = []
                            else:
                                status_rank = {
                                    "missing": 0, "partial": 1, "unverified_bookmaker": 2,
                                    "invalid_overround": 3, "confirmed": 4,
                                }
                                if status_rank.get(detailed_diagnostic.get("status"), 0) > status_rank.get(
                                    one_x_two_diagnostics.get("status"), 0
                                ):
                                    one_x_two_diagnostics = detailed_diagnostic
                            for group in (
                                "total_market_odds", "btts_market_odds",
                                "stat_market_odds", "asian_handicap_market_odds",
                            ):
                                target = {
                                    "total_market_odds": total_market_odds,
                                    "btts_market_odds": btts_market_odds,
                                    "stat_market_odds": stat_market_odds,
                                    "asian_handicap_market_odds": asian_handicap_market_odds,
                                }[group]
                                # Replace quotes and provenance together, without combining books.
                                ceiling = 100 if group == "asian_handicap_market_odds" else 8
                                verified_quotes = {
                                    pick: price for pick, price in (detailed.get(group) or {}).items()
                                    if detailed_bookmakers.get(pick) and isinstance(price, (float, int))
                                    and 1.01 < price <= ceiling
                                }
                                if not verified_quotes:
                                    continue
                                for old_selection in target:
                                    bookmaker_by_pick.pop(old_selection, None)
                                    quote_received_at.pop(old_selection, None)
                                target.clear()
                                target.update(verified_quotes)
                                if group == "total_market_odds":
                                    total_market_book_count = dict(detailed.get("total_market_book_count") or {})
                                    total_market_confirmed = dict(detailed.get("total_market_confirmed") or {})
                                for selection in verified_quotes:
                                    quote_received_at[selection] = detailed.get("odds_received_at")
                                    bookmaker_by_pick[selection] = detailed_bookmakers[selection]
                            if detailed.get("total_market_odds"):
                                total_odds_source = "sstats"
                            if detailed.get("btts_market_odds"):
                                btts_odds_source = "sstats"
                            if detailed.get("stat_market_odds"):
                                extra_market_source = "sstats"
                            if detailed.get("asian_handicap_market_odds"):
                                extra_market_source = handicap_odds_source = "sstats"

                    event_id = str(r.get("sstats_event_id") or api_context.get("sstats_event_id") or "").strip()
                    if (
                        sstats_key and not odds_access_blocked and kickoff_local
                        and model_support_status in {"team_supported", "partial_history"}
                        and re.fullmatch(r"[a-zA-Z0-9]{8}", event_id)
                        and timedelta(0) < kickoff_local - model_forecast_at <= timedelta(hours=48)
                        and timed_odds_calls < timed_odds_limit
                    ):
                        timed_odds_calls += 1
                        timed_line, timed_status = sstats_timed_1x2(
                            event_id, sstats_key, reference_lines=one_x_two_diagnostics.get("complete_lines") or (),
                        )
                        odds_access_blocked = timed_status in {"HTTP 401", "HTTP 403", "HTTP 429"}
                        if timed_line:
                            updated = _observed_time(timed_line.get("odds_provider_updated_at"))
                            received = _observed_time(timed_line.get("odds_received_at"))
                            now_odds = datetime.now(timezone.utc)
                            if (
                                updated and received and updated <= received <= now_odds < kickoff_local
                                and now_odds - updated <= QUOTE_MAX_AGE
                            ):
                                market_odds = {pick: timed_line[pick] for pick in ("П1", "X", "П2")}
                                bookmaker_by_pick.update(timed_line["bookmaker_by_pick"])
                                quote_received_at.update(dict.fromkeys(market_odds, received.isoformat()))
                                one_x_two_diagnostics = timed_line["one_x_two_diagnostics"]
                                odds_provider_updated_at = updated.isoformat()
                                odds_source = "sstats"
                                timed_odds_used += 1
                            else:
                                timed_status = "stale" if updated and now_odds - updated > QUOTE_MAX_AGE else "timing"
                        timed_odds_status[timed_status] += 1

                    # If no provider has a verified line, leave odds empty.

                    for source_name, candidate in candidates:
                        # Defensive guard: no adapter other than SStats may supply
                        # bookmaker prices to the automatic scanner.
                        if str(source_name or "").strip().casefold() != "sstats":
                            continue
                        if not isinstance(candidate, dict):
                            continue
                        valid = {}
                        for key in ("П1", "X", "П2"):
                            try:
                                value = float(candidate.get(key))
                                if 1.01 < value <= 100:
                                    valid[key] = value
                            except (TypeError, ValueError):
                                continue
                        if all(key in valid for key in ("П1", "X", "П2")):
                            # Keep the best available decimal quote across providers
                            # instead of replacing a better SStats price with a lower one.
                            improved = False
                            for key, value in valid.items():
                                current = float(market_odds.get(key) or 0)
                                if value > current:
                                    market_odds[key] = value
                                    bookmaker_by_pick.pop(key, None)
                                    improved = True
                            if improved or not odds_source:
                                odds_source = source_name

                    if market_odds:
                        funnel_counts["market_got"] += 1
                        logs.append(
                            f"🏁 Реальные кэфы ({odds_source}): {h_ru} — {a_ru} | "
                            f"П1 {market_odds['П1']:.2f} / X {market_odds['X']:.2f} / "
                            f"П2 {market_odds['П2']:.2f}"
                        )
                except Exception as exc:
                    logs.append(f"⚠️ Ошибка получения линии: {type(exc).__name__}")

            # Build one cross-market candidate set. Secondary markets are
            # admitted only when their exact line passed a leakage-safe historical test.
            referee_name_for_stats = str(
                (api_context.get("referee") or {}).get("name") or ""
            ).strip()
            historical_stats = (
                engine.match_stats.predict(
                    h_en, a_en, lg, referee_id=referee_name_for_stats
                )
                if hasattr(engine, "match_stats") else {}
            )
            asian_handicap_forecasts = []
            for handicap_pick, raw_price in asian_handicap_market_odds.items():
                match_handicap = re.fullmatch(
                    r"Ф([12])\s+([+-]?\d+(?:[.,]\d+)?)",
                    str(handicap_pick).strip(), re.I,
                )
                if not match_handicap:
                    continue
                try:
                    handicap_price = float(raw_price)
                    handicap_line = float(match_handicap.group(2).replace(",", "."))
                    if not 1.01 < handicap_price <= 100:
                        continue
                    handicap_probs = asian_handicap_probabilities(
                        P["M"], handicap_line,
                        side="home" if match_handicap.group(1) == "1" else "away",
                    )
                    asian_handicap_forecasts.append({
                        "pick": handicap_pick,
                        "line": handicap_line,
                        "odds": handicap_price,
                        "probabilities": handicap_probs,
                    })
                except (TypeError, ValueError, OverflowError):
                    continue
            # For research, generate the same fixed half-lines even when no
            # bookmaker quotes them. An actual price remains a separate field.
            try:
                handicap_reference_forecasts = [
                    {"pick": pick, "probabilities": asian_handicap_probabilities(P["M"], line, side=side)}
                    for pick, line, side in (("Ф1 -1.5", -1.5, "home"), ("Ф2 +1.5", 1.5, "away"))
                ]
            except (TypeError, ValueError, OverflowError):
                handicap_reference_forecasts = []
            selection_odds = {}
            selection_odds.update(market_odds)
            selection_odds.update(total_market_odds)
            selection_odds.update(btts_market_odds)
            selection_odds.update(stat_market_odds)
            market_source_by_pick = {
                **{pick: odds_source for pick in market_odds},
                **{pick: total_odds_source for pick in total_market_odds},
                **{pick: btts_odds_source for pick in btts_market_odds},
                **{pick: extra_market_source for pick in stat_market_odds},
                **{pick: handicap_odds_source for pick in asian_handicap_market_odds},
            }
            # Value flags are stricter than forecast flags. A full historical
            # bookmaker benchmark must pass before any market enters the selector.
            winner_market_validation = bool(
                getattr(engine, "winner_market_validation", False)
            )
            market_validation_by_pick = {
                pick: bool(winner_market_validation and model_bet_history_ready)
                for pick in ("П1", "X", "П2")
            }
            extra_rows = []

            # Only full-time O/U 2.5 has a paired out-of-sample comparison
            # against de-vig bookmaker prices. Other totals remain forecasts.
            from model.historical_match_stats import poisson_over_probability
            total_mean = float(P["lams"][0] or 0.0) + float(P["lams"][1] or 0.0)
            total_validation = getattr(engine, "total_market_validation_by_line", {}) or {}
            for selection in total_market_odds:
                match = re.fullmatch(r"Т([БМ])\s+(\d+(?:[.,]\d+)?)", str(selection), re.I)
                if not match:
                    continue
                line = float(match.group(2).replace(",", "."))
                # The binary probability/EV calculation has no push handling.
                # Keep integer and quarter lines informational, never actionable.
                if not is_half_line(line):
                    continue
                line_text = f"{line:g}"
                if (
                    abs(line - 2.5) > 1e-9
                    or not bool(getattr(engine, "total_market_validation", False))
                    or not fixed_holdout_gate["passed"]
                    or not bool(total_validation.get(line_text))
                ):
                    continue
                # SStats totals need both a coherent same-book pair and quotes
                # corroborated by at least two independent bookmakers.
                if (
                    str(total_odds_source or "").casefold() == "sstats"
                    and not bool(total_market_confirmed.get(selection))
                ):
                    continue
                over_probability = poisson_over_probability(total_mean, line)
                if over_probability is None:
                    continue
                is_over = match.group(1).upper() == "Б"
                probability = over_probability if is_over else 1.0 - over_probability
                extra_rows.append({
                    "pick": selection,
                    "label": f"Тотал голов {'больше' if is_over else 'меньше'} {line_text}",
                    "prob": probability,
                    "analysis": (
                        f"Модель голов: ожидаемый тотал {total_mean:.2f}; "
                        f"хронологический тест линии {line_text} пройден."
                    ),
                })
                market_validation_by_pick[selection] = True

            # BTTS, corners and cards still receive independent model forecasts
            # in their own tabs. Their current walk-forward reports compare with
            # a league-rate baseline, not an untouched bookmaker benchmark, so
            # they must not enter the Value/EV selector yet.

            candidate_rows = list(rows_ or []) + extra_rows
            # Preserve the exact inputs to today's Value/Kelly decision so a
            # later priority SStats XI/referee refresh can re-run the SAME gates.
            # Browser Search / LLM text is never part of this payload.
            initial_context_qualified = bool(
                context_quality["strong_value_eligible"] and model_bet_history_ready
            )
            value_recheck_inputs = None
            if not initial_context_qualified:
                base_value_verdict = copy.deepcopy(verdict)
                # The initial context block is superseded only if a fresh,
                # confirmed SStats XI + referee snapshot passes the same gates.
                # Do not carry its stale reason into a subsequently approved pick.
                base_value_verdict.pop("strong_blocked", None)
                base_value_verdict["reasons"] = [
                    reason for reason in (base_value_verdict.get("reasons") or [])
                    if not str(reason).startswith("Strong/Value заблокированы:")
                ]
                value_recheck_inputs = {
                    "base_verdict": base_value_verdict,
                    "candidate_rows": copy.deepcopy(candidate_rows),
                    "selection_odds": dict(selection_odds),
                    "bank": float(D["bank"]),
                    "kelly_frac": float(kelly_frac),
                    "min_prob": float(min_prob),
                    "min_edge": max(float(min_edge), 0.05),
                    "min_ev": 0.05,
                    "bookmaker_by_pick": dict(bookmaker_by_pick),
                    "market_validation_by_pick": dict(market_validation_by_pick),
                    "market_source_by_pick": dict(market_source_by_pick),
                    "model_bet_history_ready": bool(model_bet_history_ready),
                }
            # Evaluate each family independently before computing the one-best
            # cross-market pick. A strong 1X2 result must not suppress a goals,
            # BTTS, corners or cards signal on this fixture.
            best_by_market = best_value_markets(
                verdict, candidate_rows, selection_odds, D["bank"], kelly_frac,
                min_prob, min_edge=max(min_edge, 0.05), min_ev=0.05,
                bookmaker_by_pick=bookmaker_by_pick,
                market_validation_by_pick=market_validation_by_pick,
                context_qualified=bool(
                    context_quality["strong_value_eligible"] and model_bet_history_ready
                ),
            )
            best_odds_source = "no_market"
            if selection_odds and candidate_rows:
                chosen_verdict, best = best_value_market(
                    verdict,
                    candidate_rows,
                    selection_odds,
                    D["bank"],
                    kelly_frac,
                    min_prob,
                    min_edge=max(min_edge, 0.05),
                    min_ev=0.05,
                    bookmaker_by_pick=bookmaker_by_pick,
                    market_validation_by_pick=market_validation_by_pick,
                    context_qualified=bool(
                        context_quality["strong_value_eligible"] and model_bet_history_ready
                    ),
                )
                if best is not None:
                    verdict = chosen_verdict
                    best_odds_source = market_source_by_pick.get(best[1]) or (
                        odds_source if best[0] == "1X2" else "unknown"
                    )
                    funnel_counts["real"] += 1
                else:
                    funnel_counts["model_only"] += 1
            else:
                best = None
                funnel_counts["model_only"] += 1

            # A rejected market remains visible as a forecast/quote, never as a bet.
            if best is None:
                verdict["real_odds"] = False
                verdict["odd"] = None
                verdict["ev"] = None
                verdict["edge"] = None
                verdict["stake"] = 0.0
                verdict["is_bet"] = False
                if not selection_odds:
                    odds_source = "no_market"

            if best:
                matches_with_best += 1
                funnel_counts["bet"] += 1
                logs.append(
                    f"✅ MARKET SIGNAL: {h_ru} — {a_ru} | {best[1]} @ {best[2]:.2f} "
                    f"({best[0]} · {best_odds_source})"
                )
            else:
                if history_stale:
                    no_best_reason = f"устарела история лиги, последний результат за {last_result}"
                elif not model_bet_history_ready:
                    no_best_reason = (
                        "нет достаточной истории модели: нужны ≥20 матчей лиги и "
                        f"≥{MIN_FAVORITE_HISTORY} домашних игр хозяев / гостевых игр гостей; "
                        "общий prior не допускается к ставкам"
                    )
                elif not context_quality.get("strong_value_eligible"):
                    no_best_reason = (
                        "контекстный фильтр Strong/Value: нет подтверждённого стартового XI "
                        "обеих команд и/или назначенного судьи; ставки заблокированы"
                    )
                else:
                    no_best_reason = (
                        "ни один доступный исход не прошёл проверку для конкретной линии, "
                        "полную линию одного букмекера, минимальную вероятность, "
                        "Edge >= 5%, EV >= 5% и положительный Kelly"
                    )
                logs.append(
                    f"❌ NO BEST: {h_ru} — {a_ru} | "
                    f"is_action={verdict.get('is_action')} | reason={no_best_reason}"
                )

            cards.append({
                "div": lg,
                "league": r.get("League") or DIV_NAMES.get(lg, "Лига"),
                "home_team": h_en,
                "away_team": a_en,
                "match": f"{h_en} vs {a_en}",
                "match_ru": f"{h_ru} — {a_ru}",
                "date": d.strftime("%d.%m") +
                        (f" {kickoff_time_text}" if kickoff_time_text else ""),
                "verdict": verdict, "best": best,
                "best_by_market": best_by_market,
                "model_bet_history_ready": bool(model_bet_history_ready),
                "model_history_stale": history_stale,
                "last_league_result": last_result.isoformat() if last_result else None,
                "_value_recheck": value_recheck_inputs,
                "games": P["games"], "fh": fh, "fa": fa,
                "model_support_status": model_support_status,
                "league_history_matches": int(P.get("league_history_matches") or 0),
                "home_team_history_matches": int(P.get("home_team_history_matches") or 0),
                "away_team_history_matches": int(P.get("away_team_history_matches") or 0),
                "home_venue_history_matches": int(P.get("home_venue_history_matches") or 0),
                "away_venue_history_matches": int(P.get("away_venue_history_matches") or 0),
                # Mark a forecast calibrated only when chronological learning
                # actually promoted the correction into the served probabilities.
                # A shadow-only adjustment is not a calibrated betting signal.
                "probability_calibrated": bool(
                    isinstance(learning_preview, dict)
                    and learning_preview.get("correction_enabled")
                ),
                "calibration_matches": int(
                    (learning_preview or {}).get("history_n") or 0
                ),
                "calibration_status": str(
                    ((learning_preview or {}).get("learning_report") or {}).get("gate_reason")
                    or "not_available"
                ),
                "fixture_id": r.get("fixture_id"),
                "historical_stats": historical_stats,
                "winner_market_validation": bool(getattr(engine, "winner_market_validation", False)),
                "winner_market_validation_report": getattr(engine, "winner_market_validation_report", {}),
                "total_market_validation": bool(getattr(engine, "total_market_validation", False)),
                "fixed_holdout_1x2_passed": bool(fixed_holdout_gate["passed"]),
                "fixed_holdout_experiment_id": fixed_holdout_gate["experiment_id"],
                "model_matrix_n": matrix_n,
                "total_market_validation_by_line": getattr(engine, "total_market_validation_by_line", {}),
                "btts_market_validation": bool(getattr(engine, "btts_market_validation", False)),
                "btts_market_validation_report": getattr(engine, "btts_market_validation_report", {}),
                "stat_market_validation": getattr(engine, "stat_market_validation", {}),
                "stat_market_validation_report": getattr(engine, "stat_market_validation_report", {}),
                "best_odds_source": best_odds_source,
                "date_iso": d.strftime("%Y-%m-%d"),
                "time": kickoff_time_text,
                "kickoff_utc": r.get("kickoff_utc") or "",
                "lam_h": P["lams"][0], "lam_a": P["lams"][1],
                # LLM receives observed venue-specific goal averages, not the primary model's lambdas.
                "independent_features": {
                    **historical_features(
                        engine, h_en, a_en, league=lg, match_date=d,
                    ),
                    "xg_history": historical_xg_features(
                        engine, h_en, a_en, league=lg, match_date=d,
                    ),
                    "markets": historical_stats,
                },
                "xg_used": bool(P.get("xg_used")),
                "xg_modelled_used": bool(P.get("xg_modelled_used")),
                "xg_source": P.get("xg_source"),
                "xg_weight": float(P.get("xg_weight") or 0.0),
                "xg_modelled_home_samples": int(P.get("xg_modelled_home_samples") or 0),
                "xg_modelled_away_samples": int(P.get("xg_modelled_away_samples") or 0),
                "xg_modelled_league_samples": int(P.get("xg_modelled_league_samples") or 0),
                "total_market_validation_report": getattr(engine, "total_market_validation_report", {}),
                "p1": P_decision["p1"], "px": P_decision["x"], "p2": P_decision["p2"],
                "raw_model_probabilities": raw_model_probabilities,
                "challenger_forecast": challenger_forecast(P, lg, matrix_n=matrix_n),
                "joint_poisson_forecast": joint_forecast,
                "seasonal_form": seasonal_form[match_idx - 1],
                "seasonal_form_version": form_version if seasonal_form[match_idx - 1] else None,
                "rating_forecast": rating,
                "rating_version": RATING_VERSION if rating else None,
                "model_forecast_at": model_forecast_at.isoformat(),
                "market_forecast_at": datetime.now(scan_timezone).isoformat(),
                "odds_received_at_by_pick": quote_received_at,
                "odds_schema": 2,
                "odds_provider_updated_at": odds_provider_updated_at,
                "learning_decision": learning_preview,
                "over": P["over"], "btts": P["btts"],
                "odds_source": odds_source,
                "market_odds": dict(market_odds),
                "bookmaker_by_pick": dict(bookmaker_by_pick),
                "market_odds_source_by_pick": dict(market_source_by_pick),
                "one_x_two_diagnostics": dict(one_x_two_diagnostics),
                "total_market_odds": dict(total_market_odds),
                "total_market_book_count": dict(total_market_book_count),
                "total_market_confirmed": dict(total_market_confirmed),
                "total_odds_source": total_odds_source if total_market_odds else (str(r.get("extra_market_source") or "") if r.get("total_market_odds") else total_odds_source),
                "btts_odds_source": btts_odds_source if btts_market_odds else "no_market",
                "extra_market_source": extra_market_source,
                "btts_market_odds": dict(btts_market_odds),
                "stat_market_odds": dict(stat_market_odds),
                "asian_handicap_market_odds": dict(asian_handicap_market_odds),
                "asian_handicap_forecasts": asian_handicap_forecasts,
                "handicap_reference_forecasts": handicap_reference_forecasts,
                "asian_handicap_odds_source": handicap_odds_source,
                "api_football_fixture_id": None,
                "sstats_game_id": r.get("sstats_game_id"),
                "sstats_event_id": api_context.get("sstats_event_id") or r.get("sstats_event_id"),
                "fdorg_match_id": r.get("fdorg_match_id"),
                "api_context": api_context,
                "context_quality": context_quality,
                "context_forecasts": context_forecasts,
                "home_badge": r.get("home_badge") or "",
                "away_badge": r.get("away_badge") or "",
                "home_team_tsdb_id": r.get("home_team_tsdb_id") or "",
                "away_team_tsdb_id": r.get("away_team_tsdb_id") or "",
                "league_badge": r.get("league_badge") or "",
                "venue": r.get("venue") or r.get("stadium") or "",
                "stadium_image": r.get("stadium_image") or r.get("venue_image") or "",
                "context": {},
            })
            # Save the fixture immediately after its first complete model snapshot.
            # The same row is enriched later with the independent AI/context result.
            try:
                _snapshot_card = cards[-1]
                _stable_fixture = forecast_fixture_identity(_snapshot_card)
                if _stable_fixture is not None:
                    _snapshot_card["forecast_fixture_id"] = _stable_fixture[0]
                    _snapshot_card["scan_run_id"] = scan_run_id
                _durable_card = dict(_snapshot_card)
                _durable_card.pop("_value_recheck", None)
                scan_ledger.save_fixture_snapshot(scan_run_id, _durable_card)
                saved_fixture_snapshots += 1
                if saved_fixture_snapshots % 25 == 0:
                    try:
                        _checkpoint_scan()
                    except Exception as exc:
                        _print_log(f"Не удалось запустить резервирование: {type(exc).__name__}")
            except Exception as snapshot_exc:
                logs.append(
                    "⚠️ Не удалось сохранить карточку матча сразу: "
                    f"{type(snapshot_exc).__name__}: {str(snapshot_exc)[:120]}"
                )

        if automatic and rows and not cards:
            raise RuntimeError("No predictions for scheduled fixtures")
        if support_by_division:
            division_text = " · ".join(
                f"{item['league']} [{code}]: "
                f"team={item['team_supported']}/{item['fixtures']}, "
                f"league-only={item['league_only']}, prior={item['prior_only']}"
                for code, item in sorted(support_by_division.items())
            )
            logs.append("📚 Покрытие историей по соревнованиям: " + division_text)
        if support_examples:
            logs.append(
                "🔎 Матчи без допуска модели к Value (нужны реальные результаты команд, "
                "а не общий prior):"
            )
            for item in support_examples[:12]:
                logs.append(
                    f"  {item['league']} [{item['division']}] · "
                    f"{item['home']} ({item['home_matches']} матчей, "
                    f"{item['home_venue']} дома) — "
                    f"{item['away']} ({item['away_matches']} матчей, "
                    f"{item['away_venue']} в гостях) · "
                    f"лига={item['league_matches']} · {item['status']}"
                )

        badge_pair_count = sum(
            1 for card in cards
            if card.get("home_badge") and card.get("away_badge")
        )
        badge_any_count = sum(
            1 for card in cards
            if card.get("home_badge") or card.get("away_badge")
        )
        logs.append(
            f"🖼 Эмблемы клубов: полная пара URL у {badge_pair_count}/{len(cards)} матчей; "
            f"хотя бы одна эмблема у {badge_any_count}/{len(cards)}. "
            "Отсутствующие URL не заменяются выдуманными логотипами."
        )

        if sstats_key:
            logs.append(f"🕒 SStats 1X2: свежая линия со временем поставщика у {timed_odds_used} из {timed_odds_calls} проверенных матчей.")
            if timed_odds_status:
                labels = {
                    "confirmed": "принято", "stale": "снимок старше 30 мин", "timing": "вне предматчевого окна",
                    "empty": "нет снимка", "no_full_time_market": "в снимке нет рынка 1X2 основного времени",
                    "incomplete": "рынок 1X2 есть, полная линия не подтверждена",
                    "no_timestamp": "нет времени сохранения", "invalid_timestamp": "невалидное время сохранения",
                    "wrong_fixture": "другой матч", "unavailable": "сбой соединения", "provider_error": "ошибка API",
                }
                logs.append("🕒 SStats GameOdds: " + " · ".join(
                    f"{labels.get(status, status)}={count}" for status, count in timed_odds_status.items()
                ))
            sstats_id_count = sum(
                1 for row in rows
                if isinstance(row, dict) and row.get("sstats_game_id") not in (None, "")
            )
            sstats_compact_odds_count = sum(
                1 for row in rows
                if isinstance(row, dict) and row.get("sstats_game_id") not in (None, "")
                and row.get("market_odds")
            )
            logs.append(
                f"📚 SStats: матчей с game ID — {sstats_id_count}; "
                f"с компактными 1X2 — {sstats_compact_odds_count}; "
                f"детальных запросов Odds — {sstats_detail_calls} "
                f"(лимит {SSTATS_DETAIL_MAX_PER_SCAN} на скан)."
            )
            if sstats_id_count and not sstats_compact_odds_count and not sstats_detail_calls:
                logs.append(
                    "⚠️ SStats: ID матчей есть, но коэффициенты не загружены. "
                    "Проверьте ответ /Odds/{gameId} и журнал HTTP-статусов."
                )
        logs.append(
            f"🗓️ Фильтр горизонта {days} дн.: в окне {date_filter_counts['inside_horizon']}, "
            f"вне окна {date_filter_counts['outside_horizon']}, "
            f"уже начались/завершились {date_filter_counts['past_kickoff']}, "
            f"сегодня без времени начала {date_filter_counts['unknown_same_day_kickoff']}, "
            f"дата не распознана {date_filter_counts['invalid_date']}, "
            f"без названий команд {date_filter_counts['missing_teams']}."
        )
        logs.append(
            f"🧮 Итог скана: источники {schedule.source_rows} строк → "
            f"{unique_fixture_count} уникальных → {date_filter_counts['inside_horizon']} в окне → "
            f"{len(cards)} карточек после модели."
        )
        logs.append(f"📈 xG: использован в {xg_used_count} из {funnel_counts['model']} прогнозов")
        logs.append(f"🎯 BET: {matches_with_best}")
        context_ready = sum(
            bool((card.get("context_quality") or {}).get("strong_value_eligible"))
            for card in cards
        )
        lineup_ready = sum(
            bool((card.get("context_quality") or {}).get("lineup_confirmed"))
            for card in cards
        )
        referee_ready = sum(
            bool((card.get("context_quality") or {}).get("referee_confirmed"))
            for card in cards
        )
        logs.append(
            f"🔐 Контекст Strong/Value: допущено {context_ready}/{len(cards)}; "
            f"подтверждённые XI {lineup_ready}/{len(cards)}, "
            f"судьи {referee_ready}/{len(cards)}. "
            "Без подтверждённых XI обеих команд и судьи Value-кандидаты блокируются."
        )

        llm_prov, llm_model, llm_done, matches_with_best = analyze_shortlist(D, cards, engine, context_store, funnel_counts, matches_with_best, logs, scan_now, scan_timezone, sstats_key, token, update_loader)
        # Persist both forecasters before the fixture starts. The ledger keeps the
        # first prediction immutable, making repeated scans idempotent and auditable.
        forecasts_saved = False
        try:
            tracked = record_scan_forecasts(
                cards, provider=llm_prov, model=llm_model, db_path=DB_FILE,
                timezone_name=getattr(scan_timezone, "key", "UTC"),
                scan_run_id=scan_run_id,
            )
            forecasts_saved = True
            logs.append(
                "📚 Журнал прогнозов: "
                f"модель +{tracked['main_recorded']}, ИИ +{tracked['ai_recorded']}, "
                f"Пуассон +{tracked['joint_poisson_recorded']}, "
                f"рейтинг команд +{tracked['rating_recorded']}, "
                f"теневой ансамбль +{tracked.get('selective_ensemble_recorded', 0)}, "
                f"отбор 1X2 +{tracked.get('consensus_decisions', 0)} "
                f"(ошибок {tracked.get('consensus_errors', 0)}), "
                f"рынки +{tracked['market_recorded']}, "
                f"наблюдения других рынков +{tracked.get('research_market_recorded', 0)}, "
                f"ошибок независимой проверки {tracked.get('research_market_errors', 0)}, "
                f"предматчевые снимки 1X2 +{tracked['market_snapshots_recorded']}, "
                f"ошибок записи снимков {tracked['market_snapshot_errors']}, "
                f"калибровка сохранена {tracked['learning_recorded']}, "
                f"поправка применена {tracked['learning_promoted']}, "
                f"ошибок обучения {tracked['learning_errors']}, "
                f"без времени старта пропущено {tracked['skipped_no_time']}, "
                f"вне предматчевого окна или без точного времени {tracked['skipped_started'] + tracked['skipped_timing']}, "
                f"ошибок {tracked['invalid']}"
            )
            # SQLite backup is performed only after the complete scan, bets,
            # portfolio state and bank history have all been committed.
        except Exception as exc:
            if automatic:
                raise
            logs.append(f"⚠️ Журнал прогнозов ИИ недоступен: {type(exc).__name__}: {str(exc)[:120]}")

        # Автодобавление — только в виртуальный портфель, не в аккаунт букмекера.
        # Учитываем лучший по value исход матча, прошедший все фильтры своего рынка.
        candidates = []
        new_bets = []
        total_stake = 0.0
        if not automatic and auto_add and forecasts_saved:
            candidates = portfolio_candidates(cards, min_prob, scan_run_id)
        if candidates:
            D, new_bets = usage.add_portfolio_bets(D, candidates, event="scan")
            state["data"] = D
            total_stake = sum(bet["stake"] for bet in new_bets)
            for bet in new_bets:
                logs.append(
                    f"🤖 AUTO-PORTFOLIO: {bet.get('match_ru') or bet['match']} "
                    f"| {bet['pick']} @ {bet['odds']:.2f} | stake {bet['stake']:.2f}"
                )

        # Explain why the portfolio stayed empty instead of silently showing zero additions.
        if auto_add and not forecasts_saved:
            logs.append("⚠️ Автопортфель пропущен: журнал прогнозов недоступен.")
        elif auto_add and not new_bets:
            pending_count = sum(b.get("status") == "pending" for b in (D.get("bets") or []))
            priced_count = sum(1 for card in cards if card.get("market_odds"))
            qualified_count = sum(
                1 for card in cards
                if card.get("best")
                and (card.get("verdict") or {}).get("real_odds")
                and (card.get("verdict") or {}).get("value_passed")
            )
            logs.append(
                "ℹ️ AUTO-PORTFOLIO: новых ставок 0; "
                f"матчей с реальными котировками 1X2={priced_count}/{len(cards)}, "
                f"прошедших value-фильтры={qualified_count}, "
                f"текущих ожидающих ставок в ключах={pending_count}. "
                "Если котировки есть, но value=0, ни один исход не прошёл пороги "
                "вероятности/edge/EV/Kelly; ставки без value не добавляются."
            )
        elif not auto_add:
            logs.append("ℹ️ AUTO-PORTFOLIO выключен переключателем; ставки автоматически не добавлялись.")

        # Automated staking remains limited to markets that passed their own
        # out-of-sample bookmaker benchmark (currently 1X2 and validated O/U 2.5).
        # Other markets stay visible as forecasts; size_bet enforces combined
        # market, fixture and daily exposure across every added selection.

        logs.append(
            "🧠 Поддержка модели: "
            f"полная история команд={funnel_counts.get('team_supported', 0)}, "
            f"лига без данных одной из команд={funnel_counts.get('league_only', 0)}, "
            f"частичная история={funnel_counts.get('partial_history', 0)}, "
            f"prior-only без истории турнира={funnel_counts.get('prior_only', 0)}. "
            "Матчи без истории обеих команд исключаются из выбора фаворита, Value и журнала основной модели."
        )
        logs.append(
            f"🗓 Горизонт последнего скана: {days} календарн. дн. "
            f"({today_date.isoformat()} — {(today_date + timedelta(days=days - 1)).isoformat()}); "
            f"проанализировано в окне={date_filter_counts['inside_horizon']}, "
            f"вне окна={date_filter_counts['outside_horizon']}, "
            f"уже начались={date_filter_counts['past_kickoff']}, "
            f"без времени сегодня={date_filter_counts['unknown_same_day_kickoff']}."
        )
        D2 = dict(D)
        D2.pop("scan_failure", None)
        D2.pop("ai_analysis_status", None)
        D2["cards"] = cards
        D2["report"] = logs
        D2["scan_meta"] = {
            "status": "completed",
            "automatic": automatic,
            "partial_run": False,
            "scan_run_id": scan_run_id,
            "scan_started_at": scan_now.isoformat(),
            "scan_completed_at": datetime.now(scan_timezone).isoformat(),
            "horizon_days": int(days),
            "date_from": today_date.isoformat(),
            "date_to_inclusive": (today_date + timedelta(days=days - 1)).isoformat(),
            "source_rows": schedule.source_rows,
            "unique_fixtures": unique_fixture_count,
            "analysed_matches": int(date_filter_counts["inside_horizon"]),
            "forecast_cards": len(cards),
            "model_support_counts": {
                "prior_only": int(funnel_counts.get("prior_only", 0)),
                "league_only": int(funnel_counts.get("league_only", 0)),
                "partial_history": int(funnel_counts.get("partial_history", 0)),
                "team_supported": int(funnel_counts.get("team_supported", 0)),
            },
            "model_support_by_division": support_by_division,
            "model_support_examples": support_examples,
            "date_filter_counts": dict(date_filter_counts),
            "source_status": schedule.source_status,
            "source_counts": {
                str(name): int(count) for name, count in source_counts.items()
            },
            # Persist only credential presence, never the API key itself.
            "api_football_configured": bool(
                _runtime_secret("api_football_key_input", "API_FOOTBALL_KEY")
            ),
        }
        D2["funnel"] = {
            "trained": getattr(engine, "trained_n", 0),
            "src": unique_fixture_count, "found": matches_with_best,
            "added": len(new_bets), "frozen": total_stake, "llm": llm_done,
        }
        state["data"] = publish_scan_results(
            scan_ledger, scan_run_id, D2, timezone_name=getattr(scan_timezone, "key", "UTC"),
        )

        # Back up only after all scan forecasts, bets, balance changes and the
        # durable app-state row are committed to SQLite.
        try:
            _checkpoint_scan(final=True)
            state["_sqlite_backup_status"] = maintenance.backup.status()
        except Exception as backup_exc:
            state["_sqlite_backup_status"] = {
                "ok": False, "state": "backup_error",
                "message": f"SQLite backup failed: {type(backup_exc).__name__}",
                "checked_at": datetime.now().astimezone().isoformat(),
            }
            _print_log(f"⚠️ SQLite remote backup: {type(backup_exc).__name__}")

        # Surface source diagnostics in deployment logs, not only the in-app report.
        for source_line in logs:
            if "матчей после фильтрации" in source_line:
                _print_log(f"SOURCE: {source_line}")

        _print_log(f"FUNNEL: {funnel_counts}")

        update_loader(
            f"✅ Готово! автодобавлено {len(new_bets)} ставок · 🤖 {llm_done} LLM",
            1.0, logs)
        if automatic:
            return True
        time.sleep(1.2)
        loader_ph.empty()
        log_ph.empty()
    except Exception as exc:
        # Provider exceptions can include request URLs or credentials.
        partial = isinstance(exc, ScheduleUnavailable) and exc.partial
        message = (
            "Расписание неполное. Сохранены результаты предыдущего скана." if partial else
            "Источники расписания недоступны или вернули неполное расписание."
            if isinstance(exc, ScheduleUnavailable)
            else f"Сканирование прервано: {type(exc).__name__}."
        )
        _print_log(message)
        active_run = str(state.get("_active_scan_run_id") or "")
        failed_run = {"scan_run_id": active_run}
        partial_cards = []
        if active_run:
            try:
                failed_ledger = ScanLedger(DB_FILE)
                failed_ledger.mark_run_failed(active_run, message, partial=partial)
                failed_run = failed_ledger.get_run(active_run) or failed_run
                partial_cards = failed_ledger.cards_for_run(active_run)
            except Exception as partial_exc:
                _print_log(f"⚠️ Не удалось восстановить скан: {type(partial_exc).__name__}.")
        D2 = _failed_scan_state(
            state.get("data") or D, message,
            run=failed_run, recovered_cards=[] if automatic else partial_cards, logs=logs, days=days,
        )
        if isinstance(exc, ScheduleUnavailable):
            D2["scan_failure"].update(
                status="partial" if partial else "failed", source_status=exc.source_status,
                attempted_at=datetime.now(app_timezone()).isoformat(), scan_run_id=active_run,
            )
        state["data"] = D2
        try:
            saved = usage.set_local_data(D2, schedule_failure_only=automatic or isinstance(exc, ScheduleUnavailable))
            if isinstance(saved, dict):
                state["data"] = saved["data"]
            if saved and active_run and _runtime_secret("github_token_input", "GITHUB_TOKEN"):
                _checkpoint_scan(final=True)
        except Exception as state_exc:
            _print_log(f"⚠️ Не удалось сохранить состояние скана: {type(state_exc).__name__}.")
        if automatic:
            return False
        st.rerun()
    except BaseException:
        # Streamlit navigation/stop signals bypass Exception. Preserve partial cards.
        if "scan_ledger" in locals():
            try:
                scan_ledger.finish_interrupted(run_id=scan_run_id)
            except sqlite3.Error as exc:
                _print_log(f"Не удалось отметить прерывание: {type(exc).__name__}")
        raise
    finally:
        state["_scan_in_progress"] = False
        state.pop("_active_scan_run_id", None)
    # A completed scan should land on the dashboard with the new results visible.
    state["_pending_terminal_navigation_v16"] = "🏠 Дашборд"
    st.rerun()
