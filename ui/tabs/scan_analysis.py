from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st
from ui import scan_runtime

from betting.scan_recommendations import _recheck_value_after_priority_context
from config import LLM_PROVIDERS, MIN_FAVORITE_HISTORY, llm_provider_key_config
from data.context_data import fixture_row_key
from data.fixture_time import fixture_kickoff_local
from data.prematch_context import context_fixture_row, enrich_match_context
from llm.analyst import LLMRateLimitError
from llm.deep_analysis import (
    MAX_TOP_MATCHES,
    analyze_top_matches,
    build_match_dossier,
    last_top_matches_status,
    merge_context_snapshots,
    select_top_matches,
    top_match_shortlist_diagnostics,
)
from model.context_model import context_probabilities
from storage import usage
from ui.tabs.scan_helpers import (
    _attach_top_analysis,
    _provider_api_key,
    _provider_display_name,
    _repeated_probability_vector_diagnostic,
)


def analyze_shortlist(D, cards, engine, context_store, funnel_counts, matches_with_best, logs, scan_now, scan_timezone, sstats_key, token, update_loader):
    # ============ TOP MATCHES · INDEPENDENT AI ANALYSIS ============
    llm_prov = D.get("meta", {}).get(
        "llm_provider", "Groq (бесплатно, быстро)"
    )
    llm_key = "" if scan_runtime.scheduled() else _provider_api_key(llm_prov)
    llm_provider_name = _provider_display_name(llm_prov)
    llm_model = D.get("meta", {}).get("llm_model", "")
    llm_done = 0

    top_diagnostics = top_match_shortlist_diagnostics(
        cards, min_team_history=MIN_FAVORITE_HISTORY,
    )
    ai_now = datetime.now(scan_timezone)
    upcoming_ai_cards = [
        card for card in cards
        if (kickoff := fixture_kickoff_local(card, timezone_name=getattr(scan_timezone, "key", None)))
        and kickoff > ai_now
    ]
    top_match_items = select_top_matches(
        upcoming_ai_cards, limit=MAX_TOP_MATCHES, min_team_history=MIN_FAVORITE_HISTORY,
        allow_low_history=True, prioritize_dashboard_top=True,
    )
    strict_top_count = sum(bool(item.get("history_ready")) for item in top_match_items)
    low_history_top_count = len(top_match_items) - strict_top_count
    logs.append(
        "🏆 TOP MATCHES · независимый shortlist: "
        f"история команд ≥5: {top_diagnostics['enough_venue_history']}; "
        f"недостаточная история: {top_diagnostics['insufficient_venue_history']}; "
        f"без исторических средних: {top_diagnostics['missing_goal_features']}; "
        f"xG-история: {top_diagnostics['with_xg_history']}; "
        f"угловые: {top_diagnostics['with_corners_history']}; "
        f"карточки: {top_diagnostics['with_cards_history']}; "
        f"строгий shortlist {strict_top_count}; "
        f"ознакомительный AI-shortlist без достаточной истории {low_history_top_count}; "
        f"отобрано {len(top_match_items)}/{MAX_TOP_MATCHES}."
    )
    coverage = top_diagnostics.get("division_coverage") or []
    if coverage:
        coverage_text = " · ".join(
            f"{item['league']} [{item['code']}]: "
            f"{item['eligible']}/{item['fixtures']} shortlist, "
            f"макс. дом/выезд {item['max_home_sample']}/{item['max_away_sample']}"
            for item in coverage[:10]
        )
        logs.append("📚 TOP MATCHES · история по лигам: " + coverage_text)

    top_dossiers = []
    top_card_by_id = {}
    if top_match_items:
        # Re-check SStats context specifically for the seven selected matches.
        # This gives priority candidates their own injury/lineup/referee lookups
        # even when the general scan hit its broader provider-call caps.
        priority_rows = [context_fixture_row(item["card"]) for item in top_match_items]

        priority_contexts = {}
        if (sstats_key or token) and priority_rows:
            try:
                priority_contexts, priority_logs = enrich_match_context(
                    priority_rows, sstats_key, token,
                    # Stamp the priority re-fetch at its actual request time,
                    # not at scan start; ContextStore deduplicates fixture + observed_at.
                    now=datetime.now(scan_now.tzinfo) if scan_now.tzinfo else datetime.now(),
                    max_injury_checks=MAX_TOP_MATCHES,
                    max_lineup_checks=MAX_TOP_MATCHES,
                )
                logs.extend(
                    "🏆 TOP SStats: " + str(line) for line in priority_logs
                )
            except Exception as exc:
                logs.append(
                    f"⚠️ TOP SStats context: {type(exc).__name__}; "
                    f"{llm_provider_name} увидит только уже сохранённые подтверждённые данные."
                )

        for rank, item in enumerate(top_match_items, start=1):
            card = item["card"]
            home_name = str(card.get("home_team") or "")
            away_name = str(card.get("away_team") or "")
            date_key = str(card.get("date_iso") or "")[:10]
            context_key = fixture_row_key(home_name, away_name, date_key)
            refreshed_context = priority_contexts.get(context_key)
            context_recheck = {}
            if isinstance(refreshed_context, dict) and refreshed_context:
                previous_best = card.get("best")
                previous_best_exists = bool(previous_best)
                context_recheck = _recheck_value_after_priority_context(
                    card, refreshed_context, context_store=context_store,
                )
                if context_recheck.get("rechecked"):
                    card["market_forecast_at"] = datetime.now(scan_timezone).isoformat()
                    new_best = card.get("best")
                    if not previous_best_exists and new_best:
                        matches_with_best += 1
                        funnel_counts["bet"] += 1
                        funnel_counts["real"] += 1
                        funnel_counts["model_only"] = max(
                            0, int(funnel_counts.get("model_only") or 0) - 1
                        )
                    logs.append(
                        f"🏆 TOP SStats → VALUE: {card.get('match_ru') or card.get('match', 'Матч')} | "
                        f"XI={'подтверждён' if context_recheck.get('new_eligible') else 'нет'} · "
                        f"Value повторно проверен · "
                        + (
                            f"допущено {new_best[1]} @ {float(new_best[2]):.2f}"
                            if new_best else "ставка не прошла остальные Value/EV/Edge/Kelly-гейты"
                        )
                    )
                else:
                    logs.append(
                        f"ℹ️ TOP SStats → VALUE: {card.get('match_ru') or card.get('match', 'Матч')} | "
                        f"новый контекст сохранён, но допуск не изменён: "
                        f"{context_recheck.get('reason') or 'не хватает подтверждений/истории'}."
                    )
            if context_recheck.get("updated"):
                card["context_forecasts"] = context_probabilities(
                    {
                        "H": float(card.get("p1") or 0.0),
                        "D": float(card.get("px") or 0.0),
                        "A": float(card.get("p2") or 0.0),
                    },
                    card.get("api_context") or {},
                    model=scan_runtime.state().get("_context_blender"),
                )
                if hasattr(engine, "match_stats"):
                    try:
                        referee_name = str(
                            ((card.get("api_context") or {}).get("referee") or {}).get("name") or ""
                        ).strip()
                        refreshed_stats = engine.match_stats.predict(
                            home_name, away_name, str(card.get("div") or "G"),
                            referee_id=referee_name or None,
                        )
                        card["historical_stats"] = refreshed_stats
                        features = card.get("independent_features")
                        if isinstance(features, dict):
                            features["markets"] = refreshed_stats
                    except Exception as exc:
                        logs.append(
                            f"ℹ️ TOP SStats referee-history refresh {home_name} — {away_name}: "
                            f"{type(exc).__name__}."
                        )
            card["deep_analysis_context"] = merge_context_snapshots(
                card.get("api_context") or {},
                refreshed_context if isinstance(refreshed_context, dict) else {},
            )
            dossier = build_match_dossier(card)
            # Recheck inputs are one-scan working data, not forecast history.
            card.pop("_value_recheck", None)
            dossier["shortlist_rank"] = rank
            top_dossiers.append(dossier)
            top_card_by_id[dossier["fixture_id"]] = {
                "card": card,
                "favorite": item,
            }

        # Never persist temporary Value recheck inputs on non-shortlisted cards.
        for _card in cards:
            if isinstance(_card, dict):
                _card.pop("_value_recheck", None)

        if scan_runtime.scheduled():
            logs.append("Автоскан · платные разборы ИИ отключены.")
        elif not llm_key:
            reason = (
                f"Не задан ключ {llm_provider_key_config(llm_prov)['env']}."
            )
            logs.append(
                f"🏆 TOP MATCHES: кандидаты найдены, но {llm_provider_name} не вызван — {reason}"
            )
            logs.append(
                f"🏆 TOP MATCHES · AI STATUS: missing_key · {llm_provider_name} · {reason}"
            )
        elif usage.llm_remaining() <= 0:
            reason = "Дневной лимит AI-запросов исчерпан."
            logs.append(
                f"🏆 TOP MATCHES: кандидаты найдены, но {reason}"
            )
            logs.append(
                f"🏆 TOP MATCHES · AI STATUS: daily_limit · {llm_provider_name} · {reason}"
            )
        elif top_dossiers:
            update_loader(
                f"🏆 {llm_provider_name} Deep Analysis · {len(top_dossiers)} матчей одним пакетом",
                0.94, logs,
            )
            try:
                top_analyses = analyze_top_matches({
                    "api_key": llm_key,
                    "provider": llm_prov,
                    "model": llm_model,
                    "candidates": top_dossiers,
                })
            except LLMRateLimitError as exc:
                top_analyses = {}
                retry_after = exc.retry_after_seconds
                logs.append(
                    f"⛔ {llm_provider_name} ограничил пакетный TOP MATCHES анализ. "
                    + (
                        f"Повторить скан примерно через {retry_after:.0f} сек."
                        if retry_after is not None
                        else "Повторите скан после сброса лимита провайдера."
                    )
                )
            except Exception as exc:
                top_analyses = {}
                logs.append(
                    f"⚠️ {llm_provider_name} TOP MATCHES: {type(exc).__name__}: {str(exc)[:140]}"
                )

            ai_received_at = datetime.now(timezone.utc)
            ai_status = last_top_matches_status()
            actual_llm_provider = str(ai_status.get("provider") or llm_prov)
            actual_llm_model = str(ai_status.get("model") or (
                LLM_PROVIDERS.get(actual_llm_provider, {}).get("model") or llm_model
            ))
            actual_llm_name = _provider_display_name(actual_llm_provider)
            logs.append(
                "🏆 TOP MATCHES · AI STATUS: "
                + str(ai_status.get("state") or "unknown")
                + f" · {actual_llm_name} · {actual_llm_model or 'модель не указана'} · "
                + str(ai_status.get("message") or "нет подробностей")
            )
            for fixture_id, analysis in top_analyses.items():
                target = top_card_by_id.get(fixture_id)
                if not target:
                    continue
                card = target["card"]
                kickoff = fixture_kickoff_local(card, timezone_name=getattr(scan_timezone, "key", None))
                if kickoff is None or kickoff <= ai_received_at:
                    logs.append(f"⏱ AI-разбор вне предматчевого окна: {card.get('match', '')}.")
                    continue
                _attach_top_analysis(
                    card, analysis, fixture_id,
                    {**ai_status, "provider": actual_llm_provider, "model": actual_llm_model},
                    ai_received_at,
                )
                if card["ai_crosscheck"].get("status") == "disagreement":
                    logs.append(
                        f"⚠️ AI CROSS-CHECK: {card.get('match_ru') or card.get('match')}: "
                        f"модель {card['ai_crosscheck'].get('main_pick')} · "
                        f"AI {card['ai_crosscheck'].get('ai_pick')} · "
                        "ручная проверка расхождения; Value/EV/Edge/Kelly не изменены."
                    )
                elif card["ai_crosscheck"].get("status") == "agreement":
                    logs.append(
                        f"✅ AI CROSS-CHECK: {card.get('match_ru') or card.get('match')}: "
                        f"модель и независимый AI согласны по "
                        f"{card['ai_crosscheck'].get('main_pick')}; "
                        "это диагностическое согласие, не дополнительное доказательство Value."
                    )
                llm_done += 1

            logs.append(
                f"🏆 {llm_provider_name} Deep Analysis: {llm_done}/{len(top_dossiers)} "
                "досье получено одним пакетным запросом."
            )
            for dossier in top_dossiers:
                card = top_card_by_id[dossier["fixture_id"]]["card"]
                if not card.get("deep_analysis"):
                    logs.append(
                        f"ℹ️ {llm_provider_name} не вернул валидный разбор: "
                        f"{dossier['match']['home']} — {dossier['match']['away']}."
                    )
    else:
        reason = (
            "Нет корректных матчей для независимого AI-разбора: нужны названия "
            "обеих команд и идентифицируемая дата/игровое событие. Недостаточная "
            "история сама по себе больше не блокирует ознакомительный разбор."
        )
        logs.append("🏆 TOP MATCHES: " + reason)
        logs.append(
            f"🏆 TOP MATCHES · AI STATUS: no_candidates · {llm_provider_name} · {reason}"
        )

    # Temporary Value recheck inputs are never persisted to cards or the ledger,
    # including scans where the AI shortlist is empty or the API key is missing.
    for _card in cards:
        if isinstance(_card, dict):
            _card.pop("_value_recheck", None)

    vector_diagnostic = _repeated_probability_vector_diagnostic(cards)
    if vector_diagnostic is not None:
        dominant = vector_diagnostic["vector"]
        diagnostic_text = (
            f"{dominant[0]:.1%}/{dominant[1]:.1%}/{dominant[2]:.1%}"
        )
        if vector_diagnostic["warning"]:
            logs.append(
                "⚠️ Повторяющийся сырой 1X2-вектор: "
                f"{vector_diagnostic['dominant_count']}/{vector_diagnostic['total']} матчей "
                f"({vector_diagnostic['dominant_share']:.0%}) имеют примерно "
                f"{diagnostic_text}; уникальных векторов "
                f"{vector_diagnostic['unique_vectors']}. Проверь полноту истории "
                "SStats и соответствие LeagueId/Div. Прогнозы и Value-гейты не изменены."
            )
        else:
            logs.append(
                "✅ Диагностика 1X2: "
                f"{vector_diagnostic['unique_vectors']} разных векторов на "
                f"{vector_diagnostic['total']} матчах; доминирующий вектор "
                f"{vector_diagnostic['dominant_count']}/{vector_diagnostic['total']} "
                f"({vector_diagnostic['dominant_share']:.0%})."
            )

    return llm_prov, llm_model, llm_done, matches_with_best
