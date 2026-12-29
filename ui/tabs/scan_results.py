from __future__ import annotations

import html
from datetime import datetime

import streamlit as st

from betting.event_shortlist import build_best_market_events, build_market_coverage
from betting.kelly import market_type
from betting.market_math import proportional_devig
from betting.market_ranking import market_forecast_summary, rank_market_forecasts
from betting.ranking import (
    favorite_display,
    model_favorite,
    rank_best_fixtures,
    rank_model_favorites_with_minimum,
)
from betting.risk import MIN_BET_ODDS
from betting.scan_recommendations import _qualified_bet_cards
from config import (
    MAX_RECOMMENDED_MATCHES,
    MIN_FAVORITE_HISTORY,
    MIN_RECOMMENDED_MATCHES,
    STRONG_FORECAST_MIN_PROB,
)
from data.fixture_merge import is_sstats_market_source
from data.fixture_time import app_timezone
from llm.deep_analysis import (
    MAX_TOP_MATCHES,
    analysis_with_market_percentages,
    build_match_dossier,
    saved_top_match_opinion,
    select_top_matches,
    top_match_shortlist_diagnostics,
)
from ui.cards import day_label, parse_card_date, render_fixture_header
from ui.tabs.scan_helpers import MARKET_FORECAST_DISPLAY_LIMIT, _provider_display_name, render_ai_refresh
from ui.tabs.scan_manual import _render_context_comparison, _render_manual_odds_block


def render_results(D, visible_cards, min_prob, kelly_frac, min_edge):
    fn = D.get("funnel")
    if fn:
        st.success(
            f"🧠 Обучено {fn.get('trained', 0)} · "
            f"📡 Источников {fn.get('src', 0)} · "
            f"🎯 Найдено {fn.get('found', 0)} · "
            f"🤖 Автодобавлено {fn.get('added', 0)} · "
            f"💰 Заморожено {fn.get('frozen', 0):.0f} · "
            f"🤖 LLM: {fn.get('llm', 0)}"
        )
    report_lines = [
        str(line) for line in (D.get("report", []) or [])
    ]
    history_lines = [
        line for line in report_lines
        if "SStats history" in line or "SStats LeagueId" in line
    ]
    history_is_unavailable = any(
        "загружено 0 FT-матчей" in line
        or "нет ни одного безопасно определённого LeagueId" in line
        or "API key отсутствует" in line
        for line in history_lines
    )
    if history_is_unavailable:
        st.warning(
            "История команд SStats пока не подтверждена. "
            "Раскрой диагностику ниже: там показаны LeagueId, "
            "загруженные FT-результаты и точная причина отказа."
        )
    else:
        history_status = history_lines or [
            line for line in report_lines
            if "Исторический архив не перечитывался" in line
            or "Готовой модели в кэше нет." in line
        ]
        if history_status:
            st.caption(" · ".join(history_status[-2:]))
    with st.expander("Расширенная диагностика", expanded=False):
        for line in report_lines:
            st.text(line)

    all_cards = list(visible_cards)
    if not all_cards:
        st.info("Предстоящих матчей с готовым прогнозом пока нет.")
        return

    live_panel = st.expander("Текущие коэффициенты · все линии", key="scan_live_prices", on_change="rerun")
    if live_panel.open:
        from ui.tabs.dashboard import scanner_prices
        with live_panel:
            scanner_prices(all_cards)
    st.caption("Ниже — снимок последнего скана. Текущие цены доступны в разделе «Все линии» выше.")
    qualified = _qualified_bet_cards(all_cards)
    try:
        from betting.ranking import rank_score
        qualified.sort(key=lambda c: (
            -rank_score(c),
            -float((c.get("verdict") or {}).get("ev") or -1),
            -float((c.get("verdict") or {}).get("prob") or 0),
        ))
    except Exception:
        qualified.sort(key=lambda c: -float(
            (c.get("verdict") or {}).get("ev") or -1))

    # Forecast favorites are ranked independently of bookmaker value gates.
    # They are displayed as model probabilities, never as guaranteed winners
    # or automatic betting recommendations.
    favorite_history_floor = MIN_FAVORITE_HISTORY
    favorite_matches = rank_model_favorites_with_minimum(
        all_cards,
        minimum=MIN_RECOMMENDED_MATCHES,
        limit=MAX_RECOMMENDED_MATCHES,
        min_sample_games=favorite_history_floor,
    )
    low_history_favorites = sum(
        1 for item in favorite_matches if not item.get("history_sufficient", False)
    )
    strong_favorites = sum(
        1 for item in favorite_matches
        if item.get("history_sufficient", False)
        and item.get("calibration_ready", True)
        and float(item.get("probability") or 0.0) >= STRONG_FORECAST_MIN_PROB
    )
    st.subheader("Самые вероятные исходы 1X2")
    st.caption(
        f"Показано {len(favorite_matches)} уникальных матчей: целевой минимум {MIN_RECOMMENDED_MATCHES}, "
        f"максимум {MAX_RECOMMENDED_MATCHES}. Сильных прогнозов ≥{STRONG_FORECAST_MIN_PROB:.0%} "
        f"с историей ≥{favorite_history_floor} и калибровкой лиги: {strong_favorites}. "
        "Сортировка прежде всего по вероятности. Матчи с короткой историей явно помечаются "
        "и не считаются сильными сигналами. Это прогнозы, не гарантии победы."
    )
    if low_history_favorites:
        st.caption(
            f"Матчей с историей менее {favorite_history_floor} игр хотя бы у одной команды: "
            f"{low_history_favorites}. Они остаются в списке как прогнозы с ограниченной историей."
        )
    uncalibrated_count = sum(
        1 for item in favorite_matches
        if item.get("history_sufficient", False)
        and not item.get("calibration_ready", True)
    )
    if uncalibrated_count:
        st.caption(
            f"Матчей с достаточной историей, но без обученного калибратора своей лиги: "
            f"{uncalibrated_count}. Их проценты показываются как сырые вероятности, "
            "без статуса сильного сигнала."
        )
    if len(favorite_matches) < MIN_RECOMMENDED_MATCHES:
        st.caption(
            f"В текущем расписании доступно только {len(favorite_matches)} уникальных "
            "матчей с корректным распределением вероятностей. Недостающие матчи не создаются искусственно."
        )
    if favorite_matches:
        favorite_columns = st.columns(2)
        for favorite_rank, favorite_item in enumerate(favorite_matches[:10], start=1):
            favorite_card = favorite_item["card"]
            favorite_match = str(
                favorite_card.get("match_ru") or favorite_card.get("match") or "Матч"
            )
            favorite_league = str(favorite_card.get("league") or "Футбол")
            favorite_date_text = str(favorite_card.get("date") or "")
            favorite_time_text = str(favorite_card.get("time") or "").strip()
            favorite_kickoff = favorite_date_text
            if favorite_time_text and favorite_time_text not in favorite_date_text:
                favorite_kickoff = " · ".join(
                    value for value in (favorite_date_text, favorite_time_text) if value
                )
            favorite_probability = float(favorite_item["probability"])
            favorite_margin = float(favorite_item["probability_margin"])
            favorite_sample = int(favorite_item["sample_games"])
            favorite_history_sufficient = bool(
                favorite_item.get("history_sufficient", False)
            )
            favorite_calibration_ready = bool(
                favorite_item.get("calibration_ready", True)
            )
            favorite_strength_label = (
                "ОГРАНИЧЕННАЯ ИСТОРИЯ · НЕ СИЛЬНЫЙ СИГНАЛ"
                if not favorite_history_sufficient
                else "СЫРАЯ ВЕРОЯТНОСТЬ · НЕТ КАЛИБРАТОРА ЛИГИ"
                if not favorite_calibration_ready
                else f"СИЛЬНЫЙ ПРОГНОЗ ≥{STRONG_FORECAST_MIN_PROB:.0%} · КАЛИБРОВАН"
                if favorite_probability >= STRONG_FORECAST_MIN_PROB
                else f"НИЖЕ ПОРОГА СИЛЬНОГО ПРОГНОЗА {STRONG_FORECAST_MIN_PROB:.0%}"
            )
            favorite_strength_title = (
                "МАЛО ИСТОРИИ" if not favorite_history_sufficient
                else favorite_item["strength"] if favorite_calibration_ready
                else "НЕ КАЛИБРОВАНО"
            )
            display_favorite = favorite_display(favorite_item)
            favorite_outcome_html = (
                f"{html.escape(display_favorite['label'])} · {favorite_probability:.1%}"
                if display_favorite.get("calibrated", False)
                else html.escape(display_favorite["label"])
            )
            model_distribution = " · ".join(
                f"{label} {float(favorite_card.get(field) or 0):.1%}"
                for field, label in (("p1", "П1"), ("px", "X"), ("p2", "П2"))
            )
            model_distribution_label = (
                "Вероятности модели"
                if favorite_calibration_ready
                else "СЫРЫЕ вероятности · калибратор этой лиги не обучен"
            )
            market_distribution_html = ""
            if market_line := proportional_devig(
                favorite_card.get("market_odds") or {},
                ("П1", "X", "П2"),
                bookmaker_by_pick=favorite_card.get("bookmaker_by_pick") or {},
            ):
                market_pick = max(market_line, key=market_line.get)
                market_distribution = " · ".join(
                    f"{label} {market_line[pick]:.1%}"
                    for pick, label in (("П1", "П1"), ("X", "X"), ("П2", "П2"))
                )
                market_distribution_html = (
                    "<div style='color:#82c8e5;font-size:11px;margin-top:4px'>"
                    f"Рынок без маржи: {html.escape(market_distribution)} · "
                    f"фаворит рынка: {html.escape(market_pick)}</div>"
                )
            with favorite_columns[(favorite_rank - 1) % 2]:
                st.markdown(
                    "<div style='padding:13px 15px;margin:7px 0;border:1px solid rgba(118,159,180,.28);"
                    "border-radius:12px;background:linear-gradient(120deg,rgba(22,42,54,.9),rgba(15,24,32,.94))'>"
                    f"<div style='display:flex;justify-content:space-between;gap:8px;color:#9eb1bd;font-size:11px'>"
                    f"<span>#{favorite_rank} · {html.escape(favorite_league)}</span>"
                    f"<span>{html.escape(favorite_strength_title)}</span></div>"
                    f"<div style='font-weight:750;font-size:16px;color:#f0f5f7;margin:7px 0 4px'>"
                    f"{html.escape(favorite_match)}</div>"
                    f"<div style='color:#8fd8bd;font-weight:800;font-size:17px'>"
                    f"{favorite_outcome_html}</div>"
                    f"<div style='color:#d4e0e6;font-size:11px;margin-top:4px'>"
                    f"{html.escape(model_distribution_label)}: {html.escape(model_distribution)}</div>"
                    + market_distribution_html
                    + f"<div style='color:#b7c2c9;font-size:11px;margin-top:2px'>"
                    f"{html.escape(favorite_strength_label)}</div>"
                    f"<div style='color:#9aaab3;font-size:12px;margin-top:4px'>"
                    f"{html.escape(favorite_kickoff or 'Время начала уточняется')} · "
                    f"отрыв от второго исхода {favorite_margin:.1%} · история команд {favorite_sample} матчей"
                    f"</div><div style='color:#8fd8bd;font-size:11px;margin-top:3px'>"
                    f"Сортировка: вероятность → отрыв → история · это не гарантия"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
    else:
        st.info(
            f"Нет матчей с достаточной историей команд (не менее {favorite_history_floor} "
            "завершённых матчей у каждой команды). Прогнозы без этой базы не выдаются за фаворитов."
        )

    st.subheader("Подтверждённые Value-сигналы")
    st.caption(
        "Этот отдельный список намеренно строгий: полная линия одного букмекера, "
        "подтверждённый Edge и EV от 5%, положительный Kelly. Здесь может быть 0–2 матча, "
        "даже когда в расписании намного больше событий."
    )
    if not qualified:
        st.markdown(
            "<div class='pick-story' style='animation:none'><div class='pick-choice'>Пока нет ставки, которую можно подтвердить</div>"
            "<div class='pick-ai'><b>Почему так?</b>Для рекомендации нужны совпавшие реальные коэффициенты и пройденные фильтры. "
            "Сканер не будет придумывать котировки или добавлять слабый вариант ради заполнения списка.</div></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown("<div class='pick-feed'>", unsafe_allow_html=True)
        for rank, card in enumerate(qualified[:5], start=1):
            verdict = card.get("verdict") or {}
            match_name = str(card.get("match_ru") or card.get("match") or "Матч")
            league_name = str(card.get("league") or "Футбол")
            best_result = card.get("best")
            # best_value_market: (market_type, pick, odd, EV, probability, Kelly stake).
            _market, best_pick, best_odd, best_ev, best_prob, best_stake = best_result[:6]
            pick_name = str(verdict.get("label") or best_pick)
            bookmaker = str((card.get("bookmaker_by_pick") or {}).get(best_pick) or "Букмекер не указан")
            date_text = str(card.get("date") or "")
            time_text = str(card.get("time") or "")
            kickoff = " · ".join(v for v in (date_text, time_text) if v)
            try:
                edge_value = float(verdict.get("edge"))
                edge_text = f"Edge +{edge_value:.1%}"
            except (TypeError, ValueError):
                edge_text = "Edge —"
            try:
                ev_text = f"EV +{float(best_ev):.1%}"
            except (TypeError, ValueError):
                ev_text = "EV —"
            prob_text = f"Итоговая оценка {float(best_prob):.1%}"
            model_prob = verdict.get("model_prob")
            model_chip = (
                f"<span class='pick-chip'>Модель {float(model_prob):.1%}</span>"
                if model_prob is not None else ""
            )
            xg_chip = (
                "<span class='pick-chip'>xG proxy учтён</span>"
                if card.get("xg_modelled_used") else
                "<span class='pick-chip'>xG провайдера учтён</span>"
                if card.get("xg_used") else
                "<span class='pick-chip'>без xG</span>"
            )
            stake_text = f"Kelly {float(verdict.get('kelly_pct') or 0):.1%}"
            reason_items = verdict.get("reasons") or []
            reasons_html = (
                "<ul style='margin:6px 0 0 18px;padding:0'>"
                + "".join(f"<li>{html.escape(str(reason))}</li>" for reason in reason_items[:4])
                + "</ul>"
                if reason_items else ""
            )
            market_analysis = str(verdict.get("market_analysis") or "").strip()
            market_analysis_html = (
                "<div class='pick-ai'><b>Анализ рынка</b>" + html.escape(market_analysis) + "</div>"
                if market_analysis else ""
            )
            independent_note = saved_top_match_opinion(card)
            independent_html = (
                "<div class='pick-ai'><b>Независимый анализ ИИ</b>"
                + html.escape(independent_note) + "</div>"
                if independent_note else
                "<div class='pick-ai pick-ai-empty'><b>Независимый анализ</b>"
                "Не получен для этого матча; решение основано на основной модели и проверенной линии букмекера.</div>"
            )
            st.markdown(
                f"<article class='pick-story' style='animation-delay:{min(rank-1,4)*55}ms'>"
                f"<div class='pick-story-top'><span class='pick-league'>{html.escape(league_name)}</span>"
                f"<span class='pick-status'>ПРОШЛО ФИЛЬТРЫ</span></div>"
                f"{render_fixture_header(card)}"
                f"<div class='pick-match'>{html.escape(match_name)}</div>"
                f"<div class='pick-time'>{html.escape(kickoff or 'Время начала уточняется')}</div>"
                f"<div class='pick-divider'></div><div class='pick-choice-label'>КОНКРЕТНАЯ СТАВКА · {html.escape(str(_market))}</div>"
                f"<div class='pick-choice'>{html.escape(pick_name)}</div>"
                f"<div class='pick-meta'>"
                f"<span class='pick-chip'>Коэффициент {float(best_odd):.2f}</span>"
                f"<span class='pick-chip'>{html.escape(prob_text)}</span>"
                f"<span class='pick-chip'>{html.escape(edge_text)}</span>"
                f"<span class='pick-chip'>{html.escape(ev_text)}</span>"
                f"<span class='pick-chip'>{html.escape(stake_text)}</span>"
                f"{model_chip}{xg_chip}</div>"
                f"<div class='pick-ai'><b>Линия букмекера</b>{html.escape(bookmaker)}"
                f" · Источник: {html.escape(str(card.get('odds_source') or 'SStats'))}</div>"
                f"<div class='pick-ai'><b>Почему прошла отбор</b>{reasons_html}"
                f"Только полная линия одного букмекера; Edge и EV не ниже 5%; Kelly положительный.</div>"
                f"{market_analysis_html}{independent_html}</article>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([2, 3, 2])
    sort_mode = c1.selectbox(
        "Сортировка",
        ["По сбалансированному рейтингу",
         "По EV (высокие сначала)",
         "По вероятности (высокие сначала)",
         "По дате (ближайшие сначала)"],
        index=0,
        key="scanner_sort_v5")
    display_mode = c2.selectbox(
        "Что показывать",
        ["⭐ Вероятные исходы (все матчи)",
         "🎯 Только подтверждённый Value-shortlist",
         "Все матчи с реальными котировками"],
        index=0,
        key="scanner_display_mode_v4",
    )
    probability_mode = display_mode.startswith("⭐")
    recommendation_mode = display_mode.startswith("🎯")
    group_by_day = c3.checkbox("Группировать по дням", True,
                                key="scanner_group_by_day")

    # The combined shortlist is intentionally one best pick per fixture.
    # Dedicated market tabs must never inherit that 1X2/global-best filter:
    # each market is recalculated across the complete fixture pool.
    cards_view = qualified if recommendation_mode else all_cards
    market_pool = list(all_cards)
    if not recommendation_mode and not probability_mode:
        market_pool = [card for card in market_pool if any(
            (card.get("bookmaker_by_pick") or {}).get(pick)
            for field in ("market_odds", "total_market_odds", "btts_market_odds",
                          "stat_market_odds", "asian_handicap_market_odds")
            for pick in (card.get(field) or {})
        )]
        cards_view = list(market_pool)
    if recommendation_mode:
        st.caption(
            "Показаны только исходы, прошедшие строгую проверку Value/EV/Edge/Kelly. "
            "Для просмотра остальных матчей переключитесь на прогнозный режим."
        )
    elif probability_mode:
        st.caption(
            "По умолчанию показываются все найденные матчи, отсортированные по вероятнейшему "
            "исходу 1X2. Отдельные вкладки также показывают весь пул событий; отсутствие цены "
            "или Value не скрывает прогноз и не превращает его в ставку."
        )
    else:
        st.caption(
            "Показаны матчи с доступными котировками. Для полного списка событий выберите "
            "«Вероятные исходы (все матчи)»."
        )

    if sort_mode.startswith("По дате"):
        cards_view.sort(key=lambda c: parse_card_date(c))
    elif sort_mode.startswith("По вероятности"):
        cards_view.sort(key=lambda c: (
            -float((model_favorite(c) or {}).get("probability") or 0.0),
            -float((model_favorite(c) or {}).get("probability_margin") or 0.0),
            -int((model_favorite(c) or {}).get("sample_games") or 0),
        ))
    elif sort_mode.startswith("По EV"):
        cards_view.sort(
            key=lambda c: -(c.get("verdict", {}).get("ev") or -1))
    else:
        try:
            from betting.ranking import rank_score
            cards_view.sort(key=lambda c: -rank_score(c))
        except Exception:
            cards_view.sort(key=lambda c: -float(
                (c.get("verdict", {}).get("prob") or 0)))

    if not market_pool:
        st.warning("Матчи для отображения не найдены.")
        return
    if recommendation_mode and not cards_view:
        st.info(
            "Общий shortlist пуст, но отдельные рынки ниже всё равно проверяются "
            "по всем матчам — хорошие варианты на тоталы, BTTS, угловые или карточки "
            "не зависят от наличия сигнала 1X2."
        )

    quote_counts = {
        "winner": sum(
            bool(x.get("market_odds")) and is_sstats_market_source(x.get("odds_source"))
            for x in market_pool
        ),
        "goals": sum(
            bool(x.get("total_market_odds")) and is_sstats_market_source(x.get("total_odds_source"))
            for x in market_pool
        ),
        "btts": sum(
            bool(x.get("btts_market_odds")) and is_sstats_market_source(x.get("btts_odds_source"))
            for x in market_pool
        ),
        "corners": sum(
            is_sstats_market_source(x.get("extra_market_source"))
            and any(str(k).startswith("Угл ") for k in (x.get("stat_market_odds") or {}))
            for x in market_pool
        ),
        "cards": sum(
            is_sstats_market_source(x.get("extra_market_source"))
            and any(str(k).startswith("Карты ") for k in (x.get("stat_market_odds") or {}))
            for x in market_pool
        ),
        "handicap": sum(
            bool(x.get("asian_handicap_market_odds"))
            and is_sstats_market_source(x.get("extra_market_source"))
            for x in market_pool
        ),
    }
    signal_counts = {
        family: sum(
            isinstance((x.get("best_by_market") or {}).get(family), dict)
            for x in market_pool
        )
        for family in ("winner", "goals", "btts", "corners", "cards")
    }
    ranked_forecast_pool = {
        family: rank_market_forecasts(market_pool, family)
        for family in ("winner", "goals", "btts", "corners", "cards")
    }
    top_match_diagnostics = top_match_shortlist_diagnostics(
        market_pool, min_team_history=MIN_FAVORITE_HISTORY,
    )
    top_match_candidates = select_top_matches(
        market_pool, limit=MAX_TOP_MATCHES, min_team_history=MIN_FAVORITE_HISTORY,
        prioritize_dashboard_top=True,
    )
    best_match_diagnostics = {}
    best_match_pool = rank_best_fixtures(
        market_pool,
        now=datetime.now(app_timezone()),
        limit=None,
        min_sample_games=MIN_FAVORITE_HISTORY,
        min_probability=0.52,
        include_limited_history=False,
        require_calibration=False,
        diagnostics=best_match_diagnostics,
    )
    best_matches = best_match_pool[:10]

    # A passable BET is not just a high model probability: require the
    # same conservative portfolio gates used by the automatic portfolio.
    passable_bets = _qualified_bet_cards(market_pool)
    try:
        passable_bets.sort(key=lambda c: (
            -rank_score(c),
            -float((c.get("verdict") or {}).get("ev") or -1),
            -float((c.get("verdict") or {}).get("prob") or 0),
        ))
    except Exception:
        passable_bets.sort(
            key=lambda c: -float((c.get("verdict") or {}).get("ev") or -1)
        )
    passable_bets = passable_bets[:10]

    passable_diagnostics = {}
    passable_pool = rank_best_fixtures(
        market_pool,
        now=datetime.now(app_timezone()),
        limit=None,
        min_sample_games=MIN_FAVORITE_HISTORY,
        min_probability=STRONG_FORECAST_MIN_PROB,
        include_limited_history=True,
        require_calibration=True,
        diagnostics=passable_diagnostics,
    )
    passable_watchlist = [
        item for item in passable_pool
        if item.get("history_ready")
        and item.get("probability_ready")
        and not item.get("calibration_ready")
    ][:10]
    forecast_counts = {
        family: len(items) for family, items in ranked_forecast_pool.items()
    }
    strong_forecast_counts = {
        family: sum(bool(item.get("strong_forecast")) for item in items)
        for family, items in ranked_forecast_pool.items()
    }
    market_tabs = st.tabs([
        "🏆 Лучшие события · все рынки",
        f"Тоталы · прогнозы {forecast_counts['goals']} (сильных {strong_forecast_counts['goals']}) / Value {signal_counts['goals']} / цены {quote_counts['goals']}",
        f"{'Общий shortlist' if recommendation_mode else 'Все матчи'} ({len(cards_view)})",
        f"1X2 · прогнозы {forecast_counts['winner']} (сильных {strong_forecast_counts['winner']}) / Value {signal_counts['winner']} / цены {quote_counts['winner']}",
        f"BTTS · прогнозы {forecast_counts['btts']} (сильных {strong_forecast_counts['btts']}) / Value {signal_counts['btts']} / цены {quote_counts['btts']}",
        f"Угловые · прогнозы {forecast_counts['corners']} (сильных {strong_forecast_counts['corners']}) / Value {signal_counts['corners']} / цены {quote_counts['corners']}",
        f"Карточки · прогнозы {forecast_counts['cards']} (сильных {strong_forecast_counts['cards']}) / Value {signal_counts['cards']} / цены {quote_counts['cards']}",
        f"Форы · котировки {quote_counts['handicap']}",
        f"🏆 ЛУЧШИЕ / VALUE · {len(best_matches)}/{len(passable_bets)}",
        f"🔎 AI-ДОСЬЕ · {len(top_match_candidates)}/{MAX_TOP_MATCHES}",
    ])

    def _market_recommendation(card, family):
        return (card.get("best_by_market") or {}).get(family)

    def _global_market_recommendation(card):
        best = card.get("best")
        if not isinstance(best, (tuple, list)) or len(best) < 2:
            return None
        pick = str(best[1])
        kind = market_type(pick)
        family = (
            "winner" if kind == "1X2"
            else "goals" if kind == "OU"
            else "btts" if kind == "BTTS"
            else "corners" if kind == "STAT" and pick.startswith("Угл ")
            else "cards" if kind == "STAT" and pick.startswith("Карты ")
            else None
        )
        recommendation = _market_recommendation(card, family) if family else None
        candidate = (recommendation or {}).get("best")
        return (
            recommendation
            if isinstance(candidate, (tuple, list)) and len(candidate) >= 2
            and str(candidate[1]) == pick
            else None
        )

    def _market_summary_caption(card, family):
        summary = market_forecast_summary(card, family)
        if not summary:
            return None
        details = [
            f"Модельный прогноз: {summary['label']} — {summary['probability']:.1%}",
        ]
        if summary.get("reference_line") is not None:
            details.append(f"контрольная линия {summary['reference_line']:g}")
        if summary.get("expected_total") is not None:
            details.append(f"ожидаемый тотал {summary['expected_total']:.2f}")
        history_n = int(summary.get("history_matches") or 0)
        if family in {"corners", "cards"}:
            details.append(
                f"история лиги {history_n}; домашняя/выездная выборка "
                f"{summary.get('home_team_games', 0)}/{summary.get('away_team_games', 0)}"
            )
        elif summary.get("team_samples"):
            details.append(
                f"минимальная выборка матчей команд: {summary['team_samples']}"
            )
        return " · ".join(details)

    def _render_ranked_market_card(card, family):
        st.markdown(render_fixture_header(card), unsafe_allow_html=True)
        _render_context_comparison(card)
        summary = market_forecast_summary(card, family)
        summary_text = _market_summary_caption(card, family)
        if summary is not None and summary_text:
            strength_threshold = float(
                summary.get("strength_threshold") or STRONG_FORECAST_MIN_PROB
            )
            if not summary.get("history_sufficient", True):
                strength_label = "НЕДОСТАТОЧНО ИСТОРИИ КОМАНД (нужно не менее 10 матчей)"
            elif (
                summary.get("strong_forecast")
                and bool((card.get("context_quality") or {}).get("strong_value_eligible"))
            ):
                strength_label = f"СИЛЬНЫЙ ПРОГНОЗ ≥{strength_threshold:.0%}"
            elif summary.get("strong_forecast"):
                strength_label = "Strong заблокирован: нет подтверждённого XI и/или судьи"
            else:
                strength_label = f"ниже порога сильного прогноза {strength_threshold:.0%}"
            st.caption(
                f"{strength_label} · {summary_text} · прогноз модели, не гарантия и не подтверждённая ставка"
            )
        else:
            st.caption(
                "Для этого матча нет достаточной истории, чтобы рассчитать отдельный прогноз этого рынка."
            )
        _render_manual_odds_block(
            card, D, kelly_frac, min_prob, min_edge,
            market_filter=family,
            market_recommendation=_market_recommendation(card, family),
        )

    def _sort_market_cards(cards, family):
        def _key(card):
            recommendation = _market_recommendation(card, family)
            result = (recommendation or {}).get("verdict") or {}
            summary = market_forecast_summary(card, family) or {}
            market_probability = float(summary.get("probability") or 0.0)
            market_history = int(summary.get("history_matches") or 0)
            market_team_sample = int(summary.get("team_samples") or 0)
            if sort_mode.startswith("По дате"):
                return (0 if recommendation else 1, parse_card_date(card))
            if sort_mode.startswith("По вероятности"):
                # Every tab ranks with its own event probability; 1X2 is
                # never used as a proxy for totals, BTTS, corners or cards.
                return (
                    -market_probability,
                    -market_history,
                    -market_team_sample,
                )
            if sort_mode.startswith("По EV"):
                return (
                    0 if recommendation else 1,
                    -float(result.get("ev") or -1.0),
                    -market_probability,
                )
            return (
                0 if recommendation else 1,
                -float((recommendation or {}).get("score") or -1.0),
                -market_probability,
                -market_history,
                -market_team_sample,
            )
        return sorted(cards, key=_key)

    # Forecast lists are market-specific. They are not derived from the
    # global 1X2 shortlist and do not repeat every fixture on every tab.
    goal_cards = (
        [card for card in market_pool if _market_recommendation(card, "goals")]
        if recommendation_mode else
        [item["card"] for item in rank_market_forecasts(
            market_pool, "goals", limit=MARKET_FORECAST_DISPLAY_LIMIT,
            mode="balanced" if sort_mode.startswith("По сбалансированному") else "probability",
        )] if probability_mode else
        [card for card in market_pool if card.get("total_market_odds")]
    )
    goal_cards = _sort_market_cards(goal_cards, "goals")
    with market_tabs[1]:
        st.caption(
            "Тоталы ранжируются независимо по всем матчам. Проверка конкретной линии "
            "против исторической средней лиги оценивает прогноз модели, но сама по себе "
            "не доказывает преимущество над букмекером. Для портфеля отдельно проверяется "
            "только полный матч ТБ/ТМ 2.5 против букмекерского рынка."
        )
        if not goal_cards:
            st.info(
                "В этом скане нет тоталов, прошедших собственную проверку, "
                "согласованную линию одного букмекера и пороги Value/EV/Kelly."
            )
        elif quote_counts["goals"] == 0:
            st.info(
                "Котировок на тоталы в источниках нет. Модельные оценки не являются "
                "ставкой без реальной цены."
            )
        st.caption(
            f"Показаны отдельные прогнозы тотала, ранжированные по вероятности события "
            f"(не по рейтингу 1X2); максимум {MARKET_FORECAST_DISPLAY_LIMIT} матчей."
        )
        for card in goal_cards:
            _render_ranked_market_card(card, "goals")

    with market_tabs[2]:
        if not cards_view:
            st.info("В общем shortlist нет ставок, прошедших все пороги. Отдельные вкладки рынков проверяются независимо.")
        elif group_by_day:
            grouped = {}
            for card in cards_view:
                grouped.setdefault(day_label(parse_card_date(card)), []).append(card)
            sorted_groups = sorted(grouped.items(), key=lambda kv: parse_card_date(kv[1][0]))
            for label, items in sorted_groups:
                st.markdown(f"### {label} · {len(items)} матч.")
                for card in items:
                    st.markdown(render_fixture_header(card), unsafe_allow_html=True)
                    _render_context_comparison(card)
                    _render_manual_odds_block(
                        card, D, kelly_frac, min_prob, min_edge,
                        market_filter=None,
                        market_recommendation=_global_market_recommendation(card),
                    )
        else:
            for card in cards_view:
                st.markdown(render_fixture_header(card), unsafe_allow_html=True)
                _render_context_comparison(card)
                _render_manual_odds_block(
                        card, D, kelly_frac, min_prob, min_edge,
                        market_filter=None,
                        market_recommendation=_global_market_recommendation(card),
                    )

    market_specs = [
        (3, "winner", "market_odds", "1X2"),
        (4, "btts", "btts_market_odds", "BTTS"),
        (5, "corners", "stat_market_odds", "угловые"),
        (6, "cards", "stat_market_odds", "карточки"),
    ]
    for tab_index, market_filter, odds_field, market_label in market_specs:
        with market_tabs[tab_index]:
            if market_filter == "btts":
                st.caption(
                    "BTTS оценивается отдельно от победы и тоталов. Исторический фильтр "
                    "сравнивает прогноз с предыдущей средней лиги; он не подтверждает "
                    "положительный EV против букмекерского рынка. Рынок остаётся прогнозным."
                )
            elif market_filter in {"corners", "cards"}:
                st.caption(
                    "Этот рынок рассчитывается и ранжируется независимо. Исторический "
                    "walk-forward сравнивает модель с предыдущей средней лиги, а не доказывает "
                    "прибыльность ставки против букмекера. Поэтому угловые и карточки не "
                    "добавляются в виртуальный портфель автоматически."
                )
            def has_market_quote(card):
                quotes = card.get(odds_field) or {}
                if market_filter == "corners":
                    return any(str(key).startswith("Угл ") for key in quotes)
                if market_filter == "cards":
                    return any(str(key).startswith("Карты ") for key in quotes)
                return bool(quotes)

            if recommendation_mode:
                selected_cards = [
                    card for card in market_pool
                    if _market_recommendation(card, market_filter)
                ]
            elif probability_mode:
                ranked_market = rank_market_forecasts(
                    market_pool, market_filter,
                    limit=MARKET_FORECAST_DISPLAY_LIMIT,
                    mode="balanced" if sort_mode.startswith("По сбалансированному") else "probability",
                )
                selected_cards = [item["card"] for item in ranked_market]
                # If a statistical market has quotes but lacks enough team
                # history for a forecast, retain a small diagnostic sample.
                if not selected_cards and market_filter in {"corners", "cards"}:
                    selected_cards = [
                        card for card in market_pool if has_market_quote(card)
                    ][:5]
            else:
                selected_cards = [
                    card for card in market_pool if has_market_quote(card)
                ]
            selected_cards = _sort_market_cards(selected_cards, market_filter)
            if not selected_cards:
                if recommendation_mode:
                    st.info(
                        f"Нет {market_label}-сигналов, прошедших собственные критерии "
                        "вероятности, Value, исторической проверки и полного рынка одного букмекера."
                    )
                elif probability_mode:
                    st.info(
                        f"Для найденных матчей нет рассчитанного прогноза или цены рынка {market_label}. "
                        "Матчи с отсутствующей котировкой не удаляются из остальных разделов."
                    )
                else:
                    st.info(
                        f"Нет подтверждённых котировок на {market_label} для найденных матчей. "
                        "Коэффициенты 1X2 не подставляются вместо отсутствующего рынка."
                    )
            if probability_mode and selected_cards:
                st.caption(
                    f"Показаны независимые прогнозы рынка «{market_label}». "
                    f"Сильный прогноз — от {STRONG_FORECAST_MIN_PROB:.0%}. "
                    f"В сбалансированной сортировке 60% веса даёт вероятность; EV и Edge учитываются "
                    f"только у уже прошедших строгий Value-отбор. Максимум "
                    f"{MARKET_FORECAST_DISPLAY_LIMIT} матчей; отсутствие Value не скрывает прогноз."
                )
            for card in selected_cards:
                _render_ranked_market_card(card, market_filter)

    with market_tabs[7]:
        handicap_cards = [
            card for card in market_pool
            if card.get("asian_handicap_market_odds")
            and is_sstats_market_source(card.get("extra_market_source"))
        ]
        if not handicap_cards:
            st.info("SStats не вернул подтверждённых котировок на форы для показанных матчей.")
        for card in handicap_cards:
            st.markdown(render_fixture_header(card), unsafe_allow_html=True)
            _render_context_comparison(card)
            quotes = card.get("asian_handicap_market_odds") or {}
            st.caption("Котировки SStats: " + " · ".join(
                f"{pick}: **{float(odd):.2f}**" for pick, odd in sorted(quotes.items())
            ))
            for forecast in card.get("asian_handicap_forecasts") or []:
                probabilities = forecast["probabilities"]
                st.write(
                    f"**{forecast['pick']} @ {forecast['odds']:.2f}** · "
                    f"победа {probabilities['win']:.1%} · "
                    f"полпобеды {probabilities['half_win']:.1%} · "
                    f"возврат {probabilities['push']:.1%} · "
                    f"полупоражение {probabilities['half_loss']:.1%} · "
                    f"поражение {probabilities['loss']:.1%}"
                )
            st.caption(
                "EV азиатской форы рассчитан по полной матрице счетов, включая push и split-ставки. "
                "Пока нет отдельного out-of-sample benchmark на одинаковой выборке, рынок остаётся "
                "информационным и не может попасть в Value-портфель."
            )

    with market_tabs[8]:
        st.subheader("Лучшие матчи и проходные ставки")
        st.caption(
            "Лучшие матчи — прогнозы с командной поддержкой, минимум 10 домашних "
            "игр хозяев и 10 выездных игр гостей, ранжированные по вероятности, "
            "отрыву от второго исхода, истории, xG и полноте линии. "
            "Проходные ставки — отдельный, более строгий фильтр: подтверждённый состав "
            "обеих команд и судья, согласованная котировка одного букмекера, "
            "проверка рынка, положительные Edge и EV не ниже 5% и допустимый Kelly."
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Лучшие матчи", len(best_matches))
        m2.metric("Проходные Value-ставки", len(passable_bets))
        m3.metric("Отсечены prior/league-only", best_match_diagnostics.get("unsupported_model", 0))

        st.markdown("**🏆 Лучшие матчи по качеству прогноза**")
        if best_matches:
            best_rows = []
            for number, item in enumerate(best_matches, start=1):
                card = item.get("card") or {}
                best_rows.append({
                    "№": number,
                    "Матч": card.get("match") or (
                        f"{card.get('home_team') or card.get('HomeTeam') or 'Хозяева'} — "
                        f"{card.get('away_team') or card.get('AwayTeam') or 'Гости'}"
                    ),
                    "Лига": card.get("league") or card.get("div") or "—",
                    "Начало": " ".join(
                        str(value) for value in (card.get("date") or card.get("date_iso"), card.get("time"))
                        if value
                    ),
                    "Наиболее вероятный исход": item.get("label") or item.get("pick") or "—",
                    "Вероятность": f"{float(item.get('probability') or 0):.1%}",
                    "Отрыв от 2-го": f"{float(item.get('probability_margin') or 0):.1%}",
                    "История дом/выезд": f"{item.get('home_sample', 0)}/{item.get('away_sample', 0)}",
                    "Калибровка": (
                        f"применена · {item.get('calibration_matches', 0)}"
                        if item.get("calibration_ready")
                        else f"не применена · {item.get('calibration_matches', 0)}"
                    ),
                    "Качество": f"{float(item.get('quality_score') or 0):.1f}/100",
                })
            st.dataframe(
                best_rows,
                width="stretch",
                hide_index=True,
                height=min(520, 42 + 36 * len(best_rows)),
            )
        else:
            st.info(
                "Нет матчей с подтверждённой командной историей и вероятностью фаворита от 52%. "
                "Prior-only и league-only прогнозы в этот список не допускаются."
            )

        st.divider()
        st.markdown("**✅ Проходные ставки · только проверенный Value**")
        if passable_bets:
            bet_rows = []
            for number, card in enumerate(passable_bets, start=1):
                best = card.get("best") or ()
                verdict = card.get("verdict") or {}
                if len(best) < 6:
                    continue
                try:
                    odd = float(best[2])
                    ev = float(best[3])
                    probability = float(best[4])
                    stake = float(best[5])
                except (TypeError, ValueError):
                    continue
                edge = verdict.get("edge")
                try:
                    edge_text = f"{float(edge):+.1%}"
                except (TypeError, ValueError):
                    edge_text = "—"
                context = card.get("context_quality") or {}
                bet_rows.append({
                    "№": number,
                    "Матч": card.get("match") or card.get("match_ru") or "—",
                    "Лига": card.get("league") or card.get("div") or "—",
                    "Рынок": best[0],
                    "Выбор": best[1],
                    "Кэф": f"{odd:.2f}",
                    "Вероятность": f"{probability:.1%}",
                    "EV": f"{ev:+.1%}",
                    "Edge": edge_text,
                    "Составы / судья": (
                        "подтверждены"
                        if context.get("strong_value_eligible") else "не подтверждены"
                    ),
                    "Источник цены": (
                        (card.get("market_odds_source_by_pick") or {}).get(str(best[1]))
                        or card.get("best_odds_source")
                        or card.get("odds_source")
                        or "—"
                    ),
                    "Размер ставки": f"{stake:.2f}",
                })
            if bet_rows:
                st.dataframe(
                    bet_rows,
                    width="stretch",
                    hide_index=True,
                    height=min(520, 42 + 36 * len(bet_rows)),
                )
            else:
                st.info("Нет корректно сформированных Value-строк для этого скана.")
        else:
            st.info(
                "В текущем скане нет ставки, прошедшей все фильтры Value. "
                "Высокая вероятность без проверенного рынка и цены не считается проходной ставкой."
            )

        if passable_watchlist:
            st.divider()
            st.markdown("**🔎 На наблюдение — сильный прогноз, но калибровка ещё не допущена**")
            watch_rows = []
            for number, item in enumerate(passable_watchlist, start=1):
                card = item.get("card") or {}
                pick = str(item.get("pick") or "")
                quoted = (card.get("market_odds") or {}).get(pick)
                try:
                    odds_text = f"{float(quoted):.2f}" if quoted is not None else "—"
                except (TypeError, ValueError):
                    odds_text = "—"
                watch_rows.append({
                    "№": number,
                    "Матч": card.get("match") or card.get("match_ru") or "—",
                    "Лига": card.get("league") or card.get("div") or "—",
                    "Исход": item.get("label") or pick,
                    "Вероятность": f"{float(item.get('probability') or 0):.1%}",
                    "История дом/выезд": f"{item.get('home_sample', 0)}/{item.get('away_sample', 0)}",
                    "Кэф": odds_text,
                    "Калибратор": f"нет · settled n={item.get('calibration_matches', 0)}",
                })
            st.dataframe(
                watch_rows,
                width="stretch",
                hide_index=True,
                height=min(420, 42 + 36 * len(watch_rows)),
            )
            st.caption(
                "Это не Value и не ставка. Варианты показаны отдельно, чтобы не выдавать "
                "сырые или shadow-only вероятности за подтверждённый сигнал."
            )

        st.caption(
            "Диагностика строгого фильтра фаворитов: "
            f"в пуле {passable_diagnostics.get('input_cards', 0)} · "
            f"отсечены prior/league-only {passable_diagnostics.get('unsupported_model', 0)} · "
            f"не хватает домашней истории {passable_diagnostics.get('insufficient_home_history', 0)} · "
            f"не хватает выездной истории {passable_diagnostics.get('insufficient_away_history', 0)} · "
            f"ниже 65% {passable_diagnostics.get('below_probability', 0)} · "
            f"без калибровки {passable_diagnostics.get('uncalibrated_candidates', 0)}."
        )

    with market_tabs[9]:
        st.caption(
            "Независимый список для глубокого анализа: минимум 5 домашних матчей хозяев "
            "и 5 выездных матчей гостей. Отбор не зависит от фаворита основной модели "
            "и наличия коэффициентов. Это исследовательские кандидаты, а не Value-ставки. "
            "ИИ не получает вероятности и котировки основной модели."
        )
        st.caption(
            "Фильтр: "
            f"матчей {top_match_diagnostics['fixtures']} → "
            f"история команд ≥5 {top_match_diagnostics['enough_venue_history']} → "
            f"xG {top_match_diagnostics['with_xg_history']} → "
            f"угловые {top_match_diagnostics['with_corners_history']} → "
            f"карточки {top_match_diagnostics['with_cards_history']} → "
            f"кандидатов {top_match_diagnostics['eligible']}."
        )
        if not top_match_candidates:
            st.info(
                "В этом сканировании нет матчей с достаточной домашней/выездной историей для независимого анализа."
            )

        render_ai_refresh(D, top_match_candidates, button_key="top_matches_refresh_sstats_groq")

        for rank, favorite_item in enumerate(top_match_candidates, start=1):
            card = favorite_item["card"]
            analysis = card.get("deep_analysis") or {}
            if analysis:
                analysis = analysis_with_market_percentages(analysis)
            dossier = build_match_dossier(card)
            sstats_data = dossier.get("sstats_context") or {}
            match_title = str(card.get("match_ru") or card.get("match") or "Матч")
            st.markdown(f"### #{rank} · {html.escape(match_title)}")
            st.caption(
                f"{html.escape(str(card.get('league') or 'Футбол'))} · "
                f"{html.escape(str(card.get('date') or card.get('date_iso') or ''))} "
                f"{html.escape(str(card.get('time') or ''))} · "
                f"история команд {favorite_item['sample_games']} матчей"
            )
            top_cols = st.columns(3)
            top_cols[0].metric(
                "История хозяева / гости",
                f"{favorite_item['home_sample_games']} / {favorite_item['away_sample_games']}",
                "домашние / выездные матчи",
            )
            top_cols[1].metric(
                f"Независимый вердикт {_provider_display_name(D.get('meta', {}).get('llm_provider', 'Groq (бесплатно, быстро)'))}",
                (
                    f"{analysis.get('independent_pick')} · "
                    f"{float((analysis.get('probabilities') or {}).get(analysis.get('independent_pick')) or 0):.1f}%"
                    if analysis else "Не получен"
                ),
                str(analysis.get("data_quality") or "ожидается") if analysis else "проверь LLM key/лимит",
            )
            top_cols[2].metric(
                "Контекст SStats",
                (
                    "Подтверждён"
                    if (
                        sstats_data.get("lineup", {}).get("home_confirmed")
                        and sstats_data.get("lineup", {}).get("away_confirmed")
                        and sstats_data.get("referee", {}).get("confirmed")
                    )
                    else "Частичный / неизвестен"
                ),
                "составы · травмы · судья",
            )

            if analysis:
                st.markdown(f"**Вердикт {_provider_display_name(D.get('meta', {}).get('llm_provider', 'Groq (бесплатно, быстро)'))}**")
                st.write(analysis.get("match_assessment") or "Общий разбор не вернулся.")
                p = analysis.get("probabilities") or {}
                st.caption(
                    "Независимая оценка 1X2 · "
                    f"П1 {float(p.get('П1') or 0):.1f}% · "
                    f"X {float(p.get('X') or 0):.1f}% · "
                    f"П2 {float(p.get('П2') or 0):.1f}%"
                )
                market_groups = (
                    ("goal_markets", "Голы и ОЗ", (
                        ("expected_home_goals", "λ хозяев"), ("expected_away_goals", "λ гостей"),
                        ("over_1_5", "ТБ 1.5"), ("over_2_5", "ТБ 2.5"),
                        ("over_3_5", "ТБ 3.5"), ("over_4_5", "ТБ 4.5"),
                        ("btts_yes", "ОЗ Да"),
                    )),
                    ("corner_markets", "Угловые", (
                        ("expected_home_corners", "хозяева"), ("expected_away_corners", "гости"),
                        ("over_8_5", "ТБ 8.5"), ("over_9_5", "ТБ 9.5"),
                        ("over_10_5", "ТБ 10.5"), ("over_11_5", "ТБ 11.5"),
                    )),
                    ("card_markets", "Карточки", (
                        ("expected_home_cards", "хозяева"), ("expected_away_cards", "гости"),
                        ("over_2_5", "ТБ 2.5"), ("over_3_5", "ТБ 3.5"),
                        ("over_4_5", "ТБ 4.5"), ("over_5_5", "ТБ 5.5"),
                    )),
                )
                for group_key, group_title, group_fields in market_groups:
                    group_data = analysis.get(group_key)
                    if isinstance(group_data, dict):
                        st.markdown(f"**{group_title} · независимая оценка**")
                        market_cols = st.columns(min(4, len(group_fields)))
                        for field_index, (field_key, field_label) in enumerate(group_fields):
                            value = group_data.get(field_key)
                            if value is None:
                                continue
                            suffix = "%" if field_key.startswith("over_") or field_key == "btts_yes" else ""
                            market_cols[field_index % len(market_cols)].metric(
                                field_label, f"{float(value):.1f}{suffix}"
                            )
                    else:
                        st.caption(f"{group_title}: недостаточно проверенной истории для независимой оценки.")
                assessment_cols = st.columns(2)
                with assessment_cols[0]:
                    st.markdown("**Составы и влияние**")
                    st.write(analysis.get("lineup_assessment") or "Нет отдельной оценки.")
                    st.markdown("**Травмы и дисквалификации**")
                    st.write(analysis.get("injury_assessment") or "Нет отдельной оценки.")
                    st.markdown("**Форма и история**")
                    st.write(analysis.get("form_assessment") or "Нет отдельной оценки.")
                with assessment_cols[1]:
                    st.markdown("**Судья**")
                    st.write(analysis.get("referee_assessment") or "Нет отдельной оценки.")
                    st.markdown("**Риски**")
                    st.write(analysis.get("risks") or "Дополнительные риски не указаны.")
                model_pick_code = max(
                    (("П1", float(card.get("p1") or 0.0)),
                     ("X", float(card.get("px") or 0.0)),
                     ("П2", float(card.get("p2") or 0.0))),
                    key=lambda pair: pair[1],
                )[0]
                if analysis.get("independent_pick") != model_pick_code:
                    st.warning(
                        f"Расхождение моделей: основная модель — {model_pick_code}, "
                        f"независимый ИИ — {analysis.get('independent_pick')}."
                    )
                else:
                    st.success(
                        f"Независимый выбор ИИ совпал с основной моделью: {model_pick_code}."
                    )
                st.caption(
                    "Качество данных ограничено полнотой и размером переданных источников: "
                    f"{analysis.get('data_quality', 'low')}."
                )
            else:
                st.warning(
                    f"Подбор прошёл, но подробный разбор {_provider_display_name(D.get('meta', {}).get('llm_provider', 'Groq (бесплатно, быстро)'))} не получен. "
                    "Проверь ключ выбранного провайдера, дневной лимит и журнал диагностики."
                )

            with st.expander("Проверенные исходные данные SStats", expanded=False):
                st.caption(
                    f"SStats game ID: {sstats_data.get('sstats_game_id') or 'нет'} · "
                    f"Flashscore event ID: {'найден' if sstats_data.get('event_id_resolved') else 'не найден'} · "
                    f"начало: {sstats_data.get('kickoff_at') or 'не указано'}"
                )
                xg_block = dossier.get("xg") or {}
                provider_xg = xg_block.get("provider_history") or {}
                proxy_xg = xg_block.get("proxy_history") or {}
                st.caption(
                    "Исторический xG/xGA до даты матча: "
                    f"provider {provider_xg.get('home_xg_samples', 0)}/"
                    f"{provider_xg.get('away_xg_samples', 0)} наблюдений; "
                    f"proxy {proxy_xg.get('home_xg_samples', 0)}/"
                    f"{proxy_xg.get('away_xg_samples', 0)} наблюдений. "
                    f"Источник xG основной модели: {xg_block.get('primary_model_source', 'не использован')}."
                )
                st.caption(
                    "Наблюдения: "
                    f"досье {sstats_data.get('observed_at') or 'время неизвестно'} · "
                    f"составы {sstats_data.get('lineup_observed_at') or 'не подтверждены'} · "
                    f"травмы {sstats_data.get('injuries_observed_at') or 'нет подтверждения'} · "
                    f"судья {sstats_data.get('referee_observed_at') or 'нет подтверждения'}"
                )
                lineups = sstats_data.get("lineup") or {}
                source_cols = st.columns(2)
                with source_cols[0]:
                    st.markdown("**Стартовый XI хозяев**")
                    home_players = lineups.get("home_players") or []
                    if lineups.get("home_confirmed"):
                        st.write(", ".join(home_players) if home_players else "Подтверждённый XI без имён в ответе.")
                    else:
                        st.warning("Стартовый XI хозяев не подтверждён.")
                    st.markdown("**Стартовый XI гостей**")
                    away_players = lineups.get("away_players") or []
                    if lineups.get("away_confirmed"):
                        st.write(", ".join(away_players) if away_players else "Подтверждённый XI без имён в ответе.")
                    else:
                        st.warning("Стартовый XI гостей не подтверждён.")
                with source_cols[1]:
                    st.markdown("**Судья**")
                    referee = sstats_data.get("referee") or {}
                    if referee.get("confirmed") and referee.get("name"):
                        st.write(referee.get("name"))
                        ref_stats = referee.get("historical_cards") or {}
                        if ref_stats.get("available"):
                            st.caption(
                                f"История карточек: n={ref_stats.get('n', 0)} · "
                                f"среднее {ref_stats.get('mean', 0):.2f} · "
                                f"дисперсия {ref_stats.get('variance', 0):.2f}"
                            )
                    else:
                        st.warning("Назначение судьи не подтверждено.")
                    st.markdown("**Травмы / дисквалификации**")
                    if sstats_data.get("injury_feed_confirmed"):
                        injuries = sstats_data.get("injuries_listed") or []
                        if injuries:
                            for injury in injuries:
                                st.caption(
                                    f"{injury.get('team', 'Команда не указана')}: "
                                    f"{injury.get('player', 'Игрок не указан')} · "
                                    f"{injury.get('reason') or injury.get('status') or 'причина не указана'}"
                                )
                        else:
                            st.info(
                                "SStats вернул подтверждённый пустой список. "
                                "Это не доказывает отсутствие всех травм."
                            )
                    else:
                        st.warning("Фид травм не подтверждён.")
            st.divider()

    with market_tabs[0]:
        st.subheader("Лучшие события по всем рынкам")
        st.caption(
            "Здесь сравниваются отдельные исходы, а не только фавориты 1X2: "
            "победа/ничья, тоталы, обе забьют, угловые, карточки и азиатские форы. "
            "Один матч может дать несколько разных рыночных событий."
        )

        coverage = build_market_coverage(market_pool)
        coverage_table = [{
            "Рынок": item["market"],
            "Матчи с прогнозом": item["forecast_matches"],
            "Есть котировка": item["quoted_matches"],
            "Value подтверждён": item["value_matches"],
            "Пока только прогноз": item["forecast_only_matches"],
            "Сильный прогноз": item["strong_matches"],
        } for item in coverage]
        st.markdown("**Покрытие рынков в текущем скане**")
        st.dataframe(coverage_table, width="stretch", hide_index=True)

        events = build_best_market_events(market_pool, limit=50)
        if not events:
            st.info(
                "Пока нет событий с корректной вероятностью. Проверь историю команд, "
                "полноту линий SStats и наличие статистики для выбранных рынков."
            )
        else:
            verified_count = sum(bool(item["value_verified"]) for item in events)
            priced_count = sum(item.get("odds") is not None for item in events)
            strong_count = sum(bool(item["strong_forecast"]) for item in events)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Событий в рейтинге", len(events))
            k2.metric("Есть коэффициент", priced_count)
            k3.metric("Подтверждённый Value", verified_count)
            k4.metric("Сильные прогнозы ≥65%", strong_count)

            event_filter = st.selectbox(
                "Показывать",
                [
                    "Сильные прогнозы ≥65% и кэф ≥1.70",
                    "Все рынки и события",
                    "Только подтверждённый Value",
                    "Сильные прогнозы ≥65%",
                    "Только события с коэффициентами",
                ],
                key="scanner_all_market_event_filter",
            )
            shown_events = list(events)
            if event_filter == "Сильные прогнозы ≥65% и кэф ≥1.70":
                shown_events = [
                    item for item in shown_events
                    if item.get("strong_forecast")
                    and item.get("odds") is not None
                    and float(item.get("odds") or 0.0) >= MIN_BET_ODDS
                    and "sstats" in str(item.get("source") or "").casefold()
                    and bool(str(item.get("bookmaker") or "").strip())
                ]
            elif event_filter == "Только подтверждённый Value":
                shown_events = [item for item in shown_events if item["value_verified"]]
            elif event_filter == "Сильные прогнозы ≥65%":
                shown_events = [item for item in shown_events if item["strong_forecast"]]
            elif event_filter == "Только события с коэффициентами":
                shown_events = [item for item in shown_events if item.get("odds") is not None]

            event_table = []
            for index, item in enumerate(shown_events, start=1):
                odds_text = f"{item['odds']:.2f}" if item.get("odds") is not None else "—"
                fair_text = f"{item['fair_odds']:.2f}" if item.get("fair_odds") is not None else "—"
                ev_text = (
                    f"{item['model_ev']:+.1%}"
                    if item.get("model_ev") is not None else "—"
                )
                edge_text = (
                    f"{item['edge']:+.1%}"
                    if item.get("edge") is not None else "не подтверждён"
                )
                event_table.append({
                    "№": index,
                    "Матч": item["match"],
                    "Лига": item["league"],
                    "Начало": " ".join(v for v in (item["date"], item["time"]) if v),
                    "Рынок": item["family_label"],
                    "Лучший исход": item["pick"],
                    "Вероятность": f"{item['probability']:.1%}",
                    "База вероятности": (
                        "полный + половинный выигрыш"
                        if item["family"] == "handicap" else "вероятность выбранного исхода"
                    ),
                    "Разбивка форы": item.get("outcome_detail") or "—",
                    "Коэффициент": odds_text,
                    "Букмекер": item.get("bookmaker") or "не указан",
                    "Источник": item.get("source") or "не указан",
                    "Справедливый кэф": fair_text,
                    "Модельный EV*": ev_text,
                    "Edge": edge_text,
                    "Статус": item["status_label"],
                })
            if event_table:
                st.dataframe(
                    event_table,
                    width="stretch",
                    hide_index=True,
                    height=min(620, 42 + 36 * len(event_table)),
                )
            else:
                st.info("По выбранному фильтру подходящих событий нет.")

            st.caption(
                "*Вероятность ≥65% — оценка модели на доступной истории, а не доказанная фактическая проходимость. "
                "Модельный EV для непроверенных рынков — предварительная оценка по вероятности модели и фактическому коэффициенту. "
                "Это не подтверждённый Edge и не рекомендация ставить. "
                "Edge/EV/Келли в статусе «ПРОВЕРЕННЫЙ VALUE» означают прохождение отдельной рыночной проверки."
            )
            if events:
                with st.expander("Почему события имеют разные статусы", expanded=False):
                    st.markdown(
                        "**ПРОВЕРЕННЫЙ VALUE** — рынок прошёл собственный benchmark, "
                        "полную линию одного букмекера, Edge и EV от 5%, положительный Kelly.\n\n"
                        "**ПРОГНОЗ + КОЭФФИЦИЕНТ · НЕ VALUE** — модель и цена есть, "
                        "но независимая проверка именно этого рынка ещё не разрешает ставку.\n\n"
                        "**ФОРА · ИССЛЕДОВАТЕЛЬСКАЯ ОЦЕНКА** — расчёт по полной матрице счёта "
                        "учитывает win/half-win/push/half-loss/loss; отдельный out-of-sample benchmark "
                        "для азиатских фор пока не подключён.\n\n"
                        "**ПРОГНОЗ · НЕТ КОЭФФИЦИЕНТА** — модельная оценка есть, "
                        "но котировки именно на этот исход нет."
                    )

    st.caption(
        "✅ Общий shortlist: " + str(len(cards_view))
        + " матчей · отдельные рынки: весь пул из " + str(len(market_pool)) + " матчей"
    )
    return
