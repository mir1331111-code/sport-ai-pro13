"""Independent AI dossiers and their verified prediction history."""
from datetime import datetime
from html import escape

import streamlit as st

from betting.market_ranking import is_strong_model_1x2
from config import MIN_FAVORITE_HISTORY
from data.fixture_time import app_timezone, fixture_kickoff_local
from llm.deep_analysis import saved_top_match_opinion, select_top_matches
from model.independent_forecasts import structured_ai_probabilities
from ui.tabs import scanner, stats
from ui.tabs.dashboard import _dashboard_latest_ai_status


def _render_dossiers(data):
    saved = [card for card in data.get("cards") or [] if isinstance(card, dict)]
    today = datetime.now(app_timezone())
    upcoming = [card for card in saved if (start := fixture_kickoff_local(card)) and start > today]
    remaining_top = [
        card for card in upcoming
        if is_strong_model_1x2(card) and structured_ai_probabilities(card) is None
    ]
    candidates = select_top_matches(
        remaining_top or upcoming, min_team_history=MIN_FAVORITE_HISTORY, allow_low_history=True,
        prioritize_dashboard_top=True,
    )
    dossiers = [card for card in saved if card.get("deep_analysis") or card.get("llm_opinion")]
    dossiers.sort(key=lambda card: str(card.get("ai_forecast_at") or ""), reverse=True)
    status = data.get("ai_analysis_status") or {}
    last_message = status.get("message") or _dashboard_latest_ai_status(data.get("report") or [])
    if "HTTP 413" in str(last_message):
        last_message = "Последний пакет превысил лимит Groq. При повторном запросе он будет разделён при необходимости."
    if last_message:
        st.caption(str(last_message))
    if candidates:
        scanner.render_ai_refresh(data, candidates, button_key="ai_workspace_refresh")
    elif not saved:
        st.info("Топ-матчи появятся после первого сканирования расписания.")
    else:
        st.caption("В сохранённом скане сейчас нет предстоящих матчей с известным временем начала.")

    if not dossiers:
        st.info("В последнем скане нет сохранённых разборов ИИ.")
        if candidates:
            st.markdown("**Матчи для разбора**")
            st.dataframe([{
                "Матч": item["card"].get("match_ru") or item["card"].get("match"),
                "Турнир": item["card"].get("league") or item["card"].get("div"),
                "Начало": fixture_kickoff_local(item["card"]).strftime("%d.%m %H:%M"),
                "История дом / выезд": f"{item['home_sample_games']} / {item['away_sample_games']}",
            } for item in candidates], width="stretch", hide_index=True)
        return

    def label(index):
        card = dossiers[index]
        return " · ".join(str(value) for value in (
            card.get("match_ru") or card.get("match") or "Матч", card.get("league"), card.get("date_iso"),
        ) if value)

    with st.container(border=True, key="mc_ai_dossier"):
        index = st.selectbox("Матч", range(len(dossiers)), format_func=label, key="ai_workspace_dossier")
        card = dossiers[index]
        analysis = card.get("deep_analysis") or {}
        probs = structured_ai_probabilities(card)
        if probs:
            for column, outcome, name in zip(st.columns(3), ("H", "D", "A"), ("П1", "X", "П2")):
                column.metric(name, f"{probs[outcome]:.1%}")
        provenance = card.get("deep_analysis_model") or card.get("deep_analysis_provider")
        if provenance:
            st.caption(str(provenance))
        opinion = saved_top_match_opinion(card) or "Текст разбора отсутствует."
        st.html(f'<p class="mc-ai-opinion">{escape(opinion)}</p>')
        for field, title in (("lineup_assessment", "Составы"), ("injury_assessment", "Травмы и дисквалификации"),
                             ("form_assessment", "Форма и история"), ("referee_assessment", "Судья")):
            if analysis.get(field):
                with st.expander(title):
                    st.html(f'<p class="mc-ai-opinion">{escape(str(analysis[field]))}</p>')


def render():
    dossiers, statistics = st.tabs(["Топ-матчи", "Статистика ИИ"])
    with dossiers:
        _render_dossiers(st.session_state.get("data") or {})
    with statistics:
        stats.render_independent_ai()
