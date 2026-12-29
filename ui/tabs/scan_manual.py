from __future__ import annotations

import html
import math
import re
from datetime import datetime

import streamlit as st

from betting.kelly import market_type
from betting.market_consensus import fresh_card_price
from betting.market_math import proportional_devig
from betting.market_ranking import market_forecast_summary
from betting.risk import (
    KELLY_FRACTION,
    MAX_DAILY_EXPOSURE_PCT,
    MAX_MARKET_STAKE_PCT,
    MAX_MATCH_EXPOSURE_PCT,
    MIN_BET_ODDS,
    size_bet,
)
from betting.scan_recommendations import AUTO_PORTFOLIO_MIN_PROB, _secondary_market_gate_passed
from config import STRONG_FORECAST_MIN_PROB
from data.fixture_merge import is_sstats_market_source
from data.fixture_time import app_timezone, fixture_kickoff_local
from data.sources import parse_date
from model.market_forecasts import count_over_probability, is_half_line
from model.market_models import adjust_corners_for_game_state
from storage import usage


def _render_context_comparison(card: dict) -> None:
    """Show Base/Context side-by-side and make missing mandatory data explicit."""
    quality = card.get("context_quality") or {}
    pair = card.get("context_forecasts") or {}
    base = pair.get("Base") or {}
    contextual = pair.get("Context") or {}
    api_context = card.get("api_context") or {}
    lineup = api_context.get("lineup") or {}
    referee = api_context.get("referee") or {}
    home_xi = (lineup.get("home") or {}).get("confirmed", False)
    away_xi = (lineup.get("away") or {}).get("confirmed", False)
    referee_name = str(referee.get("name") or "не подтверждён")
    q_label = str(quality.get("level") or "Low")
    gate = "разрешён" if quality.get("strong_value_eligible") else "ЗАБЛОКИРОВАН"
    st.caption(
        f"Контекст {q_label} · стартовый XI: хозяева {'✓' if home_xi else 'нет'}, "
        f"гости {'✓' if away_xi else 'нет'} · судья: {referee_name} · "
        f"Strong/Value: {gate}"
    )
    if base and contextual:
        st.caption(
            "Base → Context · "
            f"П1 {base.get('H', 0):.1%} → {contextual.get('H', 0):.1%} "
            f"(Δ {(contextual.get('H', 0) - base.get('H', 0)) * 100:+.2f} п.п.) · "
            f"X {base.get('D', 0):.1%} → {contextual.get('D', 0):.1%} · "
            f"П2 {base.get('A', 0):.1%} → {contextual.get('A', 0):.1%}"
        )
    if not quality.get("strong_value_eligible"):
        st.warning(
            str(quality.get("reason") or "Контекст не подтверждён; Strong/Value запрещены."),
            icon="🔒",
        )

    # Show the source records, not just the yes/no confirmation flags.
    predicted = api_context.get("predicted_lineup") or {}
    home_players = ((lineup if home_xi else predicted).get("home") or {}).get("starting_xi") or []
    away_players = ((lineup if away_xi else predicted).get("away") or {}).get("starting_xi") or []
    injuries = api_context.get("injuries") or []
    if home_players or away_players or injuries:
        with st.expander("Составы и сведения о травмах", expanded=False):
            if home_players or away_players:
                col_home, col_away = st.columns(2)
                with col_home:
                    st.markdown("**Подтверждённый состав хозяев**" if home_xi else "**Ожидаемый состав хозяев**")
                    if home_players:
                        st.write(", ".join(
                            str(
                                player.get("name") or player.get("player_name") or player.get("id") or "Игрок"
                                if isinstance(player, dict) else player
                            )
                            for player in home_players
                        ))
                    else:
                        st.caption("Стартовый состав не опубликован.")
                with col_away:
                    st.markdown("**Подтверждённый состав гостей**" if away_xi else "**Ожидаемый состав гостей**")
                    if away_players:
                        st.write(", ".join(
                            str(
                                player.get("name") or player.get("player_name") or player.get("id") or "Игрок"
                                if isinstance(player, dict) else player
                            )
                            for player in away_players
                        ))
                    else:
                        st.caption("Стартовый состав не опубликован.")
            st.markdown("**Травмы / дисквалификации по фиду API**")
            if injuries:
                for entry in injuries:
                    player_name = str(entry.get("player_name") or "Игрок без имени")
                    team_name = str(entry.get("team_name") or "Команда не указана")
                    reason = str(entry.get("reason") or entry.get("type") or "Причина не указана")
                    st.caption(f"{team_name}: {player_name} · {reason}")
            else:
                st.caption(
                    "Ответ API получен без записей. Это не доказывает, что в турнире "
                    "отсутствуют травмированные игроки."
                )

    reliability = referee.get("source_reliability")
    lineup_reliability = lineup.get("source_reliability")
    st.caption(
        "Надёжность источников · составы: "
        + (f"{float(lineup_reliability):.0%}" if lineup_reliability is not None else "не откалибрована")
        + " · судья: "
        + (f"{float(reliability):.0%}" if reliability is not None else "не откалибрована")
        + " · травматический фид: "
        + ("ответ получен" if api_context.get("injuries_is_confirmed") else "нет подтверждения")
    )

    historical = card.get("historical_stats") or {}
    card_stats = historical.get("cards") or {}
    ref_stats = card_stats.get("referee") or {}
    if ref_stats.get("available"):
        st.caption(
            f"Судья в исторической выборке карточек: n={ref_stats['n']} · "
            f"среднее {ref_stats['mean']:.2f} · "
            f"дисперсия {ref_stats['variance']:.2f} · "
            f"вес shrinkage {ref_stats['blend_weight']:.0%}. "
            "Это информационная поправка, не проверенный букмекерский edge."
        )

    corner_stats = historical.get("corners") or {}
    state_splits = corner_stats.get("game_state_splits") or {}
    level_stats = state_splits.get("level") or {}
    if level_stats.get("n", 0) > 0:
        means = {
            state: value.get("mean")
            for state, value in state_splits.items()
            if isinstance(value, dict) and value.get("mean") is not None
        }
        state_labels = {
            "home_trailing": "хозяева проигрывают к перерыву",
            "level": "ничья к перерыву",
            "away_trailing": "гости проигрывают к перерыву",
        }
        scenario_text = []
        for state in ("home_trailing", "level", "away_trailing"):
            sample = state_splits.get(state) or {}
            if sample.get("n", 0) <= 0:
                continue
            adjusted = adjust_corners_for_game_state(
                float(level_stats["mean"]),
                state=state,
                historical_state_means=means,
            )
            scenario_text.append(
                f"{state_labels[state]}: {adjusted['mean']:.1f} угловых во 2-м тайме "
                f"(n={sample['n']})"
            )
        if scenario_text:
            st.caption(
                "Исторические угловые по состоянию счёта на перерыв · "
                + " · ".join(scenario_text)
                + ". Требуются HTHG/HTAG и HTHC/HTAC; сценарии не подменяют предматчевую базу."
            )


def _stat_market_lines(odds: dict, prefix: str) -> list[float]:
    """Return the exact half/integer lines present in an SStats corner/card quote map."""
    if not isinstance(odds, dict):
        return []
    pattern = re.compile(
        rf"^{re.escape(str(prefix))}\s+(?:ТБ|ТМ)\s+(\d+(?:[.,]\d+)?)$",
        re.IGNORECASE,
    )
    lines = set()
    for selection in odds:
        match = pattern.fullmatch(str(selection or "").strip())
        if not match:
            continue
        try:
            line = float(match.group(1).replace(",", "."))
        except ValueError:
            continue
        if 0.0 < line <= 30.0 and is_half_line(line):
            lines.add(line)
    return sorted(lines)


def _print_log(msg: str):
    try:
        import sys
        print(f"[SCAN] {msg}", file=sys.stdout, flush=True)
    except Exception:
        pass


def _render_manual_odds_block(
    c, D, kelly_frac, min_prob=0.40, min_edge=0.03, min_ev=0.03,
    market_filter=None, market_recommendation=None,
):
    """Понятный ввод букмекерского коэффициента для выбранного рынка."""
    v = c.get("verdict", {})
    stat_preds = c.get("historical_stats") or {}
    from model.historical_match_stats import poisson_over_probability
    market_options = {
        "Победа хозяев (П1)": ("П1", float(c.get("p1") or 0)),
        "Ничья (X)": ("X", float(c.get("px") or 0)),
        "Победа гостей (П2)": ("П2", float(c.get("p2") or 0)),
        "Обе команды забьют — да": ("BTTS Да", float(c.get("btts") or 0)),
        "Обе команды забьют — нет": ("BTTS Нет", 1.0 - float(c.get("btts") or 0)),
    }
    # Evaluate every common full-match goals line, not only 2.5.
    try:
        total_mean = max(0.05, float(c.get("lam_h") or 0) + float(c.get("lam_a") or 0))
    except (TypeError, ValueError):
        total_mean = 0.0
    for line in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5):
        over_p = (float(c.get("over") or 0) if line == 2.5 else
                  poisson_over_probability(total_mean, line) if total_mean else None)
        if over_p is None or not 0.0 < over_p < 1.0:
            continue
        line_label = f"{line:.1f}"
        market_options[f"Тотал голов больше {line_label}"] = (f"ТБ {line_label}", over_p)
        market_options[f"Тотал голов меньше {line_label}"] = (f"ТМ {line_label}", 1.0 - over_p)
    # Build statistical-market forecasts for the exact lines returned by SStats.
    # Previously the UI knew only corners 8.5/9.5/10.5 and cards 3.5/4.5/5.5;
    # a real quote at another line caused the fixture to appear in the tab but
    # its price was then hidden from the card.
    stat_odds = c.get("stat_market_odds") or {}
    stat_specs = (
        ("corners", "Угл", "Угловые", (8.5, 9.5, 10.5)),
        ("cards", "Карты", "Карточки", (3.5, 4.5, 5.5)),
    )
    for stat_market, market_code, label_prefix, default_lines in stat_specs:
        pred = stat_preds.get(stat_market) or {}
        quoted_lines = _stat_market_lines(stat_odds, market_code)
        # Keep the stable reference line available even when the bookmaker only
        # publishes alternative lines; the card will label it as model-only.
        lines = sorted(set(quoted_lines) | set(default_lines))
        if pred.get("total") is not None and pred.get("history_matches", 0) >= 30:
            for line in lines:
                over_p = count_over_probability(
                    pred["total"], line, pred.get("total_variance")
                )
                if over_p is not None and 0.0 < over_p < 1.0:
                    line_label = f"{line:g}"
                    market_options[f"{label_prefix}: больше {line_label}"] = (
                        f"{market_code} ТБ {line_label}", over_p
                    )
                    market_options[f"{label_prefix}: меньше {line_label}"] = (
                        f"{market_code} ТМ {line_label}", 1.0 - over_p
                    )

    # Automatically select the strongest forecast; no manual market cycling.
    source_odds = c.get("market_odds") or {}
    total_odds = c.get("total_market_odds") or {}
    btts_odds = c.get("btts_market_odds") or {}
    all_market_odds = {}
    for price_group in (source_odds, total_odds, btts_odds, stat_odds):
        if isinstance(price_group, dict):
            all_market_odds.update(price_group)
    bookmaker_by_pick = c.get("bookmaker_by_pick") or {}

    def has_coherent_market_line(candidate_pick):
        kind = market_type(candidate_pick)
        if kind == "1X2":
            paired = ("П1", "X", "П2")
        elif kind == "OU":
            matched = re.fullmatch(
                r"Т[БМ]\s+(\d+(?:[.,]\d+)?)", str(candidate_pick), re.I
            )
            if not matched:
                return False
            line = matched.group(1).replace(",", ".")
            paired = (f"ТБ {line}", f"ТМ {line}")
        elif kind == "BTTS":
            paired = ("BTTS Да", "BTTS Нет")
        elif kind == "STAT":
            matched = re.fullmatch(
                r"(Угл|Карты)\s+Т[БМ]\s+(\d+(?:[.,]\d+)?)",
                str(candidate_pick), re.I,
            )
            if not matched:
                return False
            prefix = "Угл" if matched.group(1).casefold() == "угл" else "Карты"
            line = matched.group(2).replace(",", ".")
            paired = (f"{prefix} ТБ {line}", f"{prefix} ТМ {line}")
        else:
            return False
        return proportional_devig(
            all_market_odds, paired, bookmaker_by_pick=bookmaker_by_pick
        ) is not None

    def quote_for(candidate_pick):
        kind = market_type(candidate_pick)
        # The automatic scanner accepts only explicitly SStats-tagged prices.
        # Do not grandfather Highlightly/manual-import quotes on persisted cards.
        if kind == "1X2":
            if not is_sstats_market_source(c.get("odds_source")):
                return None
            raw = source_odds.get(candidate_pick)
        elif kind == "OU":
            if not is_sstats_market_source(c.get("total_odds_source")):
                return None
            raw = total_odds.get(candidate_pick)
        elif kind == "BTTS":
            if not is_sstats_market_source(c.get("btts_odds_source")):
                return None
            raw = btts_odds.get(candidate_pick)
        elif kind == "STAT":
            if not is_sstats_market_source(c.get("extra_market_source")):
                return None
            raw = stat_odds.get(candidate_pick)
        else:
            raw = None
        try:
            value = float(raw or 0)
            return value if 1.01 < value <= 100 else None
        except (TypeError, ValueError):
            return None

    filter_types = {
        "winner": {"1X2"},
        "goals": {"OU"},
        "btts": {"BTTS"},
        "corners": {"STAT"},
        "cards": {"STAT"},
    }
    # In "all matches" mode, compare every modeled market. Dedicated tabs
    # restrict the list to their own market type.
    # The default "all matches" view is a betting shortlist, not a list of
    # every visible quote. Keep unvalidated BTTS/stat markets out of the
    # headline selection; they remain available in their dedicated info tabs.
    allowed_types = filter_types.get(market_filter, {"1X2", "OU"} if market_filter is None else {"1X2", "OU", "BTTS", "STAT"})
    if market_filter is None and not c.get("total_market_validation"):
        allowed_types = {"1X2"}
    candidate_options = {
        label: item for label, item in market_options.items()
        if market_type(item[0]) in allowed_types
    }
    if market_filter == "corners":
        candidate_options = {label: item for label, item in candidate_options.items()
                             if item[0].startswith("Угл ")}
    elif market_filter == "cards":
        candidate_options = {label: item for label, item in candidate_options.items()
                             if item[0].startswith("Карты ")}

    # Hard visibility gate: a fixture is not shown in the scanner unless the
    # exact selected market has a real, SStats-backed bookmaker quote. A price
    # from another market (or a model fair price) must never qualify it.
    candidate_options = {
        label: item for label, item in candidate_options.items()
        if quote_for(item[0]) is not None
    }

    # Show all available exact-market prices in the current market view.
    displayed_quotes = [
        (item[0], quote_for(item[0]))
        for item in candidate_options.values()
        if quote_for(item[0]) is not None
    ]
    if displayed_quotes:
        quote_text = " · ".join(f"{pick}: **{odd:.2f}**" for pick, odd in displayed_quotes)
        with st.expander("Другие коэффициенты", expanded=False):
            st.caption("Котировки SStats по точным рынкам: " + quote_text)
    elif market_filter in {"goals", "btts"}:
        market_names = {"goals": "тотала голов", "btts": "рынка «Обе забьют»"}
        st.caption(
            f"Нет подтверждённой котировки SStats на точный исход {market_names.get(market_filter, 'рынка')}. "
            "Коэффициенты 1X2 не подставляются вместо неё."
        )
    asian_quotes = c.get("asian_handicap_market_odds") or {}
    if asian_quotes and is_sstats_market_source(c.get("extra_market_source")):
        asian_text = " · ".join(
            f"{pick}: **{float(odd):.2f}**"
            for pick, odd in sorted(asian_quotes.items())
        )
        st.caption("Азиатские форы SStats (информационно): " + asian_text)

    quoted_candidates = [
        (label, item[0], item[1], quote_for(item[0]))
        for label, item in candidate_options.items()
        if quote_for(item[0]) is not None and 0 < item[1] < 1
    ]
    # Prefer the strongest model forecast among markets with a real,
    # exact-market quote. If none is priced, keep the best model forecast
    # visible but mark it as unpriced and do not allow value/portfolio actions.
    if not candidate_options:
        if market_filter in {"corners", "cards"}:
            market_code = "Угл" if market_filter == "corners" else "Карты"
            actual_quotes = []
            for selection, raw_price in stat_odds.items():
                if not str(selection).startswith(market_code + " "):
                    continue
                try:
                    price = float(raw_price)
                    if 1.01 < price <= 100:
                        actual_quotes.append((str(selection), price))
                except (TypeError, ValueError):
                    continue
            if actual_quotes:
                quote_text = " · ".join(
                    f"{selection}: **{price:.2f}**"
                    for selection, price in sorted(actual_quotes)
                )
                st.caption("Реальные котировки SStats по доступным линиям: " + quote_text)
                stat_name = "corners" if market_filter == "corners" else "cards"
                stat_history = stat_preds.get(stat_name) or {}
                history_n = int(stat_history.get("history_matches") or 0)
                home_n = int(stat_history.get("home_team_games") or 0)
                away_n = int(stat_history.get("away_team_games") or 0)
                league_name = str(c.get("league") or "неизвестная лига")
                div_code = str(c.get("div") or "G")
                if history_n == 0:
                    reason = (
                        f"Для лиги «{league_name}» (код {div_code}) в обучающей выборке нет "
                        f"подтверждённых исторических данных {('HC/AC' if stat_name == 'corners' else 'HY/AY/HR/AR')}."
                    )
                elif history_n < 30:
                    reason = (
                        f"По лиге «{league_name}» (код {div_code}) найдено только {history_n} "
                        "матчей с полной статистикой; требуется минимум 30."
                    )
                else:
                    reason = (
                        f"История лиги: {history_n} матчей; домашних матчей хозяев: {home_n}; "
                        f"выездных матчей гостей: {away_n}. Для оценки пары нужно минимум "
                        "4 домашних и 4 выездных наблюдения."
                    )
                st.info(reason + " Коэффициенты получены, но вероятность не рассчитывается; ставку не рекомендую.")
            else:
                st.info("Для этого матча SStats не вернул котировки этого статистического рынка.")
        else:
            st.info("Для этого рынка модель пока не сформировала прогноз с достаточными данными.")
        return
    # Rank priced picks by expected value, not raw probability. A 38% outcome
    # at 2.36 is not a recommendation when its EV is negative. Keep unpriced
    # model forecasts visible in market-specific views, but never present them
    # as a bet recommendation.
    priced_metrics = [
        (label, pick_name, probability, odd, probability * odd - 1,
         probability - (1.0 / odd))
        for label, pick_name, probability, odd in quoted_candidates
    ]
    positive_value = [row for row in priced_metrics if row[4] > 0 and row[5] > 0]
    if positive_value:
        selected_label, pick, model_prob, selected_odd, selected_ev, selected_edge = max(
            positive_value, key=lambda row: (row[4], row[5], row[2])
        )
        auto_quote_exists = True
        has_positive_value = True
    elif priced_metrics:
        selected_label, pick, model_prob, selected_odd, selected_ev, selected_edge = max(
            priced_metrics, key=lambda row: (row[4], row[5], row[2])
        )
        auto_quote_exists = True
        has_positive_value = False
    else:
        summary = market_forecast_summary(c, market_filter) if market_filter else None
        preferred_pick = str((summary or {}).get("pick") or "")
        preferred = next(
            (
                (label, item) for label, item in candidate_options.items()
                if str(item[0]) == preferred_pick
            ),
            None,
        )
        if preferred is None:
            selected_label, (pick, model_prob) = max(
                candidate_options.items(), key=lambda row: row[1][1]
            )
        else:
            selected_label, (pick, model_prob) = preferred
        selected_odd = None
        selected_ev = None
        selected_edge = None
        auto_quote_exists = False
        has_positive_value = False

    # Dedicated market tabs render their own independently selected best pick.
    rec_verdict = None
    if isinstance(market_recommendation, dict):
        candidate_verdict = market_recommendation.get("verdict")
        candidate_best = market_recommendation.get("best")
        if isinstance(candidate_verdict, dict) and isinstance(candidate_best, (tuple, list)) and len(candidate_best) >= 6:
            try:
                rec_verdict = candidate_verdict
                pick = str(candidate_best[1])
                selected_label = str(candidate_verdict.get("label") or candidate_best[1])
                selected_odd = float(candidate_best[2])
                selected_ev = float(candidate_verdict.get("ev"))
                selected_edge = float(candidate_verdict.get("edge"))
                model_prob = float(candidate_verdict.get("model_prob") or candidate_verdict.get("prob"))
                auto_quote_exists = True
                has_positive_value = bool(candidate_verdict.get("value_passed"))
            except (TypeError, ValueError):
                rec_verdict = None

    selected_market_type = market_type(pick)
    if market_filter is None:
        try:
            selected_probability = float(model_prob)
        except (TypeError, ValueError):
            selected_probability = None
        if (
            selected_probability is not None
            and math.isfinite(selected_probability)
            and 0.0 < selected_probability < 1.0
        ):
            context_eligible = bool(
                (c.get("context_quality") or {}).get("strong_value_eligible")
            )
            strength_label = (
                f"СИЛЬНЫЙ ПРОГНОЗ ≥{STRONG_FORECAST_MIN_PROB:.0%}"
                if selected_probability >= STRONG_FORECAST_MIN_PROB and context_eligible else
                "Strong заблокирован: нет подтверждённого XI и/или судьи"
                if selected_probability >= STRONG_FORECAST_MIN_PROB else
                f"прогноз ниже порога сильного {STRONG_FORECAST_MIN_PROB:.0%}"
            )
            st.caption(
                f"{strength_label} · {selected_label} "
                f"{selected_probability:.1%}; это вероятность модели, не гарантия."
            )
    market_pair_validated = has_coherent_market_line(pick)
    if selected_market_type == "1X2":
        market_is_validated = (
            is_sstats_market_source(c.get("odds_source"))
            and bool(c.get("winner_market_validation")) and market_pair_validated
        )
        validation_parts = []
        if not is_sstats_market_source(c.get("odds_source")):
            validation_parts.append("Рыночная котировка отсутствует из SStats; другие источники не допускаются.")
        if not c.get("winner_market_validation"):
            validation_parts.append(
                "Модель пока не доказала статистически значимое улучшение над de-vig букмекерским рынком "
                "на ≥500 парных исторических матчах. Это прогноз, не Value-ставка."
            )
        if not market_pair_validated:
            validation_parts.append(
                "Нет полной линии П1/X/П2 у одного идентифицированного букмекера."
            )
        validation_note = " ".join(validation_parts)
    elif selected_market_type == "OU":
        # Validate the exact goal-total line, not whichever line happened to
        # make the fixture's global shortlist.
        line_match = re.fullmatch(r"Т[БМ]\s+(\d+(?:[.,]\d+)?)", str(pick), re.I)
        line_key = (
            f"{float(line_match.group(1).replace(',', '.')):g}"
            if line_match else ""
        )
        line_reports = c.get("total_market_validation_by_line") or {}
        # Only an explicitly tested exact line is eligible. A passing 2.5
        # line must never validate 1.5, 3.5, or another untested line.
        history_validated = bool(line_reports.get(line_key, False))
        source = str(c.get("total_odds_source") or "").casefold()
        book_count = int((c.get("total_market_book_count") or {}).get(pick) or 0)
        quote_corroborated = (
            is_sstats_market_source(source)
            and bool((c.get("total_market_confirmed") or {}).get(pick))
        )
        bookmaker_benchmark_validated = (
            abs(float(line_key or 0.0) - 2.5) < 1e-9
            and bool(c.get("total_market_validation"))
        )
        from model.holdout import load_fixed_holdout_gate_status
        active_gate = load_fixed_holdout_gate_status(matrix_n=int(c.get("model_matrix_n") or 12))
        holdout_gate_passed = (
            _secondary_market_gate_passed(c) and active_gate["passed"]
            and active_gate["experiment_id"] == c.get("fixed_holdout_experiment_id")
        )
        market_is_validated = (
            holdout_gate_passed and history_validated and bookmaker_benchmark_validated
            and quote_corroborated and market_pair_validated
        )
        validation_notes = []
        if not holdout_gate_passed:
            validation_notes.append(
                "O/U forecast-only: сначала должен пройти Fixed Holdout Model Lab v1 на независимом 1X2 holdout."
            )
        if not history_validated:
            validation_notes.append(
                f"Линия тотала {line_key or 'выбранная'} не прошла отдельную историческую проверку."
            )
        if not bookmaker_benchmark_validated:
            validation_notes.append(
                "Для этой линии нет подтверждённого улучшения модели над de-vig букмекерским рынком; "
                "проверка против средней лиги не даёт права на Value."
            )
        if not quote_corroborated:
            validation_notes.append(
                f"Котировка тотала получена только от {book_count or 1} букмекера. "
                "Для допуска нужна вторая независимая котировка."
            )
        if not market_pair_validated:
            validation_notes.append("Нет обеих сторон линии у одного и того же букмекера.")
        validation_note = " ".join(validation_notes)
    elif selected_market_type == "BTTS":
        # Existing BTTS walk-forward compares against the league base rate,
        # not an untouched bookmaker benchmark. Keep the forecast visible only.
        market_is_validated = False
        validation_notes = [
            "BTTS пока не прошёл отдельный out-of-sample тест против de-vig букмекерского рынка."
        ]
        if not market_pair_validated:
            validation_notes.append("Нет обеих сторон BTTS у одного и того же букмекера.")
        validation_note = " ".join(validation_notes)
    elif selected_market_type == "STAT":
        stat_match = re.fullmatch(
            r"(Угл|Карты)\s+Т[БМ]\s+(\d+(?:[.,]\d+)?)",
            str(pick), re.I,
        )
        if stat_match:
            stat_name = (
                "corners" if stat_match.group(1).casefold() == "угл" else "cards"
            )
            stat_line = f"{float(stat_match.group(2).replace(',', '.')):g}"
            line_validated = bool(
                ((c.get("stat_market_validation") or {}).get(stat_name) or {}).get(stat_line)
            )
            stat_prediction = stat_preds.get(stat_name) or {}
            history_sufficient = (
                int(stat_prediction.get("history_matches") or 0) >= 30
                and int(stat_prediction.get("home_team_games") or 0) >= 4
                and int(stat_prediction.get("away_team_games") or 0) >= 4
            )
            source = str(c.get("extra_market_source") or "").casefold()
            quote_source_valid = is_sstats_market_source(source)
            # The current statistical walk-forward compares with a league
            # baseline, not bookmaker prices. It is not an actionable Value gate.
            market_is_validated = False
            validation_parts = [
                "Модель угловых/карточек пока не прошла парный исторический тест против de-vig букмекерского рынка."
            ]
            if not line_validated:
                validation_parts.append(
                    f"Линия {stat_line} рынка {stat_name} не прошла собственный walk-forward тест."
                )
            if not history_sufficient:
                validation_parts.append(
                    "Недостаточно фактической истории: "
                    f"лига {stat_prediction.get('history_matches', 0)}/30, "
                    f"хозяева дома {stat_prediction.get('home_team_games', 0)}/4, "
                    f"гости на выезде {stat_prediction.get('away_team_games', 0)}/4."
                )
            if not quote_source_valid:
                validation_parts.append("Нет подтверждённой котировки на этот рынок.")
            if not market_pair_validated:
                validation_parts.append("Нет обеих сторон линии у одного и того же букмекера.")
            validation_note = " ".join(validation_parts)
        else:
            market_is_validated = False
            validation_note = "Не удалось определить точный статистический рынок и линию."
    else:
        market_is_validated = False
        validation_note = "Для этого рынка нет отдельной исторической проверки."

    if rec_verdict is not None and has_positive_value and market_is_validated:
        st.success("Рынок прошёл независимый отбор: полная линия, историческая проверка и положительный Value.")
    elif has_positive_value and not market_is_validated:
        st.warning((validation_note or "Рынок не прошёл подтверждение.") + " Ставку не рекомендовать.")
    elif auto_quote_exists and rec_verdict is None:
        st.caption("Котировка и модельная оценка есть, но этот исход не прошёл независимый отбор рынка.")
    elif auto_quote_exists and not market_is_validated:
        st.caption(validation_note or "Историческая надёжность или линия букмекера не подтверждена — не ставить.")
    elif auto_quote_exists:
        st.caption("Коэффициент есть, но надёжного преимущества не подтверждено — не ставить.")
    else:
        st.caption("Нет подтверждённого коэффициента — рекомендации к ставке нет.")

    # Only markets with an actual bookmaker quote can be auto-priced.
    # Model fair odds are not a substitute for a real quote.
    if selected_odd is not None:
        st.markdown(
            f"<div style='display:flex;align-items:center;justify-content:space-between;gap:12px;padding:14px 16px;margin:8px 0;border:1px solid #285f51;border-radius:12px;background:linear-gradient(120deg,#102923,#101b22)'>"
            f"<div><div style='font-size:11px;letter-spacing:.12em;color:#8fd8bd;font-weight:700'>{'НАШ ВЫБОР' if rec_verdict is not None and market_is_validated else 'КОТИРОВКА · НЕТ ОТБОРА' if rec_verdict is None else 'КОТИРОВКА · РЫНОК НЕ ПРОВЕРЕН'}</div>"
            f"<strong style='font-size:20px;color:#f1f7f5'>{html.escape(selected_label)}</strong></div>"
            f"<div style='font-size:22px;font-weight:800;color:#8fe2c1;white-space:nowrap'>КФ {selected_odd:.2f}</div></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div style='padding:12px 16px;margin:8px 0;border:1px solid #46515a;border-radius:12px;background:#121a20'>"
            f"<div style='font-size:11px;letter-spacing:.12em;color:#9aa9b2;font-weight:700'>НЕТ ПОДТВЕРЖДЁННОГО КЭФА</div>"
            f"<strong style='font-size:18px;color:#d9e1e5'>{html.escape(selected_label)}</strong></div>",
            unsafe_allow_html=True,
        )

    col_input, col_metrics, col_btn = st.columns([2, 2, 1])

    # Reuse the exact-market quote from any accepted real-odds source, including imported CSV/JSON.
    # Never treat the model's fair price as a bookmaker quote.
    source_odd = quote_for(pick)

    if source_odd is not None:
        manual_odd = source_odd
        quote_is_confirmed = True
        selected_kind = market_type(pick)
        source_label = str(
            c.get("total_odds_source") if selected_kind == "OU"
            else c.get("btts_odds_source") if selected_kind == "BTTS"
            else c.get("extra_market_source") if selected_kind == "STAT"
            else c.get("odds_source")
            or "SStats"
        )
        if selected_kind == "1X2" and not market_pair_validated:
            quote_is_confirmed = False
            source_label += " · нет полной линии одного букмекера"
        elif selected_kind != "1X2" and not market_pair_validated:
            quote_is_confirmed = False
            source_label += " · нет полной пары одного букмекера"
        if market_type(pick) == "OU" and str(c.get("total_odds_source") or "").casefold() == "sstats":
            book_name = (c.get("bookmaker_by_pick") or {}).get(pick)
            book_count = int((c.get("total_market_book_count") or {}).get(pick) or 0)
            quote_is_confirmed = bool((c.get("total_market_confirmed") or {}).get(pick))
            source_label = (
                f"SStats · {book_name or 'букмекер не указан'} · "
                f"{book_count} {'букмекера' if book_count in (2, 3, 4) else 'букмекеров' if book_count > 4 else 'букмекер'}"
            )
            if not quote_is_confirmed:
                source_label += " · не подтверждена второй книгой"
        if quote_is_confirmed:
            col_input.success(f"Коэффициент: **{manual_odd:.2f}** · {source_label}")
        else:
            col_input.warning(f"Коэффициент: **{manual_odd:.2f}** · {source_label}")
    else:
        manual_odd = None
        col_input.warning(
            "Нет реального коэффициента именно на этот рынок и линию из доступных источников. "
            "Расчёт value и добавление в портфель отключены — коэффициент 1X2 нельзя "
            "использовать для «Обе забьют», тоталов, угловых или карточек."
        )

    if manual_odd is not None and manual_odd > 1.01 and 0.0 < model_prob < 1.0:
        market_implied = 1.0 / manual_odd
        if rec_verdict is not None:
            # Preserve the blended probability and risk metrics selected for this
            # exact market using a complete same-bookmaker line.
            prob = float(rec_verdict.get("prob"))
            ev = float(rec_verdict.get("ev"))
            edge = float(rec_verdict.get("edge"))
            stake = float(rec_verdict.get("stake"))
            market_fair_probability = rec_verdict.get("market_fair_prob")
        else:
            # Informational fallback; a two-way market without a complete
            # same-bookmaker line cannot pass the validation gate below.
            prob = model_prob
            ev = prob * manual_odd - 1
            edge = prob - market_implied
            # Unvalidated fallback prices are informational only; never size a bet.
            stake = 0.0
            market_fair_probability = None

        context_eligible = bool(
            (c.get("context_quality") or {}).get("strong_value_eligible")
        )
        risk_info = {}
        if rec_verdict is not None and market_is_validated and manual_odd >= MIN_BET_ODDS:
            stake, risk_info = size_bet(
                probability=prob, odds=manual_odd, bank=D.get("bank"),
                bets=D.get("bets") or [], fixture_id=c.get("fixture_id"),
                match=c.get("match"), date_iso=c.get("date_iso"),
                market=market_type(pick), pick=pick,
                division=c.get("div"),
                now=datetime.now(app_timezone()),
            )

        with col_metrics.expander("Детали (по желанию)", expanded=False):
            st.write(f"Вероятность модели: {prob * 100:.1f}%")
            st.write(f"Вероятность из коэффициента до снятия маржи: {market_implied * 100:.1f}%")
            if market_fair_probability is not None:
                st.write(f"Вероятность рынка без маржи (один букмекер): {float(market_fair_probability) * 100:.1f}%")
            st.write(f"Преимущество модели: {edge * 100:+.1f}%")
            st.write(f"Ожидаемая доходность: {ev * 100:+.1f}%")
            if abs(model_prob - market_implied) >= 0.20:
                st.warning("Модель сильно расходится с котировкой. Проверьте матч, исход и точную линию.")
            if market_is_validated and stake > 0:
                st.caption(f"Размер после Kelly и всех лимитов риска: {stake:.2f} у.е.")
            elif manual_odd < MIN_BET_ODDS:
                st.caption(f"Не проходит минимальный коэффициент {MIN_BET_ODDS:.2f}.")

        passed = (
            manual_odd >= MIN_BET_ODDS
            and context_eligible
            and rec_verdict is not None
            and market_is_validated
            and prob >= max(float(min_prob), AUTO_PORTFOLIO_MIN_PROB)
            and edge >= min_edge
            and ev >= min_ev
            and stake > 0
        )
        if not context_eligible:
            col_btn.info(
                "Добавление в портфель отключено: требуется подтверждённый стартовый XI "
                "обеих команд и подтверждённый судья."
            )
        elif rec_verdict is None:
            col_btn.info(
                "Справочная котировка: исход не прошёл независимый отбор этого рынка. "
                "Добавление в портфель отключено."
            )
        elif not market_is_validated:
            col_btn.info("Автодобавление отключено: для этого рынка не пройдена историческая проверка или не подтверждена полная линия одного букмекера.")
        elif manual_odd < MIN_BET_ODDS:
            col_btn.info(f"Минимальный коэффициент для ставки — {MIN_BET_ODDS:.2f}; эта цена остаётся только для просмотра.")
        elif rec_verdict is not None and stake <= 0:
            reason = str(risk_info.get("reason") or "risk_limit")
            col_btn.warning(
                "Ставка заблокирована лимитами риска (¼ Kelly; 1% на рынок; "
                "2% на матч; 5% за день). Причина: " + reason
            )
        elif passed:
            kickoff = fixture_kickoff_local(c)
            now = datetime.now(app_timezone())
            if kickoff is None or kickoff <= now or not fresh_card_price(c, pick, now):
                col_btn.caption("Обновите скан для подтверждения времени матча и котировки.")
                return
            existing = any(
                f"{b.get('match', '')}|{b.get('pick', '')}" == f"{c['match']}|{pick}"
                and b.get("status") == "pending"
                for b in (D.get("bets") or [])
            )
            if existing:
                col_btn.caption("Этот исход уже находится в портфеле.")
            else:
                fixture_key = c.get("fixture_id") or f"{c.get('date_iso')}:{c.get('match')}"
                add_key = f"portfolio_add_{fixture_key}_{market_filter}_{pick}"
                if not col_btn.button("Добавить в виртуальный портфель", key=add_key):
                    return
                new_bet = {
                    "match": c["match"], "match_ru": c["match_ru"],
                    "div": c["div"], "league": c["league"],
                    "market": market_type(pick), "pick": pick,
                    "odds": manual_odd,
                    "odds_received_at": (c.get("odds_received_at_by_pick") or {}).get(pick),
                    "odds_provider_updated_at": c.get("odds_provider_updated_at") if pick in ("П1", "X", "П2") else None,
                    "kickoff_utc": c.get("kickoff_utc"),
                    "time": c.get("time"),
                    "prob": prob, "model_prob": model_prob,
                    "market_implied_raw": market_implied,
                    "status": "pending", "strat": "scanner_auto_recommendation",
                    "odds_source": str(
                        (c.get("market_odds_source_by_pick") or {}).get(pick)
                        or (
                            c.get("total_odds_source") if selected_kind == "OU"
                            else c.get("btts_odds_source") if selected_kind == "BTTS"
                            else c.get("extra_market_source") if selected_kind == "STAT"
                            else c.get("odds_source")
                        )
                        or "unknown"
                    ),
                    "mode": "real",
                    "date": (parse_date(c.get("date_iso", "")) or datetime.now()).strftime("%d.%m.%Y"),
                    "date_iso": c.get("date_iso"),
                    "match_time": c.get("time", ""),
                    "date_time": datetime.now(app_timezone()).strftime("%Y-%m-%d %H:%M"),
                    "fixture_id": c.get("fixture_id"),
                    "scan_run_id": c.get("scan_run_id"),
                    "forecast_key": c.get("main_forecast_key"),
                    "fixture_source": c.get("source") or c.get("fixture_source") or "",
                    "sstats_game_id": c.get("sstats_game_id"),
                    "market_forecast_key": (
                        (c.get("market_forecast_keys") or {}).get(market_filter)
                        if market_filter else c.get("market_forecast_key")
                    ),
                    "probability_method": (
                        rec_verdict.get("probability_method")
                        if rec_verdict is not None
                        else "market_model_raw_price_informational"
                    ),
                    "score": None, "ev": ev,
                    "kelly_fraction": KELLY_FRACTION,
                    "risk_policy": {
                        "max_market_pct": MAX_MARKET_STAKE_PCT,
                        "max_match_pct": MAX_MATCH_EXPOSURE_PCT,
                        "max_daily_pct": MAX_DAILY_EXPOSURE_PCT,
                        "stake_reason": str(risk_info.get("reason") or "approved"),
                    },
                }
                try:
                    updated, placed = usage.add_portfolio_bets(
                        D, [new_bet], event="scanner_recommendation",
                    )
                except Exception as exc:
                    col_btn.error(f"Портфель недоступен: {type(exc).__name__}.")
                    return
                if not placed:
                    col_btn.warning(
                        "Ставка не добавлена. Обновите скан и проверьте время матча, "
                        "котировку и доступный лимит."
                    )
                    return
                st.session_state.data = updated
                st.toast("✅ Прогноз добавлен в виртуальный портфель.", icon="✅")
                st.rerun()
