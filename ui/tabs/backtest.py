"""ui/tabs/backtest.py — walk-forward бэктест."""
from __future__ import annotations

from datetime import datetime
from itertools import groupby
import math

import streamlit as st

from config import DIV_NAMES
from data.fixture_time import app_timezone
from data.seasonal import SEASON_FILES, season_start
from data.sources import load_seasonal, season_str
from model.training import prepare_completed_training_rows
from model.shot_xg import enrich_history_with_shot_xg
from model.engine import Engine
from betting.kelly import edge, expected_value, kelly


def _f(value):
    try:
        if value in (None, ""):
            return None

        value = float(value)

        if not math.isfinite(value) or value <= 1:
            return None

        return value

    except (TypeError, ValueError):
        return None


def _result(pick: str, home_goals: float, away_goals: float) -> bool:
    if pick == "П1":
        return home_goals > away_goals

    if pick == "X":
        return home_goals == away_goals

    if pick == "П2":
        return home_goals < away_goals

    return False


def _max_drawdown(equity_curve):
    if not equity_curve:
        return 0.0

    peak = equity_curve[0]
    max_dd = 0.0

    for value in equity_curve:
        if value > peak:
            peak = value

        if peak > 0:
            dd = (peak - value) / peak

            if dd > max_dd:
                max_dd = dd

    return max_dd


def _pick_historical_odds(row):
    """Require all three outcomes at the same bookmaker."""
    for prefix in ("PS", "B365"):
        line = [_f(row.get(prefix + pick)) for pick in "HDA"]
        if all(line):
            return dict(zip(("П1", "X", "П2"), line))
    return {}


def _best_signal(P, odds, min_edge, min_ev):
    """
    На один матч разрешаем только ОДИН сигнал.

    Выбирается сигнал с максимальным EV,
    при условии:
        edge >= min_edge
        EV >= min_ev
        odds существуют.
    """

    candidates = []

    markets = (
        ("П1", P.get("p1")),
        ("X", P.get("x")),
        ("П2", P.get("p2")),
    )

    for pick, prob in markets:
        odd = odds.get(pick)

        if prob is None or odd is None:
            continue

        try:
            prob = float(prob)
            odd = float(odd)
        except (TypeError, ValueError):
            continue

        if not (0.0 < prob < 1.0):
            continue

        if odd <= 1.01:
            continue

        market_edge = edge(prob, odd)
        ev = expected_value(prob, odd)

        if market_edge < min_edge:
            continue

        if ev < min_ev:
            continue

        candidates.append(
            {
                "pick": pick,
                "prob": prob,
                "odd": odd,
                "edge": market_edge,
                "ev": ev,
            }
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda x: (
            x["ev"],
            x["edge"],
            x["prob"],
        ),
        reverse=True,
    )

    return candidates[0]


def _simulate(engine, games, *, min_train, min_edge, min_ev, mode, flat_pct, kelly_frac,
              initial_bank, progress):
    """All forecasts and stake sizes on a date use only earlier dates."""
    bank = initial_bank
    equity = [bank]
    log = []
    processed = 0
    for day, group in groupby(games, key=lambda item: item["match_date"].date()):
        batch = list(group)
        # Engine.learn_batch returns predictions made before learning this date.
        predictions = engine.learn_batch(batch)
        day_bank = remaining = bank
        if processed >= min_train:
            for game, prediction in zip(batch, predictions, strict=True):
                if prediction.get("model_support_status") != "team_supported":
                    continue
                odds = _pick_historical_odds(game["row"])
                signal = _best_signal(prediction, odds, min_edge, min_ev)
                if not signal:
                    continue
                pick, prob, odd = signal["pick"], signal["prob"], signal["odd"]
                size = (kelly(prob=prob, odds=odd, bank=day_bank, frac=kelly_frac, cap=0.05)
                        if mode == "Kelly" else day_bank * flat_pct / 100)
                stake = round(min(size, day_bank * 0.05, remaining), 2)
                if stake <= 0:
                    continue
                remaining -= stake
                won = _result(pick, game["home_goals"], game["away_goals"])
                pnl = round(stake * (odd - 1.0) if won else -stake, 2)
                bank = round(bank + pnl, 2)
                log.append({
                    "date": day.isoformat(), "home": game["home"], "away": game["away"],
                    "pick": pick, "prob": round(prob, 4), "odd": round(odd, 3),
                    "edge": round(signal["edge"], 4), "ev": round(signal["ev"], 4),
                    "stake": stake, "won": won, "pnl": pnl, "bank": bank,
                })
        processed += len(batch)
        equity.append(bank)
        progress(processed / len(games))
    return log, equity


def render(matrix_n):
    st.header("Бэктест (walk-forward)")

    st.caption(
        "Базовая модель 1X2. Все прогнозы и размеры ставок за день используют данные до начала дня. "
        "Учитываются матчи с историей обеих команд и полной линией одного букмекера. "
        "Точное время получения архивных цен неизвестно."
    )

    b1, b2, b3, b4 = st.columns(4)

    bt_div = b1.selectbox(
        "Лига",
        [key for key in DIV_NAMES if key in SEASON_FILES],
        format_func=lambda k: DIV_NAMES[k],
    )

    year = season_start(bt_div, datetime.now(app_timezone()).date())
    bt_season = b2.selectbox(
        "Сезон", [season_str(year - offset) for offset in range(5)], index=1,
        format_func=lambda season: f"20{season[:2]}/{season[2:]}",
    )

    bt_edge = b3.slider(
        "Мин. edge",
        0.00,
        0.15,
        0.03,
        0.01,
    )

    bt_ev = b4.slider(
        "Мин. EV",
        0.00,
        0.20,
        0.03,
        0.01,
    )

    b5, b6, b7 = st.columns(3)

    bt_mode = b5.selectbox(
        "Стейк",
        [
            "Flat",
            "Kelly",
        ],
    )

    flat_pct = b6.slider(
        "Flat % банка",
        0.25,
        3.00,
        1.00,
        0.25,
        disabled=bt_mode != "Flat",
    )

    kelly_frac = b7.slider(
        "Kelly fraction",
        0.05,
        1.00,
        0.25,
        0.05,
        disabled=bt_mode != "Kelly",
    )

    if not st.button(
        "Прогнать",
        type="primary",
    ):
        return

    # ================================================================
    # Загрузка истории
    # ================================================================

    rows_all = load_seasonal(
        bt_div,
        bt_season,
    )

    history = {bt_div: [rows_all]}
    enrich_history_with_shot_xg(history, [bt_div])
    games, _ = prepare_completed_training_rows(history, [bt_div])
    today = datetime.now(app_timezone()).date()
    games = [game for game in games if game["match_date"].date() < today]
    if len(games) < 150:
        st.error("Для проверки нужно минимум 150 завершённых матчей. Выберите более ранний сезон.")
        return

    INITIAL_BANK = 10000.0
    progress = st.progress(0.0)
    log, equity_curve = _simulate(
        Engine(matrix_n=matrix_n), games, min_train=120, min_edge=bt_edge, min_ev=bt_ev,
        mode=bt_mode, flat_pct=flat_pct, kelly_frac=kelly_frac,
        initial_bank=INITIAL_BANK, progress=progress.progress,
    )
    bank = equity_curve[-1]
    st.caption("Банк и просадка рассчитываются по итогам каждого игрового дня.")

    if not log:
        st.warning(
            "На этом периоде нет матчей, которые прошли все условия отбора."
        )
        return

    n = len(log)

    wins = sum(
        1
        for x in log
        if x["won"]
    )

    losses = n - wins

    profit = sum(
        x["pnl"]
        for x in log
    )

    staked = sum(
        x["stake"]
        for x in log
    )

    roi = (
        profit / staked * 100.0
        if staked > 0
        else 0.0
    )

    win_rate = (
        wins / n * 100.0
        if n > 0
        else 0.0
    )

    max_dd = (
        _max_drawdown(
            equity_curve
        )
        * 100.0
    )

    avg_ev = (
        sum(
            x["ev"]
            for x in log
        )
        / n
        if n
        else 0.0
    )

    avg_edge = (
        sum(
            x["edge"]
            for x in log
        )
        / n
        if n
        else 0.0
    )

    # ================================================================
    # Верхние метрики
    # ================================================================

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Ставок",
        n,
    )

    k2.metric(
        "WinRate",
        f"{win_rate:.1f}%",
    )

    k3.metric(
        "PnL",
        f"{profit:+.2f}",
    )

    k4.metric(
        "ROI",
        f"{roi:+.2f}%",
    )

    k5, k6, k7, k8 = st.columns(4)

    k5.metric(
        "Банк",
        f"{bank:.2f}",
    )

    k6.metric(
        "Max Drawdown",
        f"{max_dd:.2f}%",
    )

    k7.metric(
        "Средний Edge",
        f"{avg_edge * 100:.2f}%",
    )

    k8.metric(
        "Средний EV",
        f"{avg_ev * 100:.2f}%",
    )

    # ================================================================
    # Дополнительная статистика
    # ================================================================

    st.caption(
        f"Побед: {wins} · "
        f"Поражений: {losses} · "
        f"Оборот: {staked:.2f} · "
        f"Начальный банк: {INITIAL_BANK:.2f} · "
        f"Финальный банк: {bank:.2f}"
    )

    # ================================================================
    # Таблица
    # ================================================================

    st.subheader(
        "Последние ставки"
    )

    st.dataframe(
        log[-50:],
        width="stretch",
        hide_index=True,
    )

    # ================================================================
    # Кривая банка
    # ================================================================

    st.subheader(
        "Кривая банка"
    )

    st.line_chart(
        equity_curve,
        height=300,
    )
