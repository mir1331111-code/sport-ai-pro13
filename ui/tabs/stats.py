"""ui/tabs/stats.py — Статистика по СВОИМ ставкам."""
from __future__ import annotations
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import os
import sqlite3

import streamlit as st

from data.scores import archive_1x2_score, completed_matches_for_day
from data.fixture_time import app_timezone
from storage import sqlite_store as db
from storage.user_datasets import export_user_datasets
from betting.event_shortlist import build_market_coverage
from config import DB_FILE
from model.independent_forecasts import _observed_time, comparison_report, parse_llm_probabilities
from model.forecast_ledger import ForecastLedger, MarketForecastLedger, OUTCOMES
from model.audit_export import build_audit_export
from model.display_audit import NAMES, board_rows, compare_board
from model.forecast_quality import verified_forecast
from model.independent_forecasts import compare_forecast_rows
from model.prematch_challenger import archived_challenger_probabilities
from model.prematch_selection import (
    MIN_FAVORITE_PROBABILITY, SELECTION_LABEL, TOP_MARKET_LABEL, TOP_MARKET_PROBABILITY,
    qualifying_favorite, verified_snapshot_line,
)
from storage.secret_store import load_local_secrets
from data.team_names import normalize_team


def _sharpe(returns: list, periods_per_year: int = 252) -> float:
    if len(returns) < 3:
        return 0.0
    mu = sum(returns) / len(returns)
    var = sum((r - mu) ** 2 for r in returns) / len(returns)
    sigma = var ** 0.5
    if sigma <= 1e-12:
        return 0.0
    return (mu / sigma) * (periods_per_year ** 0.5)


def _scan_summary(cards: object) -> dict[str, int]:
    """Summarize current-scan fixtures without treating forecasts as bets."""
    valid_cards = [card for card in cards or [] if isinstance(card, dict)]
    forecasted = ai_forecasted = quoted_1x2 = quoted_any = value_signals = ai_opinions = 0
    for card in valid_cards:
        try:
            probabilities = [float(card.get(key)) for key in ("p1", "px", "p2")]
            if all(0 <= p <= 1 for p in probabilities) and 0.90 <= sum(probabilities) <= 1.10:
                forecasted += 1
        except (TypeError, ValueError):
            pass
        market_odds = card.get("market_odds") or {}
        if isinstance(market_odds, dict) and market_odds:
            quoted_1x2 += 1
        if any(
            isinstance(card.get(field), dict) and bool(card.get(field))
            for field in (
                "market_odds", "total_market_odds", "btts_market_odds",
                "stat_market_odds", "asian_handicap_market_odds",
            )
        ):
            quoted_any += 1
        # Count every independently approved market, not only the one
        # global pick retained in card["best"]. A fixture can have multiple
        # separately validated market-family recommendations.
        approved_picks = set()
        card_value_count = 0
        for family in ("winner", "goals", "btts", "corners", "cards"):
            recommendation = (card.get("best_by_market") or {}).get(family)
            if not isinstance(recommendation, dict):
                continue
            verdict = recommendation.get("verdict") or {}
            best = recommendation.get("best")
            if (
                isinstance(best, (tuple, list)) and len(best) >= 6
                and bool(verdict.get("value_passed"))
            ):
                approved_picks.add(str(best[1]))
                card_value_count += 1

        # Backward compatibility for older saved cards that predate per-family
        # recommendations. A global pick is added only when it is not already
        # represented by a validated family candidate.
        if not card_value_count:
            verdict = card.get("verdict") or {}
            best = card.get("best")
            if (
                isinstance(best, (tuple, list)) and len(best) >= 6
                and verdict.get("real_odds") and verdict.get("value_passed")
            ):
                approved_picks.add(str(best[1]))
                card_value_count += 1
        else:
            verdict = card.get("verdict") or {}
            best = card.get("best")
            if (
                isinstance(best, (tuple, list)) and len(best) >= 6
                and verdict.get("real_odds") and verdict.get("value_passed")
                and str(best[1]) not in approved_picks
            ):
                card_value_count += 1

        value_signals += card_value_count
        opinion = str(card.get("llm_opinion") or "").strip()
        if opinion:
            ai_opinions += 1
        if parse_llm_probabilities(opinion) is not None:
            ai_forecasted += 1
    return {
        "matches": len(valid_cards),
        "forecasted": forecasted,
        "ai_forecasted": ai_forecasted,
        "quoted_1x2": quoted_1x2,
        "quoted_any": quoted_any,
        "value_signals": value_signals,
        "ai_opinions": ai_opinions,
    }


def _render_forecast_journal(D):
    summary = _scan_summary(D.get("cards") or [])
    st.subheader("🔎 Результаты последнего сканирования")
    if not summary["matches"]:
        st.info("Пока нет сохранённого скана. Запусти сканер — здесь появятся прогнозы и охват котировок.")
    else:
        columns = st.columns(5)
        columns[0].metric("Матчей проанализировано", summary["matches"])
        columns[1].metric("Прогнозов модели 1X2", summary["forecasted"])
        columns[2].metric("Прогнозов ИИ", summary["ai_forecasted"])
        columns[3].metric("Матчей с котировками 1X2", summary["quoted_1x2"])
        columns[4].metric("Подтверждённых Value-событий", summary["value_signals"])
        if summary["ai_opinions"] > summary["ai_forecasted"]:
            st.caption(
                f"Текстовых мнений ИИ: {summary['ai_opinions']}; "
                f"валидных прогнозов с вероятностями: {summary['ai_forecasted']}."
            )
        st.caption(
            f"Котировки хотя бы одного рынка есть у {summary['quoted_any']} матчей. "
            "Прогнозы и котировки не равны ставкам в портфеле."
        )

    market_coverage = build_market_coverage(D.get("cards") or [])
    if summary["matches"] and market_coverage:
        st.markdown("**Охват всех рынков — не только 1X2**")
        st.caption(
            "«Матчи с прогнозом» — модель рассчитала исход; «есть котировка» — источник "
            "вернул цену именно на этот рынок; «Value подтверждён» — рынок прошёл отдельную "
            "рыночную проверку. Эти числа не нужно складывать: один матч может иметь несколько рынков."
        )
        st.dataframe(
            [{
                "Рынок": item["market"],
                "Прогнозы": item["forecast_matches"],
                "Котировки": item["quoted_matches"],
                "Value подтверждён": item["value_matches"],
                "Только прогноз": item["forecast_only_matches"],
                "Сильные ≥65%": item["strong_matches"],
            } for item in market_coverage],
            width="stretch",
            hide_index=True,
        )

    funnel = D.get("funnel") or {}
    if funnel:
        st.caption(
            "Сводка последнего скана: "
            f"источники расписания — {funnel.get('src', 0)}; "
            f"найдено Value-сигналов — {funnel.get('found', 0)}; "
            f"добавлено в портфель — {funnel.get('added', 0)}; "
            f"LLM-мнений — {funnel.get('llm', 0)}."
        )

    try:
        rows = ForecastLedger(DB_FILE).rows()
        main_rows = [
            row for row in rows
            if str(row.get("model_version") or "").startswith("main-model-")
        ]
        ai_rows = [
            row for row in rows
            if str(row.get("model_version") or "").startswith("independent-llm-")
        ]
        settled_main = sum(bool(verified_forecast(row)) for row in main_rows)
        settled_ai = sum(bool(verified_forecast(row)) for row in ai_rows)
        pending_main = sum(row.get("result") is None for row in main_rows)
        pending_ai = sum(row.get("result") is None for row in ai_rows)
        excluded = len(main_rows) + len(ai_rows) - settled_main - settled_ai - pending_main - pending_ai
        if excluded:
            st.caption(f"Из оценки исключены записи без подтверждённого времени или счёта · {excluded}")
        journal_columns = st.columns(6)
        journal_columns[0].metric("Журнал · модель", len(main_rows))
        journal_columns[1].metric("Модель · FT подтверждены", settled_main)
        journal_columns[2].metric("Модель · ждут FT", pending_main)
        journal_columns[3].metric("Журнал · ИИ", len(ai_rows))
        journal_columns[4].metric("ИИ · FT подтверждены", settled_ai)
        journal_columns[5].metric("ИИ · ждут FT", pending_ai)
        xg_tracked = [row for row in main_rows if row.get("xg_used") is not None]
        xg_used_n = sum(bool(row.get("xg_used")) for row in xg_tracked)
        st.caption(
            "Журнал сохраняет только предматчевые прогнозы. Результат попадает в него "
            "после подтверждённого FT; не найденный счёт остаётся в ожидании, а не "
            "считается проигрышем. "
            f"xG учтён у {xg_used_n}/{len(xg_tracked)} размеченных прогнозов; "
            f"старых записей без флага xG: {len(main_rows) - len(xg_tracked)}."
        )
        market_rows = MarketForecastLedger(DB_FILE).rows()
        market_settled = sum(row.get("result_status") is not None for row in market_rows)
        market_pending = len(market_rows) - market_settled
        stat_market_pending = sum(
            row.get("result_status") is None and str(row.get("market") or "").upper() == "STAT"
            for row in market_rows
        )
        st.caption(
            f"Аудит Value-рынков: {len(market_rows)} рекомендаций · "
            f"{market_settled} закрыто · {market_pending} ожидают. "
            f"Из них статистические рынки (угловые/карточки) ожидают SStats: {stat_market_pending}."
        )
        if rows:
            calibration = ForecastLedger(DB_FILE).reliability_bins(verified_only=True,
                model_version_prefix="main-model-", bins=10,
            )
            if calibration.get("rows"):
                import pandas as pd
                labels = {"H": "П1", "D": "X", "A": "П2"}
                table = [{
                    "Исход": labels.get(item["outcome"], item["outcome"]),
                    "Интервал P": f"{item['bin_from']:.0%}–{item['bin_to']:.0%}",
                    "N": item["n"],
                    "Средняя P": item["mean_probability"],
                    "Фактическая частота": item["observed_frequency"],
                    "Факт − прогноз": item["observed_minus_predicted"],
                } for item in calibration["rows"]]
                with st.expander("Калибровка основной модели по бинам (только FT)"):
                    st.dataframe(pd.DataFrame(table), width="stretch", hide_index=True)
                    ece = calibration.get("expected_calibration_error") or {}
                    st.caption(
                        "ECE по исходам: "
                        + " · ".join(
                            f"{labels.get(key, key)} {value:.3f}"
                            for key, value in ece.items() if value is not None
                        )
                        + ". Ни один бин не оценивается без фактического результата."
                    )
            else:
                st.caption("Калибровочные бины появятся после накопления подтверждённых результатов прогнозов основной модели.")

            # Export only audit records and derived metrics. API credentials,
            # Streamlit secrets and provider session state are never included.
            try:
                market_ledger = MarketForecastLedger(DB_FILE)
                market_rows = market_ledger.rows()
                market_report = market_ledger.metrics(verified_only=True)
                exported_keys = {row["forecast_key"] for row in rows}
                market_snapshots = [
                    row for row in ForecastLedger(DB_FILE).market_snapshot_rows()
                    if row["forecast_key"] in exported_keys
                ]
                xg_usage = {
                    "total_main_forecasts": len(main_rows),
                    "tracked": len(xg_tracked),
                    "xg_used": xg_used_n,
                    "share_among_tracked": (
                        xg_used_n / len(xg_tracked) if xg_tracked else None
                    ),
                    "untracked_legacy": len(main_rows) - len(xg_tracked),
                }
                audit_payload = {
                    "schema_version": 1,
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "source_database": "application forecast ledger (sensitive credentials excluded)",
                    "summary": {
                        "decision_snapshots": len(db.fetch_decision_snapshots(limit=100000)),
                        "user_datasets": len(export_user_datasets()),
                        "user_dataset_rows": sum(
                            len(item.get("rows") or []) for item in export_user_datasets()
                        ),
                        "paper_bets": len(db.fetch_bets(limit=100000)),
                        "bank_history": len(db.bank_history(limit=100000)),
                        "main_forecasts": len(main_rows),
                        "main_settled": settled_main,
                        "llm_forecasts": len(ai_rows),
                        "llm_settled": settled_ai,
                        "market_forecasts": len(market_rows),
                        "xg_usage": xg_usage,
                    },
                    "main_reliability_bins": calibration,
                    "main_settled_metrics": ForecastLedger(DB_FILE).metrics(verified_only=True,
                        model_version=(
                            sorted({str(row.get("model_version")) for row in main_rows})[-1]
                            if main_rows else None
                        )
                    ) if main_rows else {},
                    "main_vs_llm_paired_comparison": compare_forecast_rows(rows, verified_timing_only=True),
                    "market_ledger_metrics": market_report,
                    "forecasts": rows,
                    "board_forecasts": board_rows(ForecastLedger(DB_FILE)),
                    "forecast_market_snapshots": market_snapshots,
                    "market_forecasts": market_rows,
                    "paper_bets": db.fetch_bets(limit=100000),
                    "bank_history": db.bank_history(limit=100000),
                    "decision_snapshots": db.fetch_decision_snapshots(limit=100000),
                    "user_datasets": export_user_datasets(),
                    "notes": {
                        "h2h_rest_days_ablation": (
                            "Not stored as live ledger variants. Historical walk-forward "
                            "ablation exists separately in model.walk_forward."
                        ),
                        "ensemble": (
                            "The LLM is evaluated as a separate forecaster; no weighted "
                            "ensemble is served by the application."
                        ),
                        "xg_usage": (
                            "xg_used is authoritative only for tracked rows. Legacy NULL "
                            "values are not inferred or backfilled."
                        ),
                    },
                }
                st.download_button(
                    "⬇️ Скачать архив ledger для аудита",
                    data=build_audit_export(audit_payload),
                    file_name="neuro_bet_forecast_audit.zip",
                    mime="application/zip",
                    key="download_forecast_audit_archive",
                    help=(
                        "Включает прогнозы, подтверждённые результаты, калибровку, "
                        "xG-флаги, корреляцию ошибок LLM/модели, рыночный ledger "
                        "и paper-портфель. API-ключи не включаются."
                    ),
                )
            except Exception as export_exc:
                st.warning(
                    "Не удалось подготовить архив аудита: "
                    f"{type(export_exc).__name__}: {str(export_exc)[:120]}"
                )
    except Exception as exc:
        st.warning(f"Журнал прогнозов пока недоступен: {type(exc).__name__}: {str(exc)[:120]}")


def _render_overview(D):
    _render_forecast_journal(D)
    st.divider()
    st.subheader("💼 Статистика виртуального портфеля")
    bets = [b for b in D.get("bets", []) if isinstance(b, dict)]
    if not bets:
        st.info(
            "Ставок в портфеле пока нет. Это не означает, что прогнозов нет: "
            "они показаны выше. Win Rate, PnL и ROI появятся после добавления и закрытия ставок."
        )
        bank = float(D.get("bank", 10000))
        initial = float(D.get("meta", {}).get("initial_bank", 10000))
        growth = ((bank - initial) / initial * 100) if initial else 0
        b1, b2 = st.columns(2)
        b1.metric("Текущий банкролл", f"{bank:.0f}")
        b2.metric("Изменение к начальному банку", f"{growth:+.1f}%")
        return

    total = len(bets)
    pending = [b for b in bets if b.get("status") == "pending"]
    won = [b for b in bets if b.get("status") == "won"]
    lost = [b for b in bets if b.get("status") == "lost"]
    push = [b for b in bets if b.get("status") == "push"]
    void = [b for b in bets if b.get("status") == "void"]
    closed = len(won) + len(lost)
    total_stake = sum(float(b.get("stake") or 0) for b in bets)
    closed_stake = sum(
        float(b.get("stake") or 0) for b in bets
        if b.get("status") in {"won", "lost"}
    )
    total_pnl = 0.0
    for b in bets:
        status = b.get("status")
        stake = float(b.get("stake") or 0)
        odds = float(b.get("odds") or 1)
        if status == "won":
            total_pnl += stake * (odds - 1)
        elif status == "lost":
            total_pnl -= stake
    winrate = (len(won) / closed * 100) if closed else None
    roi = (total_pnl / closed_stake * 100) if closed_stake else None

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Всего ставок", total)
    k2.metric("В работе", len(pending))
    k3.metric("WinRate", "—" if winrate is None else f"{winrate:.1f}%")
    k4.metric("PnL", f"{total_pnl:+.2f}" if closed else "—")
    k5.metric("ROI закрытых ставок", "—" if roi is None else f"{roi:+.2f}%")

    bank = float(D.get("bank", 10000))
    initial = float(D.get("meta", {}).get("initial_bank", 10000))
    growth = ((bank - initial) / initial * 100) if initial else 0
    k1, k2, k3 = st.columns(3)
    k1.metric("Банкролл", f"{bank:.0f}", f"{growth:+.1f}%")
    k2.metric("Заморожено", f"{sum(float(b.get('stake') or 0) for b in pending):.0f}")
    k3.metric("Сумма стейков", f"{total_stake:.0f}")

    st.divider()
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("🟢 Выиграно", len(won))
    s2.metric("🔴 Проиграно", len(lost))
    s3.metric("⚪ Возврат", len(push))
    s4.metric("⬜ Void", len(void))

    if not closed:
        st.info("Закрытых ставок пока нет. Прибыльность стратегии ещё нельзя оценить.")

    try:
        history = db.bank_history(limit=5000)
        if len(history) > 1:
            import pandas as pd
            df = pd.DataFrame(history)
            st.subheader("📈 Динамика банка")
            st.line_chart(df.set_index("ts")["bank"])
    except Exception:
        pass


def _render_by_league(D):
    bets = [b for b in D.get("bets", []) if isinstance(b, dict)
            and b.get("status") in ("won", "lost")]
    if not bets:
        st.info("Нет закрытых ставок.")
        return
    agg = defaultdict(lambda: {"won": 0, "lost": 0, "pnl": 0.0,
                                 "stake": 0.0, "total": 0})
    for b in bets:
        lg = b.get("league") or b.get("div") or "—"
        stake = float(b.get("stake") or 0)
        odds = float(b.get("odds") or 1)
        agg[lg]["total"] += 1
        agg[lg]["stake"] += stake
        if b.get("status") == "won":
            agg[lg]["won"] += 1
            agg[lg]["pnl"] += stake * (odds - 1)
        else:
            agg[lg]["lost"] += 1
            agg[lg]["pnl"] -= stake
    rows = []
    for lg, d in sorted(agg.items(), key=lambda kv: -kv[1]["pnl"]):
        closed = d["won"] + d["lost"]
        wr = (d["won"] / closed * 100) if closed else 0
        roi = (d["pnl"] / d["stake"] * 100) if d["stake"] else 0
        rows.append({"Лига": lg, "Ставок": d["total"],
                     "Won": d["won"], "Lost": d["lost"],
                     "WinRate": f"{wr:.0f}%",
                     "PnL": f"{d['pnl']:+.2f}",
                     "ROI": f"{roi:+.1f}%"})
    st.dataframe(rows, width="stretch", hide_index=True)


def _render_by_day(D):
    bets = [b for b in D.get("bets", []) if isinstance(b, dict)
            and b.get("status") in ("won", "lost")]
    if not bets:
        st.info("Нет закрытых ставок.")
        return
    agg = defaultdict(lambda: {"won": 0, "lost": 0, "pnl": 0.0, "total": 0})
    for b in bets:
        d_iso = (b.get("date_iso") or "")[:10] or "—"
        stake = float(b.get("stake") or 0)
        odds = float(b.get("odds") or 1)
        agg[d_iso]["total"] += 1
        if b.get("status") == "won":
            agg[d_iso]["won"] += 1
            agg[d_iso]["pnl"] += stake * (odds - 1)
        else:
            agg[d_iso]["lost"] += 1
            agg[d_iso]["pnl"] -= stake
    rows = []
    for d in sorted(agg.keys())[-30:]:
        v = agg[d]
        closed = v["won"] + v["lost"]
        wr = (v["won"] / closed * 100) if closed else 0
        rows.append({"Дата": d, "Ставок": v["total"],
                     "Won": v["won"], "Lost": v["lost"],
                     "WinRate": f"{wr:.0f}%",
                     "PnL": f"{v['pnl']:+.2f}"})
    st.dataframe(rows, width="stretch", hide_index=True)


def _render_by_market(D):
    bets = [b for b in D.get("bets", []) if isinstance(b, dict)
            and b.get("status") in ("won", "lost")]
    if not bets:
        st.info("Нет закрытых ставок.")
        return
    agg = defaultdict(lambda: {"won": 0, "lost": 0, "pnl": 0.0,
                                 "stake": 0.0, "total": 0})
    for b in bets:
        mkt = b.get("market") or "OTHER"
        stake = float(b.get("stake") or 0)
        odds = float(b.get("odds") or 1)
        agg[mkt]["total"] += 1
        agg[mkt]["stake"] += stake
        if b.get("status") == "won":
            agg[mkt]["won"] += 1
            agg[mkt]["pnl"] += stake * (odds - 1)
        else:
            agg[mkt]["lost"] += 1
            agg[mkt]["pnl"] -= stake
    rows = []
    for mkt, d in sorted(agg.items(), key=lambda kv: -kv[1]["pnl"]):
        closed = d["won"] + d["lost"]
        wr = (d["won"] / closed * 100) if closed else 0
        roi = (d["pnl"] / d["stake"] * 100) if d["stake"] else 0
        rows.append({"Рынок": mkt, "Ставок": d["total"],
                     "Won": d["won"], "Lost": d["lost"],
                     "WinRate": f"{wr:.0f}%",
                     "PnL": f"{d['pnl']:+.2f}",
                     "ROI": f"{roi:+.1f}%"})
    st.dataframe(rows, width="stretch", hide_index=True)


def render_independent_ai():
    st.subheader("🤖 Независимый прогноз ИИ против основной модели")
    st.caption(
        "Сравниваются вероятности П1/X/П2 на одних и тех же матчах. "
        "В журнал попадают только прогнозы, записанные до начала матча; "
        "результат учитывается после подтверждённого статуса FT."
    )

    # The app-level synchronizer handles automatic checks for both portfolio bets
    # and forecast ledgers. Keep this tab's button as a ledger-only manual retry.
    if st.button("🔄 Дополнительно проверить журнал прогнозов", width="content"):
        st.session_state["_force_forecast_sync_requested"] = True
        st.rerun()

    settle_status = st.session_state.get("_forecast_ledger_sync_status") or {}
    if settle_status.get("error"):
        st.warning("Автоматическая сверка временно недоступна: " + str(settle_status["error"]))
    elif settle_status:
        st.caption(
            f"Последняя общая сверка: проверено матчей {settle_status.get('fixtures_checked', 0)}, "
            f"обновлено прогнозов модели/ИИ {settle_status.get('forecasts_settled', 0)}, "
            f"закрыто рыночных рекомендаций {settle_status.get('market_forecasts_settled', 0)}, "
            f"ошибок источников {settle_status.get('errors', 0)}."
        )

    try:
        report = comparison_report(DB_FILE)
    except Exception as exc:
        st.error(f"Журнал независимых прогнозов недоступен: {type(exc).__name__}: {str(exc)[:180]}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Прогнозы основной модели", report["main_forecasts"])
    c2.metric("Прогнозы ИИ", report["ai_forecasts"])
    c3.metric("Сверено основной модели", report["main_settled"])
    c4.metric("Сверено ИИ", report["ai_settled"])

    versions = report.get("ai_metrics_by_version") or []
    if versions:
        st.markdown("**Результаты ИИ по версиям**")
        st.dataframe([{
            "Версия ИИ": row["model_version"].removeprefix("independent-llm-"),
            "Записано": row["recorded"], "Подтверждённый FT": row["n"],
            "Точность 1X2": f"{row['accuracy']:.1%}" if row["n"] else "—",
            "Brier": round(row["brier"], 4) if row["n"] else "—",
            "Log Loss": round(row["log_loss"], 4) if row["n"] else "—",
        } for row in versions], width="stretch", hide_index=True)
        st.caption("Для каждой версии учитывается первый проверенный предматчевый прогноз по матчу.")

    if report.get("settled_unverified_timing"):
        st.caption(
            "В парное сравнение входят записи с подтверждённым временем готовности. "
            f"Старых сверенных записей без такой отметки: {report['settled_unverified_timing']}."
        )
    best = report.get("best_paired")
    if not best or not best.get("n"):
        st.info(
            "Пока недостаточно завершённых матчей с прогнозами ОБЕИХ систем. "
            "После сканов журнал будет накапливать прогнозы до начала игры; "
            "после подтверждённого FT результат попадёт в сравнение. "
            "Отсутствие данных не считается ни победой, ни поражением."
        )
        if report.get("unsettled_due"):
            st.caption(f"Ожидают проверки результата: {report['unsettled_due']} записей.")
        return

    st.markdown(f"**Сравнение на одинаковых матчах:** {best['n']} завершённых матчей")
    main_metrics, ai_metrics = best["main"], best["ai"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Точность основной модели", f"{main_metrics['accuracy']:.1%}")
    k2.metric("Точность ИИ", f"{ai_metrics['accuracy']:.1%}",
              delta=f"{best['accuracy_delta']:+.1%} к модели")
    k3.metric("Brier · основная модель", f"{main_metrics['brier']:.4f}")
    k4.metric("Brier · ИИ", f"{ai_metrics['brier']:.4f}",
              delta=f"{best['brier_delta']:+.4f} к модели", delta_color="inverse")

    l1, l2 = st.columns(2)
    l1.metric("Log loss · основная модель", f"{main_metrics['log_loss']:.4f}")
    l2.metric("Log loss · ИИ", f"{ai_metrics['log_loss']:.4f}",
              delta=f"{best['log_loss_delta']:+.4f} к модели", delta_color="inverse")
    st.caption(
        "Для Brier и log loss меньше — лучше; для точности больше — лучше. "
        "Это качество вероятностного прогноза, а не доходность ставок и не гарантия будущего результата."
    )
    st.caption("Сравниваемый вариант ИИ: " + str(best.get("model_version") or "не определён"))
    correlation = best.get("error_correlation") or {}
    corr1, corr2, corr3 = st.columns(3)
    corr1.metric("Парных ошибок для корреляции", correlation.get("n", 0))
    corr2.metric(
        "Корреляция Log loss ошибок",
        "—" if correlation.get("log_loss") is None else f"{correlation['log_loss']:+.3f}",
    )
    corr3.metric(
        "Корреляция Brier ошибок",
        "—" if correlation.get("brier") is None else f"{correlation['brier']:+.3f}",
    )
    st.caption(
        "Положительная корреляция означает, что системы чаще ошибаются на одних и тех же матчах. "
        "Это проверка разнообразия ошибок, не готовый ансамбль: веса прогнозов не смешиваются."
    )

    if report.get("models"):
        model_rows = []
        for item in report["models"]:
            model_rows.append({
                "Версия ИИ": item["model_version"],
                "Общих завершённых матчей": item["n"],
                "Точность основной модели": (
                    f"{item['main']['accuracy']:.1%}" if item["main"]["accuracy"] is not None else "—"
                ),
                "Точность ИИ": (
                    f"{item['ai']['accuracy']:.1%}" if item["ai"]["accuracy"] is not None else "—"
                ),
                "Brier Δ (ИИ − модель)": (
                    f"{item['brier_delta']:+.4f}" if item["brier_delta"] is not None else "—"
                ),
                "Log loss Δ (ИИ − модель)": (
                    f"{item['log_loss_delta']:+.4f}" if item["log_loss_delta"] is not None else "—"
                ),
            })
        st.dataframe(model_rows, width="stretch", hide_index=True)

    picks = {"H": "П1", "D": "X", "A": "П2"}
    recent = []
    for row in best.get("recent_pairs") or []:
        mp, ap = row["main_probs"], row["ai_probs"]
        recent.append({
            "Дата": row["date"],
            "Матч": f"{row['home']} — {row['away']}",
            "Факт": picks.get(row["result"], row["result"]),
            "Основная модель": picks.get(row["main_pick"], row["main_pick"]),
            "ИИ": picks.get(row["ai_pick"], row["ai_pick"]),
            "Модель верна": "Да" if row["main_correct"] else "Нет",
            "ИИ верен": "Да" if row["ai_correct"] else "Нет",
            "Вероятности модели П1/X/П2": " / ".join(f"{mp[k]*100:.0f}%" for k in ("H", "D", "A")),
            "Вероятности ИИ П1/X/П2": " / ".join(f"{ap[k]*100:.0f}%" for k in ("H", "D", "A")),
        })
    if recent:
        st.subheader("Последние парные прогнозы")
        st.dataframe(recent, width="stretch", hide_index=True)

    if report.get("unsettled_due"):
        st.caption(
            f"Прогнозов ожидают подтверждённого результата: {report['unsettled_due']}. "
            "Если источник не подтверждает матч как FT или названия не совпали, запись не закрывается автоматически."
        )


def _render_market_audit():
    st.subheader("📚 Аудит рекомендаций по рынкам")
    st.caption(
        "Одна лучшая pre-match рекомендация на матч. ROI рассчитан на фиксированную "
        "единичную ставку и не является доходностью фактического банка."
    )
    report = MarketForecastLedger(DB_FILE).metrics(verified_only=True)
    overall = report["overall"]
    if not overall["n"]:
        st.info("Пока нет рекомендаций, прошедших проверку цены и рынка.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Рекомендаций", overall["n"])
    c2.metric("Закрыто", overall["settled"])
    c3.metric("ROI · 1 ед.", "—" if overall["roi"] is None else f"{overall['roi']*100:+.2f}%")
    c4.metric("CLV", "—" if overall["mean_clv"] is None else f"{overall['mean_clv']*100:+.2f}%")
    rows = []
    for item in report["by_market"]:
        rows.append({
            "Рынок": item["market"], "Всего": item["n"], "Закрыто": item["settled"],
            "Победы / поражения": f"{item['wins']} / {item['losses']}",
            "Win rate": "—" if item["win_rate"] is None else f"{item['win_rate']*100:.1f}%",
            "Средний кэф": "—" if item["avg_odds"] is None else f"{item['avg_odds']:.2f}",
            "ROI · 1 ед.": "—" if item["roi"] is None else f"{item['roi']*100:+.2f}%",
            "CLV": "—" if item["mean_clv"] is None else f"{item['mean_clv']*100:+.2f}%",
            "Brier": "—" if item["brier"] is None else f"{item['brier']:.4f}",
        })
    st.dataframe(rows, width="stretch", hide_index=True)
    if overall["pending"]:
        st.caption(
            f"Ожидают результата: {overall['pending']}. Угловые и карточки закрываются "
            "только после ввода фактической статистики в портфеле."
        )


def _render_comparison():
    st.subheader("Сравнение прогнозов 1X2")
    selected = st.multiselect("Источники прогноза", list(NAMES), default=["base", "display"],
                              format_func=NAMES.get, key="display_audit_sources")
    if not selected:
        st.info("Выберите хотя бы один источник.")
        return
    first = ("первый показ «Формы»" if {"form_v1", "form_mix_v1"}.intersection(selected)
             else "первый показ матча")
    st.caption(f"Берём {first} и подтверждённый итоговый счёт. "
               "Сравниваем источники на одних и тех же матчах в момент показа.")
    try:
        scores = compare_board(ForecastLedger(DB_FILE), selected)
    except (OSError, sqlite3.Error):
        st.warning("Не удалось прочитать журнал показов.")
        return
    if not scores[0]["n"]:
        st.info("Общих завершённых матчей пока нет. Прогнозы сохраняются при показе в расписании.")
        return
    st.dataframe([{
        "Источник": NAMES[row["name"]], "Матчей": row["n"], "Точность": row["accuracy"],
        "Brier": row["brier"], "Log Loss": row["log_loss"], "С ценой": row["priced"], "ROI": row["roi"],
    } for row in scores], hide_index=True, width="stretch", column_config={
        name: st.column_config.NumberColumn(format="percent") for name in ("Точность", "ROI")
    })
    st.caption("Меньшие Brier и Log Loss лучше. Для расчёта ROI берём по одной условной единице "
               "на самый вероятный исход каждого источника по общей проверенной линии на момент показа. "
               "Число таких матчей указано в графе «С ценой». Это моделирование, а не доход портфеля.")


def render():
    D = st.session_state.data
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        ["📊 Обзор", "🏆 По лигам", "📅 По дням", "🎯 По рынкам", "🤖 ИИ против модели", "⚽ Результаты"])
    with tab1:
        _render_comparison()
        _render_overview(D)
    with tab2:
        _render_by_league(D)
    with tab3:
        _render_by_day(D)
    with tab4:
        _render_by_market(D)
        _render_market_audit()
    with tab5:
        render_independent_ai()
    with tab6:
        _render_results_archive()

    if db.SQLITE_BOOT_OK:
        st.divider()
        st.subheader("🗄 CLV / Drawdown / Sharpe")
        try:
            clv = db.clv_summary()
            ib = float(D.get("meta", {}).get("initial_bank", 10000.0))
            hist = db.bank_history(limit=100000)
            banks = [ib] + [float(h.get("bank") or 0)
                            for h in hist if h.get("bank") is not None]
            max_dd = 0.0
            if len(banks) >= 2:
                peak = banks[0]
                for b in banks:
                    if b > peak:
                        peak = b
                    if peak > 0:
                        max_dd = max(max_dd, (peak - b) / peak)
            rets = []
            for i in range(1, len(banks)):
                if banks[i - 1] > 0:
                    rets.append((banks[i] - banks[i - 1]) / banks[i - 1])
            sharpe = _sharpe(rets)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("CLV avg", f"{clv.get('avg_clv', 0)*100:+.2f}%")
            c2.metric("CLV N", clv.get("n", 0))
            c3.metric("Max DD", f"-{max_dd*100:.1f}%")
            c4.metric("Sharpe", f"{sharpe:.2f}")
        except Exception:
            pass


def _results_api_secret(session_key, env_names, secret_names, storage_key):
    """Resolve a results-provider key from UI, server env, Streamlit Secrets or local store."""
    session_value = str(st.session_state.get(session_key, "") or "").strip()
    if session_value:
        return session_value
    for name in env_names:
        value = str(os.environ.get(name, "") or "").strip()
        if value:
            return value
    try:
        secrets = st.secrets
        for name in secret_names:
            value = str(secrets.get(name, "") or "").strip()
            if value:
                return value
        for section_name in ("api", "apis", "secrets", "sstats", "football_data"):
            section = secrets.get(section_name, {})
            if hasattr(section, "get"):
                for name in secret_names:
                    value = str(section.get(name, "") or "").strip()
                    if value:
                        return value
                if section_name == "sstats":
                    for alias in ("api_key", "key"):
                        value = str(section.get(alias, "") or "").strip()
                        if value:
                            return value
    except Exception:
        pass
    try:
        return str(load_local_secrets().get(storage_key) or "").strip()
    except Exception:
        return ""


def _result_outcome(home_score, away_score):
    try:
        home, away = int(home_score), int(away_score)
    except (TypeError, ValueError, OverflowError):
        return ""
    return "H" if home > away else "A" if home < away else "D"


def _prediction_label(row):
    probabilities = row.get("probabilities")
    if not isinstance(probabilities, dict):
        return "—"
    values = {}
    for key in OUTCOMES:
        try:
            value = float(probabilities.get(key))
        except (TypeError, ValueError, OverflowError):
            continue
        if 0 <= value <= 1:
            values[key] = value
    if len(values) != 3:
        return "—"
    code = max(OUTCOMES, key=values.get)
    return f"{ {'H': 'П1', 'D': 'X', 'A': 'П2'}[code] } {values[code]:.0%}"


def _prediction_rows_for_day(day, matches):
    """Match one ledger fixture per archive event and check when it was saved."""
    try:
        rows = ForecastLedger(DB_FILE).rows()
    except Exception:
        rows = []
    wanted = defaultdict(list)
    for index, item in enumerate(matches):
        names = (normalize_team(item.get("home") or ""), normalize_team(item.get("away") or ""))
        if all(names):
            wanted[names].append((index, _observed_time(item.get("kickoff_at"))))

    candidates = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        fixture_id = row.get("fixture_id")
        if not fixture_id or not row.get("timing_verified"):
            continue
        kickoff, predicted, saved = (
            _observed_time(row.get(key)) for key in ("kickoff_at", "forecast_at", "created_at")
        )
        if not (kickoff and predicted and saved and predicted <= saved < kickoff
                and kickoff.astimezone(app_timezone()).date().isoformat() == day):
            continue
        home_key = normalize_team(row.get("home_team") or "")
        away_key = normalize_team(row.get("away_team") or "")
        targets = wanted.get((home_key, away_key), ())
        exact = [index for index, stamp in targets if stamp == kickoff]
        if len(exact) != 1 and not (not exact and len(targets) == 1 and targets[0][1] is None):
            continue
        index = exact[0] if exact else targets[0][0]
        version = str(row.get("model_version") or "")
        family = (
            "ai" if version.startswith("independent-llm-")
            else "model" if version.startswith("main-model-")
            else ""
        )
        if not family or _prediction_label(row) == "—":
            continue
        target = candidates[index][fixture_id]
        previous = target.get(family)
        if previous is None or predicted > _observed_time(previous["forecast_at"]):
            target[family] = row
    return {
        index: next(iter(fixtures.values())) for index, fixtures in candidates.items() if len(fixtures) == 1
    }


def _format_entry_odds(row):
    odds = row.get("entry_odds") if isinstance(row.get("entry_odds"), dict) else {}
    labels = []
    for key, label in (("П1", "П1"), ("X", "X"), ("П2", "П2")):
        try:
            price = float(odds.get(key))
        except (TypeError, ValueError, OverflowError):
            continue
        if 1.01 < price <= 100:
            labels.append(f"{label} {price:.2f}")
    if not labels:
        return "Не сохранены"
    source = str(row.get("odds_source") or "").strip()
    return " / ".join(labels) + (f" · {source}" if source else "")


def _daily_market_lines(prediction_index):
    models = {
        (row["fixture_id"], _observed_time(row["kickoff_at"]))
        for forecasts in prediction_index.values() if (row := forecasts.get("model"))
    }
    thresholds = {TOP_MARKET_LABEL: TOP_MARKET_PROBABILITY, SELECTION_LABEL: MIN_FAVORITE_PROBABILITY}
    first_selected = {label: {} for label in thresholds}
    if not models:
        return {}, first_selected
    try:
        snapshots = ForecastLedger(DB_FILE).market_snapshot_rows()
    except Exception:
        return {}, first_selected
    latest = {}
    fixture_ids = {key[0] for key in models}
    for row in snapshots:
        if row["fixture_id"] not in fixture_ids:
            continue
        line = verified_snapshot_line(row)
        if line is None:
            continue
        key = (row["fixture_id"], line["kickoff_at"])
        if key not in models:
            continue
        if key not in latest or line["observed_at"] > latest[key]["observed_at"]:
            latest[key] = line
        for label, threshold in thresholds.items():
            selected = first_selected[label]
            if qualifying_favorite(line["probabilities"], minimum=threshold) and (
                key not in selected or line["observed_at"] < selected[key]["observed_at"]
            ):
                selected[key] = line
    return latest, first_selected


def _record_daily_pair(scores, label, candidate, base, actual):
    if candidate:
        pick = max(OUTCOMES, key=candidate.__getitem__)
        scores[label].append((pick == actual, base == actual))


def _render_daily_pairs(scores, eligible):
    st.markdown("**Проверка точности на тех же матчах**")
    if not scores:
        st.caption("Пары с CatBoost или проверенной линией появятся после завершения матчей.")
        return
    rows = []
    for label, pairs in scores.items():
        count = len(pairs)
        hits = sum(hit for hit, _ in pairs)
        base_hits = sum(hit for _, hit in pairs)
        rows.append({
            "Вариант": label, "Попадания": f"{hits}/{count}", "Точность": f"{hits/count:.1%}",
            "Базовая модель на тех же матчах": f"{base_hits}/{count} · {base_hits/count:.1%}",
            "Охват результатов за день": f"{count/eligible:.1%}",
        })
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Для линии берётся последний проверенный снимок до старта, для порогов 70% и 75% — первый подходящий.")


def _render_results_archive():
    """Daily results archive with durable storage and pre-match prediction comparison."""
    st.subheader("⚽ История вчерашних и завершённых матчей")
    st.caption(
        "Результаты автоматически загружаются для выбранной даты и сохраняются в SQLite. "
        "Предматчевые прогнозы и коэффициенты показываются только тогда, когда они были "
        "реально записаны до начала матча; отсутствующие данные не подставляются."
    )

    now = datetime.now(timezone.utc)
    today = now.astimezone(app_timezone()).date()
    selected_day = st.date_input(
        "Дата матчей", value=today,
        min_value=today - timedelta(days=365), max_value=today,
        key="stats_results_selected_day",
    )
    date_key = selected_day.strftime("%Y-%m-%d")
    result_state_key = f"_completed_results_{date_key}"
    attempted_key = f"_completed_results_attempted_{date_key}"
    refresh_requested = st.button(
        f"↻ Обновить результаты за {selected_day.strftime('%d.%m.%Y')}",
        key="refresh_completed_results",
        type="secondary",
    )

    force_key = f"_completed_results_force_refresh_{date_key}"
    if refresh_requested:
        st.session_state.pop(result_state_key, None)
        st.session_state.pop(attempted_key, None)
        st.session_state[force_key] = True

    result_data = st.session_state.get(result_state_key)
    if not isinstance(result_data, dict):
        try:
            result_data = db.fetch_completed_results(date_key)
        except Exception as exc:
            st.warning(f"Не удалось прочитать архив SQLite: {type(exc).__name__}")
            result_data = None
        if isinstance(result_data, dict):
            st.session_state[result_state_key] = result_data

    last_attempt = st.session_state.get(attempted_key)
    archived_at = _observed_time((result_data or {}).get("archive_updated_at"))
    recent = now - timedelta(minutes=15)
    due_today = selected_day == today and not any(
        stamp and stamp > recent for stamp in (last_attempt, archived_at)
    )
    should_fetch = (bool(st.session_state.get(force_key)) or due_today
                    or (not isinstance(result_data, dict) and not last_attempt))
    if should_fetch:
        previous_archive = result_data
        st.session_state[attempted_key] = now
        fdorg_token = _results_api_secret(
            "fdorg_token_input", ("FDORG_TOKEN",),
            ("FDORG_TOKEN", "fdorg_token"), "fdorg_token",
        )
        sstats_key = _results_api_secret(
            "sstats_api_key_input", ("SSTATS_API_KEY",),
            ("SSTATS_API_KEY", "sstats_api_key"), "sstats_api_key",
        )
        try:
            with st.spinner(f"Загружаю завершённые матчи за {selected_day.strftime('%d.%m.%Y')}…"):
                result_data = completed_matches_for_day(
                    date_key, token=fdorg_token or None,
                    sstats_api_key=sstats_key or None,
                )
            previous_matches = (previous_archive or {}).get("matches") or []
            if not result_data["matches"] and previous_matches:
                st.warning("Источники вернули пустой ответ. Показаны последние сохранённые результаты.")
                result_data = previous_archive
            else:
                try:
                    saved_at = db.save_completed_results(result_data)
                    result_data["archive_updated_at"] = saved_at
                except Exception as save_exc:
                    result_data["archive_save_error"] = (
                        f"{type(save_exc).__name__}: {str(save_exc)[:140]}"
                    )
            st.session_state[result_state_key] = result_data
            st.session_state.pop(force_key, None)
        except Exception as exc:
            st.warning(f"Не удалось обновить результаты: {type(exc).__name__}.")
            st.session_state[result_state_key] = previous_archive or {
                "date": date_key, "matches": [], "source_counts": {},
                "source_errors": {"archive": f"{type(exc).__name__}: {str(exc)[:180]}"},
                "total": 0, "goals": 0, "home_wins": 0, "draws": 0,
                "away_wins": 0, "score_conflicts": 0,
            }
            result_data = st.session_state[result_state_key]
            st.session_state.pop(force_key, None)

    result_data = result_data if isinstance(result_data, dict) else st.session_state.get(result_state_key)
    if not isinstance(result_data, dict):
        st.info("Архив пока пуст. Нажми «Обновить результаты», чтобы повторить запрос к источникам.")
        return

    matches = result_data.get("matches") or []
    metrics = st.columns(5)
    metrics[0].metric("Матчей найдено", int(result_data.get("total") or len(matches)))
    metrics[1].metric("Победы хозяев", int(result_data.get("home_wins") or 0))
    metrics[2].metric("Ничьи", int(result_data.get("draws") or 0))
    metrics[3].metric("Победы гостей", int(result_data.get("away_wins") or 0))
    metrics[4].metric("Голов", int(result_data.get("goals") or 0))

    prediction_index = _prediction_rows_for_day(date_key, matches)
    joined_rows = []
    if matches:
        import pandas as pd

        table = []
        latest_market, first_selected = _daily_market_lines(prediction_index)
        pairs = defaultdict(list)
        compared = {"model": 0, "model_correct": 0, "ai": 0, "ai_correct": 0}
        eligible = 0
        for index, item in enumerate(matches):
            forecasts = prediction_index.get(index, {})
            model_row = forecasts.get("model") or {}
            ai_row = forecasts.get("ai") or {}
            score = archive_1x2_score(item)
            actual = _result_outcome(*score) if score is not None else ""
            eligible += int(bool(actual))
            model_label = _prediction_label(model_row) if model_row else "Нет подтверждённого прогноза"
            ai_label = _prediction_label(ai_row) if ai_row else "ИИ не анализировал"
            if model_row and actual:
                model_pick = {"П1": "H", "X": "D", "П2": "A"}[model_label.split(" ", 1)[0]]
                compared["model"] += 1
                compared["model_correct"] += int(model_pick == actual)
                market_key = (model_row["fixture_id"], _observed_time(model_row["kickoff_at"]))
                for label, probabilities in (
                    ("CatBoost", archived_challenger_probabilities(model_row.get("challenger"))),
                    ("Проверенная линия", latest_market.get(market_key, {}).get("probabilities")),
                    *((label, selected.get(market_key, {}).get("probabilities"))
                      for label, selected in first_selected.items()),
                ):
                    _record_daily_pair(pairs, label, probabilities, model_pick, actual)
            if ai_row and actual:
                ai_pick = {"П1": "H", "X": "D", "П2": "A"}[ai_label.split(" ", 1)[0]]
                compared["ai"] += 1
                compared["ai_correct"] += int(ai_pick == actual)
                if model_row:
                    _record_daily_pair(pairs, "Независимый ИИ", ai_row["probabilities"], model_pick, actual)
            check = "OK" if actual else "Нет подтверждённого счёта 90 мин"
            if item.get("score_conflict"):
                check = "Расхождение: " + "; ".join(
                    f"{x.get('score')} ({x.get('source')})" for x in item.get("alternate_scores") or []
                )
            quote_row = model_row or ai_row
            odds_text = _format_entry_odds(quote_row) if quote_row else "Нет сохранённой линии"
            table.append({
                "Лига": item.get("league") or "—",
                "Матч": f"{item.get('home')} — {item.get('away')}",
                "Счёт": item.get("score") or "—",
                "Счёт 90 мин": ":".join(map(str, score)) if score is not None else "—",
                "Факт": {"H": "П1", "D": "X", "A": "П2"}.get(actual, "—"),
                "Прогноз модели": model_label,
                "ИИ": ai_label,
                "Предматчевые кэфы 1X2": odds_text,
                "Источник счёта": ", ".join(item.get("sources") or []),
                "Проверка": check,
            })
            joined_rows.append({
                "home": item.get("home"), "away": item.get("away"),
                "score": item.get("score"), "model": model_label,
                "ai": ai_label, "odds": odds_text,
            })
        st.dataframe(pd.DataFrame(table), width="stretch", hide_index=True)
        summary_cols = st.columns(4)
        summary_cols[0].metric(
            "Прогнозов модели", compared["model"],
            help="Только предматчевые прогнозы, сохранённые до начала матча.",
        )
        summary_cols[1].metric(
            "Совпало с фактом · модель",
            f"{compared['model_correct']}/{compared['model']} · {compared['model_correct']/compared['model']:.1%}"
            if compared["model"] else "—",
        )
        summary_cols[2].metric("Разборов ИИ", compared["ai"])
        summary_cols[3].metric(
            "Совпало с фактом · ИИ",
            f"{compared['ai_correct']}/{compared['ai']} · {compared['ai_correct']/compared['ai']:.1%}"
            if compared["ai"] else "—",
        )
        st.caption(f"Счёт за 90 минут подтверждён у {eligible} из {len(matches)} матчей. "
                   f"С моделью сопоставлено {compared['model']} · без подтверждённого прогноза "
                   f"{eligible - compared['model']}.")
        _render_daily_pairs(pairs, eligible)
    else:
        st.warning(
            "Завершённые матчи за эту дату не найдены в подключённых источниках. "
            "Это не доказывает, что матчей не было: покрытие источников ограничено."
        )

    source_counts = result_data.get("source_counts") or {}
    st.caption(
        "Получено до удаления дублей: "
        + " · ".join(f"{name}: {int(count or 0)}" for name, count in source_counts.items())
    )
    if result_data.get("archive_updated_at"):
        st.caption("Архив сохранён в SQLite: " + str(result_data["archive_updated_at"]))
    if result_data.get("archive_save_error"):
        st.warning("Результаты загружены, но не удалось сохранить локальный архив: " + str(result_data["archive_save_error"]))
    if result_data.get("score_conflicts"):
        st.warning(
            f"У {int(result_data['score_conflicts'])} матчей источники вернули разные счета. "
            "Расхождения отмечены в таблице; спорные результаты не включаются в оценку точности."
        )
    source_errors = result_data.get("source_errors") or {}
    if source_errors.get("archive"):
        st.error(source_errors["archive"])
    else:
        failures = [
            f"{name}: {error}" for name, error in source_errors.items()
            if error != "API token not configured" and "не настроен" not in str(error).casefold()
        ]
        disabled = [
            name for name, error in source_errors.items()
            if error == "API token not configured"
        ]
        if disabled:
            st.caption("Не подключены дополнительные источники с API-ключами: " + ", ".join(disabled) + ".")
        if failures:
            st.warning("Ошибки источников: " + " · ".join(failures))

    st.caption(
        "Источники: ESPN, SStats (завершённые матчи status 8), football-data.org "
        "и OpenLigaDB. Покрытие мирового футбола не исчерпывающее; источник и статус "
        "счёта видны в таблице."
    )
