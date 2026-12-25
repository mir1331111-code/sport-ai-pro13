"""Analytics terminal: data quality, learning audit, model lab and portfolio risk."""
from __future__ import annotations

from datetime import datetime, timezone
import csv
import hashlib
import json
import os
import sqlite3
from pathlib import Path
import streamlit as st

from betting.market_math import PRODUCTION_MODEL_WEIGHT
from config import APP_VERSION, DB_FILE
from model.adaptive_market import evaluate_adaptive_market
from model.analytics_quality import card_quality, merge_bet_records, portfolio_risk
from model.forecast_ledger import ForecastLedger, MarketForecastLedger
from model.forecast_quality import league_favorite_reliability
from model.scan_ledger import ScanLedger
from model.error_learner import verified_learning_times
from model.independent_forecasts import compare_forecast_rows
from model.learning_service import production_forecast_learning
from model.prematch_benchmark import (
    ALL_LEAD_WINDOWS, RELIABILITY_MIN_MATCHES, evaluate_prematch_cohort, evaluate_shared_market_variants,
    pooled_prematch_cohort, prematch_cohorts,
)
from model.prematch_challenger import archive_report, evaluate_live_challenger
from model.joint_poisson_validation import evaluate_joint_poisson, evaluate_candidate
from model.team_ratings import VERSION as RATING_VERSION
from model.selective_ensemble import (
    VERSION as SELECTIVE_ENSEMBLE_VERSION, MIN_PROBABILITY as ENSEMBLE_THRESHOLD,
    MIN_SETTLED as ENSEMBLE_MIN_SETTLED, MIN_MATCHDAYS as ENSEMBLE_MIN_DAYS, TARGET_ACCURACY,
)
from model.prematch_selection import (
    ARCHIVE_RESULTS, HIGH_FAVORITE_PROBABILITY, MIN_FAVORITE_PROBABILITY,
    TOP_MARKET_ARCHIVE, TOP_MARKET_PROBABILITY, evaluate_live_selection,
)
from model.prematch_calibration import (
    MIN_EVALUATION_DAYS, MIN_EVALUATION_MATCHES, MIN_FIT_MATCHES, evaluate_calibration_experiment,
)
from model.player_context_audit import evaluate_player_context
from model.opponent_form import form_archive_report
from storage import sqlite_store as db


STATE = {
    "confirmed": ("Подтверждено", "🟢"),
    "empty": ("Нет данных / подтверждение отсутствует", "🟡"),
    "unavailable": ("Источник недоступен", "🔴"),
    "stale": ("Данные устарели", "🟠"),
    "conflict": ("Источники противоречат", "🔴"),
    "not_configured": ("Не настроен", "⚪"),
}


def render_data_quality():
    """Show the last durable quality snapshot; fall back to current cards for legacy scans."""
    data = st.session_state.get("data") or {}
    with st.expander("Обновление коэффициентов перед матчем"):
        st.caption("Пока открыт дашборд, проверка идёт каждые пять минут для ближайших матчей пяти ведущих лиг. За один проход проверяется до четырёх матчей.")
        refresh = st.session_state.get("_prematch_refresh_report") or {}
        if refresh:
            at = datetime.fromisoformat(refresh["at"])
            st.caption(f"Последняя проверка · {at:%d.%m %H:%M %Z} · обращений {refresh.get('checked', 0)} · новых снимков {refresh.get('stored', 0)}")
            names = {
                "verified": "Есть свежая линия проверенного букмекера",
                "no_fixture": "Не найден идентификатор Flashscore",
                "no_baseline": "Нет сохранённого доматчевого прогноза",
                "stale": "Котировка устарела у поставщика",
                "no_validated_book": "В ответе нет проверенного букмекера",
                "no_timestamp": "Поставщик не указал время котировки",
                "timing": "Время получения линии не согласуется с прогнозом",
                "incomplete": "Неполная линия П1/X/П2",
                "queued": "Ожидает следующей проверки",
                "cooldown": "Недавно проверен",
                "unchanged": "Линия у поставщика не изменилась",
                "started": "Матч уже начался",
                "not_configured": "Ключ SStats не настроен",
                "HTTP 429": "Лимит запросов SStats",
                "HTTP 401": "Ошибка авторизации SStats",
                "HTTP 403": "Нет доступа к линии SStats",
                "storage_error": "Ошибка сохранения проверки",
            }
            if refresh.get("matches"):
                st.dataframe([{"Матч": row["match"], "Начало": row["kickoff"], "Результат": names.get(row["reason"], row["reason"])}
                              for row in refresh["matches"]], hide_index=True, width="stretch")
            elif refresh["status"]:
                st.caption(" · ".join(names.get(reason, reason) for reason in refresh["status"]))
            else:
                st.caption("В ближайшие 90 минут в расписании нет матчей пяти ведущих лиг.")
        else:
            st.info("Детали появятся после первой проверки ближайших матчей через SStats.")
    run_id = None
    persisted_reports = []
    try:
        ledger = ScanLedger(DB_FILE)
        latest = ledger.latest_run()
        run_id = latest.get("scan_run_id") if latest else None
        for item in ledger.quality_rows(run_id, limit=5000):
            quality = item.get("quality")
            if not isinstance(quality, dict) or not quality.get("checks"):
                continue
            quality = dict(quality)
            quality.setdefault(
                "match",
                f"{item.get('home_team') or ''} — {item.get('away_team') or ''}".strip(" —")
                or "Матч без названия",
            )
            quality.setdefault("league", item.get("league") or "Неизвестно")
            persisted_reports.append((item, quality))
    except Exception as exc:
        st.caption(f"Сохранённый Data Quality snapshot пока недоступен: {type(exc).__name__}")

    if persisted_reports:
        reports = persisted_reports
        st.caption(
            f"Источник: сохранённый снимок SQLite · scan_run_id={run_id}. "
            "Статусы отражают состояние данных на момент сканирования."
        )
    else:
        cards = [c for c in (data.get("cards") or []) if isinstance(c, dict)]
        if not cards:
            st.info("Сначала выполни сканирование: здесь появится аудит источников по каждому матчу.")
            return
        api_football_configured = bool(
            st.session_state.get("api_football_key_input")
            or os.environ.get("API_FOOTBALL_KEY")
        )
        if not api_football_configured:
            try:
                api_football_configured = bool(st.secrets.get("API_FOOTBALL_KEY", ""))
            except Exception:
                api_football_configured = False
        reports = [
            (card, card_quality(card, api_football_configured=api_football_configured))
            for card in cards
        ]
        st.caption("Источник: текущая сессия (совместимость со старыми сканированиями без SQLite snapshots).")

    good = sum(sum(x["state"] == "confirmed" for x in report["checks"]) for _, report in reports)
    total = sum(len(report["checks"]) for _, report in reports)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Матчей", len(reports))
    c2.metric("Подтверждённые поля", f"{good}/{total}")
    scores = [report["completeness"] for _, report in reports if report.get("completeness") is not None]
    c3.metric("Средняя полнота", f"{sum(scores)/len(scores):.0f}/100" if scores else "—")
    c4.metric("Матчей с Low-контекстом", sum(report.get("context_level") == "Low" for _, report in reports))
    st.warning("Жёлтый статус означает, что подтверждённых данных нет. Он не доказывает отсутствие события; неизвестные поля не считаются подтверждёнными.")
    search = st.text_input("Фильтр по матчу или турниру", key="dq_filter")
    for card, report in reports:
        if search and search.casefold() not in (
            str(report.get("match") or "") + " " + str(report.get("league") or "")
        ).casefold():
            continue
        completeness = report.get("completeness")
        with st.expander(
            f"{report.get('match', 'Матч')} · {report.get('league', 'Неизвестно')} · "
            f"полнота {completeness if completeness is not None else '—'}/100",
            expanded=False,
        ):
            left, right = st.columns(2)
            for index, item in enumerate(report.get("checks") or []):
                label, icon = STATE.get(item.get("state"), ("Неизвестно", "⚪"))
                col = left if index % 2 == 0 else right
                col.markdown(
                    f"**{icon} {item.get('name', 'Поле')}**  \n"
                    f"{label} · {item.get('detail', 'Нет пояснения')}"
                )
            st.caption(
                f"Контекст: {report.get('context_level', 'Unknown')} · "
                f"{report.get('context_reason', 'Нет оценки контекста')}"
            )


def render_scan_history():
    """Render recent durable scan runs from SQLite, including interrupted runs."""
    st.subheader("История последних сканирований")
    try:
        ledger = ScanLedger(DB_FILE)
        runs = ledger.runs(limit=10)
    except Exception as exc:
        st.warning(
            f"Не удалось прочитать историю сканирований: {type(exc).__name__}"
        )
        return

    if not runs:
        st.info(
            "В SQLite пока нет сохранённых запусков сканера. "
            "После первого сканирования здесь появятся завершённые и прерванные запуски."
        )
        return

    status_labels = {
        "completed": "🟢 Завершено",
        "running": "🟠 Не завершено / статус не подтверждён",
        "failed": "🔴 Прервано",
        "partial": "🟠 Неполное расписание",
    }
    summary = []
    for run in runs:
        if not isinstance(run, dict):
            continue
        started = str(run.get("started_at") or "—")
        date_from = str(run.get("date_from") or "")
        date_to = str(run.get("date_to_inclusive") or "")
        period = (
            f"{date_from} — {date_to}" if date_from or date_to else "—"
        )
        status = str(run.get("status") or "")
        summary.append({
            "Начало": started.replace("T", " ")[:19],
            "Статус": status_labels.get(status, status or "Неизвестно"),
            "Период": period,
            "Матчей обработано": int(run.get("analysed_matches") or 0),
            "Карточек сохранено": int(run.get("saved_card_count") or 0),
            "Прогнозных карточек": int(run.get("forecast_cards") or 0),
            "Строк источников": int(run.get("source_rows") or 0),
            "ID запуска": str(run.get("scan_run_id") or "—"),
        })

    if not summary:
        st.info("В журнале пока нет корректных записей сканирований.")
        return

    st.dataframe(summary, width="stretch", hide_index=True)
    latest_report = runs[0].get("report") if isinstance(runs[0], dict) else None
    if isinstance(latest_report, list) and latest_report:
        messages = [str(item).strip() for item in latest_report[-3:] if str(item).strip()]
        if messages:
            st.caption("Последние сообщения журнала: " + " · ".join(messages))


def render_forecast_sync_status():
    """Expose verified-result synchronization and actionable queue diagnostics."""
    st.subheader("Сверка фактических результатов FT")
    if st.button(
        "🔄 Проверить результаты матчей сейчас",
        key="learning_center_force_result_sync",
        help=(
            "Сверяет результаты SStats за дни из очереди и делает до 12 отдельных запросов по матчам. "
            "В журнал попадают подтверждённые результаты основного времени."
        ),
    ):
        st.session_state["_force_forecast_sync_requested"] = True
        st.rerun()

    status = st.session_state.get("_forecast_ledger_sync_status") or {}
    if status.get("state") == "running":
        st.info("Сверка результатов выполняется в фоне.")
        return
    if not status:
        st.info(
            "Сверка ещё не выполнялась в этой сессии. "
            "При обычной работе приложения она запускается автоматически; "
            "кнопка выше запускает её вручную."
        )
        return

    checked_at = str(status.get("checked_at") or "—").replace("T", " ")[:19]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Матчей проверено", int(status.get("fixtures_checked") or 0))
    c2.metric("Прогнозов закрыто", int(status.get("forecasts_settled") or 0))
    c3.metric("Ожидают FT", int(status.get("pending_forecasts") or 0))
    c4.metric(
        "Осталось доступных матчей",
        int(status.get("eligible_fixtures_remaining") or 0),
    )
    st.caption(
        f"Последняя проверка: {checked_at} · "
        f"режим: {'ручной' if status.get('mode') == 'manual' else 'автоматический'}"
    )

    diagnostics = [
        f"невалидный kickoff/ID: {int(status.get('invalid_fixture_ids') or 0)}",
        f"ещё не прошло 2 ч 15 мин: {int(status.get('not_due_grace_fixtures') or 0)}",
        f"будущие матчи: {int(status.get('future_fixtures') or 0)}",
        f"старше окна сверки: {int(status.get('age_limited_fixtures') or 0)}",
        f"ожидают повторного запроса: {int(status.get('retry_deferred_fixtures') or 0)}",
        f"результат не найден: {int(status.get('not_found_fixtures') or 0)}",
        f"статус пока не FT: {int(status.get('non_ft_fixtures') or 0)}",
        f"ошибки источников: {int(status.get('errors') or 0)}",
    ]
    sources = status.get("result_sources") or {}
    source_summary = ", ".join(
        f"{name}: {count}" for name, count in sorted(sources.items())
    ) or "подтверждённых источников пока нет"
    st.caption("Диагностика очереди · " + " · ".join(diagnostics))
    st.caption("Источники подтверждённых результатов: " + source_summary)
    if status.get("sstats_days_checked"):
        st.caption(
            f"Пакетная сверка SStats · дней {status['sstats_days_checked']} · "
            f"найдено счетов {status.get('sstats_bulk_matched', 0)} · "
            f"дней с ошибкой источника {status.get('sstats_day_errors', 0)} · "
            f"отдельных проверок {status.get('individual_lookups', 0)}"
        )

    if status.get("error"):
        st.error("Сверка завершилась ошибкой: " + str(status.get("error")))
    elif int(status.get("invalid_fixture_ids") or 0):
        st.warning(
            "Часть прогнозов не может быть проверена: в ledger отсутствует "
            "корректный kickoff или стабильный ID матча. Такие записи нельзя "
            "автоматически сопоставлять с результатами."
        )
    elif int(status.get("not_found_fixtures") or 0):
        st.warning(
            "Для части завершившихся матчей источники пока не вернули счёт. "
            "Они останутся ожидающими и будут проверены повторно по расписанию."
        )


def render_learning_center():
    st.caption(
        "Сканер использует готовую основную модель. Её история обновляется вручную в блоке «Данные контекста и исторические архивы». "
        "Завершённые матчи автоматически пополняют общую выборку калибровки. "
        "Поправка для лиги учитывается сильнее по мере накопления её собственных результатов."
    )
    render_scan_history()
    render_forecast_sync_status()
    active_version = f"main-model-v{APP_VERSION}"
    try:
        ledger = ForecastLedger(DB_FILE)
        metrics = ledger.metrics(model_version=active_version, verified_only=True)
        rows = ledger.rows(settled_only=True, model_version=active_version)
        market = MarketForecastLedger(DB_FILE).metrics(model_version=active_version, verified_only=True)
        learning = production_forecast_learning(ledger)
        learning_status = learning.status(as_of=datetime.now(timezone.utc))
        all_rows = ledger.rows()
    except Exception as exc:
        st.error(f"Не удалось прочитать журнал: {type(exc).__name__}")
        return
    total_forecasts = sum(row["model_version"] == active_version for row in all_rows)
    settled_forecasts = int(metrics.get("n", 0) or 0)
    pending_forecasts = total_forecasts - len(rows)
    a, b, c, d = st.columns(4)
    a.metric("Прогнозов текущей версии", total_forecasts)
    b.metric("Ожидают подтверждённого FT", pending_forecasts)
    c.metric("Закрыто", settled_forecasts)
    d.metric("Средний CLV", f"{metrics['mean_clv']:+.2%}" if metrics.get("mean_clv") is not None else "—")
    e, f = st.columns(2)
    e.metric("Brier score · только FT", f"{metrics['brier']:.4f}" if metrics.get("brier") is not None else "—")
    f.metric("Log loss · только FT", f"{metrics['log_loss']:.4f}" if metrics.get("log_loss") is not None else "—")

    st.caption(
        f"Качество и калибровка ниже рассчитаны только для активной версии {active_version}; "
        "старые версии остаются в истории и не смешиваются с текущей."
    )
    st.subheader("Постоянное накопление и обучение")
    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Матчей в обучении", learning_status["training_n"])
    l2.metric("Записано решений калибровки", learning_status["decisions"])
    l3.metric("Прогнозов с применённой поправкой", learning_status["promoted_decisions"])
    l4.metric("Проверено новых поправок", learning_status["shadow_evaluation"]["n"])
    gate = learning_status["promotion_gate"]
    evaluation = gate["evaluation"]
    source = "Перепроверка журнала по датам" if evaluation["source"] == "replay" else "Прогнозы с поправкой, сохранённой до старта"
    st.caption(f"{source} · {evaluation['n']} матчей · {evaluation['matchdays']} игровых дней.")
    if gate.get("passed"):
        st.success(
            "Поправка допущена для новых прогнозов. На проверочной выборке улучшились Brier и Log Loss, точность исхода сохранилась или выросла."
        )
    else:
        st.info("Модель рассчитывает поправку для проверки. Для допуска нужно "
                f"от {gate['minimum_samples']} матчей и {gate['minimum_days']} игровых дней, "
                f"улучшение Brier и Log Loss от {gate['minimum_relative_improvement']:.0%} "
                "и сохранение точности 1X2.")
    if evaluation["n"]:
        st.dataframe([{
            "Точность исходная": f"{evaluation['raw_accuracy']:.1%}",
            "Точность с поправкой": f"{evaluation['shadow_accuracy']:.1%}",
            "Brier исходный": evaluation["raw_brier"],
            "Brier с поправкой": evaluation["shadow_brier"],
            "Log Loss исходный": evaluation["raw_log_loss"],
            "Log Loss с поправкой": evaluation["shadow_log_loss"],
        }], width="stretch", hide_index=True)

    st.subheader("Система и ИИ на одних матчах")
    verified_rows = [
        row for row in all_rows if (row["model_version"] == active_version
                                   or row["model_version"].startswith("independent-llm-"))
        and verified_learning_times(row)
    ]
    base = compare_forecast_rows(verified_rows, verified_timing_only=True)["best_paired"]
    if base and base["n"]:
        st.caption(f"Матчей в паре {base['n']} · система {base['main']['accuracy']:.1%} · ИИ {base['ai']['accuracy']:.1%}.")
    adjusted = learning.served_previews()
    if adjusted:
        paired = compare_forecast_rows([
            {**row, "probabilities": adjusted[row["forecast_key"]]["probabilities"]}
            if row["forecast_key"] in adjusted else row for row in verified_rows
            if row["forecast_key"] in adjusted or row["model_version"].startswith("independent-llm-")
        ], verified_timing_only=True)["best_paired"]
        if paired and paired["n"]:
            st.caption(f"С применённой поправкой · {paired['n']} матчей · "
                       f"система {paired['main']['accuracy']:.1%} · ИИ {paired['ai']['accuracy']:.1%}.")
    backup = st.session_state.get("_sqlite_backup_status") or {}
    restore = st.session_state.get("_sqlite_restore_status") or {}
    if backup.get("ok"):
        st.success(
            "Удалённая зашифрованная копия SQLite подтверждена: "
            + str(backup.get("backup_at") or backup.get("checked_at") or "сохранена")
        )
    elif backup.get("state") == "not_configured" or restore.get("state") == "not_configured":
        st.warning(
            "Удалённая копия не настроена. На Streamlit Cloud SQLite-файл "
            "может исчезнуть при перезапуске или redeploy. Добавь GIST_ID, "
            "GITHUB_TOKEN и NEURO_BACKUP_KEY в Streamlit → Manage app → Settings → Secrets. "
            "После этого каждый скан сохранит зашифрованную копию; пустая база "
            "сможет автоматически восстановиться."
        )
    elif backup.get("state") == "backup_error":
        st.error("Не удалось сохранить удалённую копию: " + str(backup.get("message") or "ошибка"))
    st.caption(
        "Журнал прогнозов, проверенные результаты, решения калибровки и рынок "
        "находятся в одном SQLite DB_FILE; резервная копия включает все таблицы."
    )

    st.subheader("Разбор последних завершённых прогнозов")
    if rows:
        display = []
        for row in rows[-30:][::-1]:
            probs = row.get("probabilities") or {}
            actual = row.get("result")
            predicted = max(probs, key=probs.get) if probs else "—"
            display.append({"Матч": f"{row.get('home_team','')} — {row.get('away_team','')}",
                            "Лига": row.get("league") or "—", "Прогноз": predicted,
                            "Факт": actual, "P факта": f"{probs.get(actual, 0):.1%}" if actual in probs else "—",
                            "Ошибка Brier": round(sum((probs.get(k,0)-float(k==actual))**2 for k in ("H","D","A")),4) if actual else None,
                            "Версия": row.get("model_version") or "—"})
        st.dataframe(display, width="stretch", hide_index=True)
    else:
        st.info("Пока нет подтверждённых завершённых прогнозов в ledger. Данные не подменяются статистикой портфеля.")
    st.subheader("Результаты по рынкам")
    market_rows = market.get("by_market") or []
    if market_rows:
        st.dataframe([{"Рынок": x.get("market"), "Прогнозов": x.get("n"),
                       "Brier": x.get("brier"), "Log loss": x.get("log_loss"),
                       "ROI": x.get("roi")} for x in market_rows],
                     width="stretch", hide_index=True)
    else:
        st.info("Рыночный ledger пока не содержит закрытых прогнозов.")


def _render_fixed_holdout_runner(matrix_n=12):
    """Run and publish the frozen 1X2 Model Lab v1 on an operator-supplied CSV."""
    from model.holdout import (
        MARKET_SOURCES,
        evaluate_fixed_holdout,
        load_fixed_holdout_gate_status,
        read_historical_csv_bytes,
        validate_historical_rows,
        write_model_lab_artifacts,
    )
    from storage import user_datasets

    st.subheader("Fixed Holdout Model Lab v1 · независимая проверка 1X2")
    st.caption(
        "Загрузи архив завершённых матчей, задай один фиксированный holdout-период "
        "и выбери ровно одного букмекера. Модель обучается только на матчах до даты "
        "начала holdout; каждый игровой день прогнозируется до добавления результатов "
        "этого дня. Результаты holdout нельзя использовать для подгонки параметров."
    )

    try:
        gate_status = load_fixed_holdout_gate_status(matrix_n=matrix_n)
    except Exception as exc:
        gate_status = {"passed": False, "status": "NOT_READY", "gate_file": "неизвестен"}
        st.warning(f"Не удалось прочитать текущий gate: {type(exc).__name__}")
    if gate_status.get("passed"):
        st.success(
            "Текущий promotion gate: PASS · "
            f"{gate_status.get('holdout_start')} — {gate_status.get('holdout_end')}"
        )
    else:
        st.warning(
            "Текущий promotion gate: NOT_READY. "
            + {
                "dataset_mismatch": "SHA-256 архива отличается от заданного для допуска.",
                "model_mismatch": "Код или параметры модели изменились. Запустите проверку заново.",
                "policy_mismatch": "Отчёт создан с другой политикой допуска.",
            }.get(gate_status.get("reason"), "Нет действующего отчёта с подтверждённым PASS.")
        )

    data_source = st.radio(
        "Источник исторических матчей",
        ("Новый CSV", "Сохранённый архив из SQLite"),
        horizontal=True,
        key="model_lab_v1_data_source",
    )
    parsed_rows = None
    field_names = []
    raw = b""
    dataset_source = "uploaded_csv"
    if data_source == "Новый CSV":
        uploaded = st.file_uploader(
            "Исторический CSV (football-data.co.uk или совместимая таблица)",
            type=["csv"],
            key="model_lab_v1_csv_upload",
            help=(
                "Нужны дата, лига, хозяева, гости и счёт FT. Для подтверждённого "
                "pre-kickoff сравнения с рынком дополнительно нужны две timezone-aware "
                "колонки: время снятия коэффициента и время начала матча."
            ),
        )
        if uploaded is not None:
            raw = uploaded.getvalue()
            try:
                parsed_rows, field_names = read_historical_csv_bytes(raw)
                st.caption(
                    f"Файл: {uploaded.name} · строк матчей: {len(parsed_rows):,} · "
                    f"размер: {len(raw) / (1024 * 1024):.2f} МБ."
                )
            except ValueError as exc:
                st.error(str(exc))
    else:
        saved_rows = st.session_state.get("_model_lab_v1_saved_rows")
        refresh_saved = st.button(
            "Перечитать сохранённый архив из SQLite",
            key="model_lab_v1_reload_saved_archive",
        )
        if saved_rows is None or refresh_saved:
            try:
                saved_rows = user_datasets.load_user_dataset("custom_historical_match_rows")
                st.session_state["_model_lab_v1_saved_rows"] = saved_rows
            except Exception as exc:
                saved_rows = []
                st.error(f"Не удалось прочитать архив из SQLite: {type(exc).__name__}: {exc}")
        if saved_rows:
            try:
                parsed_rows, field_names = validate_historical_rows(saved_rows)
                raw = json.dumps(
                    parsed_rows, ensure_ascii=False, sort_keys=True,
                    separators=(",", ":"), default=str,
                ).encode("utf-8")
                dataset_source = "sqlite:user_datasets.custom_historical_match_rows"
                divisions = sorted({
                    str(row.get("Div") or row.get("div") or row.get("league") or "").strip()
                    for row in parsed_rows
                } - {""})
                st.caption(
                    f"SQLite архив: {len(parsed_rows):,} матчей · "
                    f"лиги/Div: {', '.join(divisions[:20]) or 'не указаны'} · "
                    f"SHA-256: {hashlib.sha256(raw).hexdigest()[:16]}…"
                )
                st.info(
                    "Model Lab v1 считает только E0, D1, I1, SP1 и F1. "
                    "Другие сохранённые дивизионы будут прозрачно исключены из отчёта."
                )
            except ValueError as exc:
                st.error(str(exc))
        else:
            st.warning(
                "В SQLite пока нет custom_historical_match_rows. Сначала импортируй "
                "архив в Сканере → Данные контекста и исторические архивы или переключись на CSV."
            )

    c1, c2, c3 = st.columns([1, 1, 1.2])
    with c1:
        holdout_start = st.text_input(
            "Начало holdout (включительно)", key="model_lab_v1_start",
            placeholder="YYYY-MM-DD",
        ).strip()
    with c2:
        holdout_end = st.text_input(
            "Конец holdout (включительно)", key="model_lab_v1_end",
            placeholder="YYYY-MM-DD",
        ).strip()
    market_options = list(MARKET_SOURCES)
    with c3:
        market_source = st.selectbox(
            "Единый букмекерский benchmark",
            options=market_options,
            format_func=lambda key: MARKET_SOURCES[key]["label"],
            key="model_lab_v1_market_source",
        )

    ts1, ts2 = st.columns(2)
    timestamp_options = ["— не указано —"] + field_names
    default_odds_ts = (
        field_names.index("OddsCapturedAt") + 1
        if "OddsCapturedAt" in field_names else 0
    )
    default_kickoff_ts = (
        field_names.index("KickoffAt") + 1
        if "KickoffAt" in field_names else 0
    )
    with ts1:
        odds_timestamp = st.selectbox(
            "Колонка времени снятия коэффициента",
            options=timestamp_options,
            index=min(default_odds_ts, len(timestamp_options) - 1),
            key="model_lab_v1_odds_timestamp",
        )
    with ts2:
        kickoff_timestamp = st.selectbox(
            "Колонка времени начала матча",
            options=timestamp_options,
            index=min(default_kickoff_ts, len(timestamp_options) - 1),
            key="model_lab_v1_kickoff_timestamp",
        )

    if odds_timestamp == "— не указано —" and kickoff_timestamp == "— не указано —":
        st.info(
            "Без обеих временных колонок отчёт всё равно рассчитает качество 1X2 "
            "и диагностическое сравнение с выбранным букмекером, но market snapshot "
            "не будет считаться доказанно снятым до kickoff, поэтому строгий PASS невозможен."
        )
    elif odds_timestamp == "— не указано —" or kickoff_timestamp == "— не указано —":
        st.warning("Для проверки pre-kickoff snapshot нужно выбрать обе временные колонки.")

    can_run = bool(
        parsed_rows
        and holdout_start
        and holdout_end
        and (
            (odds_timestamp == "— не указано —" and kickoff_timestamp == "— не указано —")
            or (odds_timestamp != "— не указано —" and kickoff_timestamp != "— не указано —")
        )
    )
    run = st.button(
        "Запустить фиксированный holdout",
        type="primary",
        width="stretch",
        disabled=not can_run,
        key="model_lab_v1_run",
    )
    if run:
        try:
            with st.spinner(
                "Считаю четыре хронологических ветки на одних и тех же матчах, "
                "строю paired benchmark и доверительные интервалы…"
            ):
                report = evaluate_fixed_holdout(
                    parsed_rows,
                    holdout_start=holdout_start,
                    holdout_end=holdout_end,
                    market_source=market_source,
                    matrix_n=matrix_n,
                    dataset_sha256=hashlib.sha256(raw).hexdigest(),
                    dataset_source=dataset_source,
                    odds_timestamp_field=(
                        odds_timestamp if odds_timestamp != "— не указано —" else None
                    ),
                    kickoff_timestamp_field=(
                        kickoff_timestamp if kickoff_timestamp != "— не указано —" else None
                    ),
                )
                configured_gate = os.environ.get("MODEL_LAB_GATE_PATH", "").strip()
                output_dir = (
                    Path(configured_gate).expanduser().parent
                    if configured_gate else Path("reports/model_lab")
                )
                artifacts = write_model_lab_artifacts(
                    report, output_dir,
                    gate_path=Path(configured_gate).expanduser() if configured_gate else None,
                )
                st.session_state["_model_lab_v1_report"] = report
                st.session_state["_model_lab_v1_artifacts"] = artifacts
        except Exception as exc:
            st.error(f"Fixed Holdout Model Lab не завершился: {type(exc).__name__}: {exc}")

    report = st.session_state.get("_model_lab_v1_report")
    artifacts = st.session_state.get("_model_lab_v1_artifacts") or {}
    if not isinstance(report, dict):
        return
    candidate = report.get("candidate") or {}
    market = report.get("market") or {}
    paired = market.get("candidate_minus_market") or {}
    difference = paired.get("differences") or {}
    intervals = paired.get("confidence_intervals_95") or {}
    log_ci = intervals.get("log_loss") or {}
    readiness = report.get("readiness") or {}
    data_quality = report.get("data_quality") or {}

    st.divider()
    status = readiness.get("status") or "NOT_READY"
    if status == "PASS":
        st.success("Fixed Holdout Model Lab v1: PASS · строгий gate пройден.")
    else:
        st.warning(
            "Fixed Holdout Model Lab v1: NOT_READY · "
            + str(readiness.get("explanation") or "Один или несколько обязательных критериев не выполнены.")
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Матчей holdout", f"{candidate.get('n', 0):,}")
    m2.metric("Brier · H/D/A", f"{candidate.get('brier'):.4f}" if candidate.get("brier") is not None else "—")
    m3.metric("Log Loss", f"{candidate.get('log_loss'):.4f}" if candidate.get("log_loss") is not None else "—")
    m4.metric("Accuracy", f"{candidate.get('accuracy'):.1%}" if candidate.get("accuracy") is not None else "—")

    candidate_ci = candidate.get("confidence_intervals_95") or {}
    st.subheader("95% matchday-clustered CI · качество модели")
    st.dataframe([{
        "Метрика": label,
        "Оценка": candidate.get(metric),
        "Нижняя 95% граница": (candidate_ci.get(metric) or {}).get("low"),
        "Верхняя 95% граница": (candidate_ci.get(metric) or {}).get("high"),
    } for metric, label in (
        ("brier", "Brier"), ("log_loss", "Log Loss"), ("accuracy", "Accuracy")
    )], width="stretch", hide_index=True)

    market_candidate = market.get("candidate_on_same_fixtures") or {}
    st.subheader("Одна и та же выборка: модель против рынка")
    st.dataframe([{
        "Показатель": "Brier",
        "Рынок": (market.get("metrics") or {}).get("brier"),
        "Модель на тех же матчах": market_candidate.get("brier"),
        "Модель − рынок": difference.get("brier"),
    }, {
        "Показатель": "Log Loss",
        "Рынок": (market.get("metrics") or {}).get("log_loss"),
        "Модель на тех же матчах": market_candidate.get("log_loss"),
        "Модель − рынок": difference.get("log_loss"),
    }, {
        "Показатель": "Количество пар",
        "Рынок": market.get("n", 0),
        "Модель на тех же матчах": market.get("n", 0),
        "Модель − рынок": None,
    }], width="stretch", hide_index=True)
    st.caption(
        f"Букмекер: {market.get('source_label') or market.get('source') or market_source} · "
        f"95% CI для Δ Log Loss: [{log_ci.get('low', '—')}, {log_ci.get('high', '—')}] · "
        f"Pre-kickoff snapshot: "
        f"{'подтверждён' if readiness.get('market_snapshot_verified') else 'не подтверждён'}."
    )
    blend = market.get("production_value_blend") or {}
    if (blend.get("metrics") or {}).get("n"):
        st.subheader(f"Рабочая смесь Value · вес модели {blend['model_weight']:.0%}")
        st.dataframe([{
            "Метрика": label,
            "Смесь": blend["metrics"].get(metric),
            "Смесь − модель": (blend["vs_model"].get("differences") or {}).get(metric),
            "Смесь − рынок": (blend["vs_market"].get("differences") or {}).get(metric),
        } for metric, label in (("brier", "Brier"), ("log_loss", "Log Loss"))],
            width="stretch", hide_index=True)
    timestamp_audit = market.get("timestamp_audit") or {}
    st.info(str(timestamp_audit.get("note") or "Временные метки рынка отсутствуют."))

    league_rows = []
    for code, label in ((report.get("manifest") or {}).get("leagues") or {}).items():
        metric = (((report.get("stratified") or {}).get("by_league") or {}).get(code) or {}).get("arms", {}).get("full") or {}
        league_rows.append({
            "Лига": label,
            "N": metric.get("n", 0),
            "Brier": metric.get("brier"),
            "Log Loss": metric.get("log_loss"),
            "Accuracy": metric.get("accuracy"),
        })
    st.subheader("Пять фиксированных лиг")
    st.dataframe(league_rows, width="stretch", hide_index=True)

    st.subheader("Строгие критерии promotion gate")
    gate_rows = [
        {"Критерий": "Объём holdout / покрытие 5 лиг / число игровых дней",
         "Статус": "PASS" if readiness.get("sample_size_met") else "NOT MET"},
        {"Критерий": "Brier ≤ 0.57 и Log Loss ≤ 0.99",
         "Статус": "PASS" if readiness.get("absolute_targets_met") else "NOT MET"},
        {"Критерий": "≥ 3,000 пар с единым букмекером",
         "Статус": "PASS" if readiness.get("market_paired_sample_met") else "NOT MET"},
        {"Критерий": "Время снятия коэффициента строго до kickoff",
         "Статус": "PASS" if readiness.get("market_snapshot_verified") else "NOT VERIFIED"},
        {"Критерий": "Верхняя граница 95% CI Δ Log Loss ≤ +0.02",
         "Статус": "PASS" if readiness.get("not_worse_than_market") else "NOT MET"},
        {"Критерий": "Итоговый строгий gate",
         "Статус": "PASS" if readiness.get("strict_holdout_gate_passed") else "NOT READY"},
    ]
    st.dataframe(gate_rows, width="stretch", hide_index=True)
    st.caption(
        f"Training rows before holdout: {data_quality.get('training_rows_before_holdout', 0):,} · "
        f"invalid rows: {data_quality.get('invalid_rows', 0):,} · "
        f"duplicates skipped: {data_quality.get('duplicate_rows_skipped', 0):,} · "
        f"experiment ID: {report.get('experiment_id')}."
    )

    st.subheader("Reliability · калибровка вероятностей")
    reliability = candidate.get("reliability") or {}
    reliability_classes = reliability.get("classes") or {}
    reliability_rows = []
    for outcome, label in (("H", "П1"), ("D", "X"), ("A", "П2")):
        class_report = reliability_classes.get(outcome) or {}
        for bucket in class_report.get("bins") or []:
            if not bucket.get("count"):
                continue
            reliability_rows.append({
                "Исход": label,
                "Диапазон P": f"{bucket.get('lower', 0):.0%}–{bucket.get('upper', 0):.0%}",
                "N": bucket.get("count"),
                "Средняя P": bucket.get("mean_predicted"),
                "Факт": bucket.get("observed_frequency"),
                "Абсолютный разрыв": bucket.get("absolute_gap"),
                "ECE класса": class_report.get("ece"),
            })
    if reliability_rows:
        st.dataframe(reliability_rows, width="stretch", hide_index=True)
    else:
        st.info("В holdout нет достаточных данных для reliability-bin таблицы.")

    st.subheader("Ablation · вклад отдельных компонентов")
    ablation = (report.get("feature_ablation") or {}).get("full_minus_ablation") or {}
    ablation_rows = []
    for key, label in (
        ("full_minus_without_h2h", "Без H2H"),
        ("full_minus_without_rest_days", "Без rest-days"),
        ("full_minus_without_xg", "Без xG"),
    ):
        item = ablation.get(key) or {}
        values = item.get("differences") or {}
        ci = item.get("confidence_intervals_95") or {}
        ablation_rows.append({
            "Ветка": label,
            "Δ Brier (full − ablation)": values.get("brier"),
            "95% CI Brier": (
                f"[{(ci.get('brier') or {}).get('low')}, {(ci.get('brier') or {}).get('high')}]"
                if ci.get("brier") else "—"
            ),
            "Δ Log Loss (full − ablation)": values.get("log_loss"),
            "95% CI Log Loss": (
                f"[{(ci.get('log_loss') or {}).get('low')}, {(ci.get('log_loss') or {}).get('high')}]"
                if ci.get("log_loss") else "—"
            ),
        })
    st.dataframe(ablation_rows, width="stretch", hide_index=True)
    xg_usage = report.get("xg_usage") or {}
    st.caption(
        "xG coverage: "
        + (
            f"{xg_usage.get('share'):.1%}"
            if xg_usage.get("share") is not None else "не рассчитано"
        )
        + " · источники и фактическое использование разделены в JSON отчёте."
    )

    download_map = (
        ("JSON", "json", "application/json"),
        ("Markdown", "markdown", "text/markdown"),
        ("Reliability SVG", "reliability_svg", "image/svg+xml"),
        ("Promotion gate JSON", "promotion_gate", "application/json"),
    )
    download_columns = st.columns(4)
    for column, (label, key, mime) in zip(download_columns, download_map):
        path = artifacts.get(key)
        if not path:
            continue
        try:
            data = Path(path).read_bytes()
        except OSError:
            continue
        file_path = Path(path)
        column.download_button(
            f"Скачать {label}",
            data=data,
            file_name=file_path.name,
            mime=mime,
            key=f"model_lab_v1_download_{key}",
            width="stretch",
        )


def _render_calibration_experiment(cohort, selected_league=None):
    st.subheader("Калибровка 1X2 · эксперимент")
    st.caption(
        "Мультиномиальная регрессия корректирует П1, X и П2 вместе. "
        "Обучение использует результаты, подтверждённые до начала проверочного периода. "
        "При малой выборке лиги применяется общая поправка."
    )
    report = evaluate_calibration_experiment(cohort, league=selected_league)
    if report.get("training_source") == "archive":
        st.caption(
            f"Зафиксированная архивная калибровка · обучение на {report['archive_training']} "
            f"матчах до {report['archive_cutoff']} · свежая проверка на {report['evaluation']} "
            f"матчах за {report['matchdays']} игровых дней"
        )
    elif report.get("cutoff"):
        st.caption(
            f"Проверка с {report['cutoff']} (UTC) · "
            f"Обучение: {report['training']} матчей · Проверка: {report['evaluation']} матчей"
        )
    if not report["eligible"]:
        st.info("Сравнение появится после первых подтверждённых результатов с сохранённым временем прогноза и сверки.")
        return
    if not report["scores"]:
        st.info(
            f"Для эксперимента нужны предматчевые снимки и минимум {MIN_FIT_MATCHES} "
            "ранее сверенных матчей с достаточным числом результатов каждого исхода. "
            "На более поздних матчах появится парная проверка."
        )
        return

    weight = f"{PRODUCTION_MODEL_WEIGHT:.0%}"
    labels = {
        "market": "Рынок без маржи",
        "model": "Текущая модель",
        "production_blend": f"Текущая смесь · {weight} модели",
        "calibrated": "Модель с калибровкой",
        "calibrated_blend_25": "Смесь · 25% калиброванной модели",
        "calibrated_blend_default": f"Смесь · {weight} калиброванной модели",
    }
    comparison = []
    for key, score in report["scores"].items():
        interval = score["market_intervals"].get("log_loss") or {}
        comparison.append({
            "Вариант": labels[key],
            "Brier": round(score["brier"], 4),
            "Log Loss": round(score["log_loss"], 4),
            "Δ Log Loss к рынку": round(score["market_delta"].get("log_loss", 0), 4),
            "95% интервал Δ": f"{interval['low']:+.4f} … {interval['high']:+.4f}"
            if interval.get("low") is not None else "—",
        })
    st.dataframe(comparison, width="stretch", hide_index=True)
    delta = report["calibration_delta"]
    st.caption(
        f"Калибровка относительно текущей модели · Δ Brier {delta['brier']:+.4f} "
        f"· Δ Log Loss {delta['log_loss']:+.4f} · Отдельных поправок по лигам: {report['models_by_league']}"
    )
    if not report["sufficient"]:
        st.info(
            f"Предварительный результат. Для интервалов нужно {MIN_EVALUATION_MATCHES} "
            f"проверочных матчей и {MIN_EVALUATION_DAYS} игровых дней."
        )
    elif all(
        report["calibration_intervals"][metric]["high"] < 0 for metric in ("brier", "log_loss")
    ):
        st.success("На проверочной выборке калибровка улучшила обе метрики относительно текущей модели.")
    else:
        st.info("Улучшение одновременно по Brier и Log Loss пока не подтверждено.")

    draw = report["draw_bin"]
    if draw["n"] >= RELIABILITY_MIN_MATCHES:
        raw, corrected, actual = draw["averages"]
        st.caption(
            f"Ничьи на тех же {draw['n']} матчах с исходной оценкой 30–40% · "
            f"модель {raw:.1%} · после калибровки {corrected:.1%} · по результатам {actual:.1%}"
        )
    elif draw["n"]:
        st.caption(f"Для сравнения ничьих в диапазоне 30–40% накоплено {draw['n']} из {RELIABILITY_MIN_MATCHES} матчей.")


def _render_adaptive_market(cohorts, selected):
    st.subheader("Консенсус букмекеров и вес модели")
    st.caption(
        "Консенсус строится из полных линий одного ответа SStats. С каждой линии отдельно "
        "снимается маржа, затем вероятности объединяются по медиане. Для подбора веса используются "
        "снимки с подтверждённым временем сохранения в SStats."
    )
    report = evaluate_adaptive_market(cohorts, selected)
    st.caption(
        f"Матчей с датированной линией · {len(selected)} "
        f"· Минимум два букмекера · {report['observed']} "
        f"· С финальным счётом · {report['settled']}"
    )
    if report["test"]:
        st.caption(
            f"Подбор веса · {report['training']} матчей · Общий вес модели {report['global_weight']:.0%} "
            f"· Более поздняя проверка с {report['cutoff']} (UTC) · {report['test']} матчей"
        )
        if not report["scores"]["adaptive"].get("intervals"):
            st.caption(
                f"Предварительно. Для интервалов нужны {MIN_EVALUATION_MATCHES} "
                f"проверочных матчей и {MIN_EVALUATION_DAYS} игровых дней."
            )
    else:
        st.caption(
            f"Адаптивный вес появится в сравнении после обучения на {MIN_EVALUATION_MATCHES} "
            f"матчах за {MIN_EVALUATION_DAYS} игровых дней и появления более поздних результатов."
        )
    if report["scores"]:
        names = {
            "single": "Один букмекер без маржи", "fixed": "Модель 25% / один букмекер 75%",
            "consensus": "Консенсус без маржи", "consensus_fixed": "Модель 25% / консенсус 75%",
            "adaptive": "Подобранный вес модели / консенсус",
        }
        comparison = []
        for key, score in report["scores"].items():
            bounds = score.get("intervals", {}).get("log_loss") or {}
            comparison.append({
                "Вариант": names[key], "Brier": round(score["brier"], 4),
                "Log Loss": round(score["log_loss"], 4),
                "95% интервал Δ Log Loss к 25/75": f"{bounds['low']:+.4f} … {bounds['high']:+.4f}"
                if bounds.get("low") is not None else "—",
            })
        st.dataframe(comparison, hide_index=True, width="stretch")
    if report["weights"]:
        with st.expander("Веса по турнирам и времени до матча"):
            st.dataframe([{
                "Турнир": division or "Общий вес", "До начала": lead, "Вес модели": f"{weight:.0%}",
            } for (division, lead), weight in sorted(report["weights"].items())], hide_index=True, width="stretch")
    moves = [row for row in selected if row.get("movement")]
    if moves:
        with st.expander("Изменения линии между снимками"):
            st.caption(
                "Сравниваются одни и те же букмекеры. Дробь рядом с изменением показывает, "
                "сколько из них сдвинули оценку в ту же сторону хотя бы на 0,25 п.п."
            )
            st.dataframe([{
                "Матч": f"{row['home_team']} — {row['away_team']}",
                "Последний снимок": row["market_at"].astimezone(timezone.utc).strftime("%d.%m %H:%M UTC"),
                "Букмекеров в обоих снимках": row["movement"]["books"],
                **{label: f"{100 * row['movement']['delta'][key]:+.1f} п.п. · "
                   f"{row['movement']['supporting'][key]}/{row['movement']['books']}"
                   for key, label in (("H", "П1"), ("D", "X"), ("A", "П2"))},
            } for row in sorted(moves, key=lambda row: row["market_at"], reverse=True)[:30]],
                hide_index=True, width="stretch",
            )


def _render_accuracy_selection(snapshots):
    with st.expander("Отбор 75% · попадания и охват"):
        st.caption("Пять ведущих лиг. «Рынок от 70%» — фавориты свежей линии без маржи; «Топ модели» — отдельный модельный отбор. Для «Отбора 75%» действует порог 75%.")
        st.markdown("**Архивная проверка**")
        top = {row["book"]: row for row in TOP_MARKET_ARCHIVE}
        st.dataframe([
            {
                "Букмекер": row["book"], "Период": row["period"],
                "Попадания от 70%": f'{top[row["book"]]["hits"]}/{top[row["book"]]["selected"]}',
                "Точность от 70%": f'{top[row["book"]]["hits"] / top[row["book"]]["selected"]:.1%}',
                "Охват от 70%": f'{top[row["book"]]["selected"] / top[row["book"]]["matches"]:.1%}',
                "Попадания от 75%": f'{row["hits"]}/{row["selected"]}',
                "Точность от 75%": f'{row["hits"] / row["selected"]:.1%}',
                "Охват от 75%": f'{row["selected"] / row["matches"]:.1%}',
                "Нижняя граница для порога 75%": f'{row["lower"]:.1%}',
                "Попадания от 80%": f'{row["high_hits"]}/{row["high_selected"]}',
                "Точность от 80%": f'{row["high_hits"] / row["high_selected"]:.1%}',
                "Охват от 80%": f'{row["high_selected"] / row["matches"]:.1%}',
            }
            for row in ARCHIVE_RESULTS
        ], hide_index=True, width="stretch")
        st.caption("Граница рассчитана с повторной выборкой по игровым дням. Источник — доматчевые линии Football-Data.co.uk.")
        st.markdown("**Рабочая проверка по сохранённым снимкам с 12 декабря**")
        st.caption("Для каждого матча оценивается первый подходящий снимок, сохранённый до стартового свистка.")
        live = []
        for minimum in (TOP_MARKET_PROBABILITY, MIN_FAVORITE_PROBABILITY, HIGH_FAVORITE_PROBABILITY):
            report = evaluate_live_selection(snapshots, minimum=minimum)
            live.append({
                "Порог": f"{minimum:.0%}", "Матчей в отборе": report["selected"],
                "Охват": f'{report["selected"] / report["eligible"]:.1%}' if report["eligible"] else "—",
                "Попадания / FT": f'{report["hits"]}/{report["settled"]}',
                "Точность": f'{report["hits"] / report["settled"]:.1%}' if report["settled"] else "—",
            })
        st.dataframe(live, hide_index=True, width="stretch")


def _render_prematch_benchmark(ledger, model_version):
    snapshots = ledger.market_snapshot_rows(model_version=model_version)
    _render_accuracy_selection(snapshots)
    st.subheader("Предматчевая проверка 1X2")
    st.caption(
        "Модель, рынок без маржи и их смеси сравниваются на одних и тех же сыгранных матчах. "
        "Для каждого матча берётся один последний снимок полной линии одного букмекера в выбранном интервале."
    )
    cohorts = {label: rows for label, rows in prematch_cohorts(snapshots).items() if rows}
    if not cohorts:
        st.info("Первый подходящий снимок появится после скана будущих матчей с подтверждённой линией П1/X/П2.")
        _render_adaptive_market({}, [])
        _render_calibration_experiment([])
        return

    lead_cohorts = cohorts
    cohorts = {ALL_LEAD_WINDOWS: pooled_prematch_cohort(lead_cohorts), **lead_cohorts}
    lead, league = st.columns(2)
    window = lead.selectbox("До начала матча", list(cohorts), key="prematch_benchmark_window")
    all_leagues = cohorts[window]
    cohort = all_leagues
    leagues = sorted({row["league"] for row in cohort if row["league"]})
    selected_league = league.selectbox(
        "Турнир", [None, *leagues], format_func=lambda value: value or "Все турниры",
        key="prematch_benchmark_league",
    )
    if selected_league is not None:
        cohort = [row for row in cohort if row["league"] == selected_league]
    provider_cohorts = prematch_cohorts(snapshots, provider_time_only=True)
    provider_rows = pooled_prematch_cohort(provider_cohorts) if window == ALL_LEAD_WINDOWS else provider_cohorts[window]
    if selected_league is not None:
        provider_rows = [row for row in provider_rows if row["league"] == selected_league]
    _render_adaptive_market(provider_cohorts, provider_rows)
    with st.expander("Модель, CatBoost и рынок на одних матчах"):
        paired = evaluate_shared_market_variants(provider_rows)
        st.caption(
            f"С финальным счётом · {paired['matches']} · Игровых дней · {paired['days']}. "
            "В каждом сравнении совпадают матч и интервал до старта. Для рынка берётся датированная линия."
        )
        if paired["scores"]:
            names = {"model": "Основная модель", "catboost": "CatBoost", "market": "Один букмекер",
                     "consensus": "Консенсус букмекеров",
                     "blend": f"{PRODUCTION_MODEL_WEIGHT:.0%} модели / {1 - PRODUCTION_MODEL_WEIGHT:.0%} консенсуса"}
            _render_paired_scores(paired["scores"], names, "консенсусу")
            if paired["confirmed"]:
                better = ", ".join(names[name] for name in paired["confirmed"])
                st.caption(f"Улучшение по Brier и Log Loss подтверждено для вариантов · {better}")
            else:
                st.caption("Преимущество над консенсусом подтверждается, когда оба 95% интервала разницы целиком ниже нуля.")
        else:
            st.info("Накопление совпадающих прогнозов, котировок и подтверждённых результатов.")
    report = evaluate_prematch_cohort(cohort)
    played, waiting, days = st.columns(3)
    played.metric("Матчи с финальным счётом", report["settled"])
    waiting.metric("Ожидают финального счёта", report["observed"] - report["settled"])
    days.metric("Игровые дни с результатами", report["matchdays"])
    if not report["settled"]:
        st.info("Снимки сохранены. Сравнение появится после получения финальных результатов.")
        _render_calibration_experiment(all_leagues, selected_league)
        return

    comparison = []
    for weight, score in report["scores"].items():
        if weight == 0:
            name = "Рынок без маржи"
        elif weight == 1:
            name = "Модель"
        else:
            name = f"Смесь · {weight:.0%} модели"
            if weight == PRODUCTION_MODEL_WEIGHT:
                name += " (текущий вес)"
        interval = score["intervals"].get("log_loss") or {}
        comparison.append({
            "Вариант": name, "Brier": round(score["brier"], 4), "Log Loss": round(score["log_loss"], 4),
            "Точность 1X2": f"{score['accuracy']:.1%}",
            "Δ Log Loss к рынку": round(score["difference"]["log_loss"], 4) if weight else 0.0,
            "95% интервал Δ": f"{interval['low']:+.4f} … {interval['high']:+.4f}"
            if interval.get("low") is not None else "—",
        })
    st.dataframe(comparison, width="stretch", hide_index=True)
    st.caption(
        "Меньшие Brier и Log Loss лучше. Интервал разницы учитывает группировку по игровым дням и "
        "появляется от 100 матчей и 20 игровых дней. Для смены веса нужна проверка на следующих матчах."
    )
    st.markdown(f"**Как часто сбывается наиболее вероятный исход · смесь с {PRODUCTION_MODEL_WEIGHT:.0%} модели**")
    st.dataframe([{
        "Диапазон": f"{row['from']:.0%}–{row['to']:.0%}", "Матчи": row["n"],
        "Средняя вероятность": f"{row['predicted']:.1%}",
        "Фактическая частота": f"{row['observed']:.1%}" if row["observed"] is not None else "—",
    } for row in report["reliability"]], width="stretch", hide_index=True)
    st.caption(f"Фактическая частота отображается от {RELIABILITY_MIN_MATCHES} матчей в диапазоне.")
    _render_calibration_experiment(all_leagues, selected_league)


def _render_parallel_model(ledger, model_version, *, rating=False):
    title = "Рейтинг команд по прошлым линиям" if rating else "Модель Пуассона с учётом соперников"
    with st.expander(f"{title} · 1X2", expanded=True):
        if rating:
            st.caption(
                "Рейтинг учитывает линии предыдущих игр, соперников и преимущество своего поля. "
                "В пяти ведущих лигах он может заменить обычный базовый прогноз на экране. "
                "Для оценки Value и расчёта ставок используется прежняя модель."
            )
            report = evaluate_candidate(ledger, model_version, RATING_VERSION, as_of=datetime.now(timezone.utc))
        else:
            st.caption(
                "Оценивает атаку и защиту команд по завершённым матчам с учётом соперников и давности игр. "
                "Сканер записывает прогнозы для проверки параллельно с основной моделью."
            )
            report = evaluate_joint_poisson(ledger, model_version, as_of=datetime.now(timezone.utc))
        st.caption(f"Предматчевых пар в журнале · {report['recorded']}")
        if not report["all"]["matches"]:
            st.info("Сравнение появится после первых подтверждённых результатов.")
            return
        comparison = []
        for group, name in (("all", "Все пары"), ("balanced", "Оценка фаворита 40–49%")):
            data = report[group]
            if not data["matches"]:
                continue
            for key, model in (("baseline", "Основная модель"), ("candidate", title)):
                score = data["scores"][key]
                comparison.append({
                    "Матчи": name, "Вариант": model, "События": data["matches"],
                    "Игровые дни": data["days"], "Точность 1X2": f"{score['accuracy']:.1%}",
                    "Brier": round(score["brier"], 4), "Log Loss": round(score["log_loss"], 4),
                })
        st.dataframe(comparison, hide_index=True, width="stretch")
        accuracy = report["all"]["intervals"].get("accuracy")
        if accuracy:
            st.caption(
                f"95% интервал разницы точности · {accuracy['low'] * 100:+.1f} … "
                f"{accuracy['high'] * 100:+.1f} п.п."
            )
        else:
            st.caption(
                f"Интервал разницы появится от {MIN_EVALUATION_MATCHES} пар "
                f"за {MIN_EVALUATION_DAYS} игровых дней."
            )


def _render_selective_ensemble(ledger, model_version):
    with st.expander("Теневой ансамбль 1X2 · контроль цели 70%", expanded=True):
        st.caption("25% базовой модели и 75% рейтинга по прошлым линиям. "
                   "Пять ведущих лиг, одинаковая достаточная история команд; "
                   "фиксированный отбор при вероятности от 65%. Ставки и прогнозы на экране не меняются.")
        report = evaluate_candidate(ledger, model_version, SELECTIVE_ENSEMBLE_VERSION,
                                    as_of=datetime.now(timezone.utc), minimum=ENSEMBLE_THRESHOLD)
        subset = report["selected"]
        selected, settled = report["selected_recorded"], subset["matches"]
        candidate, base = subset["scores"]["candidate"], subset["scores"]["baseline"]
        st.caption(f"Предматчевых пар: {report['recorded']} · В отборе: {selected} · "
                   f"С подтверждённым итогом: {settled} · Ожидают/не подтверждены: {selected-settled} · "
                   f"Игровых дней: {subset['days']}")
        coverage = report["selection_coverage"]
        if coverage is not None:
            st.caption(f"Охват допустимых пар: {coverage:.1%}")
        if not settled:
            st.info("Нет завершённых пар; 70% фактических попаданий ещё не подтверждены.")
            return
        hits = round(settled * candidate["accuracy"])
        st.metric("Фактические попадания ансамбля", f"{hits}/{settled} · {candidate['accuracy']:.1%}")
        st.caption(f"Базовая модель на тех же матчах: {round(settled * base['accuracy'])}/{settled} · {base['accuracy']:.1%}")
        bounds = candidate["confidence_intervals_95"].get("accuracy")
        if bounds and bounds.get("low") is not None and bounds.get("high") is not None:
            st.caption(f"95% интервал по игровым дням: {bounds['low']:.1%}–{bounds['high']:.1%}")
        if (settled >= ENSEMBLE_MIN_SETTLED and subset["days"] >= ENSEMBLE_MIN_DAYS
                and bounds and bounds.get("low") is not None and bounds["low"] >= TARGET_ACCURACY):
            st.success("В накопленной выборке нижняя граница достигла 70%. "
                       "Перед изменением рабочей модели потребуется отдельный нетронутый период.")
        else:
            st.info(f"Цель не подтверждена: нужно не менее {ENSEMBLE_MIN_SETTLED} пар за "
                    f"{ENSEMBLE_MIN_DAYS} игровых дней и нижняя граница интервала от 70%.")


def _render_challenger(ledger, model_version):
    st.subheader("CatBoost · проверка нового движка 1X2")
    archive = archive_report()
    if not archive:
        st.info("Архив проверки относится к другой версии модели или недоступен.")
        return
    st.caption(
        "АПЛ, Бундеслига, Серия А, Ла Лига и Лига 1. CatBoost рассчитывает П1, X и П2 "
        "по состоянию команд до матча, без коэффициентов, составов и назначения судьи."
    )
    report = evaluate_live_challenger(
        ledger.rows(model_version=model_version, challenger_only=True), model_version=model_version,
    )
    st.caption(
        f"Предматчевых пар в журнале · {report['recorded']} · С финальным счётом · "
        f"{report['matches']} · Игровых дней · {report['days']}"
    )
    labels = {
        "engine": "Текущая модель", "full": "CatBoost", "market": "Рынок без маржи",
        "blend40": "Модель 40% / рынок 60%", "blend25": "Модель 25% / рынок 75%",
    }

    def table(scores):
        return [{
            "Вариант": labels[key], "Brier": round(score["brier"], 4),
            "Log Loss": round(score["log_loss"], 4),
            "Точность исхода": f"{score['accuracy']:.1%}",
        } for key, score in scores.items()]

    if report["scores"]:
        st.dataframe(table(report["scores"]), width="stretch", hide_index=True)
        for label, key in (("Brier", "brier"), ("Log Loss", "log_loss")):
            interval = report["intervals"].get(key)
            if interval:
                st.caption(f"95% интервал Δ {label} · {interval['low']:+.4f} … {interval['high']:+.4f}")
    if not report["intervals"]:
        st.caption(
            f"Для оценки устойчивости нужно от {MIN_EVALUATION_MATCHES} пар "
            f"и {MIN_EVALUATION_DAYS} игровых дней. Пары сохраняются при сканировании будущих матчей."
        )

    with st.expander("Результаты архивной проверки CatBoost"):
        training = archive["training"]
        st.caption(
            f"Обучение · {training['n']} матчей до {training['cutoff']} · "
            "Параметры подобраны на сезоне 2024/25. Время снятия архивных котировок Bet365 неизвестно."
        )
        for title, key in (("Сезон 2025/26", "test_2526"), ("Сезон 2026/27", "test_2627")):
            result = archive[key]
            st.markdown(f"**{title} · {result['n']} матчей**")
            st.dataframe(table(result["arms"]), width="stretch", hide_index=True)
        st.caption("Меньшие Brier и Log Loss означают более точные оценки вероятностей.")
        st.markdown("[Архив Football-Data](https://www.football-data.co.uk/data.php)")


def _render_paired_scores(scores, names, baseline):
    rows = []
    for arm, score in scores.items():
        bounds = score.get("confidence_intervals_95", {}).get("log_loss") or {}
        loss_delta = (score.get("differences") or {}).get("log_loss")
        rows.append({
            "Вариант": names[arm], "Brier": round(score["brier"], 4), "Log Loss": round(score["log_loss"], 4),
            "Точность 1X2": f"{score['accuracy']:.1%}",
            f"Δ Log Loss к {baseline}": f"{loss_delta:+.4f}" if loss_delta is not None else "—",
            "95% интервал Δ": f"{bounds['low']:+.4f} … {bounds['high']:+.4f}" if bounds.get("low") is not None else "—",
        })
    st.dataframe(rows, width="stretch", hide_index=True)


def _render_league_reliability(forecasts):
    with st.expander("Точность заявленных вероятностей по лигам"):
        rows = league_favorite_reliability(forecasts)
        if not rows:
            st.info("Нужны исходы FT для прогнозов с подтверждённым временем до старта.")
            return
        st.caption("По каждому матчу проверяется самый вероятный исход основной модели. Охват — доля сыгранных матчей с прогнозом в лиге, попавших в диапазон.")
        leagues = sorted({row["league"] for row in rows})
        league = st.selectbox("Лига для проверки вероятностей", ["Все лиги", *leagues])
        st.dataframe([{
            "Лига": row["league"], "Вероятность": f"{row['low']:.0%}–{row['high']:.0%}",
            "Попадания / FT": f"{row['hits']}/{row['settled']}", "Охват": f"{row['coverage']:.1%}",
            "Средняя оценка": f"{row['mean']:.1%}", "Фактическая частота": f"{row['accuracy']:.1%}",
            "95% интервал": f"{row['interval'][0]:.1%} … {row['interval'][1]:.1%}",
            "Выборка": "Малая" if row["settled"] < RELIABILITY_MIN_MATCHES else "Достаточно для отчёта",
        } for row in rows if league == "Все лиги" or row["league"] == league], width="stretch", hide_index=True)


def _render_player_ablation(forecasts, store):
    with st.expander("Вклад составов и травм в 1X2"):
        st.caption("Сравнение на одних матчах. Учитываются подтверждённые составы и данные о травмах до начала игры, а регулярные игроки определяются по предыдущим составам.")
        try:
            report = evaluate_player_context(forecasts, store.snapshots())
        except (OSError, sqlite3.Error, TypeError, ValueError):
            st.warning("Предматчевые снимки составов временно недоступны.")
            return
        st.caption(
            f"Матчей с составами · {report['lineups']} · С данными о травмах · {report['with_injuries']} "
            f"· Полных пар с результатом · {report['pairs']}"
        )
        if not report["scores"]:
            st.info(f"Накоплено {report['training']} более ранних матчей для обучения. Для первого сравнения нужны от {MIN_FIT_MATCHES} и результаты последующих матчей.")
            return
        st.caption(f"Обучение · {report['training']} матчей · Более поздняя проверка · {report['test']} матчей за {report['days']} игровых дней.")
        if report["test"] < MIN_EVALUATION_MATCHES or report["days"] < MIN_EVALUATION_DAYS:
            st.caption("Промежуточный результат. Для интервалов нужна более крупная выборка.")
        names = {"base": "Базовая модель", "lineup": "С составами", "injuries": "С травмами", "combined": "С составами и травмами"}
        _render_paired_scores(report["scores"], names, "базовой модели")


def _render_opponent_form():
    with st.expander("Форма с учётом силы соперников · проверка"):
        report = form_archive_report()
        if not report:
            st.info("Архив проверки временно недоступен.")
            return
        st.caption(
            "Учитываются последние пять завершённых матчей. Победа над сильной командой даёт больший вклад, "
            "поскольку результат сопоставляется с ожиданием по рейтингу Elo до матча."
        )
        comparison = []
        for season, item in report["holdout"].items():
            for arm, scores in item["scores"].items():
                comparison.append({
                    "Период": "Всего" if season == "total" else season,
                    "Вариант": "Основная модель" if arm == "base" else "С поправкой на форму",
                    "Матчи": item["matches"], "Точность 1X2": f"{scores['accuracy']:.1%}",
                    "Brier": round(scores["brier"], 4), "Log Loss": round(scores["log_loss"], 4),
                })
        st.dataframe(comparison, hide_index=True, width="stretch")
        paired = report["holdout"]["total"]["paired"]
        log_loss = paired["differences"]["log_loss"]
        brier = paired["differences"]["brier"]
        bounds = paired["confidence_intervals_95"]["log_loss"]
        st.caption(
            f"Разница Log Loss к базе {log_loss:+.4f} · 95% интервал {bounds['low']:+.4f} … {bounds['high']:+.4f}. "
            f"Разница Brier {brier:+.4f}. В карточке форма показана справочно."
        )
        st.markdown("[Архив Football-Data](https://www.football-data.co.uk/data.php)")


def _render_squad_value_audit():
    with st.expander("Стоимость состава · проверка точности 1X2"):
        st.caption(
            "Пять ведущих лиг, сезон 2025/26. Для каждой команды брали стартовый XI прошлого матча "
            "и оценки игроков, опубликованные до даты следующей игры. Обучение завершено до июля 2024 года."
        )
        variants = (
            ("Основная модель", "48,8%", "0,61265", "1,02362", "54/71"),
            ("Основная модель с калибровкой", "50,2%", "0,61008", "1,02013", "56/71"),
            ("Калибровка со стоимостью XI", "51,0%", "0,60528", "1,01456", "56/71"),
            ("CatBoost", "51,6%", "0,59872", "1,00269", "59/71"),
            ("CatBoost с поправкой на стоимость XI", "51,0%", "0,59659", "1,00029", "59/71"),
            ("Линия Bet365 без маржи", "53,1%", "0,58507", "0,98200", "60/71"),
            ("Линия с поправкой на стоимость XI", "52,6%", "0,58457", "0,98094", "62/71"),
        )
        st.dataframe([
            dict(zip(("Вариант", "Точность на 1 605 матчах", "Brier", "Log Loss", "Попадания в 71 лучшем прогнозе"), row))
            for row in variants
        ], hide_index=True, width="stretch")
        st.caption(
            "Прибавка стоимости к уже откалиброванной модели составила 0,7 п.п. "
            "95% интервал по игровым дням от −0,3 до +1,8 п.п. "
            "Проверка фактических стартовых XI на 1 641 матче дала похожий результат. "
            "Последние оценки в архиве датированы июнем 2026 года. В рабочих прогнозах стоимость пока не используется."
        )
        st.markdown(
            "[Архив оценок Transfermarkt](https://github.com/dcaribou/transfermarkt-datasets) · "
            "[Архив матчей и коэффициентов Football-Data](https://www.football-data.co.uk/data.php)"
        )


def render_model_lab(matrix_n=12):
    from storage.context_store import ContextStore

    with st.expander("Проверка ожидаемых составов · последние 90 дней"):
        try:
            audit = ContextStore(DB_FILE).lineup_audit(as_of=datetime.now(timezone.utc))
        except (OSError, sqlite3.Error, ValueError):
            st.caption("Журнал составов временно недоступен.")
        else:
            paired = audit["paired_teams"]
            if paired:
                st.metric("Игроков, попавших в старт", f"{audit['matching_players']}/{audit['possible_players']}")
                st.caption(f"Сопоставлено составов команд: {paired} из {audit['expected_teams']}.")
            else:
                st.caption("Ожидаем первые пары ожидаемых и подтверждённых составов, полученных до матча.")
    try:
        ledger = ForecastLedger(DB_FILE)
        model_version = f"main-model-v{APP_VERSION}"
        _render_selective_ensemble(ledger, model_version)
        _render_parallel_model(ledger, model_version, rating=True)
        _render_parallel_model(ledger, model_version)
        _render_challenger(ledger, model_version)
        _render_prematch_benchmark(ledger, model_version)
    except Exception as exc:
        st.warning(f"Не удалось загрузить предматчевую проверку ({type(exc).__name__}).")
    _render_fixed_holdout_runner(matrix_n)
    try:
        ledger = ForecastLedger(DB_FILE)
        active_version = f"main-model-v{APP_VERSION}"
        metrics = ledger.metrics(model_version=active_version, verified_only=True)
        reliability = ledger.reliability_bins(verified_only=True, bins=10, model_version=active_version)
        market_metrics = MarketForecastLedger(DB_FILE).metrics(model_version=active_version, verified_only=True)
    except Exception as exc:
        st.error(f"Ошибка чтения модельного аудита: {type(exc).__name__}")
        return
    all_forecasts = ledger.rows(model_version=active_version)
    _render_league_reliability(all_forecasts)
    _render_opponent_form()
    _render_squad_value_audit()
    try:
        _render_player_ablation(all_forecasts, ContextStore(DB_FILE))
    except (OSError, sqlite3.Error, ValueError):
        st.caption("Журнал для проверки вклада составов временно недоступен.")
    n = int(metrics.get("n", 0) or 0)
    total_forecasts = len(all_forecasts)
    pending_forecasts = sum(row.get("result") is None for row in all_forecasts)
    xg = metrics.get("xg_usage") or {}
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Всего pre-match прогнозов", total_forecasts)
    c2.metric("Ожидают результата", pending_forecasts)
    c3.metric("Закрыто · FT", n)
    c4.metric("xG coverage", f"{xg.get('share'):.1%}" if xg.get("share") is not None else "—")
    st.caption(
        f"Все показатели этого блока относятся к активной версии {active_version}. "
        "Исторические версии показаны отдельно в журнале сканирований/прогнозов."
    )
    c5,c6 = st.columns(2)
    c5.metric("Brier · только FT", f"{metrics['brier']:.4f}" if metrics.get("brier") is not None else "—")
    c6.metric("Log loss · только FT", f"{metrics['log_loss']:.4f}" if metrics.get("log_loss") is not None else "—")
    st.caption("Исторические обучающие матчи — не прогнозы. В журнале учитываются только записанные до начала матча прогнозы; метрики качества рассчитываются после подтверждённого FT.")
    st.subheader("Reliability / калибровка")
    if reliability.get("rows"):
        st.dataframe([{"Исход": x["outcome"], "Диапазон P": f"{x['bin_from']:.0%}–{x['bin_to']:.0%}",
                       "N": x["n"], "Средняя P": round(x["mean_probability"],3),
                       "Факт": round(x["observed_frequency"],3),
                       "Разница": round(x["observed_minus_predicted"],3)}
                      for x in reliability["rows"]], width="stretch", hide_index=True)
    else:
        st.info("Недостаточно закрытых прогнозов для оценки калибровки.")
    st.subheader("Независимая проверка рынков")
    statuses = {
        "1X2": ("Основная модель", "Действуют существующие проверки модели, Edge, EV, цены и ограничения сканера. MODEL LAB не меняет этот допуск."),
        "Тоталы голов": ("Отдельная проверка", "Нужны подтверждённые линии и самостоятельные out-of-sample результаты."),
        "BTTS": ("Forecast-only", "Не наследует статус Value от 1X2; нужен отдельный OOS benchmark."),
        "Угловые": ("Forecast-only", "Нужны завершённые матчи и подтверждённая статистика угловых."),
        "Карточки": ("Forecast-only", "Нужны подтверждённый судья и фактические карточки."),
        "Asian Handicap": ("Forecast-only", "Нужны четвертные линии, корректный settlement и OOS benchmark."),
    }
    for name,(ledger_name,rule) in statuses.items():
        with st.container(border=True):
            st.markdown(f"**{name}** · {ledger_name}")
            st.caption(rule)
            if name == "1X2":
                st.info("Используется действующий gate основного рынка. Этот экран не выдаёт новый допуск и не блокирует существующий.")
            else:
                st.warning("Не допущен к Value/автопортфелю без независимого подтверждения.")
    market_rows = market_metrics.get("by_market") or []
    if market_rows:
        st.caption("Фактические записи рыночного ledger (включая ожидающие расчёта):")
        st.dataframe([{
            "Рынок": item.get("market"), "Записано": item.get("n"),
            "Закрыто": item.get("settled"), "Ожидает": item.get("pending"),
            "Brier": item.get("brier"), "Log loss": item.get("log_loss"),
            "ROI": item.get("roi"),
        } for item in market_rows], width="stretch", hide_index=True)
    else:
        st.info("В рыночном ledger пока нет записанных рекомендаций. Это не отменяет отдельный основной gate 1X2.")


def render_portfolio_risk():
    data = st.session_state.get("data") or {}
    legacy_bets = data.get("bets") or []
    try:
        persisted_bets = db.fetch_bets(limit=100000)
    except Exception as exc:
        persisted_bets = []
        st.warning(f"SQLite ставки недоступны: {type(exc).__name__}")
    bets = merge_bet_records(persisted_bets, legacy_bets)

    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    initial_bank = None
    try:
        stored_initial = db.get_meta("initial_bank")
        if stored_initial not in (None, ""):
            initial_bank = float(stored_initial)
    except Exception:
        initial_bank = None
    if initial_bank is None or not (initial_bank > 0):
        try:
            initial_bank = float(meta.get("initial_bank") or 0)
        except (TypeError, ValueError):
            initial_bank = 0.0
        if initial_bank <= 0:
            try:
                initial_bank = float(data.get("bank") or 0)
            except (TypeError, ValueError):
                initial_bank = 0.0
        if initial_bank > 0:
            try:
                db.set_meta("initial_bank", str(initial_bank))
            except Exception:
                pass

    report = portfolio_risk(bets, initial_bank)
    a,b,c,d = st.columns(4)
    a.metric("Открытых позиций", report["open_count"])
    b.metric("Открытая экспозиция", f"{report['exposure']:.2f}")
    c.metric("Экспозиция / стартовый банк", f"{report['exposure_pct']:.1%}" if report["exposure_pct"] is not None else "—")
    d.metric("Макс. просадка", f"{report['max_drawdown']:.1%}")
    source_note = (
        f"SQLite: {len(persisted_bets)} · legacy JSON-only: "
        f"{max(0, len(bets) - len(persisted_bets))} · всего позиций: {len(bets)}"
    )
    st.caption(source_note + ". При совпадении позиции SQLite имеет приоритет по статусу и расчёту.")
    if not bets:
        st.info(
            "В реестре пока нет зарегистрированных ставок. Прогнозы и карточки матчей "
            "не являются открытыми позициями: в портфель попадают только рекомендации, "
            "которые прошли фильтры и были добавлены сканером."
        )
    else:
        pending_positions = sum(
            str(item.get("status") or "").casefold() == "pending" for item in bets
        )
        settled_positions = len(bets) - pending_positions
        st.caption(
            f"Всего зарегистрировано позиций: {len(bets)} · "
            f"открыто: {pending_positions} · закрыто/рассчитано: {settled_positions}."
        )
    if report["warning"]:
        st.error("Экспозиция достигла 20% стартового банка. Рассмотри сокращение новых позиций.")
    st.subheader("Концентрация на одном матче")
    st.dataframe([{"Матч / ID": key, "Открытый риск": round(value,2)} for key,value in report["fixture_top"]],
                 width="stretch", hide_index=True) if report["fixture_top"] else st.info("Открытых позиций пока нет.")
    st.subheader("Риск по лигам")
    st.dataframe([{"Лига": key, "Открытый риск": round(value,2)} for key,value in report["league_top"]],
                 width="stretch", hide_index=True) if report["league_top"] else st.info("Нет открытых позиций.")
    st.subheader("Риск по дням")
    st.dataframe([{"Дата": key, "Открытый риск": round(value,2)} for key,value in report["day_top"]],
                 width="stretch", hide_index=True) if report["day_top"] else st.info("Нет открытых позиций.")
    st.caption("Корреляция исходов одного матча пока не оценивается численно: без исторической совместной матрицы она не должна изображаться точной.")


def render_api_center():
    """Show configured integrations and persisted daily counters without exposing credentials."""
    import json
    import os
    from pathlib import Path
    from config import DISK_CACHE_DIR, LLM_DAILY_LIMIT, ODDS_LIMIT_DAILY, FOOTBALL_DATA_ORG_DAILY_LIMIT

    providers = [
        ("API-Football", "api_football_key_input", "API_FOOTBALL_KEY", "Составы, травмы, судьи"),
        ("SStats.net", "sstats_api_key_input", "SSTATS_API_KEY", "Расписание, коэффициенты и контекст Flashscore"),
        ("football-data.org", "fdorg_token_input", "FDORG_TOKEN", "Результаты и архив"),
        ("Football API xG", "footballapi_key_input", "FOOTBALLAPI_KEY", "xG в пределах покрытия провайдера"),
        ("LLM", "llm_api_key_input", "LLM_API_KEY", "Независимый текстовый анализ"),
    ]
    for start in range(0, len(providers), 2):
        cols = st.columns(2)
        for col, item in zip(cols, providers[start:start+2]):
            name, session_key, env_key, purpose = item
            configured = bool(st.session_state.get(session_key) or os.environ.get(env_key))
            with col.container(border=True):
                st.markdown(f"**{name}**")
                st.markdown(("🟢 Ключ задан" if configured else "⚪ Ключ не задан"))
                st.caption(purpose)
    st.subheader("Дневные лимиты и использование")
    try:
        from storage import usage
        rows = [
            {"Сервис": "LLM", "Остаток": usage.llm_remaining(), "Лимит": LLM_DAILY_LIMIT},
            {"Сервис": "Odds API", "Остаток": usage.odds_remaining(), "Лимит": ODDS_LIMIT_DAILY},
            {"Сервис": "football-data.org", "Остаток": usage.fdorg_remaining(), "Лимит": FOOTBALL_DATA_ORG_DAILY_LIMIT},
            {"Сервис": "Автопроверка результатов", "Остаток": usage.settle_remaining(), "Лимит": 999},
        ]
        st.dataframe(rows, width="stretch", hide_index=True)
    except Exception as exc:
        st.warning(f"Счётчики локального хранилища недоступны: {type(exc).__name__}")
    budget_path = Path(DISK_CACHE_DIR) / "api_football" / "daily_budget.json"
    budget = {}
    try:
        budget = json.loads(budget_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        pass
    api_limit = int(os.environ.get("API_FOOTBALL_DAILY_LIMIT", "100") or 100)
    api_reserve = int(os.environ.get("API_FOOTBALL_DAILY_RESERVE", "10") or 10)
    used = int(budget.get("used", 0) or 0) if budget.get("date") == datetime.now(timezone.utc).date().isoformat() else 0
    st.markdown("**API-Football quota**")
    q1, q2, q3 = st.columns(3)
    q1.metric("Использовано сегодня", used)
    q2.metric("Лимит", api_limit)
    q3.metric("Доступно с учётом резерва", max(0, api_limit - api_reserve - used))
    st.caption("API-ключи не отображаются и не передаются в этот экран. Для реальной проверки доступности используй кнопки проверки в боковой панели.")
