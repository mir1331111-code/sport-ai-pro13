from __future__ import annotations

import sqlite3
from datetime import datetime
from functools import partial as bind

import streamlit as st

from config import DB_FILE, DEFAULT_SCAN_HORIZON_DAYS, MAX_SCAN_HORIZON_DAYS
from data.context_history import parse_context_csv
from data.fixture_merge import enforce_sstats_market_card, is_sstats_market_source
from data.fixture_time import app_timezone, fixture_kickoff_local
from data.history_import import parse_historical_matches_csv
from data.sources import parse_date
from model.context_model import walk_forward_context_ablation
from model.independent_forecasts import parse_llm_probabilities
from model.prematch_refresh import active_value_cards
from model.scan_ledger import COMPLETED_SCAN_DETAILS_LIMIT, ScanLedger
from storage import maintenance, usage, user_datasets
from storage.scan_state import load_scan_schedule_snapshot
from ui.tabs.scan_helpers import (
    _backup_imported_archive,
    _download_saved_dataset,
    _merge_sstats_historical_rows,
    _scan_snapshot_metadata,
    _show_schedule_preview,
)
from ui.tabs.scan_manual import _print_log
from ui.tabs.scan_results import render_results


def render_controls(min_prob, kelly_frac, matrix_n, min_edge, run_scan):
    D = st.session_state.data
    # Read only small archive metadata during rendering; the verified rows
    # are loaded only for a scan, explicit export or ablation.
    dataset_meta = {}
    for dataset_key in ("custom_historical_match_rows", "historical_context_rows"):
        try:
            dataset_meta[dataset_key] = user_datasets.user_dataset_metadata(dataset_key)
        except Exception as dataset_exc:
            dataset_meta[dataset_key] = {"row_count": 0}
            st.warning(f"Не удалось прочитать метаданные архива {dataset_key}: "
                       f"{type(dataset_exc).__name__}. Локальная база не изменена.")
    # If a legacy app-state snapshot has no cards, recover the latest scan from
    # the durable SQLite card ledger before presenting an empty scanner.
    if not D.get("cards") and not D.get("scan_meta") and not D.get("scan_failure"):
        try:
            recovered_cards = ScanLedger(DB_FILE).latest_cards(prefer_completed=True)
            if recovered_cards:
                D["cards"] = recovered_cards
                D["report"] = list(D.get("report") or []) + [
                    f"♻️ Восстановлено из SQLite {len(recovered_cards)} карточек последнего сохранённого скана."
                ]
                st.session_state.data = D
                usage.set_local_data(D)
                st.success(
                    f"История восстановлена: {len(recovered_cards)} матчей из постоянного SQLite-архива."
                )
        except Exception as restore_exc:
            st.warning(
                "Не удалось восстановить карточки из реестра сканирований: "
                f"{type(restore_exc).__name__}."
            )

    # Existing saved cards may outlive an odds provider configuration. Strip any
    # legacy non-SStats prices before they can be shown or treated as real quotes.
    saved_cards = D.get("cards") or []
    cleaned_cards = [
        enforce_sstats_market_card(card)
        for card in saved_cards if isinstance(card, dict)
    ]
    if cleaned_cards != saved_cards:
        D["cards"] = cleaned_cards
        st.session_state.data = D
        usage.set_local_data(D)
    # Keep the saved scan intact so it can still be opened from the archive.
    previous_cards = cleaned_cards
    last_scan_meta = D.get("scan_meta") if isinstance(D.get("scan_meta"), dict) else {}
    archive_view = bool(last_scan_meta.get("restored_from_scan_ledger"))
    now = datetime.now(app_timezone())
    if archive_view:
        visible_cards = previous_cards
    else:
        visible_cards = []
        for card in previous_cards:
            kickoff = fixture_kickoff_local(card, timezone_name=getattr(now.tzinfo, "key", None))
            if kickoff is not None:
                if kickoff > now:
                    visible_cards.append(card)
            else:
                day = parse_date(card.get("date_iso") or card.get("date") or card.get("Date"))
                if day is not None and day.date() > now.date():
                    visible_cards.append(card)
    if visible_cards and not archive_view:
        visible_cards = active_value_cards(visible_cards, now, DB_FILE)
    priced_count = sum(
        bool(c.get("market_odds")) and is_sstats_market_source(c.get("odds_source"))
        for c in visible_cards
    )
    qualified_count = sum(
        bool(c.get("best") is not None
             and is_sstats_market_source(c.get("best_odds_source"))
             and (c.get("verdict") or {}).get("real_odds")
             and (c.get("verdict") or {}).get("value_passed"))
        for c in visible_cards
    )
    model_forecast_count = 0
    ai_forecast_count = 0
    for card in visible_cards:
        try:
            probabilities = [float(card.get(key)) for key in ("p1", "px", "p2")]
            if (
                all(0 <= probability <= 1 for probability in probabilities)
                and 0.90 <= sum(probabilities) <= 1.10
            ):
                model_forecast_count += 1
        except (TypeError, ValueError):
            pass
        if parse_llm_probabilities(card.get("llm_opinion") or "") is not None:
            ai_forecast_count += 1
    pending_count = sum(1 for b in (D.get("bets") or []) if b.get("status") == "pending")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Матчи в архиве скана" if archive_view else "Предстоящие с прогнозом",
        len(visible_cards),
    )
    k2.metric("Прогнозы 1X2", model_forecast_count)
    k3.metric("Прогнозы ИИ", ai_forecast_count)
    k4.metric("С реальными кэфами", priced_count)
    k5.metric("Value-проходы", qualified_count)
    k6.metric("Открытые ставки", pending_count)

    scan_failure = D.get("scan_failure")
    if isinstance(scan_failure, dict):
        st.error(str(scan_failure.get("message") or "Сканирование прервано."))
        if not scan_failure.get("recovered_cards"):
            if visible_cards:
                st.info("Новые карточки не восстановлены. Показаны доступные карточки предыдущего скана.")
            elif previous_cards:
                st.info("Новые карточки не восстановлены. Предыдущий скан сохранён в архиве.")
            else:
                st.info("Новые карточки не восстановлены; сохранённых результатов пока нет.")

    if last_scan_meta:
        last_horizon = max(1, int(last_scan_meta.get("horizon_days") or 1))
        last_from = str(last_scan_meta.get("date_from") or "—")
        last_to = str(last_scan_meta.get("date_to_inclusive") or last_from)
        last_analysed = int(last_scan_meta.get("analysed_matches") or 0)
        last_status = str(last_scan_meta.get("status") or "completed")
        if last_scan_meta.get("partial_run") or last_status in {"running", "failed", "partial"}:
            st.warning(
                f"Последний запуск прерван: {last_horizon} дн. "
                f"({last_from} — {last_to}); в SQLite сохранено "
                f"{len(D.get('cards') or [])} частичных карточек. "
                "Показаны сохранённые результаты этого запуска, а не старый успешный скан."
            )
        else:
            st.caption(
                f"Последний завершённый скан: {last_horizon} календарн. дн. "
                f"({last_from} — {last_to}) · в окне проанализировано {last_analysed} матчей. "
                "Изменение ползунка применяется только к следующему запуску; "
                "сохранённые карточки предыдущего скана не меняются."
            )
    else:
        st.caption(
            "Ползунок задаёт горизонт следующего сканирования. "
            "Сохранённые результаты обновятся только после нажатия «Запустить сканирование»."
        )

    with st.container(border=True, key="mc_scan_controls"):
        c1, c2 = st.columns([1.25, 1], vertical_alignment="bottom", gap="medium")
        days = c1.slider(
            "Горизонт матчей", 1, MAX_SCAN_HORIZON_DAYS, DEFAULT_SCAN_HORIZON_DAYS,
            key="scanner_horizon_days_v6",
            help="Календарные дни в часовом поясе приложения, включая сегодня. "
                 "Выбранный период применяется и к загрузке, и к анализу."
        )
        scan = c2.button("⚡ Запустить сканирование", type="primary",
                         width="stretch",
                         disabled=st.session_state.get("_scan_in_progress", False))
    dashboard_auto_start = bool(
        st.session_state.pop("_scanner_autostart_next", False)
    )
    scan = scan or (
        dashboard_auto_start
        and not st.session_state.get("_scan_in_progress", False)
    )

    schedule_preview = st.empty()
    if not scan:
        try:
            recent_schedule = load_scan_schedule_snapshot()
            _show_schedule_preview(
                schedule_preview, recent_schedule,
                results_run_id=(last_scan_meta.get("scan_run_id")
                                if previous_cards and last_scan_meta.get("status") == "completed" else None),
            )
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            _print_log(f"Расписание не восстановлено: {type(exc).__name__}.")

    with st.expander("📚 Данные контекста и исторические архивы", expanded=False):
        st.caption(
            "Коэффициенты автоматического сканирования поступают только из SStats. "
            "Резервные расписания не поставляют котировки."
        )
        st.markdown("**Последние попытки запуска (включая без карточек)**")
        try:
            for attempt in ScanLedger(DB_FILE).recent_attempts():
                stamp = str(attempt["started_at"])
                try:
                    parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                    if parsed.tzinfo is not None:
                        stamp = parsed.astimezone(app_timezone()).isoformat(timespec="seconds")
                except ValueError:
                    pass
                state = {"running": "запущен, завершение не подтверждено",
                         "completed": "завершён", "failed": "ошибка",
                         "partial": "прерван"}.get(attempt["status"], attempt["status"])
                st.caption(f"{stamp} · {state} · анализ: {attempt['analysed_matches']} · "
                           f"карточек в архиве: {attempt['saved_card_count']} · "
                           f"горизонт {attempt['horizon_days']} дн.")
        except (OSError, sqlite3.Error):
            st.caption("Журнал попыток временно недоступен.")
        st.markdown("**Сохранённые сканы**")
        st.caption(
            f"Подробности хранятся для {COMPLETED_SCAN_DETAILS_LIMIT} последних завершённых сканов. "
            "Прогнозы и результаты доступны в журнале."
        )
        try:
            recent_runs = ScanLedger(DB_FILE).recoverable_runs()
            if recent_runs:
                run_choices = {
                    str(run["scan_run_id"]): run
                    for run in recent_runs if run.get("scan_run_id")
                }
                for run in recent_runs:
                    state = str(run.get("status") or "unknown")
                    state_label = {
                        "completed": "завершён",
                        "running": "прерван / выполняется",
                        "partial": "прерван, карточки сохранены",
                        "failed": "прерван с ошибкой",
                    }.get(state, state)
                    st.caption(
                        f"{str(run.get('started_at') or '')[:19]} · {state_label} · "
                        f"{int(run.get('saved_card_count') or 0)} сохранённых матчей · "
                        f"горизонт {int(run.get('horizon_days') or 0)} дн."
                    )
                if run_choices:
                    selected_run_id = st.selectbox(
                        "Выбери сохранённый скан для восстановления",
                        list(run_choices),
                        format_func=lambda run_id: (
                            f"{str(run_choices[run_id].get('started_at') or '')[:19]} · "
                            f"{int(run_choices[run_id].get('saved_card_count') or 0)} матчей · "
                            f"{run_id[:12]}"
                        ),
                        key="scanner_saved_run_restore_select",
                    )
                    if st.button(
                        "♻️ Восстановить матчи выбранного скана",
                        key="scanner_restore_saved_run",
                        width="stretch",
                    ):
                        restored_cards = ScanLedger(DB_FILE).cards_for_run(selected_run_id)
                        selected_run = run_choices[selected_run_id]
                        if restored_cards:
                            restored_data = dict(st.session_state.get("data") or D)
                            restored_data["cards"] = restored_cards
                            restored_data["report"] = list(selected_run.get("report") or [])
                            restored_data["scan_meta"] = {
                                **_scan_snapshot_metadata(selected_run, len(restored_cards)),
                                "restored_from_scan_ledger": True,
                            }
                            restored_data.pop("scan_failure", None)
                            st.session_state.data = restored_data
                            usage.set_local_data(restored_data)
                            st.success(
                                f"Восстановлено {len(restored_cards)} матчей из скана "
                                f"{selected_run_id[:12]}."
                            )
                            st.rerun()
                        else:
                            st.warning("В выбранном скане нет сохранённых карточек.")
            else:
                st.caption("Сканирований в постоянном архиве пока нет.")
        except Exception as archive_exc:
            st.warning(f"Архив сканирований недоступен: {type(archive_exc).__name__}.")

        st.caption(
            "Обычный скан использует готовую модель. Если модели в кэше нет, "
            "сезонная история нужна для первоначального обучения. "
            "Историю команд текущих лиг можно обновить отдельно "
            "без запуска тяжёлого market benchmark. Полная рыночная проверка — отдельная операция."
        )
        if st.button(
            "📚 Обновить историю команд текущих лиг (без долгой проверки рынка)",
            key="scanner_team_history_refresh",
            width="stretch",
            help=(
                "Загрузит до 5 лет завершённых матчей SStats только для соревнований "
                "из следующего расписания, сохранит их в SQLite и переобучит базовую модель. "
                "Не запускает walk-forward benchmark по 25 тысячам матчей. "
                "Value-допуск останется закрытым до отдельной полной рыночной проверки."
            ),
        ):
            st.session_state["_scanner_team_history_refresh_next"] = True
        if st.session_state.get("_scanner_team_history_refresh_next"):
            st.info(
                "Обновление истории команд поставлено в очередь. Нажми «Запустить сканирование». "
                "Архив будет сохранён в SQLite и попадёт в зашифрованную резервную копию."
            )
        if st.button(
            "🔄 Полное обновление архивов + market benchmark (долго)",
            key="scanner_force_history_refresh",
            width="stretch",
            help=(
                "Перечитает сезонные источники, обновит SStats и xG, обучит модель "
                "и пересчитает полный walk-forward market benchmark. Используй только "
                "когда нужно заново проверить допуск рынков к Value."
            ),
        ):
            st.session_state["_scanner_force_history_refresh_next"] = True
        if st.session_state.get("_scanner_force_history_refresh_next"):
            st.warning(
                "Полная рыночная проверка поставлена в очередь. Она может быть долгой; "
                "обычные обновления расписания её не запускают."
            )

        st.markdown("**Контекст матча · SStats + исторический CSV**")
        st.caption("Составы, травмы и судьи запрашиваются через SStats для тех матчей, где поставщик отдаёт подтверждённые данные.")
        context_csv_file = st.file_uploader(
            "Исторический архив составов/судей (.csv)",
            type=["csv"],
            key="scanner_context_history_csv",
            help="Нужны fixture_id, home_team, away_team, kickoff_at и observed_at до начала матча. Для проверки модели также нужен settled_at — момент подтверждения результата.",
        )
        st.download_button(
            "⬇️ Скачать шаблон контекстного CSV",
            data=(
                "fixture_id,home_team,away_team,kickoff_at,observed_at,is_confirmed,"
                "lineup_is_confirmed,referee_is_confirmed,injuries_is_confirmed,"
                "source_reliability,lineup_source_reliability,referee_source_reliability,"
                "injuries_source_reliability,data_source,lineup_strength_home,lineup_strength_away,"
                "key_players_missing_home,key_players_missing_away,referee_id,"
                "referee_yellow_mean,referee_yellow_variance,corners_home_trailing_mean,"
                "corners_away_trailing_mean,corners_home_level_mean,corners_away_level_mean,"
                "opponent_corner_style_home,opponent_corner_style_away,"
                "base_p_home,base_p_draw,base_p_away,result,settled_at\n"
            ),
            file_name="neuro_bet_context_history_template.csv",
            mime="text/csv",
        )
        if context_csv_file is not None:
            try:
                context_payload = parse_context_csv(context_csv_file.getvalue())
                if context_payload["rows"]:
                    saved_context = user_datasets.merge_user_dataset(
                        "historical_context_rows", context_payload["rows"],
                    )
                    dataset_meta["historical_context_rows"] = saved_context
                    st.session_state.pop("_historical_context_rows", None)
                    backup_context = (
                        _backup_imported_archive("historical_context_rows")
                        if saved_context["added_rows"] or saved_context["enriched_rows"]
                        else {"ok": False, "state": "unchanged"}
                    )
                    persistence_note = (
                        f"; всего в SQLite: {saved_context['row_count']} снимков "
                        f"(новых {saved_context['added_rows']}, дополнено {saved_context['enriched_rows']}, "
                        f"дубликатов {saved_context['duplicate_rows']}, конфликтов {saved_context['conflicts']})"
                    )
                    if backup_context.get("state") == "pending":
                        persistence_note += "; резервное копирование запрошено"
                    elif backup_context.get("state") == "not_configured":
                        persistence_note += "; удалённая копия не настроена"
                    elif backup_context.get("state") != "unchanged":
                        persistence_note += "; ⚠️ удалённая копия не обновилась"
                else:
                    persistence_note = "; прежний сохранённый архив оставлен без изменений"
                st.success(
                    f"Контекстный архив: принято {context_payload['accepted']} строк, "
                    f"отклонено {len(context_payload['rejected'])} "
                    f"(post-kickoff данные исключены){persistence_note}."
                )
                if context_payload["rejected"]:
                    st.caption("Причины отклонения: " + "; ".join(
                        str(item.get("reason")) for item in context_payload["rejected"][:5]
                    ))
            except Exception as exc:
                st.error(
                    "Контекстный CSV не удалось проверить или сохранить: "
                    + f"{type(exc).__name__}: {str(exc)[:160]}"
                )
        context_count = int(dataset_meta["historical_context_rows"].get("row_count") or 0)
        if context_count:
            st.caption(
                f"Постоянно сохранённый контекстный архив: {context_count} строк."
            )
            st.download_button(
                "⬇️ Скачать сохранённый контекстный архив",
                data=bind(_download_saved_dataset, "historical_context_rows"),
                on_click="ignore",
                file_name="neuro_bet_context_history_saved.csv",
                mime="text/csv",
                key="download_saved_context_history",
            )

        historical_match_file = st.file_uploader(
            "Архив исторических матчей для женских лиг / сборных (.csv)",
            type=["csv"],
            key="scanner_historical_match_csv",
            help=(
                "Обязательные колонки: Date, HomeTeam, AwayTeam, FTHG, FTAG, Div. "
                "Для женщин/сборных используйте отдельные коды, например W_E0, W_SP1, "
                "NT_EURO, NT_WC. Не загружайте odds/будущие результаты."
            ),
        )
        st.download_button(
            "⬇️ Скачать шаблон архива исторических матчей",
            data=(
                "Date,HomeTeam,AwayTeam,FTHG,FTAG,Div,League,HTHG,HTAG,HTHC,HTAC,"
                "HC,AC,HY,AY,HR,AR,Referee,HxG,AxG\\n"
                "2025-04-01,Home, Away,2,1,W_E0,Women's league,1,0,3,2,7,4,2,1,0,0,Referee Name,1.4,0.8\\n"
            ),
            file_name="neuro_bet_historical_matches_template.csv",
            mime="text/csv",
        )
        if historical_match_file is not None:
            try:
                history_payload = parse_historical_matches_csv(
                    historical_match_file.getvalue()
                )
                if history_payload["rows"]:
                    saved_history = user_datasets.merge_user_dataset(
                        "custom_historical_match_rows", history_payload["rows"],
                    )
                    dataset_meta["custom_historical_match_rows"] = saved_history
                    if (
                        st.session_state.get("_custom_historical_match_sha256")
                        != saved_history["sha256"]
                    ):
                        st.session_state["_scanner_team_history_refresh_next"] = True
                        st.session_state["_custom_historical_match_sha256"] = saved_history["sha256"]
                    backup_history = (
                        _backup_imported_archive("custom_historical_match_rows")
                        if saved_history["added_rows"] or saved_history["enriched_rows"]
                        else {"ok": False, "state": "unchanged"}
                    )
                    persistence_note = (
                        f"; в SQLite теперь {saved_history['row_count']} матчей "
                        f"(новых {saved_history['added_rows']}, дополнено {saved_history['enriched_rows']}, "
                        f"дубликатов {saved_history['duplicate_rows']}, конфликтов {saved_history['conflicts']})"
                    )
                    if backup_history.get("state") == "pending":
                        persistence_note += "; резервное копирование запрошено"
                    elif backup_history.get("state") == "not_configured":
                        persistence_note += "; удалённая копия не настроена"
                    elif backup_history.get("state") != "unchanged":
                        persistence_note += "; ⚠️ удалённая копия не обновилась"
                else:
                    persistence_note = "; прежний сохранённый архив оставлен без изменений"
                st.success(
                    f"Исторический архив: принято {history_payload['accepted']} матчей "
                    f"из {len(history_payload['divisions'])} соревнований; "
                    f"отклонено {len(history_payload['rejected'])}{persistence_note}."
                )
                st.caption(
                    "Коды: " + ", ".join(history_payload["divisions"])
                    + ". Эти соревнования обучают Base-модель отдельно и пока не проходят "
                    "Value-валидацию крупных лиг."
                )
            except Exception as exc:
                st.error(
                    "Архив исторических матчей не удалось проверить или сохранить: "
                    + f"{type(exc).__name__}: {str(exc)[:160]}"
                )
        history_count = int(dataset_meta["custom_historical_match_rows"].get("row_count") or 0)
        if history_count:
            st.caption(
                f"Постоянно сохранённый архив обучения: {history_count} матчей."
            )
            st.download_button(
                "⬇️ Скачать сохранённый архив женских лиг / сборных",
                data=bind(_download_saved_dataset, "custom_historical_match_rows"),
                on_click="ignore",
                file_name="neuro_bet_historical_matches_saved.csv",
                mime="text/csv",
                key="download_saved_custom_history",
            )

        if st.button(
            "🧪 Проверить Base vs Context (walk-forward ablation)",
            key="scanner_context_ablation",
            disabled=not context_count,
        ):
            try:
                historical_context_rows = user_datasets.load_user_dataset("historical_context_rows")
                report = walk_forward_context_ablation(
                    historical_context_rows, min_train=200, min_validation=500
                )
                st.session_state["_context_ablation_report"] = report
                st.session_state["_context_blender"] = report.get("promoted_model") or {}
            except Exception as exc:
                st.error(f"Контекстный архив не прочитан: {type(exc).__name__}.")
        context_report = st.session_state.get("_context_ablation_report") or {}
        if context_report:
            delta = context_report.get("delta_context_minus_base") or {}
            st.caption(
                f"Доступно матчей с временем подтверждения FT · {context_report['training_rows']} · "
                f"Проверено после обучения · {context_report['n']}."
            )
            if context_report["n"]:
                st.caption(
                    f"Точность 1X2 {context_report['base']['accuracy']:.1%} → "
                    f"{context_report['context']['accuracy']:.1%} · "
                    f"Δ Brier {delta['brier']:+.4f} · Δ Log Loss {delta['log_loss']:+.4f}."
                )
            if (context_report.get("promoted_model") or {}).get("walk_forward_validated"):
                st.success("Контекстная модель прошла порог абляции и может использоваться при наличии всех live-признаков.")
            else:
                st.warning("Для допуска нужны 500 проверочных матчей, улучшение Brier и Log Loss и сохранение точности 1X2.")
    with st.expander("⚙️ Настройки сканера", expanded=False):
        st.caption("Дополнительные параметры скрыты, чтобы не перегружать основной экран.")
        source_col, portfolio_col = st.columns(2)
        with portfolio_col:
            auto_add = st.checkbox(
                "Автодобавление в виртуальный портфель",
                value=False,
                key="scanner_auto_add_qualified_v4",
                help="Добавляются только прогнозы с реальными коэффициентами, прошедшие value-фильтры. Реальные ставки не размещаются.",
            )
    auto_add = not dashboard_auto_start and st.session_state.get("scanner_auto_add_qualified_v4", False)

    if not scan:
        return render_results(D, visible_cards, min_prob, kelly_frac, min_edge)

    if not maintenance.scan_lock.acquire(blocking=False):
        st.warning("Скан уже идёт в другой вкладке. Дождитесь его завершения.")
        return
    try:
        try:
            custom_historical_rows = user_datasets.load_user_dataset("custom_historical_match_rows")
            pending = st.session_state.get("_custom_historical_match_rows") or []
            if pending:
                # The durable archive wins conflicts, including final scores.
                custom_historical_rows, _ = _merge_sstats_historical_rows(custom_historical_rows, pending)
            del pending
        except Exception as exc:
            st.error(f"Архив не прочитан: {type(exc).__name__}. Скан остановлен, база не изменена.")
            return
        run_scan(D, days, min_prob, kelly_frac, matrix_n, min_edge, auto_add, schedule_preview, custom_historical_rows)
    finally:
        maintenance.scan_lock.release()
