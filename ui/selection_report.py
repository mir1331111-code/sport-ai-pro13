"""The experimental selection is deliberately separate from actionable recommendations."""
from datetime import timedelta

import streamlit as st

from config import BEST_BOARD_MIN_ODDS
from model.consensus_selection import MIN_PROBABILITY, favorite, scores
from model.forecast_quality import verified_results
from model.independent_forecasts import _observed_time, _valid_probabilities

PICKS = {"H": "П1", "D": "X", "A": "П2"}
REASONS = {"selected": "Отобран", "probability": "Ниже 65%", "spread": "Разброс цен",
           "agreement": "Нет согласия", "movement": "Линия против"}
METHODS = {"base": "Базовая модель", "calibrated": "После калибровки",
           "market": "Букмекеры без маржи", "blend": "Новый расчёт"}


BASE_GROUP = "База 65%+"


def confident_forecasts(fixtures, rows, now):
    """Use exactly the original probabilities scored in the verified baseline."""
    by_match = {}
    for row in rows:
        if not row.get("timing_verified") or row.get("result") or not row.get("fixture_id"):
            continue
        kickoff = _observed_time(row.get("kickoff_at"))
        if not kickoff or kickoff <= now:
            continue
        ready, saved = (_observed_time(row.get(k)) for k in ("forecast_at", "created_at"))
        if ready and saved and ready <= saved <= now:
            key = row["fixture_id"], kickoff
            if key not in by_match or by_match[key][0] > saved:
                by_match[key] = saved, ready, row
    selected = {}
    for key, fixture in fixtures.items():
        card = fixture["card"]
        identity = card.get("forecast_fixture_id") or card.get("fixture_id")
        frozen = by_match.get((identity, fixture["kickoff"]))
        if not frozen:
            continue
        _, ready, row = frozen
        probabilities = _valid_probabilities(row.get("probabilities"))
        if probabilities and max(probabilities.values()) >= MIN_PROBABILITY:
            selected[key] = {
                **fixture, "forecast": {PICKS[k]: probabilities[k] for k in PICKS},
                "market_only": False, "display_source": "base", "forecast_model_weight": None,
                "calculated_at": ready, "context_adjusted": False, "context_model_used": None,
                "model_for_audit": probabilities, "frozen_base": True,
            }
    return dict(sorted(selected.items(), key=lambda pair: -max(pair[1]["forecast"].values())))


def baseline_summary(rows, now):
    verified = list(verified_results(rows, now=now))
    strong = [r for r in verified if max(r["probabilities"].values()) >= MIN_PROBABILITY]
    if strong:
        hits = sum(favorite(r["probabilities"]) == r["result"] for r in strong)
        st.caption(f"Уверенность базовой модели от {MIN_PROBABILITY:.0%} · верно {hits} из {len(strong)} "
                   f"({hits / len(strong):.1%}) · охват {len(strong) / len(verified):.1%} завершённых матчей. "
                   "Включены прогнозы без коэффициентов.")


def _price(row):
    return row["odds"][row["pick"]]


def _ev(row):
    return row["blend"][row["pick"]] * _price(row) - 1


def _match(row, now):
    p = row["pick"]
    movement = row["movement"]
    return {
        "Начало": row["kickoff"].astimezone(now.tzinfo).strftime("%d.%m %H:%M"),
        "Матч": row["match"], "Отбор": REASONS[row["reason"]], "Исход": PICKS[p],
        "Вероятность": row["blend"][p], "Коэф. при записи": _price(row),
        "Ожидание": f"{_ev(row):+.2%}",
        "Честный кэф.": round(1 / row["blend"][p], 3),
        "Безубыточность": f"{1 / _price(row):.2%}",
        "CLV": f"{row['clv']:+.2%}" if "clv" in row else "—",
        **{f"−{m} мин": row.get("checkpoints", {}).get(m) for m in (60, 30, 15, 5)},
        "Время цены": "Поставщик" if row.get("provider") else "Только получение",
        "Букмекеры за": f"{row['votes']} из {row['books']}",
        "До решения": f"{movement['delta'][p] * 100:+.1f} п.п." if movement else "—",
        "База": row["base"][p], "Рынок": row["market"][p], "Ничья": row["blend"]["D"],
        "Букмекер": row["bookmaker"], "Лига": row["league"],
        "Записано": row["recorded"].astimezone(now.tzinfo).strftime("%d.%m %H:%M"),
        "FT": PICKS.get(row["result"], "—"),
        "Итог, ед.": ((_price(row) if row["result"] == p else 0) - 1) if row["result"] else None,
    }


def _comparison(entries):
    settled = [e for e in entries if e["result"]]
    if not settled:
        st.info("Результатов FT пока нет. После завершения матчей здесь появятся точность и доходность.")
        return
    selected = [e for e in settled if e["reason"] == "selected"]
    priced = [e for e in selected if _price(e) >= BEST_BOARD_MIN_ODDS]
    strong = [e for e in settled if max(e["base"].values()) >= MIN_PROBABILITY]
    rows = []
    for group, items, methods in (
        ("Вся проверка", settled, METHODS),
        ("Отобранные", selected, ("base", "market", "blend")),
        ("Ожидание > 0 · включая старые решения", [e for e in selected if _ev(e) > 0], ("blend",)),
        ("База от 65%", strong, ("base",)),
        (f"Отбор от {BEST_BOARD_MIN_ODDS:.2f}", priced, ("blend",)),
    ):
        for name in methods:
            m = scores(items, name)
            if m["n"]:
                rows.append({"Матчи": group, "Метод": METHODS[name], "Верно": f"{m['hits']}/{m['n']}",
                             "Точность": m["accuracy"], "ROI": m["roi"], "Итог, ед.": m["units"],
                             "Brier": m["brier"], "Brier ничьей": m["draw_brier"], "Log Loss": m["log_loss"]})
    st.caption(f"Отбор прошли {len(selected)} из {len(settled)} завершённых матчей "
               f"({len(selected)/len(settled):.1%}). С коэффициентом от {BEST_BOARD_MIN_ODDS:.2f} · {len(priced)}.")
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        **{k: st.column_config.NumberColumn(format="percent") for k in ("Точность", "ROI")},
        **{k: st.column_config.NumberColumn(format="%.4f") for k in ("Brier", "Brier ничьей", "Log Loss")},
        "Итог, ед.": st.column_config.NumberColumn(format="%.2f"),
    })
    st.caption("Каждый метод выбирает свой самый вероятный исход по одной и той же линии в момент записи. "
               "ROI рассчитан при одной условной единице на матч. Чем меньше Brier и Log Loss, тем точнее вероятности.")


def render(entries, now):
    active = [r for r in entries if r["kickoff"] > now]
    chosen = [r for r in active if r["reason"] == "selected"]
    completed = [r for r in entries if r["result"]]
    performance = scores((r for r in completed if r["reason"] == "selected"), "blend")
    st.subheader("Отбор 1X2 · проверка на новых матчах")
    st.caption("Первое решение за 24 часа до начала фиксируется один раз. Коэффициенты указаны на момент записи. "
               "Отбор не добавляет ставки в портфель.")
    left, middle, right = st.columns(3)
    left.metric("Отобрано на ближайшие сутки", f"{len(chosen)} из {len(active)}")
    n = performance["n"]
    middle.metric("Точность отбора", f"{performance['accuracy']:.1%} · {performance['hits']}/{n}" if n else "—")
    right.metric("Расчётный ROI отбора", f"{performance['roi']:+.1%}" if n else "—")
    pending = [r for r in entries if r["kickoff"] <= now and not r["result"]]
    late = [r for r in pending if now - r["kickoff"] >= timedelta(hours=4)]
    started = [r for r in entries if r["kickoff"] <= now and r["reason"] == "selected"]
    changes = [r["clv"] for r in started if "clv" in r]
    change = f"{sum(changes)/len(changes):+.2%}" if changes else "—"
    positive = [r for r in chosen if _ev(r) > 0]
    st.caption(f"Средний CLV {change} · покрытие {len(changes)} из {len(started)} начавшихся отобранных. "
               f"Ждём результат по всем решениям · {len(pending)} · свыше 4 часов {len(late)}. "
               f"Из предстоящих отобранных с положительным ожиданием {len(positive)} из {len(chosen)}.")
    st.caption(f"Время обновления от поставщика есть у {sum(bool(r.get('provider')) for r in entries)} "
               f"из {len(entries)} решений. Для остальных известно только время получения.")
    if late:
        st.warning(f"Матчей без подтверждённого FT спустя 4 часа после начала · {len(late)}. "
                   "Они остаются вне расчёта ROI до подтверждения результата.")
    from ui import paper_edge
    paper_edge.render(entries, now)
    with st.expander("Как читать цены и CLV"):
        st.write("Ожидание = вероятность × коэффициент при записи − 1. Это оценка модели. "
                 "Отдельная группа с ожиданием выше нуля не меняет отбор и портфель. "
                 "Честный коэффициент = 1 / вероятность. Безубыточность = 1 / коэффициент при записи.")
        st.write("До решения показано изменение вероятности без маржи. После решения запрашиваем цены "
                 "за 60, 30, 15 и 5 минут в течение каждого следующего пятиминутного окна. "
                 "CLV = коэффициент при записи / последний доступный коэффициент того же букмекера "
                 "за пять минут до старта − 1. Учитываются только начавшиеся матчи с датированной ценой. "
                 "Пропуски исключаются. Сбор работает, пока запущен сервер приложения.")
    group = st.radio("Показать", ("Отобранные", "Все решения", "В игре / ждём FT", "Завершённые",
                                  "Ожидание > 0"), horizontal=True,
                     key="trial_filter", label_visibility="collapsed")
    items = {"Отобранные": chosen, "Все решения": entries, "В игре / ждём FT": pending,
             "Ожидание > 0": positive, "Завершённые": completed[::-1]}[group]
    if items:
        st.dataframe([_match(r, now) for r in items], hide_index=True, width="stretch",
                     column_config={
                         **{k: st.column_config.NumberColumn(format="percent")
                            for k in ("Вероятность", "База", "Рынок", "Ничья")},
                         "Коэф. при записи": st.column_config.NumberColumn(format="%.2f"),
                         "Итог, ед.": st.column_config.NumberColumn(format="%.2f"),
                     })
    elif group == "Отобранные":
        st.info("Пока нет подходящих матчей. Причины пропуска видны в списке «Все решения».")
    elif group == "Все решения":
        st.info("Ждём матчи с базовым прогнозом и свежей линией минимум двух букмекеров.")
    else:
        st.info("В этой группе пока нет матчей.")
    st.markdown("**Сравнение на одних и тех же матчах**")
    _comparison(entries)
    with st.expander("Как работает отбор"):
        st.write("Модель отдельно оценивает ничью и вероятность победы хозяев при игре без ничьей. "
                 "Поправки для турнира учитывают только подтверждённые результаты до начала суток по UTC. "
                 "При малой выборке сильнее влияет общая статистика.")
        st.write("Итоговая вероятность складывается из 40% откалиброванной модели и 60% медианной оценки "
                 "букмекеров без маржи. Для отбора нужны вероятность от 65%, согласие модели и большинства "
                 "букмекеров и разброс вероятностей до 12 процентных пунктов.")
        st.write("Движение сравнивается по одним и тем же букмекерам на двух снимках с интервалом от 10 минут. "
                 "Падение вероятности на 2 процентных пункта и более при поддержке большинства исключает матч. "
                 "Прочерк означает, что сравнимой ранней линии нет. Время получения цены может отличаться "
                 "от времени её изменения букмекером.")


def historical_report(ledger, rows, entries):
    from model.consensus_selection import BASE, replay

    if not entries:
        return
    stop = min(e["recorded"] for e in entries)
    panel = st.expander("Архив до запуска · проверка на прошлых матчах",
                        key="trial_archive", on_change="rerun")
    if panel.open:
        with panel:
            raw = ledger.market_snapshot_rows(model_version=BASE)
            past = [r for r in replay(rows, raw, now=stop) if r["result"] and r["kickoff"] < stop]
            if not past:
                st.caption("Пока нет архивных матчей с подходящими линиями.")
                return
            first = min(r["recorded"] for r in past)
            st.caption(f"Пересчёт по датам с {first:%d.%m.%Y} до {stop:%d.%m.%Y %H:%M} UTC. "
                       f"Матчей с двумя сравнимыми снимками {sum(bool(r['movement']) for r in past)}. "
                       f"Время обновления поставщика известно для {sum(bool(r['provider']) for r in past)} "
                       f"из {len(past)} матчей. Для остальных проверено время получения. "
                       "В статистику новых прогнозов этот пересчёт не входит.")
            _comparison(past)
