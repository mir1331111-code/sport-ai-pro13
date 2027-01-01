"""Public aggregate results for frozen trials and sanitized quote diagnostics."""

from datetime import timedelta

import streamlit as st

from model import paper_edge as edge

REASONS = {
    "no_fixture": "Нет ID матча в скане",
    "ambiguous": "Несколько ID матча",
    "wrong_fixture": "Другой матч",
    "expired": "Окно закрылось",
    "no_timestamp": "Нет времени цены",
    "invalid_timestamp": "Некорректное время",
    "cached": "Старый кеш",
    "stale": "Цена устарела или не прошла проверку времени",
    "wrong_book": "Нет цены того же букмекера",
    "queue": "Лимит цикла",
    "blocked": "Пауза провайдера",
    "changed": "Запись изменилась",
    "empty": "Пустая линия",
    "unavailable": "Нет ответа",
    "no_full_time_market": "Нет рынка 1X2",
    "incomplete": "Неполная линия",
    "provider_error": "Ошибка источника",
    "saved": "Цена не прошла проверку",
    "HTTP 429": "Лимит SStats",
    "HTTP 401": "Ошибка ключа",
    "HTTP 403": "Нет доступа",
}


def missing(row, minutes, now):
    if minutes in row.get("checkpoints", {}):
        return None
    end = row["kickoff"] - timedelta(minutes=minutes - 5)
    if row["recorded"] >= end:
        return "Решение после окна"
    if now < end:
        return None
    check = row.get("price_checks", {}).get(minutes)
    if not check:
        return "Нет записи о проверке"
    reason, count = check
    return f"{REASONS.get(reason, 'Ошибка ответа')} · запросов {count}"


def pct(value):
    return "—" if value is None else f"{value:+.2%}"


def render(entries, now):
    selected = [r for r in entries if r["reason"] == "selected"]
    trial = [r for r in selected if edge.accepted(r)]
    sample = edge.performance(trial)
    with st.expander("Эксперимент EV+ · прибыль и сравнение с фаворитом"):
        st.caption(
            "EV+ v1 · только новые решения основного отбора с вероятностью × коэффициентом выше 1. "
            "Цена и выбор заморожены. Одна условная единица на матч. Портфель не меняется."
        )
        st.write(
            f"Прошли EV+ · {len(trial)} из {sum(r.get('edge_trial', {}).get('version') == edge.VERSION for r in selected)} "
            f"новых отобранных · подтверждено {sample['n']} · ROI {pct(sample['roi'])}"
        )
        if trial:
            st.dataframe(
                [
                    {
                        "Матч": r["match"],
                        "Дата": r["kickoff"]
                        .astimezone(now.tzinfo)
                        .strftime("%d.%m %H:%M"),
                        "Исход": {"H": "П1", "D": "X", "A": "П2"}[r["pick"]],
                        "Коэф.": r["odds"][r["pick"]],
                        "EV": pct(r["edge_trial"]["ev"]),
                        "Букмекер": r["bookmaker"],
                        "Итог, ед.": edge.performance([r])["units"],
                    }
                    for r in reversed(trial)
                ],
                hide_index=True,
                width="stretch",
            )
        st.caption(
            "Фаворит — исход с минимальным коэффициентом того же букмекера при записи. "
            "Обе стратегии сравниваются на одних и тех же подтверждённых матчах. "
            "При равенстве цен порядок П1, X, П2. Малые группы ненадёжны."
        )
        scope = st.radio(
            "Выборка",
            ["Основной отбор", "EV+ v1", "Все решения"],
            horizontal=True,
            key="edge_scope",
        )
        rows = {"Основной отбор": selected, "EV+ v1": trial, "Все решения": entries}[
            scope
        ]
        key = st.radio(
            "Разбивка",
            ["Коэффициент", "Лига", "Букмекер"],
            horizontal=True,
            key="edge_dimension",
        )
        dimension = {"Коэффициент": "odds", "Лига": "league", "Букмекер": "bookmaker"}[
            key
        ]
        results = []
        if edge.performance(rows)["n"]:
            for name, a, b in [
                (
                    "Всего",
                    edge.performance(rows),
                    edge.performance(rows, benchmark=True),
                ),
                *edge.groups(rows, dimension),
            ]:
                results.append(
                    {
                        key: name,
                        "Матчей": a["n"],
                        "Верно": a["hits"],
                        "Точность": f"{a['accuracy']:.1%}",
                        "Итог, ед.": a["units"],
                        "ROI": pct(a["roi"]),
                        "Верно у фаворита": b["hits"],
                        "ROI фаворита": pct(b["roi"]),
                        "Разница, п.п.": round((a["roi"] - b["roi"]) * 100, 2),
                    }
                )
            st.dataframe(results, hide_index=True, width="stretch")
        else:
            st.caption("Пока нет подтверждённых результатов в этой выборке.")
    with st.expander("Пропуски цен перед матчем · CLV"):
        st.caption(
            "Последняя причина для каждого закрытого окна. Прочерк означает, что цена есть или окно ещё открыто. "
            "У старых матчей причины могли не записываться."
        )
        gaps = []
        for row in reversed(selected):
            cells = {f"−{m} мин": missing(row, m, now) for m in (5, 15, 30, 60)}
            if any(cells.values()):
                gaps.append(
                    {
                        "Матч": row["match"],
                        "Начало": row["kickoff"]
                        .astimezone(now.tzinfo)
                        .strftime("%d.%m %H:%M"),
                        **{k: v or "—" for k, v in cells.items()},
                    }
                )
        if gaps:
            st.dataframe(gaps, hide_index=True, width="stretch")
        else:
            st.caption("Нет пропусков в закрытых окнах.")
