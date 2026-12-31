from __future__ import annotations

import math
from datetime import timedelta

from betting.market_consensus import QUOTE_MAX_AGE
from betting.market_math import PRODUCTION_MODEL_WEIGHT, blend_probability
from data.fixture_time import app_timezone
from model.forecast_quality import (
    FAVORITE_RELIABILITY_MIN,
    favorite_bucket,
    match_league_reliability,
    verified_forecast,
)
from model.historical_match_stats import poisson_over_probability
from model.independent_forecasts import _observed_time, _valid_probabilities, structured_ai_probabilities
from model.prematch_selection import SELECTION_LABEL
from ui.tabs.dashboard_metrics import (
    OUTCOME_LABELS,
    OUTCOMES,
    _forecast_metrics,
    context_summary,
    esc,
    match_name,
    num,
)


def _board_ai_pick(card):
    probabilities = structured_ai_probabilities(card)
    if not probabilities:
        return None
    leader = max(OUTCOMES, key=probabilities.get)
    return OUTCOME_LABELS[leader], f"{probabilities[leader]:.1%}".replace(".", ",")

def _daily_model_accuracy(rows, now):
    """Count verified fixtures by local kickoff date over the last seven calendar days."""
    by_day = {now.date() - timedelta(days=offset): [0, 0] for offset in range(6, -1, -1)}
    seen = set()
    for row in rows:
        fixture_id = row.get("fixture_id")
        if not fixture_id or fixture_id in seen:
            continue
        verified = verified_forecast(row)
        if verified is None:
            continue
        probabilities, kickoff, _, settled = verified
        day = kickoff.astimezone(now.tzinfo).date()
        if day not in by_day or settled > now:
            continue
        seen.add(fixture_id)
        by_day[day][0] += int(max(OUTCOMES, key=probabilities.__getitem__) == row["result"])
        by_day[day][1] += 1
    return by_day


def _overview_metrics(rows, now, *, metrics=None):
    metrics = metrics or _forecast_metrics(rows, now=now)
    brier = metrics["brier"]
    loss = metrics["log_loss"]
    accuracy = metrics["accuracy"]
    delta = metrics["market_delta_brier"]
    items = (
        ("◎", "Точность модели 1X2", f"{accuracy:.1%}" if accuracy is not None else "—", ""),
        ("▤", "Прогнозов в журнале", f"{len(rows):,}".replace(",", " "), ""),
        ("✓", "С результатом FT", f'{metrics["n"]:,}'.replace(",", " "), ""),
        ("▥", "Brier", f"{brier:.3f}" if brier is not None else "—", ""),
        ("◫", "Log Loss", f"{loss:.3f}" if loss is not None else "—", ""),
        ("⇄", "Δ Brier к рынку", f"{delta:+.3f}" if delta is not None else "—",
         "mc-positive" if delta is not None and delta < 0 else ""),
    )
    cards = "<div class='mc-metrics'>" + "".join(
        f"<article><span aria-hidden='true'>{icon}</span><div><small>{label}</small>"
        f"<strong class='{tone}'>{value}</strong></div></article>"
        for icon, label, value, tone in items
    ) + "</div>"
    daily = _daily_model_accuracy(rows, now)
    trend = "<p class='mc-muted'>За последние 7 дней пока нет подтверждённых результатов 1X2.</p>"
    if any(count for _, count in daily.values()):
        bars = []
        for day, (hits, count) in daily.items():
            rate = hits / count if count else 0
            bars.append(
                f"<div class='mc-accuracy-day{' mc-accuracy-today' if day == now.date() else ''}'>"
                f"<b>{f'{rate:.0%}' if count else '—'}</b>"
                f"<span class='mc-accuracy-track' aria-hidden='true'><i style='--pct:{rate:.2%}'></i></span>"
                f"<time datetime='{day.isoformat()}'>{day:%d.%m}</time>"
                f"<small>{f'{hits}/{count}' if count else '—'}</small></div>"
            )
        trend = (
            "<p class='mc-muted'>Последние 7 дней · попадания / подтверждённые результаты 1X2</p>"
            f"<div class='mc-accuracy-chart'>{''.join(bars)}</div>"
        )
    return (
        "<div class='mc-performance-shell'>"
        "<section class='mc-performance' aria-labelledby='mc-performance-title'>"
        "<h2 id='mc-performance-title'>Статистика прогнозов <small>Базовая модель · за всё время</small></h2>"
        f"{cards}<details class='mc-performance-trend' open><summary>Точность по дням</summary>"
        f"{trend}</details></section></div>"
    )


def _overview_panel(area, title, body):
    return f"<section class='mc-panel mc-{area}'><h2>{title}</h2>{body}</section>"


def _overview_goals(card, home, away):
    home_mean, away_mean = num(card.get("lam_h")), num(card.get("lam_a"))
    if home_mean is None or away_mean is None or min(home_mean, away_mean) < 0:
        empty = "<p class='mc-muted'>Оценок голов пока нет.</p>"
        return _overview_panel("goals", "Ожидаемые голы", empty), _overview_panel("distribution", "Распределение голов", empty)
    max_mean = max(home_mean, away_mean, 1)
    bars = "".join(
        f"<div class='mc-goal-row'><span>{esc(team)}</span><b>{mean:.2f}</b></div>"
        f"<div class='mc-track'><i style='width:{mean / max_mean * 100:.2f}%'></i></div>"
        for team, mean in ((home, home_mean), (away, away_mean))
    )
    diff = home_mean - away_mean
    goals = _overview_panel(
        "goals", "Ожидаемые голы",
        bars + f"<div class='mc-goal-delta'><span>Разница</span><strong>{diff:+.2f}</strong></div>",
    )
    mean = home_mean + away_mean
    probabilities = [math.exp(-mean)]
    for goals_count in range(1, 5):
        probabilities.append(probabilities[-1] * mean / goals_count)
    tail = poisson_over_probability(mean, 4.5) if mean else 0
    probabilities.append(tail)
    distribution = "".join(
        f"<div title='{probability:.1%}'><span>{probability:.0%}</span>"
        f"<i style='--height:{probability / max(probabilities) * 55:.2f}px'></i>"
        f"<b>{label}</b></div>"
        for label, probability in zip(("0", "1", "2", "3", "4", "5+"), probabilities)
    )
    return goals, _overview_panel(
        "distribution", "Распределение голов",
        f"<div class='mc-bars' aria-label='Вероятность числа голов'>{distribution}</div>"
        f"<small class='mc-muted'>Пуассон · λ = {mean:.2f}</small>",
    )


def _overview_context(fixture):
    card = fixture["card"]
    api = card.get("api_context")
    if not isinstance(api, dict) or not api:
        api = card.get("deep_analysis_context")
    api = api if isinstance(api, dict) else {}
    summary = context_summary(card)
    referee = api.get("referee")
    referee = referee if isinstance(referee, dict) else {}
    injuries = api.get("injuries")
    injuries = injuries if isinstance(injuries, list) and api.get("injuries_is_confirmed") else []
    injuries = [*injuries, *(api.get("lineup_absences") or [])]
    absence_rows = []
    seen_players = set()
    for item in injuries:
        if not isinstance(item, dict) or not item.get("player_name"):
            continue
        name = str(item["player_name"])
        if name.casefold() in seen_players:
            continue
        seen_players.add(name.casefold())
        status = {"doubtful": "Под вопросом", "missing": "Отсутствует"}.get(item.get("type"))
        detail = " · ".join(str(part) for part in (status, item.get("reason") or item.get("team_name")) if part)
        absence_rows.append(f"<li><span>{esc(name)}</span><small>{esc(detail)}</small></li>")
    absent = "".join(absence_rows[:3])
    official = api.get("lineup") or {}
    predicted = api.get("predicted_lineup") or {}
    team_lineups = []
    source_names = {"sstats": "SStats", "sstats-flashscore": "Flashscore / SStats", "football-data.org": "football-data.org"}
    for side, label in (("home", "Хозяева"), ("away", "Гости")):
        confirmed = (official.get(side) or {}).get("confirmed")
        lineup = (official if confirmed else predicted).get(side) or {}
        names = lineup.get("starting_xi") or []
        if not names:
            continue
        source = source_names.get(lineup.get("source"), "")
        status = "Подтверждённый" if confirmed else "Ожидаемый"
        formation = f" · {esc(lineup['formation'])}" if lineup.get("formation") else ""
        stamp = _observed_time(lineup.get("source_updated_at") if not confirmed else lineup.get("timestamp"))
        source_label = f"{source} · {stamp.astimezone(app_timezone()):%d.%m %H:%M}" if source and stamp else source
        team_lineups.append(
            f"<details class='mc-lineup'><summary>{label} · {status} ({len(names)}){formation}</summary>"
            f"<p>{esc(', '.join(str(name) for name in names))}</p>"
            f"<p class='mc-muted'>{esc(source_label)}</p></details>"
        )
    quote_at = fixture.get("quote_at")
    quote_status = (
        quote_at.astimezone(fixture["kickoff"].tzinfo).strftime("%d.%m %H:%M")
        if quote_at else "Время неизвестно"
    ) if fixture["quotes"] else "Нет котировок"
    return _overview_panel(
        "context", "Данные матча",
        "<dl class='mc-list'>"
        f"<div><dt>Коэффициенты</dt><dd>{quote_status}</dd></div>"
        f"<div><dt>Стартовые составы</dt><dd>{'Подтверждены' if summary['xi'] else 'Нет подтверждения'}</dd></div>"
        f"<div><dt>Травмы</dt><dd>{'Есть сведения' if summary['injuries'] or absent else 'Нет сведений'}</dd></div>"
        f"<div><dt>Судья</dt><dd>{esc(referee.get('name') or 'Нет подтверждения') if summary['referee'] else 'Нет подтверждения'}</dd></div>"
        "</dl>"
        + "".join(team_lineups)
        + (f"<ul class='mc-absent'>{absent}</ul>" if absent else ""),
    )


def _overview_market(fixture):
    market, model, quotes = (fixture[key] for key in ("market", "model", "quotes"))
    shown_weight = fixture.get("forecast_model_weight")
    consensus = fixture.get("consensus")
    quote_age = fixture.get("quote_age")
    blend = None
    if market and model and not fixture["market_only"] and len(fixture.get("fresh_quote_picks", ())) == 3 and quote_age is not None and quote_age <= QUOTE_MAX_AGE:
        blend = fixture["forecast"] if shown_weight is not None else {
            pick: blend_probability(model[pick], market[pick]) for pick in market
        }
    bookmaker = quotes["П1"]["bookmaker"] if market else ""
    comparison_header = "<th title='Вероятность без маржи букмекера'>Рынок</th>" if market else ""
    if blend:
        comparison_header += "<th>Смесь</th>"
    if consensus:
        comparison_header += "<th title='Медиана вероятностей без маржи'>Консенсус</th>"
    rows = []
    for key, pick in OUTCOME_LABELS.items():
        quote = quotes.get(pick)
        odds = f"{quote['odds']:.2f}" if quote else "—"
        if quote and quote["bookmaker"] and not bookmaker:
            odds += f"<small>{esc(quote['bookmaker'])}</small>"
        market_cell = f"<td>{market[pick]:.1%}</td>" if market else ""
        blend_cell = f"<td><strong>{blend[pick]:.1%}</strong></td>" if blend else ""
        consensus_cell = f"<td>{consensus['probabilities'][key]:.1%}</td>" if consensus else ""
        rows.append(f"<tr><th scope='row'>{pick}</th><td>{odds}</td>{market_cell}{blend_cell}{consensus_cell}</tr>")
    note = f"<p class='mc-muted'>Линия {esc(bookmaker)} · SStats</p>" if bookmaker else ""
    if quotes:
        if quote_age is None:
            age_label = "Время получения линии неизвестно"
        else:
            minutes = int(quote_age.total_seconds() // 60)
            clock_label = "Сохранено SStats" if fixture.get("provider_time_verified") else "Получено приложением"
            age_label = f"{clock_label} {minutes} мин назад"
            if quote_age > QUOTE_MAX_AGE:
                age_label += " · снимок устарел"
        note += f"<p class='mc-muted'>{age_label}</p>"
    if consensus:
        spread = 100 * consensus["spread"]
        note += f"<p class='mc-muted'>Консенсус · букмекеров {consensus['books']} · разброс до {spread:.1f} п.п.</p>"
    if blend:
        weight = shown_weight if shown_weight is not None else PRODUCTION_MODEL_WEIGHT
        note += f"<p class='mc-muted'>Смесь · модель {weight:.0%} / рынок {1 - weight:.0%}</p>"
    body = (
        "<table class='mc-market-table'><thead><tr><th>Исход</th><th>Коэф.</th>"
        f"{comparison_header}</tr></thead><tbody>{''.join(rows)}</tbody></table>{note}"
        if quotes else _missing_market_quotes(fixture)
    )
    return _overview_panel("market", "Рынок 1X2", body)


def _missing_market_quotes(fixture):
    diagnostics = fixture.get("quote_diagnostics") or {}
    reason = diagnostics.get("reason")
    if not reason:
        reason = "Котировки на матч ещё не получены."
    body = f"<p class='mc-muted'>{esc(reason)}</p>"
    if diagnostics.get("status") != "partial":
        return body
    rows = []
    for book in diagnostics.get("quotes_by_bookmaker") or []:
        if not isinstance(book, dict) or not book.get("bookmaker") or book["bookmaker"] == "Букмекер не указан":
            continue
        prices = book.get("quotes") or {}
        values = [num(prices.get(pick)) for pick in OUTCOME_LABELS.values()]
        if any(value is not None and 1 < value <= 100 for value in values):
            cells = "".join(
                f"<td>{value:.2f}</td>" if value is not None and 1 < value <= 100 else "<td>—</td>"
                for value in values
            )
            rows.append(f"<tr><th scope='row'>{esc(book['bookmaker'])}</th>{cells}</tr>")
    return body + (
        "<table class='mc-market-table'><caption>Частичные котировки SStats</caption>"
        "<thead><tr><th>Букмекер</th><th>П1</th><th>X</th><th>П2</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
        if rows else ""
    )


def _forecast_times(first_rows, fixture):
    card, kickoff = fixture["card"], fixture["kickoff"]
    fixture_id = card.get("forecast_fixture_id") or card.get("fixture_id")
    for row in first_rows:
        if not fixture_id or row.get("fixture_id") != fixture_id or not row.get("timing_verified"):
            continue
        first = _observed_time(row.get("forecast_at"))
        saved = _observed_time(row.get("created_at"))
        probabilities = _valid_probabilities(row.get("probabilities"))
        if probabilities and first and saved and first <= saved < kickoff == _observed_time(row.get("kickoff_at")):
            return probabilities, first
    return None, None


def _overview_history(row_data, fixture):
    current = fixture["forecast"]
    first, first_at = _forecast_times(row_data, fixture)
    current_at = fixture.get("calculated_at")
    timezone = fixture["kickoff"].tzinfo
    history = []
    for outcome, pick in OUTCOME_LABELS.items():
        opening = first[outcome] if first else None
        delta = (current[pick] - opening) * 100 if opening is not None else None
        history.append(
            f"<tr><th scope='row'>{pick}</th><td>{f'{opening:.1%}' if opening is not None else '—'}</td>"
            f"<td><strong>{current[pick]:.1%}</strong></td>"
            f"<td>{f'{delta:+.1f} п.п.' if delta is not None else '—'}</td></tr>"
        )
    markup = (
        "<table class='mc-market-table'><thead><tr><th>Исход</th><th title='Первый прогноз модели'>Первый</th>"
        f"<th title='Текущая оценка'>Текущий</th><th>Изменение</th></tr></thead><tbody>{''.join(history)}</tbody></table>"
    )
    time_labels = []
    for title, stamp in (("Первый", first_at), ("Текущий", current_at)):
        if stamp:
            time_labels.append(f"{title} · {stamp.astimezone(timezone):%d.%m %H:%M %Z}")
    if time_labels:
        markup += f"<p class='mc-muted'>{' · '.join(time_labels)}</p>"
    if first and fixture.get("display_source"):
        source = {"base": "базовая модель", "rating": "рейтинг команд", "paired": "две модели", "calibrated": "модель с поправкой", "market": "проверенная линия"}[
            fixture["display_source"]
        ]
        markup += f"<p class='mc-muted'>Первый прогноз базовой модели · текущая оценка — {source}.</p>"
    if first is None:
        markup += "<p class='mc-muted'>Первый прогноз появится после записи в журнал.</p>"

    card = fixture["card"]
    api = card.get("api_context") or {}
    summary = context_summary(card)
    updates = []
    for title, stamp in (
        ("Составы подтверждены", _observed_time((api.get("lineup") or {}).get("timestamp")) if summary["xi"] else None),
        ("Получены сведения о травмах", _observed_time(api.get("injuries_timestamp")) if api.get("injuries_is_confirmed") else None),
        ("Получены коэффициенты", fixture.get("quote_at") if fixture["quotes"] else None),
    ):
        if stamp and stamp < fixture["kickoff"] and (first_at is None or stamp > first_at):
            updates.append((stamp, title))
    if updates:
        markup += "<dl class='mc-list'>" + "".join(
            f"<div><dt>{title}</dt><dd>{stamp.astimezone(timezone):%d.%m %H:%M}</dd></div>"
            for stamp, title in sorted(updates)
        ) + "</dl>"
        if not fixture["market_only"] and not fixture.get("context_adjusted") and (summary["xi"] or summary["injuries"]):
            markup += "<p class='mc-muted'>Составы и травмы пока используются для проверки влияния на точность.</p>"
    return _overview_panel("history", "Динамика прогноза", markup)


def _overview_reliability(fixture, ledger_rows, league):
    if fixture.get("display_source") == "paired":
        return (
            "<div class='mc-verdict mc-evidence'><span>Половину веса получает базовая модель, "
            "половину — модель Пуассона с учётом силы соперников. "
            "Коэффициенты текущего матча в расчёт не входят.</span></div>"
        )
    if fixture.get("display_source") == "rating":
        return (
            "<div class='mc-verdict mc-evidence'><span>Рейтинг учитывает силу соперников "
            "и давность прошлых матчей. Линия текущей игры в расчёт не входит.</span></div>"
        )
    model = fixture.get("model_for_audit")
    if not model:
        return ""
    outcome = max(OUTCOMES, key=model.__getitem__)
    probability = model[outcome]
    low = favorite_bucket(probability)
    lower = round(low * 100)
    upper = 100 if lower == 90 else lower + 9
    bucket = match_league_reliability(
        ledger_rows, division=fixture["card"].get("div"), league=league, probability=probability,
    )
    estimate = f"{OUTCOME_LABELS[outcome]} · {probability:.1%}"
    if bucket is None:
        summary = "Пока нет подтверждённых исходов FT"
    else:
        summary = f"{bucket['hits']} из {bucket['settled']} · {bucket['accuracy']:.1%}"
        if bucket["settled"] < FAVORITE_RELIABILITY_MIN:
            summary += " · малая выборка"
    return (
        "<div class='mc-verdict mc-evidence'>"
        f"<span>Попадания модели в лиге · {lower}–{upper}%<small>Оценка модели {estimate}</small></span>"
        f"<b>{summary}</b></div>"
    )


def _overview_match(fixture, ledger_rows, value_signal=None, *, form=None):
    card = fixture["card"]
    names = match_name(card).split(" — ", 1)
    home = names[0] if len(names) == 2 else str(card.get("home_team") or "Хозяева")
    away = names[1] if len(names) == 2 else str(card.get("away_team") or "Гости")
    league = str(card.get("league") or card.get("div") or "Турнир не указан")
    kickoff = fixture["kickoff"]
    forecast = fixture["forecast"]
    leader = max(forecast, key=forecast.get)
    picks = {"П1": "Победа хозяев", "X": "Ничья", "П2": "Победа гостей"}
    prices = fixture["quotes"]
    fresh = fixture.get("fresh_quote_picks", ())
    kind = (
        "Первый прогноз базовой модели" if fixture.get("frozen_base") else
        "Оценка по рынку · архивная линия" if fixture["market_only"] and len(fresh) != 3 else
        "Линия без маржи · отбор 75%" if fixture.get("selected_market_forecast") else
        "Проверенная линия без маржи" if fixture.get("display_source") == "market" else
        "Базовая модель и Пуассон · 50/50" if fixture.get("display_source") == "paired" else
        "Рейтинг команд по линиям прошлых матчей" if fixture.get("display_source") == "rating" else
        "Модель с поправкой" if fixture.get("display_source") == "calibrated" else
        "Оценка по рынку" if fixture["market_only"] else
        "С составами и линией" if fixture.get("context_adjusted") and fixture.get("forecast_model_weight") is not None else
        "С подтверждённым контекстом" if fixture.get("context_adjusted") else
        "С учётом линии букмекера" if fixture.get("forecast_model_weight") is not None else
        "Оценка по общим средним" if card.get("model_support_status") == "prior_only" else
        "Модельный прогноз"
    )
    featured = "".join(
        f"<article class='{'mc-leader' if pick == leader else ''}'><span>{pick} · {label}</span>"
        f"<strong>{forecast[pick]:.1%}</strong><small>"
        + (f"Коэф. {prices[pick]['odds']:.2f}" + ("" if pick in fresh else " · архив")
           if pick in prices else "Коэф. —") + "</small></article>"
        for pick, label in picks.items()
    )
    updated = fixture.get("calculated_at")
    stamp = ""
    if updated:
        local = updated.astimezone(kickoff.tzinfo)
        stamp = f"<time class='mc-match-updated' datetime='{esc(local.isoformat())}'>Обновлено {local:%d.%m %H:%M}</time>"
    hero = (
        "<section class='mc-panel mc-hero'><header class='mc-match-head'><div>"
        f"<p class='mc-match-meta'>{esc(league)} · <time datetime='{esc(kickoff.isoformat())}'>{kickoff:%d.%m · %H:%M}</time></p>"
        f"<h2>{esc(home)} — {esc(away)}</h2></div>{stamp}</header>"
        f"<div class='mc-forecast'><h3>Прогноз 1X2 <small>{kind}</small></h3>"
        f"<div class='mc-picks'>{featured}</div>{_overview_reliability(fixture, ledger_rows, league)}</div></section>"
    )
    additional = ""
    if fixture.get("selection_summary"):
        book = fixture["verified_quotes"]["П1"]["bookmaker"]
        additional += (
            f"<div class='mc-verdict'><span>{SELECTION_LABEL} · линия без маржи · {esc(book)}</span>"
            f"<b>{fixture['selection_summary']}</b></div>"
        )
    if fixture.get("model_for_audit") and fixture.get("market") and fixture.get("quote_age") is not None:
        raw = fixture["model_for_audit"]
        market = fixture["market"]
        if len(fresh) == 3 and fixture["quote_age"] <= QUOTE_MAX_AGE:
            additional += (
                f"<div class='mc-verdict'><span>{leader} · модель / рынок без маржи / итог</span>"
                f"<b>{raw[next(k for k, v in OUTCOME_LABELS.items() if v == leader)]:.1%} / "
                f"{market[leader]:.1%} / {forecast[leader]:.1%}</b></div>"
            )
    if fixture.get("forecast_model_weight") is not None:
        independent = " · ".join(f"{pick} {fixture['model'][pick]:.1%}" for pick in picks)
        label = "Прогноз с контекстом без рынка" if fixture.get("context_adjusted") else "Прогноз модели без рынка"
        additional += f"<div class='mc-verdict'><span>{label}</span><b>{independent}</b></div>"
    elif fixture.get("display_source") not in (None, "base") and fixture.get("model_for_audit"):
        base = " · ".join(
            f"{OUTCOME_LABELS[outcome]} {fixture['model_for_audit'][outcome]:.1%}" for outcome in OUTCOMES
        )
        additional += f"<div class='mc-verdict'><span>Базовая модель 1X2</span><b>{base}</b></div>"
    if fixture.get("form_v1") and fixture.get("model_for_audit"):
        form_line = " · ".join(f"{OUTCOME_LABELS[k]} {fixture['form_v1'][k]:.1%}" for k in OUTCOMES)
        source = "сезонная история" if fixture.get("form_source") == "seasonal" else "архив и журнал"
        additional += f"<div class='mc-verdict'><span>Форма команд · тест · {source}</span><b>{form_line}</b></div>"
        mix = " · ".join(
            f"{OUTCOME_LABELS[k]} {(fixture['form_v1'][k] + fixture['model_for_audit'][k]) / 2:.1%}"
            for k in OUTCOMES
        )
        additional += f"<div class='mc-verdict'><span>Форма и база 50/50 · тест</span><b>{mix}</b></div>"
    ai_pick = _board_ai_pick(card)
    if ai_pick:
        label, probability = ai_pick
        analysis = card.get("deep_analysis")
        notes = str(analysis.get("match_assessment") or "").strip() if isinstance(analysis, dict) else ""
        explanation = f"<p>{esc(notes)}</p>" if notes else ""
        additional += (
            "<section class='mc-independent' aria-label='Независимый ИИ'>"
            f"<div><span>Независимый ИИ</span><b>{label} · {probability}</b></div>"
            f"<strong>{picks[label]}</strong>{explanation}</section>"
        )
    else:
        additional += (
            "<div class='mc-verdict mc-ai-empty'><span>Независимый ИИ</span>"
            "<span>Разбор пока отсутствует</span></div>"
        )
    if value_signal:
        additional += (
            "<div class='mc-verdict'><span>Подтверждённый Value</span>"
            f"<b>{esc(value_signal['pick'])} · {value_signal['odds']:.2f} · EV {value_signal['ev']:+.1%}</b></div>"
        )
    quality = context_summary(card)
    support = {
        "team_supported": "История обеих команд",
        "league_only": "История лиги",
        "partial_history": "Частичная история команд",
        "prior_only": "Средние по футболу",
    }.get(card.get("model_support_status"), "Поддержка модели не указана")
    if card.get("last_league_result"):
        support += " · по " + esc(str(card["last_league_result"]))
    if card.get("model_history_stale"):
        support = "Устаревшие данные · " + support
    goals, distribution = _overview_goals(card, home, away)
    details = _overview_panel(
        "details", "Основа прогноза",
        "<dl class='mc-list'>"
        f"<div><dt>История модели</dt><dd>{support}</dd></div>"
        f"<div><dt>Калибровка</dt><dd>{'Применена' if card.get('probability_calibrated') else 'Нет подтверждения'}</dd></div>"
        f"<div><dt>Контекст 1X2</dt><dd>{'Составы и судья известны' if quality['xi'] and quality['referee'] else 'Расчёт доступен без составов и судьи'}</dd></div>"
        "</dl>",
    )
    features = card.get("independent_features")
    features = features if isinstance(features, dict) else {}
    samples = (
        ("Хозяева дома", num(card.get("home_venue_history_matches", features.get("home_home_sample")))),
        ("Гости на выезде", num(card.get("away_venue_history_matches", features.get("away_away_sample")))),
    )
    history_text = "<dl class='mc-list'>" + "".join(
        f"<div><dt>{label}</dt><dd>{int(value) if value is not None else '—'}</dd></div>"
        for label, value in samples
    ) + "</dl>"
    if card.get("fh") or card.get("fa"):
        history_text += (
            "<dl class='mc-list'>"
            f"<div><dt>Форма · {esc(home)}</dt><dd>{esc(card.get('fh') or '—')}</dd></div>"
            f"<div><dt>Форма · {esc(away)}</dt><dd>{esc(card.get('fa') or '—')}</dd></div></dl>"
        )
    if form:
        form_rows = "".join(
            f"<div><dt>{esc(team)}</dt><dd>{form[side]['residual'] * 100:+.1f} п.п. · {form[side]['n']} игр</dd></div>"
            for side, team in (("home", home), ("away", away))
        )
        history_text += (
            "<h3 class='mc-form-title'>Форма с учётом соперников</h3>"
            f"<dl class='mc-list'>{form_rows}</dl>"
            "<p class='mc-muted'>Результат относительно ожиданий Elo · справочно</p>"
        )
    history = _overview_panel("sample", "История команд", history_text)
    return (
        "<div class='mc-grid'>" + hero + _overview_history(ledger_rows, fixture)
        + _overview_context(fixture) + f"<div class='mc-additional'>{additional}</div>"
        + _overview_market(fixture) + goals + details + history + distribution + "</div>"
    )
