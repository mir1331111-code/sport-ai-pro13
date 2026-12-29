from __future__ import annotations

import html
import math

import streamlit as st

from betting.gate_report import classify_card, render_gate_details_html
from betting.market_consensus import QUOTE_MAX_AGE
from betting.ranking import model_favorite
from config import APP_VERSION, DB_FILE, LLM_PROVIDERS
from model.forecast_ledger import ForecastLedger
from model.forecast_quality import verified_results
from model.independent_forecasts import _observed_time, compare_forecast_rows
from ui.cards import _LEAGUE_FLAGS

OUTCOMES = ("H", "D", "A")
OUTCOME_LABELS = {"H": "П1", "D": "X", "A": "П2"}

def esc(value):
    return html.escape(str(value or ""), quote=True)


def num(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def favorite(card):
    try:
        return model_favorite(card)
    except Exception:
        return None


def ai_provider_label(data):
    provider = str((data.get("meta") or {}).get("llm_provider") or "Groq GPT-OSS 120B")
    base = str(LLM_PROVIDERS.get(provider, {}).get("base") or "").casefold()
    if "api.x.ai" in base:
        return "Grok"
    if "groq" in base:
        return "Groq"
    if "generativelanguage.googleapis.com" in base:
        return "Gemini"
    return provider.split(" (", 1)[0] or "AI"


def has_prices(card):
    prices = card.get("market_odds") or {}
    return (
        isinstance(prices, dict)
        and str(card.get("odds_source") or "").casefold() not in {"", "no_market", "model_only"}
        and all(1.01 < (num(prices.get(k)) or 0) <= 100 for k in ("П1", "X", "П2"))
    )

def dashboard_bet_approved(card):
    """Only admit a match to the dashboard bet list after every gate passes."""
    if not isinstance(card, dict) or card.get("_daily_strict_eligible") is not True:
        return False
    verdict = card.get("verdict") if isinstance(card.get("verdict"), dict) else {}
    pick = str(verdict.get("pick") or "").strip()
    return bool(
        has_prices(card)
        and verdict.get("real_odds")
        and verdict.get("value_passed")
        and verdict.get("is_bet")
        and pick in {"П1", "X", "П2"}
    )


def _provider_is_grok(provider):
    name = str(provider or "").strip()
    details = LLM_PROVIDERS.get(name, {})
    base = str(details.get("base") or "").casefold()
    return "api.x.ai" in base or "grok" in name.casefold()


def _probability_health_note(cards):
    """Detect a repeated probability vector that usually signals prior-only forecasts."""
    counts = {}
    valid = 0
    for card in cards or []:
        values = [num(card.get(key)) for key in ("p1", "px", "p2")]
        if any(value is None or not 0 <= value <= 1 for value in values):
            continue
        if not 0.90 <= sum(values) <= 1.10:
            continue
        valid += 1
        signature = tuple(round(value, 3) for value in values)
        counts[signature] = counts.get(signature, 0) + 1
    if valid < 5 or not counts:
        return ""
    signature, repeated = max(counts.items(), key=lambda item: item[1])
    if repeated < max(5, math.ceil(valid * 0.60)):
        return ""
    return (
        f"⚠️ Повторяется один и тот же вектор 1X2 у {repeated} из {valid} матчей "
        f"(П1 {signature[0]:.0%} · X {signature[1]:.0%} · П2 {signature[2]:.0%}). "
        "Это похоже на прогноз по нейтральным priors при недостатке истории команд. "
        "Такие матчи не должны попадать в список допущенных ставок."
    )


def _grok_panel(cards, meta):
    """Render independent AI analyses only when they match the currently selected provider."""
    meta = meta if isinstance(meta, dict) else {}
    selected_provider = str(meta.get("llm_provider") or "Groq GPT-OSS 120B")
    selected_is_grok = _provider_is_grok(selected_provider)
    selected_label = ai_provider_label({"meta": {"llm_provider": selected_provider}})
    rows = []
    for card in cards or []:
        if not isinstance(card, dict):
            continue
        analysis = card.get("deep_analysis")
        analysis = analysis if isinstance(analysis, dict) else {}
        analysis_provider = str(card.get("deep_analysis_provider") or "")
        matching_analysis = bool(analysis and analysis_provider == selected_provider)
        grok_comment = str(card.get("grok_comment") or "").strip()
        legacy_grok_comment = bool(selected_is_grok and grok_comment)
        if not matching_analysis and not legacy_grok_comment:
            continue
        title = match_name(card)
        body = []
        if matching_analysis:
            probabilities = analysis.get("probabilities")
            probabilities = probabilities if isinstance(probabilities, dict) else {}
            values = {key: num(probabilities.get(key)) for key in ("П1", "X", "П2")}
            if all(value is not None and 0 <= value <= 100 for value in values.values()):
                total = sum(values.values())
                if total > 0 and abs(total - 100) <= 5:
                    body.append(
                        "<div class='neo-grok-probs'>"
                        + "".join(
                            f"<span>{key}<b>{value:.1f}%</b></span>"
                            for key, value in values.items()
                        )
                        + "</div>"
                    )
            independent_pick = str(analysis.get("independent_pick") or "").strip()
            model_prediction = favorite(card) or {}
            model_pick = str(model_prediction.get("pick") or "")
            if independent_pick in {"П1", "X", "П2"}:
                comparison = (
                    "совпадает с основной моделью"
                    if independent_pick == model_pick
                    else f"расходится с основной моделью ({model_pick or 'нет прогноза'})"
                )
                body.append(
                    f"<div class='neo-grok-meta'>AI · {esc(analysis_provider)}: "
                    f"<b>{esc(independent_pick)}</b> · {esc(comparison)} · "
                    f"модель {esc(card.get('deep_analysis_model') or 'не указана')}</div>"
                )
            crosscheck = card.get("ai_crosscheck")
            if isinstance(crosscheck, dict):
                value_pick = str(crosscheck.get("validated_value_pick") or "")
                value_odds = num(crosscheck.get("validated_value_odds"))
                value_text = (
                    f"Проверенный Value-селектор: {esc(value_pick)} @ {value_odds:.2f}. "
                    if value_pick in {"П1", "X", "П2"} and value_odds is not None
                    else "Проверенный 1X2 Value-сигнал отсутствует. "
                )
                ai_value_state = (
                    "AI совпадает с Value-выбором."
                    if crosscheck.get("ai_agrees_with_value_pick") is True
                    else "AI расходится с Value-выбором."
                    if crosscheck.get("ai_agrees_with_value_pick") is False
                    else "AI не сравнивался с 1X2 Value-выбором."
                )
                body.append(
                    f"<div class='neo-grok-meta'>{value_text}{esc(ai_value_state)} "
                    "Диагностика не меняет вероятность, EV, Edge или размер ставки.</div>"
                )
            for field, label in (
                ("lineup_assessment", "Составы"),
                ("injury_assessment", "Травмы / дисквалификации"),
                ("referee_assessment", "Судья"),
                ("form_assessment", "Форма"),
            ):
                detail = str(analysis.get(field) or "").strip()
                if detail:
                    body.append(
                        f"<p class='neo-grok-copy'><b>{esc(label)}:</b> {esc(detail)}</p>"
                    )
            assessment = str(
                analysis.get("match_assessment") or analysis.get("opinion") or ""
            ).strip()
            if assessment:
                body.append(f"<p class='neo-grok-copy'>{esc(assessment)}</p>")
            risks = str(analysis.get("risks") or "").strip()
            if risks:
                body.append(f"<p class='neo-grok-risk'><b>Риски:</b> {esc(risks)}</p>")
            quality = str(analysis.get("data_quality") or "").strip()
            if quality:
                body.append(f"<small class='neo-grok-meta'>Качество данных: {esc(quality)}</small>")
        if legacy_grok_comment:
            bookmaker = str(card.get("grok_bookmaker") or "источник не указан")
            body.append(
                f"<p class='neo-grok-copy'>{esc(grok_comment)}</p>"
                f"<small class='neo-grok-meta'>Источник: {esc(bookmaker)}</small>"
            )
        rows.append(
            "<article class='neo-grok-row'><div class='neo-grok-match'>"
            + esc(title) + "</div>" + "".join(body) + "</article>"
        )
        if len(rows) >= 4:
            break

    if not rows:
        if selected_is_grok:
            message = (
                "Выбран Grok (x.ai), но сохранённого разбора пока нет. "
                "Укажите действующий XAI_API_KEY, проверьте подключение и обновите TOP MATCHES."
            )
        else:
            message = (
                f"Выбран {selected_label} · модель "
                f"{LLM_PROVIDERS.get(selected_provider, {}).get('model') or 'не указана'}. "
                "После успешной проверки API запустите обновление SStats-досье и TOP MATCHES."
            )
        content = (
            "<div class='neo-grok-empty'><b>Независимый AI-разбор пока не сохранён</b>"
            f"<span>{esc(message)}</span></div>"
        )
    else:
        content = "".join(rows)
    return (
        "<section class='neo-panel neo-grok-panel'>"
        "<div class='neo-panel-heading'><div>"
        f"<span class='neo-panel-kicker'>INDEPENDENT AI · {esc(selected_label)}</span>"
        "<h3>Независимый AI-анализ</h3></div>"
        f"<span class='neo-count-pill'>{len(rows)} разборов</span></div>"
        + content + "</section>"
    )


def context_summary(card):
    context = card.get("api_context")
    if not isinstance(context, dict) or not context:
        context = card.get("deep_analysis_context")
    context = context if isinstance(context, dict) else {}
    lineup = context.get("lineup") if isinstance(context.get("lineup"), dict) else {}
    home = lineup.get("home") if isinstance(lineup.get("home"), dict) else {}
    away = lineup.get("away") if isinstance(lineup.get("away"), dict) else {}
    referee = context.get("referee") if isinstance(context.get("referee"), dict) else {}
    return {
        "xi": bool(home.get("confirmed") and away.get("confirmed")),
        "referee": bool(referee.get("is_confirmed") and referee.get("name")),
        "injuries": bool(context.get("injuries_is_confirmed")),
    }


def match_name(card):
    return str(card.get("match_ru") or card.get("match") or (
        f"{card.get('home_team') or 'Хозяева'} — {card.get('away_team') or 'Гости'}"
    )).replace(" vs ", " — ")


def _rolling_series(values, window=12):
    values = [float(value) for value in values if num(value) is not None]
    if len(values) < 2:
        return []
    result = []
    for index in range(len(values)):
        sample = values[max(0, index - window + 1):index + 1]
        result.append(sum(sample) / len(sample))
    return result


def _forecast_metrics(rows, *, now=None):
    settled = sorted(verified_results(rows, now=now), key=lambda row: row["forecast_at"])
    if not settled:
        return {
            "n": 0, "brier": None, "log_loss": None, "accuracy": None,
            "market_delta_brier": None, "market_n": 0,
            "brier_series": [], "log_loss_series": [], "accuracy_series": [],
        }

    briers, losses, correct = [], [], 0
    market_differences = []
    brier_values, loss_values, accuracy_values = [], [], []
    for row in settled:
        probabilities = row["probabilities"]
        actual = row["result"]
        row_brier = sum(
            (float(probabilities[key]) - float(key == actual)) ** 2
            for key in OUTCOMES
        )
        row_loss = -math.log(max(float(probabilities[actual]), 1e-15))
        briers.append(row_brier)
        losses.append(row_loss)
        predicted = max(OUTCOMES, key=lambda key: float(probabilities[key]))
        correct += int(predicted == actual)
        brier_values.append(row_brier)
        loss_values.append(row_loss)
        accuracy_values.append(float(predicted == actual))

        prices = row.get("entry_odds")
        receipt = _observed_time(row.get("odds_received_at"))
        saved = _observed_time(row.get("created_at"))
        if receipt and saved and receipt <= saved <= receipt + QUOTE_MAX_AGE and isinstance(prices, dict) and all(
            num(prices.get(key)) and num(prices.get(key)) > 1 for key in OUTCOMES
        ):
            implied = {key: 1.0 / float(prices[key]) for key in OUTCOMES}
            total = sum(implied.values())
            market = {key: implied[key] / total for key in OUTCOMES}
            market_brier = sum(
                (market[key] - float(key == actual)) ** 2 for key in OUTCOMES
            )
            market_differences.append(row_brier - market_brier)

    n = len(settled)
    return {
        "n": n,
        "brier": sum(briers) / n,
        "log_loss": sum(losses) / n,
        "accuracy": correct / n,
        "market_delta_brier": (
            sum(market_differences) / len(market_differences)
            if market_differences else None
        ),
        "market_n": len(market_differences),
        "brier_series": _rolling_series(brier_values),
        "log_loss_series": _rolling_series(loss_values),
        "accuracy_series": _rolling_series(accuracy_values),
    }

def _ai_comparison_html(report):
    """Show paired settled results for the main model and each independent AI version."""
    report = report if isinstance(report, dict) else {}
    models = [
        item for item in (report.get("models") or [])
        if isinstance(item, dict) and int(item.get("n") or 0) > 0
    ]
    if not report.get("ai_forecasts"):
        detail = "Независимые AI-прогнозы ещё не попали в журнал. Выполни скан с успешным TOP MATCHES."
    elif not models:
        detail = (
            "AI-прогнозы уже записываются отдельно, но пока нет матчей с подтверждённым FT, "
            "которые присутствуют одновременно в журнале основной модели и AI."
        )
    else:
        detail = (
            "Сравнение только на одинаковых матчах с подтверждённым результатом FT. "
            "Brier и Log Loss: меньше — лучше. Это диагностическая оценка, не автоматическое "
            "смешивание вероятностей и не разрешение на ставку."
        )
    rows = []
    for item in sorted(
        models,
        key=lambda value: (
            int(value.get("n") or 0),
            str(value.get("model_version") or ""),
        ),
        reverse=True,
    )[:5]:
        main = item.get("main") or {}
        ai = item.get("ai") or {}
        metric_values = (
            num(main.get("brier")),
            num(ai.get("brier")),
            num(item.get("brier_delta")),
            num(item.get("log_loss_delta")),
            num(item.get("accuracy_delta")),
        )
        formats = (".4f", ".4f", "+.4f", "+.4f", "+.1%")
        cells = "".join(
            f"<td>{format(value, spec) if value is not None else '—'}</td>"
            for value, spec in zip(metric_values, formats)
        )
        rows.append(
            "<tr>"
            f"<td>{esc(item.get('model_version') or 'AI')}</td>"
            f"<td>{int(item.get('n') or 0)}</td>"
            + cells
            + "</tr>"
        )
    table = (
        "<div class='neo-table-scroll'><table class='neo-match-table'>"
        "<thead><tr><th>AI-версия</th><th>Парных FT</th><th>Brier · модель</th>"
        "<th>Brier · AI</th><th>Δ Brier</th><th>Δ Log Loss</th><th>Δ Accuracy</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table></div>"
        if rows else
        "<div class='neo-chart-empty'><strong>Пока нет парных результатов</strong>"
        f"<span>{esc(detail)}</span></div>"
    )
    return (
        "<section class='neo-panel neo-ai-comparison-panel'>"
        "<div class='neo-panel-heading'><div>"
        "<span class='neo-panel-kicker'>MODEL ↔ AI · VERIFIED FT COMPARISON</span>"
        "<h3>Сверка основной модели и независимого AI</h3>"
        "</div>"
        f"<span class='neo-count-pill'>{int(report.get('paired_n') or 0)} парных матчей</span></div>"
        f"<div class='neo-ranking-disclaimer'>{esc(detail)}</div>"
        + table
        + "</section>"
    )


def _ledger_snapshot():
    try:
        ledger = ForecastLedger(DB_FILE)
        all_rows = ledger.rows()
        main_history = [
            row for row in all_rows
            if str(row.get("model_version") or "").startswith("main-model-")
        ]
        active_version = f"main-model-v{APP_VERSION}"
        active_rows = [
            row for row in main_history
            if str(row.get("model_version") or "") == active_version
        ]
        settled = [row for row in active_rows if row.get("result") in OUTCOMES]
        metrics = _forecast_metrics(active_rows)
        reliability = ledger.reliability_bins(verified_only=True,
            bins=10, model_version=active_version
        )
        ai_comparison = compare_forecast_rows(all_rows, verified_timing_only=True)
        return {
            "ok": True,
            "rows": active_rows,
            "all_rows": main_history,
            "comparison_rows": all_rows,
            "ai_comparison": ai_comparison,
            "active_version": active_version,
            "settled": settled,
            "pending": max(0, len(active_rows) - len(settled)),
            "metrics": metrics,
            "reliability": reliability,
        }
    except Exception as exc:
        return {
            "ok": False, "error": type(exc).__name__, "rows": [],
            "settled": [], "pending": 0,
            "metrics": _forecast_metrics([]), "reliability": {"rows": [], "n": 0},
        }


def _reliability_svg(report):
    """Pooled one-vs-rest reliability bars, built only from settled 1X2 rows."""
    source_rows = report.get("rows") or []
    bins = 10
    buckets = [
        {"n": 0, "probability_sum": 0.0, "observed_sum": 0.0}
        for _ in range(bins)
    ]
    for row in source_rows:
        probability = num(row.get("mean_probability"))
        observed = num(row.get("observed_frequency"))
        n = int(row.get("n", 0) or 0)
        index = int(row.get("bin_index", -1))
        if probability is None or observed is None or n <= 0 or not 0 <= index < bins:
            continue
        bucket = buckets[index]
        bucket["n"] += n
        bucket["probability_sum"] += probability * n
        bucket["observed_sum"] += observed * n

    width, height = 420, 238
    left, right, top, bottom = 40, 400, 16, 190
    plot_w, plot_h = right - left, bottom - top
    grid = []
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = bottom - tick * plot_h
        x = left + tick * plot_w
        grid.append(
            f"<line x1='{left}' y1='{y:.1f}' x2='{right}' y2='{y:.1f}' class='neo-gridline'/>"
            f"<line x1='{x:.1f}' y1='{top}' x2='{x:.1f}' y2='{bottom}' class='neo-gridline'/>"
            f"<text x='{left-8}' y='{y+4:.1f}' text-anchor='end' class='neo-axis'>{tick:.2f}</text>"
            f"<text x='{x:.1f}' y='{bottom+18}' text-anchor='middle' class='neo-axis'>{tick:.1f}</text>"
        )

    bar_width = plot_w / bins * 0.58
    bars = []
    for index, bucket in enumerate(buckets):
        n = bucket["n"]
        if n < 5:
            continue
        mean_probability = bucket["probability_sum"] / n
        observed = bucket["observed_sum"] / n
        x_center = left + (index + 0.5) * plot_w / bins
        bar_height = max(0.0, min(1.0, observed)) * plot_h
        y = bottom - bar_height
        title = (
            f"Бин {index + 1}: прогноз {mean_probability:.1%}, "
            f"факт {observed:.1%}, наблюдений {n}"
        )
        bars.append(
            f"<rect x='{x_center - bar_width/2:.1f}' y='{y:.1f}' "
            f"width='{bar_width:.1f}' height='{bar_height:.1f}' rx='3' "
            f"class='neo-calibration-bar'><title>{esc(title)}</title></rect>"
        )

    paths = (
        f"<line x1='{left}' y1='{bottom}' x2='{right}' y2='{top}' class='neo-ideal'/>"
    )
    legend = (
        "<div class='neo-chart-legend'>"
        "<span><i style='background:#35d39a'></i>Фактическая частота</span>"
        "<span><i class='neo-ideal-key'></i>Идеальная калибровка</span>"
        "</div>"
    )
    return (
        "<div class='neo-chart-wrap'>"
        f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='Калибровка вероятностей по бинам'>"
        + "".join(grid) + paths + "".join(bars)
        + f"<text x='{(left+right)/2}' y='{height-4}' text-anchor='middle' class='neo-axis-title'>Средняя прогнозная вероятность</text>"
        + f"<text x='10' y='{(top+bottom)/2}' text-anchor='middle' transform='rotate(-90 10 {(top+bottom)/2})' class='neo-axis-title'>Фактическая частота</text>"
        + "</svg>" + legend + "</div>"
    )

def _team_badge_html(name, url="", size=24):
    safe_url = _https_image_url(url)
    initial = esc((str(name or "?").strip()[:1] or "?").upper())
    inner = initial
    if safe_url:
        inner += (
            f"<img src='{esc(safe_url)}' alt='{esc(name)}' loading='lazy' "
            "decoding='async' referrerpolicy='no-referrer' "
            "onerror=\"this.style.display='none'\"/>"
        )
    return (
        f"<span class='neo-team-badge' style='--badge-size:{int(size)}px' "
        f"aria-label='{esc(name)}'>{inner}</span>"
    )


def _https_image_url(value):
    """Normalize safe provider image URLs, including legacy HTTP and // URLs."""
    source = str(value or "").strip()
    if source.startswith("//"):
        return "https:" + source
    if source.casefold().startswith("http://"):
        return "https://" + source[7:]
    if source.casefold().startswith("https://"):
        return source
    return ""


def _forecast_rejection_reason(card):
    """Explain why a visible forecast is not an approved bet."""
    reasons = []
    if card.get("model_support_status") in {"prior_only", "league_only"}:
        return (
            "нет истории завершённых матчей по этому турниру: показанный общий prior "
            "не является прогнозом по данным команд"
        )
    selection_note = str(card.get("_daily_selection_note") or "").strip()
    if selection_note:
        selection_note = selection_note.replace("Ознакомительный прогноз · ", "", 1)
        if selection_note and selection_note not in reasons:
            reasons.append(selection_note)

    context = card.get("context_quality")
    context = context if isinstance(context, dict) else {}
    if not context.get("strong_value_eligible"):
        reason = str(context.get("reason") or "").strip()
        if reason and reason not in reasons:
            reasons.append(reason)

    verdict = card.get("verdict")
    verdict = verdict if isinstance(verdict, dict) else {}
    verdict_reasons = verdict.get("reasons")
    if isinstance(verdict_reasons, list):
        for item in verdict_reasons:
            text = str(item or "").strip()
            if text and ("Strong/Value" in text or "Value" in text or "Kelly" in text):
                if text not in reasons:
                    reasons.append(text)

    if not has_prices(card):
        reasons.append("нет полной подтверждённой линии П1/X/П2 одного букмекера")
    elif not verdict.get("real_odds"):
        reasons.append("рыночная линия не подтверждена для расчёта Value")
    elif not verdict.get("value_passed"):
        reasons.append("не пройдены Value / Edge / EV")
    elif not verdict.get("is_bet"):
        reasons.append("ставка не прошла итоговый допуск / Kelly")

    # Keep a concise explanation in the narrow table cell.
    return "; ".join(dict.fromkeys(reasons)) or "прогноз информационный; допуска к ставке нет"


def _match_table_row(card, *, preview_only=False):
    unsupported = card.get("model_support_status") in {"prior_only", "league_only"}
    prediction = {} if unsupported else (favorite(card) or {})
    values = []
    for key in ("p1", "px", "p2"):
        value = None if unsupported else num(card.get(key))
        values.append(
            f"<span class='neo-prob-pill'>{f'{value:.0%}' if value is not None and 0 <= value <= 1 else '—'}</span>"
        )

    odds = card.get("market_odds") or {}
    odds_cells = []
    for key in ("П1", "X", "П2"):
        price = num(odds.get(key)) if has_prices(card) else None
        odds_cells.append(
            f"<td class='neo-odds'>{f'{price:.2f}' if price is not None else '—'}</td>"
        )

    pick = "НЕТ ПРОГНОЗА · НЕТ ИСТОРИИ КОМАНД" if unsupported else str(prediction.get("pick") or "—")
    probability = None if unsupported else num(prediction.get("probability"))
    pick_text = f"{pick} · {probability:.0%}" if probability is not None else pick
    verdict = card.get("verdict") if isinstance(card.get("verdict"), dict) else {}
    value_passed = bool(
        not preview_only and verdict.get("real_odds")
        and verdict.get("value_passed") and verdict.get("is_bet")
    )
    has_confirmed_line = has_prices(card)
    if preview_only:
        reason_text = _forecast_rejection_reason(card)
        bet_status_html = (
            "<small class='neo-bet-status blocked'>ПРОГНОЗ · НЕ ДОПУЩЕН К СТАВКЕ</small>"
            f"<small class='neo-pick-note provisional'>{esc(reason_text)}</small>"
        )
    elif value_passed and verdict.get("is_bet"):
        bet_status_html = (
            "<small class='neo-bet-status approved'>VALUE · СТАВКА ДОПУЩЕНА</small>"
        )
    elif has_confirmed_line:
        bet_status_html = (
            "<small class='neo-bet-status blocked'>НЕ ДОПУЩЕНО К СТАВКЕ · "
            "строгий Value-фильтр не пройден</small>"
        )
    else:
        bet_status_html = (
            "<small class='neo-bet-status forecast-only'>ТОЛЬКО ПРОГНОЗ · "
            "нет подтверждённой полной линии 1X2</small>"
        )
    strict_daily = card.get("_daily_strict_eligible")
    daily_note = str(card.get("_daily_selection_note") or "").strip()
    quality_score = num(card.get("_daily_quality_score"))
    score_html = (
        f"<small class='neo-pick-note rank-score'>БАЛЛ СОРТИРОВКИ · {quality_score:.0f}/100</small>"
        if quality_score is not None else ""
    )
    if strict_daily is True:
        selection_html = (
            "<small class='neo-pick-note proven'>ИСТОРИЯ И ФАВОРИТ ПОДТВЕРЖДЕНЫ</small>"
            + score_html
        )
    elif strict_daily is False:
        note_text = daily_note.replace("Ознакомительный прогноз · ", "", 1)
        sample_text = (
            f"Дом/гость: {int(card.get('_daily_home_sample') or 0)}/"
            f"{int(card.get('_daily_away_sample') or 0)}"
        )
        selection_html = (
            f"<small class='neo-pick-note provisional'>ОЗНАКОМИТЕЛЬНО · "
            f"{esc(note_text or 'ограниченная доказательная база')} · "
            f"{esc(sample_text)}</small>"
            + score_html
        )
    else:
        selection_html = score_html

    league = str(card.get("league") or card.get("div") or "Футбол")
    league_code = str(card.get("div") or "")
    league_logo = str(card.get("league_badge") or "")
    safe_league_logo = _https_image_url(league_logo)
    league_mark = (
        f"<img src='{esc(safe_league_logo)}' alt='' loading='lazy' decoding='async' "
        "referrerpolicy='no-referrer' onerror=\"this.style.display='none'\"/>"
        if safe_league_logo
        else f"<span class='neo-league-flag'>{esc(_LEAGUE_FLAGS.get(league_code, '⚽'))}</span>"
    )
    time_text = str(card.get("time") or "").strip()
    date_text = str(card.get("date") or card.get("date_iso") or "").strip()
    if time_text and time_text in date_text:
        kickoff_text = date_text
    else:
        kickoff_text = " · ".join(part for part in (time_text, date_text) if part)

    home_name = str(card.get("home_team") or "Хозяева")
    away_name = str(card.get("away_team") or "Гости")
    chosen = card.get("best")
    market_code = (
        str(chosen[0]).upper()
        if isinstance(chosen, (tuple, list)) and chosen else ""
    )
    gate_family = "goals" if market_code == "OU" else "winner"
    gate_status, gate_results = classify_card(card, gate_family)
    gate_details = render_gate_details_html(gate_status, gate_results)
    return (
        "<tr>"
        f"<td class='neo-time'>{esc(kickoff_text or '—')}</td>"
        f"<td><span class='neo-league'>{league_mark}{esc(league)}</span></td>"
        "<td class='neo-fixture'><div class='neo-fixture-line'>"
        "<span class='neo-team'>"
        + _team_badge_html(home_name, card.get("home_badge"), 21)
        + f"<b>{esc(home_name)}</b></span><span class='neo-vs'>—</span>"
        "<span class='neo-team'>"
        + _team_badge_html(away_name, card.get("away_badge"), 21)
        + f"<b>{esc(away_name)}</b></span>"
        "</div></td>"
        + "".join(f"<td class='neo-prob'>{value}</td>" for value in values)
        + "".join(odds_cells)
        + f"<td class='neo-pick-cell'><span class='neo-pick {'value' if value_passed else ''}'>{esc(pick_text)}</span>{bet_status_html}{selection_html}{gate_details}</td>"
        + "</tr>"
    )


def _sparkline_svg(values, color="#39d49b"):
    cleaned = [num(value) for value in (values or [])]
    cleaned = [value for value in cleaned if value is not None]
    if len(cleaned) < 2:
        return ""
    width, height, pad = 118, 34, 3
    low, high = min(cleaned), max(cleaned)
    span = high - low or max(abs(high) * 0.08, 0.01)
    points = []
    for index, value in enumerate(cleaned):
        x = pad + index * (width - pad * 2) / (len(cleaned) - 1)
        y = height - pad - ((value - low) / span) * (height - pad * 2)
        points.append((x, y))
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    area = (
        f"M {points[0][0]:.1f},{height-pad:.1f} "
        + " ".join(f"L {x:.1f},{y:.1f}" for x, y in points)
        + f" L {points[-1][0]:.1f},{height-pad:.1f} Z"
    )
    return (
        f"<svg class='neo-sparkline' viewBox='0 0 {width} {height}' "
        "preserveAspectRatio='none' aria-hidden='true'>"
        f"<path d='{area}' fill='{color}' opacity='.12'/>"
        f"<polyline points='{line}' fill='none' stroke='{color}' "
        "stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'/>"
        "</svg>"
    )


def _kpi(label, value, note="", tone="", series=None, color="#39d49b"):
    sparkline = _sparkline_svg(series, color=color)
    trend_ready = len([item for item in (series or []) if num(item) is not None]) >= 2
    if not sparkline:
        sparkline = (
            "<div class='neo-spark-empty' aria-label='Недостаточно истории для динамики'>"
            "<span>НЕТ ИСТОРИИ</span><b>—</b></div>"
        )
    status = "" if trend_ready else (
        "НЕТ ОБОРОТА" if "ROI" in str(label).upper() else "НЕТ ВЫБОРКИ"
    )
    status_html = (
        f"<span class='neo-kpi-status'>{esc(status)}</span>"
        if status else "<span class='neo-kpi-mark' aria-hidden='true'></span>"
    )
    return (
        f"<div class='neo-kpi {esc(tone)}'>"
        "<div class='neo-kpi-label-row'>"
        f"<div class='neo-kpi-label'>{esc(label)}</div>"
        + status_html
        + "</div>"
        "<div class='neo-kpi-main'>"
        f"<div class='neo-kpi-value'>{esc(value)}</div>"
        f"<div class='neo-kpi-spark'>{sparkline}</div>"
        "</div>"
        f"<div class='neo-kpi-note'>{esc(note)}</div>"
        "</div>"
    )


def _quality_panel(cards):
    total = len(cards)
    summaries = [context_summary(card) for card in cards]
    metrics = [
        ("Коэффициенты 1X2", sum(has_prices(card) for card in cards)),
        ("Подтверждённые составы XI", sum(item["xi"] for item in summaries)),
        ("Назначенный судья", sum(item["referee"] for item in summaries)),
        ("Подтверждённый фид травм", sum(item["injuries"] for item in summaries)),
    ]
    tracked = len(metrics) * total
    quality_count = sum(count for _label, count in metrics)
    quality_pct = (quality_count / tracked * 100) if tracked else None
    quality_text = f"{quality_pct:.0f}%" if quality_pct is not None else "—"
    circumference = 2 * math.pi * 39
    dash = circumference * quality_pct / 100 if quality_pct is not None else 0
    gauge = (
        "<svg class='neo-gauge-svg' viewBox='0 0 100 100' role='img' "
        f"aria-label='Покрытие проверяемых источников {esc(quality_text)}'>"
        f"<circle cx='50' cy='50' r='39' fill='none' stroke='#263d39' stroke-width='8'/>"
        f"<circle cx='50' cy='50' r='39' fill='none' stroke='#39d49b' stroke-width='8' "
        f"stroke-linecap='round' stroke-dasharray='{dash:.1f} {circumference:.1f}' "
        "transform='rotate(-90 50 50)'/>"
        "</svg>"
    )
    rows = []
    for label, count in metrics:
        pct = count / max(1, total) * 100
        rows.append(
            "<div class='neo-quality-row'>"
            f"<div><span>{esc(label)}</span><b>{count}/{total}</b></div>"
            f"<div class='neo-progress'><i style='width:{pct:.1f}%'></i></div>"
            "</div>"
        )
    return (
        "<section class='neo-panel neo-bottom-panel'>"
        "<div class='neo-panel-heading'><div><span class='neo-panel-kicker'>DATA QUALITY</span>"
        "<h3>Качество данных</h3></div><span class='neo-panel-icon'>◈</span></div>"
        "<div class='neo-quality-layout'><div class='neo-gauge'>"
        + gauge
        + f"<div class='neo-gauge-center'><strong>{esc(quality_text)}</strong><span>КАЧЕСТВО</span></div>"
        "</div><div class='neo-quality-list'>"
        + "".join(rows)
        + "</div></div>"
        "<p class='neo-panel-footnote'>Доля подтверждённых полей в четырёх проверках по матчам текущего скана; это не вероятность исхода и не оценка уверенности модели.</p>"
        "</section>"
    )

def _backup_panel():
    backup = st.session_state.get("_sqlite_backup_status") or {}
    checked = st.session_state.get("_sqlite_remote_status_check") or {}
    restore = st.session_state.get("_sqlite_restore_status") or {}
    ok = bool(backup.get("ok") or checked.get("ok"))
    restored = bool(restore.get("restored"))
    error = backup.get("state") == "backup_error" or restore.get("state") == "restore_error"
    if ok:
        state, state_class = "ПОДТВЕРЖДЕНО", "ok"
        detail = str(
            backup.get("message") or checked.get("message")
            or "Удалённая зашифрованная копия доступна."
        )
        last_time = backup.get("backup_at") or backup.get("checked_at") or checked.get("checked_at")
    elif restored:
        state, state_class = "ВОССТАНОВЛЕНО", "ok"
        detail = str(restore.get("message") or "SQLite успешно восстановлена.")
        last_time = restore.get("checked_at")
    elif error:
        state, state_class = "ОШИБКА", "error"
        detail = str(backup.get("message") or restore.get("message") or "Не удалось проверить резервную копию.")
        last_time = backup.get("checked_at") or restore.get("checked_at")
    else:
        state, state_class = "ОЖИДАЕТ ПРОВЕРКИ", "pending"
        detail = "После первого успешного сохранения здесь появится подтверждённое состояние копии."
        last_time = None
    time_text = str(last_time or "—").replace("T", " ").replace("+00:00", " UTC")
    return (
        "<section class='neo-panel neo-bottom-panel'>"
        "<div class='neo-panel-heading'><div><span class='neo-panel-kicker'>REMOTE STORAGE</span>"
        "<h3>Резервное копирование</h3></div><span class='neo-panel-icon'>⌁</span></div>"
        f"<div class='neo-status-line'><span class='neo-status-dot {state_class}'></span>"
        f"<b>{esc(state)}</b><span>GitHub Secret Gist</span></div>"
        f"<div class='neo-backup-time'>Последняя отметка <b>{esc(time_text)}</b></div>"
        f"<p class='neo-backup-detail'>{esc(detail)}</p>"
        "<div class='neo-panel-footnote'>Проверка статуса и ручное сохранение доступны в разделе «Настройки и обслуживание» слева.</div>"
        "</section>"
    )


def _history_panel(snapshot, roi, profit, turnover):
    rows = snapshot.get("rows") or []
    all_rows = snapshot.get("all_rows") or rows
    settled = snapshot.get("settled") or []
    dates = [str(row.get("forecast_at") or "")[:10] for row in all_rows if row.get("forecast_at")]
    first_date = min(dates) if dates else "—"
    last_date = max(dates) if dates else "—"
    leagues = len({str(row.get("league") or "").strip() for row in rows if str(row.get("league") or "").strip()})
    xg_rows = [row for row in rows if row.get("xg_used") is not None]
    xg_used = sum(bool(row.get("xg_used")) for row in xg_rows)
    xg_text = f"{xg_used}/{len(xg_rows)}" if xg_rows else "—"
    metrics = snapshot.get("metrics") or {}
    brier_text = f"{metrics['brier']:.4f}" if metrics.get("brier") is not None else "—"
    log_text = f"{metrics['log_loss']:.4f}" if metrics.get("log_loss") is not None else "—"
    roi_text = f"{roi:+.1f}%" if turnover > 0 else "—"
    profit_text = f"{profit:+.2f}" if turnover > 0 else "—"
    return (
        "<section class='neo-panel neo-bottom-panel'>"
        "<div class='neo-panel-heading'><div><span class='neo-panel-kicker'>HISTORY & COVERAGE</span>"
        "<h3>История и покрытие</h3></div><span class='neo-panel-icon'>▤</span></div>"
        "<div class='neo-history-row'><span>Прогнозов основной модели · все версии</span><b>"
        f"{len(all_rows):,}</b></div>"
        "<div class='neo-history-row'><span>Прогнозов текущей версии</span><b>"
        f"{len(rows):,}</b></div>"
        "<div class='neo-history-row'><span>Подтверждено FT · текущая версия</span><b>"
        f"{len(settled):,}</b></div>"
        "<div class='neo-history-row'><span>Ожидают результата</span><b>"
        f"{snapshot.get('pending', 0):,}</b></div>"
        "<div class='neo-history-row'><span>Покрытие турниров</span><b>"
        f"{leagues}</b></div>"
        "<div class='neo-history-row'><span>xG реально использован</span><b>"
        f"{esc(xg_text)}</b></div>"
        "<div class='neo-history-divider'></div>"
        "<div class='neo-history-foot'>"
        f"<span>Период {esc(first_date)} — {esc(last_date)}</span>"
        f"<span>Brier {esc(brier_text)} · Log Loss {esc(log_text)}</span>"
        f"<span>ROI виртуального портфеля {esc(roi_text)} · прибыль {esc(profit_text)}</span>"
        "<b class='neo-baseline-note'>Baseline: отдельный эталонный снимок ещё не зафиксирован</b>"
        "</div></section>"
    )
