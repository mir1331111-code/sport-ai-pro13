from __future__ import annotations

import math
from datetime import datetime

from betting.event_shortlist import _market_quote as _event_market_quote
from betting.event_shortlist import _source as _event_market_source
from betting.event_shortlist import build_high_probability_market_events
from betting.gate_report import classify_card
from betting.market_ranking import market_forecast_summary, rank_market_forecasts
from betting.risk import MIN_BET_ODDS
from config import MIN_FAVORITE_HISTORY, STRONG_FORECAST_MIN_PROB
from data.fixture_time import app_timezone, fixture_kickoff_local
from ui.cards import _LEAGUE_FLAGS
from ui.tabs.dashboard_metrics import _https_image_url, _team_badge_html, esc, match_name, num

STRONG_EVENT_MIN_EDGE = 0.05
STRONG_EVENT_MIN_EV = 0.05


def dashboard_strong_events(
    cards,
    *,
    min_probability=STRONG_FORECAST_MIN_PROB,
    min_odds=MIN_BET_ODDS,
    min_team_history=MIN_FAVORITE_HISTORY,
    min_edge=STRONG_EVENT_MIN_EDGE,
    min_ev=STRONG_EVENT_MIN_EV,
):
    """Collect only independently validated, executable strong market signals.

    The scanner's best_by_market selector has already enforced exact coherent
    same-bookmaker lines and market walk-forward validation. This final
    dashboard gate applies the user-facing probability/price/value floor.
    """
    if not isinstance(cards, list):
        return []
    selected = {}
    for card in cards:
        if not isinstance(card, dict):
            continue
        context = card.get("context_quality")
        if not isinstance(context, dict) or not context.get("strong_value_eligible"):
            continue
        features = card.get("independent_features")
        features = features if isinstance(features, dict) else {}
        home_n = num(features.get("home_home_sample"))
        away_n = num(features.get("away_away_sample"))
        if home_n is None or away_n is None:
            continue
        if min(home_n, away_n) < min_team_history:
            continue
        recommendations = card.get("best_by_market")
        if not isinstance(recommendations, dict):
            continue
        for family, recommendation in recommendations.items():
            if not isinstance(recommendation, dict):
                continue
            verdict = recommendation.get("verdict")
            best = recommendation.get("best")
            if not isinstance(verdict, dict) or not isinstance(best, (tuple, list)) or len(best) < 6:
                continue
            try:
                pick = str(best[1])
                odds = float(best[2])
                ev = float(verdict.get("ev"))
                edge = float(verdict.get("edge"))
                probability = float(verdict.get("prob"))
                stake = float(verdict.get("stake"))
            except (TypeError, ValueError, OverflowError):
                continue
            if not all(math.isfinite(value) for value in (odds, ev, edge, probability, stake)):
                continue
            if (
                not verdict.get("real_odds")
                or not verdict.get("value_passed")
                or not verdict.get("is_bet")
                or odds < min_odds
                or probability < min_probability
                or ev < min_ev
                or edge < min_edge
                or stake <= 0
            ):
                continue
            # Every actionable recommendation must carry explicit SStats
            # quote provenance; a fair/model price is never an executable odd.
            sources = card.get("market_odds_source_by_pick")
            source = str((sources or {}).get(pick) or "").casefold() if isinstance(sources, dict) else ""
            if "sstats" not in source:
                continue
            fixture_id = str(card.get("fixture_id") or "")
            fixture_key = fixture_id or "|".join((
                str(card.get("date_iso") or ""),
                str(card.get("home_team") or ""),
                str(card.get("away_team") or ""),
            ))
            key = (fixture_key, str(family))
            item = {
                "card": card,
                "family": str(family),
                "pick": pick,
                "odds": odds,
                "probability": probability,
                "ev": ev,
                "edge": edge,
                "stake": stake,
                "home_sample": int(home_n),
                "away_sample": int(away_n),
                "bookmaker": str((card.get("bookmaker_by_pick") or {}).get(pick) or ""),
            }
            previous = selected.get(key)
            if previous is None or (
                item["probability"], item["ev"], item["edge"]
            ) > (
                previous["probability"], previous["ev"], previous["edge"]
            ):
                selected[key] = item
    return sorted(
        selected.values(),
        key=lambda item: (
            item["probability"], item["ev"], item["edge"], -item["odds"]
        ),
        reverse=True,
    )


def dashboard_all_market_candidates(
    cards, *, min_probability=STRONG_FORECAST_MIN_PROB,
    min_odds=MIN_BET_ODDS, limit=30,
):
    """Return only benchmark-validated cross-market Value selections."""
    return build_high_probability_market_events(
        cards,
        min_probability=min_probability,
        min_odds=min_odds,
        limit=limit,
    )


def all_market_candidates_html(events):
    """Render only benchmark-validated cross-market Value selections."""
    events = [
        item for item in (events or [])
        if isinstance(item, dict) and bool(item.get("value_verified"))
    ]
    if not events:
        return (
            "<div class='neo-empty-cell'>"
            "Пока нет исходов, прошедших независимую проверку именно этого рынка, "
            "подтверждение линии одного букмекера и все Value-гейты. "
            "Непроверенные вероятности не выдаются за рекомендации."
            "</div>"
        )
    rows = []
    verified = len(events)
    for item in events:
        probability = num(item.get("probability"))
        odds = num(item.get("odds"))
        if probability is None or odds is None:
            continue
        status = "<span class='neo-bet-status approved'>ПРОВЕРЕННЫЙ VALUE</span>"
        sample = (
            f"{int(item.get('history_matches') or 0)} матчей лиги"
            if int(item.get("history_matches") or 0) > 0
            else f"история команд {int(item.get('team_samples') or 0)}"
        )
        rows.append(
            "<tr>"
            f"<td>{esc(item.get('date') or '—')} {esc(item.get('time') or '')}</td>"
            f"<td>{esc(item.get('league') or '—')}</td>"
            f"<td><b>{esc(item.get('match') or '—')}</b></td>"
            f"<td>{esc(item.get('family_label') or '—')}</td>"
            f"<td><b>{esc(item.get('pick') or '—')}</b></td>"
            f"<td><b>{probability:.1%}</b></td>"
            f"<td><b>{odds:.2f}</b></td>"
            f"<td>{esc(item.get('bookmaker') or '—')}</td>"
            f"<td>{status}</td>"
            f"<td>{esc(sample)}</td>"
            "</tr>"
        )
    return (
        "<div class='neo-table-scroll'><table class='neo-match-table'>"
        "<thead><tr><th>Время</th><th>Лига</th><th>Матч</th><th>Рынок</th>"
        "<th>Исход</th><th>Вероятность</th><th>Коэф.</th><th>Букмекер</th>"
        "<th>Статус</th><th>История</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
        f"<div class='neo-table-footer'>Показано {len(rows)} проверенных сигналов. "
        f"Проверенных Value-сигналов: {verified}. Независимый benchmark, "
        "полная линия одного букмекера, EV/Edge и проверка Kelly пройдены.</div>"
    )


def strong_events_html(events):
    """Render the actionable strong-event shortlist with transparent metrics."""
    if not events:
        return (
            "<div class='neo-empty-cell'>"
            "Пока нет событий, одновременно прошедших все фильтры: "
            f"вероятность ≥{STRONG_FORECAST_MIN_PROB:.0%}, коэффициент ≥{MIN_BET_ODDS:.2f}, "
            "EV ≥5%, Edge ≥5%, история обеих команд ≥10 и проверенная линия SStats. "
            "Неподходящие матчи не добавляются искусственно."
            "</div>"
        )
    rows = []
    for item in events:
        card = item["card"]
        rows.append(
            "<tr>"
            f"<td>{esc(card.get('date') or card.get('date_iso') or '—')}</td>"
            f"<td>{esc(card.get('league') or card.get('div') or '—')}</td>"
            f"<td>{esc(match_name(card))}</td>"
            f"<td><b>{esc(item['pick'])}</b></td>"
            f"<td><b>{item['odds']:.2f}</b></td>"
            f"<td>{item['probability']:.1%}</td>"
            f"<td>{item['ev']:+.1%}</td>"
            f"<td>{item['edge']:+.1%}</td>"
            f"<td>{item['home_sample']}/{item['away_sample']}</td>"
            "</tr>"
        )
    return (
        "<div class='neo-table-scroll'><table class='neo-match-table'>"
        "<thead><tr><th>Время</th><th>Лига</th><th>Матч</th><th>Событие</th>"
        "<th>Коэф.</th><th>Вероятность</th><th>EV</th><th>Edge</th>"
        "<th>История Д/Г</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def best_matches_html(items):
    """Render the highest-quality team-supported forecasts independently of bet approval."""
    if not items:
        return (
            "<div class='neo-empty-cell'>"
            "В выбранном периоде нет матчей, одновременно имеющих подтверждённую "
            f"историю дом/выезд не менее {MIN_FAVORITE_HISTORY} игр и фаворита от 52%. "
            "Слабые и prior-only прогнозы в этот рейтинг не добавляются."
            "</div>"
        )
    rows = []
    for number, item in enumerate(items, start=1):
        card = item.get("card") if isinstance(item, dict) else {}
        card = card if isinstance(card, dict) else {}
        calibration = (
            f"Да · n={int(item.get('calibration_matches') or 0)}"
            if item.get("calibration_ready")
            else "нет · сырая вероятность"
        )
        probability = num(item.get("probability"))
        margin = num(item.get("probability_margin"))
        quality = num(item.get("quality_score"))
        probability_text = f"{probability:.1%}" if probability is not None else "—"
        margin_text = f"{margin:.1%}" if margin is not None else "—"
        quality_text = f"{quality:.0f}/100" if quality is not None else "—"
        rows.append(
            "<tr>"
            f"<td>{number}</td>"
            f"<td>{esc(card.get('date') or card.get('date_iso') or '—')} "
            f"{esc(card.get('time') or '')}</td>"
            f"<td>{esc(card.get('league') or card.get('div') or '—')}</td>"
            f"<td><b>{esc(match_name(card))}</b></td>"
            f"<td><b>{esc(item.get('label') or item.get('pick') or '—')}</b></td>"
            f"<td>{probability_text}</td>"
            f"<td>{margin_text}</td>"
            f"<td>{int(item.get('home_sample') or 0)}/"
            f"{int(item.get('away_sample') or 0)}</td>"
            f"<td>{quality_text}</td>"
            f"<td>{esc(calibration)}</td>"
            "</tr>"
        )
    return (
        "<div class='neo-table-scroll'><table class='neo-match-table'>"
        "<thead><tr><th>№</th><th>Время</th><th>Лига</th><th>Матч</th>"
        "<th>Наиболее вероятный исход</th><th>Вероятность</th><th>Отрыв от 2-го</th>"
        "<th>История Д/Г</th><th>Качество</th><th>Калибровка</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )

_DASHBOARD_STATUS_PRIORITY = {
    "approved": 3,
    "forecast": 2,
    "near_strong": 1,
    "provisional": 0,
    "background": -1,
}
_DASHBOARD_STATUS_LABELS = {
    "approved": "Одобрено к ставке",
    "forecast": "Сильный прогноз — не ставка",
    "near_strong": "Почти сильный прогноз",
    "provisional": "Предварительный прогноз — недостаточно истории",
    "background": "Фоновый прогноз — ниже порога",
}
_DASHBOARD_STATUS_HINTS = {
    "approved": "Все проверки прогноза, контекста, рынка, линии и EV/Edge/Kelly пройдены.",
    "forecast": "Истории и вероятности достаточно, но один или несколько Value-гейтов не пройдены.",
    "near_strong": "Истории достаточно, но вероятность немного ниже сильного порога.",
    "provisional": "Прогноз сохранён, но выборка команд или поддержка модели пока недостаточны. Это не рекомендация.",
    "background": "Вероятность ниже даже порога почти сильного прогноза. Это информационная оценка, не рекомендация.",
}
_DASHBOARD_FAMILIES = ("winner", "goals", "btts", "corners", "cards")
_DASHBOARD_FAMILY_LABELS = {
    "winner": "Исход 1X2",
    "goals": "Тотал голов",
    "btts": "Обе забьют",
    "corners": "Угловые",
    "cards": "Карточки",
}


def _dashboard_real_1x2_quotes(card):
    """Return only provider-backed 1X2 prices; never derive a bookmaker price."""
    if not isinstance(card, dict):
        return []
    prices = card.get("market_odds")
    prices = prices if isinstance(prices, dict) else {}
    sources = card.get("market_odds_source_by_pick")
    sources = sources if isinstance(sources, dict) else {}
    bookmakers = card.get("bookmaker_by_pick")
    bookmakers = bookmakers if isinstance(bookmakers, dict) else {}
    fallback_source = str(card.get("odds_source") or "").strip()
    result = []
    for pick in ("П1", "X", "П2"):
        price = num(prices.get(pick))
        source = str(sources.get(pick) or fallback_source).strip()
        if (
            price is None or not 1.0 < price <= 100.0
            or source.casefold() in {"", "model_only", "no_market", "unknown"}
        ):
            continue
        result.append({
            "pick": pick,
            "odds": price,
            "bookmaker": str(bookmakers.get(pick) or "").strip(),
            "source": source,
        })
    return result


def _dashboard_market_quotes(card, family):
    """Return every real provider quote for one market family, with book/source provenance."""
    if not isinstance(card, dict):
        return []
    fields = {
        "winner": ("market_odds", "odds_source"),
        "handicap": ("asian_handicap_market_odds", "asian_handicap_odds_source"),
        "goals": ("total_market_odds", "total_odds_source"),
        "btts": ("btts_market_odds", "btts_odds_source"),
        "corners": ("stat_market_odds", "extra_market_source"),
        "cards": ("stat_market_odds", "extra_market_source"),
    }
    spec = fields.get(str(family or ""))
    if not spec:
        return []
    price_map = card.get(spec[0])
    if not isinstance(price_map, dict):
        return []
    fallback_source = str(card.get(spec[1]) or "").strip()
    source_map = card.get("market_odds_source_by_pick")
    source_map = source_map if isinstance(source_map, dict) else {}
    books = card.get("bookmaker_by_pick")
    books = books if isinstance(books, dict) else {}
    result = []
    for raw_pick, raw_price in price_map.items():
        pick = str(raw_pick or "").strip()
        if family == "corners" and not pick.startswith("Угл "):
            continue
        if family == "cards" and not pick.startswith("Карты "):
            continue
        price = num(raw_price)
        source = str(source_map.get(pick) or fallback_source).strip()
        if (
            price is None or not 1.01 < price <= 100.0
            or source.casefold() in {"", "model_only", "no_market", "unknown"}
        ):
            continue
        result.append({
            "pick": pick,
            "odds": price,
            "bookmaker": str(books.get(pick) or "").strip(),
            "source": source,
        })
    result.sort(key=lambda item: (item["pick"], item["bookmaker"], item["odds"]))
    return result


def _dashboard_ai_details(card):
    """Compact per-fixture AI/context evidence, available on demand."""
    analysis = card.get("deep_analysis")
    analysis = analysis if isinstance(analysis, dict) else {}
    provider = str(card.get("deep_analysis_provider") or "").strip()
    model = str(card.get("deep_analysis_model") or "").strip()
    if not analysis:
        return (
            "<span class='neo-ai-status'>AI: анализ для этого матча не сохранён</span>"
            if not provider else
            f"<span class='neo-ai-status'>AI: {esc(provider)} · нет сохранённого разбора</span>"
        )

    parts = []
    probabilities = analysis.get("probabilities")
    if isinstance(probabilities, dict):
        normalized = []
        for label in ("П1", "X", "П2"):
            value = num(probabilities.get(label))
            if value is not None and 0 <= value <= 100:
                normalized.append(f"{label} {value:.0f}%")
        if normalized:
            parts.append("Вероятности AI: " + " · ".join(normalized))
    independent_pick = str(analysis.get("independent_pick") or "").strip()
    if independent_pick:
        parts.append(f"Выбор AI: {independent_pick}")
    for field, label in (
        ("lineup_assessment", "Составы"),
        ("injury_assessment", "Травмы / дисквалификации"),
        ("referee_assessment", "Судья"),
        ("form_assessment", "Форма"),
        ("match_assessment", "Анализ матча"),
        ("risks", "Риски"),
        ("data_quality", "Качество данных"),
    ):
        value = str(analysis.get(field) or "").strip()
        if value:
            parts.append(f"<b>{esc(label)}:</b> {esc(value)}")
    if not parts:
        parts.append("AI вернул пустой или неполный разбор.")
    heading = " · ".join(part for part in (provider, model) if part) or "Независимый AI"
    return (
        "<details class='neo-ai-details'><summary>"
        f"AI / составы / риски · {esc(heading)}</summary>"
        "<div>" + "<br>".join(parts) + "</div></details>"
    )


def _dashboard_fixture_html(card):
    """Render team crests and competition marker in the compact match cell."""
    home = str(card.get("home_team") or "Хозяева")
    away = str(card.get("away_team") or "Гости")
    league = str(card.get("league") or card.get("div") or "Футбол")
    code = str(card.get("div") or "").strip()
    league_logo = _https_image_url(card.get("league_badge"))
    if league_logo:
        league_marker = (
            f"<img class='neo-dashboard-league-logo' src='{esc(league_logo)}' "
            "alt='' loading='lazy' referrerpolicy='no-referrer' "
            "onerror=\"this.style.display='none'\"/>"
        )
    else:
        league_marker = f"<span class='neo-dashboard-league-flag'>{esc(_LEAGUE_FLAGS.get(code, '⚽'))}</span>"
    return (
        "<div class='neo-dashboard-fixture'>"
        f"<small>{league_marker}{esc(league)}</small>"
        "<div class='neo-fixture-line'>"
        f"<span class='neo-team'>{_team_badge_html(home, card.get('home_badge'), 22)}<b>{esc(home)}</b></span>"
        "<span class='neo-vs'>—</span>"
        f"<span class='neo-team'>{_team_badge_html(away, card.get('away_badge'), 22)}<b>{esc(away)}</b></span>"
        "</div></div>"
    )


def _dashboard_fixture_identity(card):
    """Stable identity for one scheduled fixture across its market families."""
    card = card if isinstance(card, dict) else {}
    identity = str(card.get("fixture_id") or "").strip()
    if not identity:
        identity = "|".join((
            str(card.get("date_iso") or card.get("date") or "")[:10],
            str(card.get("home_team") or card.get("home") or "").casefold(),
            str(card.get("away_team") or card.get("away") or "").casefold(),
        ))
    if not identity.strip("|"):
        identity = match_name(card).casefold()
    return identity


def dashboard_unique_fixture_count(items):
    """Count unique fixtures in a list that may contain multiple market signals per match."""
    return len({
        _dashboard_fixture_identity(item.get("card"))
        for item in (items or [])
        if isinstance(item, dict) and isinstance(item.get("card"), dict)
    })


def dashboard_recommendation_groups(
    cards, *, now=None, period_end=None, selected_league=None, approved_only=False,
):
    """Return each fixture's best signal per market family, with independent status gates.

    Probabilities from different event families (e.g. 1X2 and O/U 2.5) are
    not directly comparable. Keep one row per fixture/family rather than
    allowing a high-probability total to hide its separate 1X2 forecast.
    """
    now = now or datetime.now(app_timezone())
    candidates = {}
    for card in cards if isinstance(cards, list) else []:
        if not isinstance(card, dict):
            continue
        league = str(card.get("league") or card.get("div") or "").strip()
        if selected_league and selected_league != "Все турниры" and league != selected_league:
            continue
        kickoff = fixture_kickoff_local(card)
        if kickoff is None or kickoff <= now:
            continue
        if period_end is not None and kickoff >= period_end:
            continue

        for family in _DASHBOARD_FAMILIES:
            ranked = rank_market_forecasts([card], family, limit=1)
            if not ranked:
                continue
            status, gates = classify_card(card, family)
            if status not in _DASHBOARD_STATUS_PRIORITY or (approved_only and status != "approved"):
                continue

            summary = ranked[0]
            probability = num(summary.get("probability"))
            if probability is None:
                continue
            recommendation = (card.get("best_by_market") or {}).get(family)
            recommendation = recommendation if isinstance(recommendation, dict) else {}
            best = recommendation.get("best")
            best = best if isinstance(best, (tuple, list)) else None
            verdict = recommendation.get("verdict")
            verdict = verdict if isinstance(verdict, dict) else {}

            # For approved picks use the exact price that passed Value/Kelly.
            # For forecast-only statuses show the real current quote for the
            # model-selected outcome, even though Value gates did not pass.
            pick = str(summary.get("pick") or "—")
            probability_for_display = probability
            odds = _event_market_quote(card, family, pick)
            odds_source = str(_event_market_source(card, family) or "").strip()
            if odds_source.casefold() in {"", "model_only", "no_market", "unknown"}:
                odds = None
                odds_source = ""
            if (
                status == "approved"
                and verdict.get("real_odds")
                and verdict.get("value_passed")
                and verdict.get("is_bet")
                and best
                and len(best) >= 6
            ):
                verified_pick = str(best[1] or "").strip()
                verified_price = num(best[2])
                verified_probability = num(verdict.get("prob"))
                if verified_pick:
                    pick = verified_pick
                if verified_price is not None and verified_price > 1:
                    odds = verified_price
                if verified_probability is not None and 0 < verified_probability < 1:
                    probability_for_display = verified_probability
                odds_source = odds_source or "Подтверждённая линия"

            bookmaker = str(
                (card.get("bookmaker_by_pick") or {}).get(pick) or ""
            ).strip()
            if status == "approved" and not odds_source and odds is not None:
                odds_source = "Подтверждённая линия"

            if approved_only:
                # The exact approved selection must be strong, not merely another
                # outcome from the same market's model summary.
                if (
                    not best or len(best) < 6
                    or not (verdict.get("real_odds") and verdict.get("value_passed")
                            and verdict.get("is_bet"))
                    or not str(best[1] or "").strip()
                    or not MIN_BET_ODDS <= (num(best[2]) or 0.0) <= 100.0
                    or not STRONG_FORECAST_MIN_PROB <= (num(verdict.get("prob")) or 0.0) < 1.0
                ):
                    continue

            # Dashboard is a priced-fixtures view, not a model-only catalogue.
            # Hide the entire market row when its exact pick has no real quote.
            if odds is None or odds <= 1.0 or odds > 100.0:
                continue
            if not odds_source or odds_source.casefold() in {
                "model_only", "no_market", "unknown", "none",
            }:
                continue

            failed = [gate.name for gate in gates if not gate.passed]
            if status == "forecast":
                reason = "Не пройдены: " + ", ".join(failed[:3]) if failed else (
                    "Не все Value-гейты подтверждены."
                )
            elif status == "near_strong":
                gap = max(0.0, float(STRONG_FORECAST_MIN_PROB) - probability)
                reason = (
                    f"До порога {STRONG_FORECAST_MIN_PROB:.0%} не хватает "
                    f"{gap:.1%}."
                )
            elif status == "provisional":
                support = str(card.get("model_support_status") or "не указан")
                reason = (
                    f"Недостаточно истории: дома {int(summary.get('home_team_sample') or 0)}/"
                    f"{MIN_FAVORITE_HISTORY}, в гостях "
                    f"{int(summary.get('away_team_sample') or 0)}/{MIN_FAVORITE_HISTORY}; "
                    f"поддержка модели: {support}. Ставка заблокирована."
                )
            elif status == "background":
                threshold = float(STRONG_FORECAST_MIN_PROB) * 0.9
                reason = (
                    f"Вероятность {probability:.1%} ниже порога почти сильного прогноза "
                    f"{threshold:.1%}. Оставлено только для ознакомления."
                )
            else:
                reason = "Все обязательные проверки пройдены."

            fixture_key = _dashboard_fixture_identity(card)

            item = {
                "card": card,
                "kickoff": kickoff,
                "status": status,
                "family": family,
                "family_label": _DASHBOARD_FAMILY_LABELS.get(family, family),
                "pick": pick,
                "probability": probability_for_display,
                "home_sample": int(summary.get("home_team_sample") or 0),
                "away_sample": int(summary.get("away_team_sample") or 0),
                "odds": odds,
                "market_quotes": [] if approved_only else _dashboard_market_quotes(card, family),
                "one_x_two_quotes": [] if approved_only else _dashboard_real_1x2_quotes(card),
                "probabilities_1x2": {
                    "П1": num(card.get("p1")),
                    "X": num(card.get("px")),
                    "П2": num(card.get("p2")),
                },
                "ev": num(verdict.get("ev")) if status == "approved" else None,
                "edge": num(verdict.get("edge")) if status == "approved" else None,
                "stake": num(verdict.get("stake")) if status == "approved" else None,
                "bookmaker": bookmaker,
                "odds_source": odds_source,
                "reason": reason,
            }
            # Deduplicate only within the same fixture and market family.
            # A 72% total and a 68% home win are different events, not competing
            # versions of one prediction; retain both independent signals.
            rank = (
                _DASHBOARD_STATUS_PRIORITY[status],
                probability_for_display,
                float(item.get("ev") or 0.0),
                item["home_sample"] + item["away_sample"],
            )
            candidate_key = (fixture_key, family)
            previous = candidates.get(candidate_key)
            if previous is None or rank > previous["_rank"]:
                item["_rank"] = rank
                candidates[candidate_key] = item

    groups = {status: [] for status in _DASHBOARD_STATUS_PRIORITY}
    for item in candidates.values():
        item.pop("_rank", None)
        groups[item["status"]].append(item)
    for status in groups:
        groups[status].sort(key=lambda item: (
            item["kickoff"], -item["probability"], item["family_label"],
        ))
    return groups


def recommendation_group_html(status, items):
    """Render one compact recommendation table with full prices and AI evidence."""
    if status not in _DASHBOARD_STATUS_LABELS:
        return ""
    items = [item for item in (items or []) if isinstance(item, dict)]
    label = _DASHBOARD_STATUS_LABELS[status]
    hint = _DASHBOARD_STATUS_HINTS[status]
    if not items:
        empty = {
            "approved": "Сейчас нет матчей, прошедших все проверки.",
            "forecast": "Сейчас нет сильных прогнозов, заблокированных Value-гейтами.",
            "near_strong": "Сейчас нет прогнозов рядом с сильным порогом.",
            "provisional": "Нет предварительных прогнозов с неполной историей.",
            "background": "Нет фоновых прогнозов ниже почти сильного порога.",
        }[status]
        body = f"<div class='neo-empty-cell'>{esc(empty)}</div>"
    else:
        rows = []
        for item in items:
            kickoff = item.get("kickoff")
            time_text = (
                kickoff.strftime("%d.%m %H:%M")
                if isinstance(kickoff, datetime) else "—"
            )
            card = item.get("card") if isinstance(item.get("card"), dict) else {}
            odds = num(item.get("odds"))
            selected_price = (
                f"{esc(str(item.get('pick') or ''))} @ {odds:.2f}"
                if odds is not None else "нет подтверждённой цены"
            )
            selected_book = str(item.get("bookmaker") or "").strip()
            selected_source = str(item.get("odds_source") or "").strip()
            selected_quote_source = " · ".join(
                value for value in (selected_book, selected_source) if value
            )
            if status == "approved":
                ev = num(item.get("ev"))
                edge = num(item.get("edge"))
                stake = num(item.get("stake"))
                details = []
                if ev is not None:
                    details.append(f"EV {ev:+.1%}")
                if edge is not None:
                    details.append(f"Edge {edge:+.1%}")
                if stake is not None:
                    details.append(f"Kelly {stake:.2f}")
                gate_text = " · ".join(details) or "Все Value-гейты пройдены"
            else:
                gate_text = str(item.get("reason") or "")

            probabilities = item.get("probabilities_1x2")
            probabilities = probabilities if isinstance(probabilities, dict) else {}
            prob_text = " · ".join(
                f"{pick} {value:.0%}"
                for pick in ("П1", "X", "П2")
                if (value := num(probabilities.get(pick))) is not None
                and 0 <= value <= 1
            ) or "—"

            quote_rows = []
            for quote in item.get("one_x_two_quotes") or []:
                if not isinstance(quote, dict):
                    continue
                price = num(quote.get("odds"))
                if price is None:
                    continue
                pick = str(quote.get("pick") or "")
                book = str(quote.get("bookmaker") or "").strip()
                source = str(quote.get("source") or "").strip()
                quote_rows.append(
                    f"{esc(pick)} <b>{price:.2f}</b>"
                    + (f" <small>{esc(book)}</small>" if book else "")
                    + (f" <small>{esc(source)}</small>" if source else "")
                )
            one_x_two_text = (
                "<div class='neo-dashboard-odds-list'>"
                + "<br>".join(quote_rows)
                + "</div>"
                if quote_rows else
                "<span class='neo-ai-status'>Нет реальных котировок 1X2</span>"
            )
            market_quote_rows = []
            for quote in item.get("market_quotes") or []:
                price = num(quote.get("odds"))
                if price is None:
                    continue
                book = str(quote.get("bookmaker") or "").strip()
                source = str(quote.get("source") or "").strip()
                provenance = " · ".join(value for value in (book, source) if value)
                market_quote_rows.append(
                    f"{esc(quote.get('pick') or '')} <b>{price:.2f}</b>"
                    + (f" <small>{esc(provenance)}</small>" if provenance else "")
                )
            market_quotes_text = (
                "<div class='neo-dashboard-odds-list'>"
                + "<br>".join(market_quote_rows)
                + "</div>"
                if market_quote_rows else
                "<span class='neo-ai-status'>Нет подтверждённых котировок этого рынка</span>"
            )
            family_probability = num(item.get("probability"))
            probability_text = (
                f"Рынок: <b>{family_probability:.1%}</b>"
                if family_probability is not None else "Рынок: —"
            ) + f"<br><small>1X2: {esc(prob_text)}</small>"
            history_text = (
                f"{int(item.get('home_sample') or 0)}/"
                f"{int(item.get('away_sample') or 0)}"
            )
            ai_html = _dashboard_ai_details(card)
            rows.append(
                "<tr>"
                f"<td class='neo-time'>{esc(time_text)}</td>"
                f"<td>{_dashboard_fixture_html(card)}</td>"
                f"<td>{esc(item.get('family_label') or '—')}<br><b>{esc(item.get('pick') or '—')}</b></td>"
                f"<td>{probability_text}</td>"
                f"<td>{one_x_two_text}</td>"
                f"<td>{market_quotes_text}<small>Цена выбранного рынка: <b>{selected_price}</b> {esc(selected_quote_source)}</small></td>"
                f"<td>{esc(history_text)}</td>"
                f"<td>{esc(gate_text)}<br>{ai_html}</td>"
                "</tr>"
            )
        body = (
            "<div class='neo-table-scroll'><table class='neo-match-table neo-recommendation-table'>"
            "<thead><tr><th>Время</th><th>Матч / турнир</th><th>Рынок / выбор</th>"
            "<th>Вероятность выбранного рынка / 1X2</th><th>Реальные коэффициенты 1X2</th>"
            "<th>Все котировки выбранного рынка</th><th>История Д/Г</th><th>Допуск / AI</th></tr></thead>"
            "<tbody>" + "".join(rows) + "</tbody></table></div>"
        )
    return (
        "<section class='neo-panel neo-matches-panel'>"
        "<div class='neo-panel-heading'><div>"
        f"<h3>{esc(label)}</h3><div class='neo-ranking-disclaimer'>{esc(hint)}</div>"
        "</div>"
        f"<span class='neo-count-pill'>Сигналов: {len(items)} · "
        f"Матчей: {dashboard_unique_fixture_count(items)}</span></div>"
        + body
        + "</section>"
    )


def _dashboard_latest_ai_status(report):
    """Return the latest explicit TOP MATCHES status from the last scanner run."""
    if not isinstance(report, list):
        return ""
    for line in reversed(report):
        value = str(line or "").strip()
        token = "TOP MATCHES · AI STATUS:"
        if token in value:
            return value.split(token, 1)[1].strip()
    return ""


def dashboard_schedule_diagnostics(
    cards, *, now=None, period_end=None, selected_league=None,
):
    """Explain which saved fixtures are visible to the selected dashboard window."""
    now = now or datetime.now(app_timezone())
    result = {
        "total": 0,
        "in_period": 0,
        "missing_kickoff": 0,
        "already_started": 0,
        "outside_period": 0,
        "valid_1x2": 0,
        "upcoming_1x2": 0,
        "winner_validation_deferred": 0,
        "context_confirmed": 0,
    }
    seen = set()
    for card in cards if isinstance(cards, list) else []:
        if not isinstance(card, dict):
            continue
        league = str(card.get("league") or card.get("div") or "").strip()
        if selected_league and selected_league != "Все турниры" and league != selected_league:
            continue
        identity = _dashboard_fixture_identity(card)
        if identity in seen:
            continue
        seen.add(identity)
        result["total"] += 1

        probabilities = [num(card.get(key)) for key in ("p1", "px", "p2")]
        valid_1x2 = (
            all(value is not None and 0 <= value <= 1 for value in probabilities)
            and 0.90 <= sum(probabilities) <= 1.10
        )
        if valid_1x2:
            result["valid_1x2"] += 1

        kickoff = fixture_kickoff_local(card)
        if kickoff is None:
            result["missing_kickoff"] += 1
        elif kickoff <= now:
            result["already_started"] += 1
        elif period_end is not None and kickoff >= period_end:
            result["outside_period"] += 1
        else:
            result["in_period"] += 1
            if valid_1x2:
                result["upcoming_1x2"] += 1
                validation = card.get("winner_market_validation_report")
                if isinstance(validation, dict) and validation.get("state") == "deferred":
                    result["winner_validation_deferred"] += 1
                context = card.get("context_quality")
                if isinstance(context, dict) and context.get("strong_value_eligible") is True:
                    result["context_confirmed"] += 1
    return result


def dashboard_needs_fresh_schedule(schedule):
    """Tell the user when the dashboard only contains already-started fixtures."""
    if not isinstance(schedule, dict):
        return False
    try:
        total = int(schedule.get("total") or 0)
        in_period = int(schedule.get("in_period") or 0)
        already_started = int(schedule.get("already_started") or 0)
    except (TypeError, ValueError, OverflowError):
        return False
    return total > 0 and in_period == 0 and already_started == total


def dashboard_primary_statuses_to_render(groups):
    """Return only non-empty recommendation categories for the main dashboard.

    Empty approved/strong panels consume most of the first screen when every
    fixture is correctly held in the forecast-only categories. Those empty
    panels should not hide the available informational forecasts.
    """
    if not isinstance(groups, dict):
        return ()
    return tuple(
        status for status in ("approved", "forecast", "near_strong")
        if groups.get(status)
    )


def dashboard_model_coverage_diagnostics(cards):
    """Explain why saved forecasts are still provisional or background.

    This is a read-only diagnostic. It does not change forecast labels, minimum
    history, probability thresholds, bookmaker validation or betting gates.
    """
    support_counts = {
        "team_supported": 0,
        "league_only": 0,
        "prior_only": 0,
        "partial_history": 0,
        "unknown": 0,
    }
    result = {
        "total": 0,
        "support_counts": support_counts,
        "sufficient_team_history": 0,
        "strong_1x2_forecasts": 0,
        "below_strong_probability": 0,
        "insufficient_history": 0,
        "examples": [],
    }
    for card in cards if isinstance(cards, list) else []:
        if not isinstance(card, dict):
            continue
        result["total"] += 1
        support = str(card.get("model_support_status") or "unknown").strip().casefold()
        if support not in support_counts:
            support = "unknown"
        support_counts[support] += 1

        features = card.get("independent_features")
        features = features if isinstance(features, dict) else {}
        home_sample = num(features.get("home_home_sample")) or 0
        away_sample = num(features.get("away_away_sample")) or 0
        history_ok = (
            home_sample >= MIN_FAVORITE_HISTORY
            and away_sample >= MIN_FAVORITE_HISTORY
        )
        if history_ok:
            result["sufficient_team_history"] += 1
        else:
            result["insufficient_history"] += 1

        summary = market_forecast_summary(card, "winner")
        probability = num(summary.get("probability")) if summary else None
        strong = bool(
            support == "team_supported"
            and history_ok
            and probability is not None
            and probability >= STRONG_FORECAST_MIN_PROB
        )
        if strong:
            result["strong_1x2_forecasts"] += 1
        elif history_ok and probability is not None:
            result["below_strong_probability"] += 1

        if (
            len(result["examples"]) < 6
            and (support != "team_supported" or not history_ok)
        ):
            result["examples"].append({
                "match": match_name(card),
                "league": str(card.get("league") or card.get("div") or "Лига не указана"),
                "support": support,
                "home_sample": int(home_sample),
                "away_sample": int(away_sample),
            })
    return result
