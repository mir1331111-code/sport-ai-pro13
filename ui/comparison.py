"""Responsive 1X2 view. The forecast and quote eligibility come from the existing board."""
from hashlib import sha256
from pathlib import Path

import streamlit as st

from ui.tabs.dashboard_metrics import _https_image_url

ROOT = Path(__file__).parent
PICKS = ("П1", "X", "П2")
compare = st.components.v2.component(
    "sportai_comparison",
    html='<section class="compare" aria-label="Сравнение прогнозов"></section>',
    css=(ROOT / "comparison.css").read_text(encoding="utf-8"),
    js=(ROOT / "comparison.js").read_text(encoding="utf-8"),
)


def summary(key, fixture, row):
    card = fixture["card"]
    names = row["Матч"].split(" — ", 1)
    if len(names) != 2:
        names = [card.get("home_team") or row["Матч"], card.get("away_team") or "Гости"]
    forecast = [row[p] for p in PICKS]
    winner = forecast.index(max(forecast))
    price = row["Коэф."]
    expiry = fixture.get("price_expires")
    if expiry is None:
        price = None
    market = fixture["market_only"]
    ev = price * forecast[winner] - 1 if price and not market else None
    warnings = []
    if ev is not None:
        if ev >= .20:
            warnings.append("Сверьте цену")
        if not fixture.get("provider_time_verified"):
            warnings.append("Нет времени линии")
        if card.get("model_support_status") != "team_supported" or card.get("model_history_stale"):
            warnings.append("Мало актуальных данных")
    provider = fixture.get("provider_at")
    return {
        "market": market, "warning": " · ".join(warnings),
        "received": row["Получено"],
        "updated": provider.astimezone(fixture["kickoff"].tzinfo).strftime("%H:%M")
        if price and provider and fixture.get("provider_time_verified") else None,
        "id": sha256(str(key).encode()).hexdigest()[:24],
        "names": names,
        "badges": [_https_image_url(card.get(k)) for k in ("home_badge", "away_badge")],
        "start": row["Начало"], "kickoff": fixture["kickoff"].timestamp(),
        "league": row["Лига"], "source": row["Источник"],
        "p": forecast, "k": winner, "price": price, "book": row["Букмекер"],
        "expires": expiry.timestamp() if expiry else None,
        "fair": 1 / forecast[winner],
        "ev": ev,
    }


def render(fixtures, rows, now, best_only):
    items = [summary(key, fixture, row) for (key, fixture), row in zip(fixtures.items(), rows, strict=True)]
    result = compare(
        key="comparison_best" if best_only else "comparison_all",
        data={"matches": items, "now": now.timestamp()}, on_open_change=lambda: None,
    )
    # Only allow a request for a fixture still in the current server-side filter.
    return next((key for key, item in zip(fixtures, items) if item["id"] == result.open), None)
