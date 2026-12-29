from __future__ import annotations

import re
from collections import defaultdict
from typing import Optional


def _market_number(market_name: str, fallback=None):
    """Read the line from Highlightly names such as 'Total Goals 2.5'."""
    patterns = (
        r"total\s+goals?\s*[:\-]?\s*([+-]?\d+(?:[.,]\d+)?)",
        r"total\s+corners?\s*[:\-]?\s*([+-]?\d+(?:[.,]\d+)?)",
        r"total\s+cards?\s*[:\-]?\s*([+-]?\d+(?:[.,]\d+)?)",
        r"(?:totals?|over/under|corners?|cards?)\s*[:\-]?\s*([+-]?\d+(?:[.,]\d+)?)",
    )
    text = str(market_name or "").casefold()
    for pattern in patterns:
        found = re.search(pattern, text)
        if found:
            try:
                return float(found.group(1).replace(",", "."))
            except ValueError:
                pass
    try:
        return float(fallback)
    except (TypeError, ValueError):
        return None


def _parse_highlightly_odds(odds_entries: list, wanted_ids: set, logs=None) -> Optional[dict]:
    """Normalize documented Highlightly markets into NEURO BET PRO market keys.

    If multiple bookmakers quote the same selection, keep the best available price.
    Never combine prices from different market names or guess a missing outcome.
    """
    prices = {
        "П1": [], "X": [], "П2": [],
        "total_market_odds": defaultdict(list),
        "btts_market_odds": defaultdict(list),
        "stat_market_odds": defaultdict(list),
        "asian_handicap_market_odds": defaultdict(list),
    }
    found_match = False

    for entry in odds_entries or []:
        if not isinstance(entry, dict) or str(entry.get("matchId", "")) not in wanted_ids:
            continue
        found_match = True
        for market in entry.get("odds") or []:
            if not isinstance(market, dict):
                continue
            market_type = str(market.get("type") or "prematch").casefold()
            if market_type not in ("prematch", "pre-match", ""):
                continue
            market_name = str(market.get("market") or market.get("name") or "").strip()
            mname = market_name.casefold()
            selections = market.get("values") or market.get("odds") or market.get("outcomes") or []
            for outcome in selections:
                if not isinstance(outcome, dict):
                    continue
                label = str(
                    outcome.get("value") or outcome.get("label") or outcome.get("name") or ""
                ).strip().casefold()
                raw_price = outcome.get("odd", outcome.get("price", outcome.get("odds")))
                try:
                    price = float(raw_price)
                except (TypeError, ValueError):
                    continue
                if not 1.01 < price <= 100:
                    continue

                # Full Time Result is the documented 1X2 market.
                if any(term in mname for term in (
                    "full time result", "match result", "1x2", "3-way", "winner"
                )):
                    if label in ("home", "1", "home win"):
                        prices["П1"].append(price)
                    elif label in ("draw", "x", "tie"):
                        prices["X"].append(price)
                    elif label in ("away", "2", "away win"):
                        prices["П2"].append(price)
                    continue

                # Both Teams to Score has Yes/No selections, not a goals line.
                if "both teams" in mname or "btts" in mname or "обе заб" in mname:
                    if label in ("yes", "да", "both", "true"):
                        prices["btts_market_odds"]["BTTS Да"].append(price)
                    elif label in ("no", "нет", "false"):
                        prices["btts_market_odds"]["BTTS Нет"].append(price)
                    continue

                # Asian Handicap variants carry the home and away line in the
                # market label, e.g. "Asian Handicap -1.25/+1.25".
                if "asian handicap" in mname or "asian handicap" in label:
                    nums = re.findall(r"[+-]?\d+(?:[.,]\d+)?", market_name)
                    if nums and label in ("home", "1", "home win"):
                        line = nums[0].replace(",", ".")
                        prices["asian_handicap_market_odds"][f"Ф1 {line}"].append(price)
                    elif nums and label in ("away", "2", "away win"):
                        line = (nums[1] if len(nums) > 1 else str(-float(nums[0].replace(",", ".")))).replace(",", ".")
                        prices["asian_handicap_market_odds"][f"Ф2 {line}"].append(price)
                    continue

                is_over = label in ("over", "more", "больше", "o") or label.startswith(("over ", "больше "))
                is_under = label in ("under", "less", "меньше", "u") or label.startswith(("under ", "меньше "))
                if not (is_over or is_under):
                    continue

                fallback_line = outcome.get("point", outcome.get("handicap", market.get("point")))
                line = _market_number(market_name, fallback_line)
                if line is None:
                    continue
                line_text = f"{line:g}"
                side = "ТБ " if is_over else "ТМ "
                if "corner" in mname or "углов" in mname:
                    prices["stat_market_odds"][("Угл ТБ " if is_over else "Угл ТМ ") + line_text].append(price)
                elif "card" in mname or "booking" in mname or "карточ" in mname:
                    prices["stat_market_odds"][("Карты ТБ " if is_over else "Карты ТМ ") + line_text].append(price)
                elif any(term in mname for term in ("total", "goal", "over/under", "гол")):
                    prices["total_market_odds"][side + line_text].append(price)

    if not found_match:
        return None

    result = {
        "total_market_odds": {},
        "btts_market_odds": {},
        "stat_market_odds": {},
        "asian_handicap_market_odds": {},
        "extra_market_source": "highlightly",
        "source": "highlightly",
    }
    for key in ("П1", "X", "П2"):
        if prices[key]:
            result[key] = max(prices[key])
    for group in (
        "total_market_odds", "btts_market_odds", "stat_market_odds",
        "asian_handicap_market_odds",
    ):
        for key, values in prices[group].items():
            valid = [
                float(odd) for odd in values
                if 1.01 < float(odd) <= 100.0
            ]
            if not valid:
                continue
            ordered = sorted(valid)
            middle = len(ordered) // 2
            median = (
                ordered[middle] if len(ordered) % 2
                else (ordered[middle - 1] + ordered[middle]) / 2.0
            )
            credible = [odd for odd in valid if odd <= median * 1.25]
            if group in {"total_market_odds", "stat_market_odds"}:
                credible = [odd for odd in credible if odd <= 8.0]
            if credible:
                result[group][key] = max(credible)
    return result
