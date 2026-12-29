from __future__ import annotations

import re
from datetime import datetime, timezone

from betting.market_consensus import MAX_BOOKMAKERS, VALIDATED_1X2_BOOKMAKERS
from data.sstats_common import _sstats_unwrap


def _sstats_float(value):
    try:
        number = float(str(value).replace(",", "."))
        return number if 1.01 < number <= 100 else None
    except (TypeError, ValueError):
        return None


def _sstats_line(text):
    found = re.search(r"(?<!\d)(\d{1,2}(?:[.,]\d{1,2})?)(?!\d)", str(text or ""))
    if not found:
        return None
    try:
        return float(found.group(1).replace(",", "."))
    except ValueError:
        return None


def _sstats_flat_bets(odds_payload):
    """Yield (market, bookmaker) from compact Game.odds or full Odds response."""
    if isinstance(odds_payload, dict):
        odds_payload = odds_payload.get("data", odds_payload.get("odds", []))
    if not isinstance(odds_payload, list):
        return
    for item in odds_payload:
        if not isinstance(item, dict):
            continue
        # Compact /Games/list response: item itself is ApiSaBet. Some
        # detailed feeds also flatten bookmakerName onto each market row.
        if "marketName" in item or "marketId" in item:
            flat_book = item.get("bookmakerName") or item.get("bookmaker") or ""
            if isinstance(flat_book, dict):
                flat_book = (
                    flat_book.get("name") or flat_book.get("bookmakerName")
                    or flat_book.get("title")
                )
            yield item, str(flat_book or "").strip()
            continue
        # Detailed /Odds/{gameId} response: bookmaker object contains ApiSaBet[].
        nested = item.get("odds")
        bookmaker_raw = item.get("bookmakerName") or item.get("bookmaker")
        if isinstance(bookmaker_raw, dict):
            bookmaker_raw = (
                bookmaker_raw.get("name") or bookmaker_raw.get("bookmakerName")
                or bookmaker_raw.get("title")
            )
        bookmaker = str(bookmaker_raw or item.get("name") or "").strip()
        if isinstance(nested, list):
            for bet in nested:
                if isinstance(bet, dict):
                    yield bet, bookmaker


def _asian_pick(label, row):
    """The first digit can be the side, and the sign belongs to that side."""
    text = label.casefold().replace("−", "-").replace(",", ".")
    match = re.fullmatch(
        r"(home(?: team)?|away(?: team)?|[пф]?[12]|хозяева|гости)"
        r"(?:\s*\(?\s*([+-]?\s*\d{1,2}(?:\.\d{1,2})?)\s*\)?)?", text,
    )
    if not match:
        return None
    home = match[1] in {"home", "home team", "1", "п1", "ф1", "хозяева"}
    raw = match[2]
    if raw is None:
        raw = next((row.get(k) for k in ("handicap", "point", "line", "points", "param")
                    if row.get(k) not in (None, "")), None)
    try:
        line = float(str(raw).replace(" ", "").replace(",", ".").replace("−", "-"))
    except ValueError:
        return None
    if not -20 <= line <= 20 or not (line * 4).is_integer():
        return None
    return ("Ф1 " if home else "Ф2 ") + (f"{line:+g}" if line else "0")


# Exact full-match contracts. Team, period and compound bets share outcome
# labels with these markets, but settle on different events.
_BTTS = {"both teams score", "both teams to score", "btts", "обе забьют", "обе команды забьют"}
_ASIAN = {"asian handicap", "asian handicap goals", "goals asian handicap", "азиатская фора"}
_GOALS = {
    "total", "totals", "over under", "over under total", "over under match", "total over under",
    "total goals", "goals total", "total goal", "goal total", "over under goals", "goals over under",
    "total goals over under", "total over under goals", "match goals", "match total",
    "тотал голов", "тотал гола", "голы тотал",
}
_CORNERS = {"total corners", "corners total", "corners over under", "over under corners",
            "total corners over under", "тотал угловых", "угловые тотал"}
_CARDS = {"total cards", "cards total", "cards over under", "over under cards", "total cards over under",
          "тотал карточек", "карточки тотал"}


def _sstats_parse_markets(odds_payload, *, keep_books=()):
    """Normalize SStats markets while keeping 1X2 odds from one coherent book.

    Only explicit full-time result markets are accepted as 1X2. A complete
    bookmaker line is selected as a unit; prices from different bookmakers
    are never stitched together for market de-vigging.
    """
    prices = {
        "total_market_odds": {},
        "btts_market_odds": {},
        "stat_market_odds": {},
        "asian_handicap_market_odds": {},
    }
    bookmaker_by_pick = {}
    one_x_two_by_book = {}
    complete_by_book = {}

    def _record(selection, odd, bookmaker, group):
        prices[group].setdefault(selection, []).append((odd, bookmaker))

    def _market_key(value):
        return re.sub(r"[^a-zа-яё0-9]+", " ", str(value or "").casefold()).strip()

    def _book_key(value):
        # Provider casing/spacing differences must not count as two books.
        return re.sub(r"\s+", " ", str(value or "").strip()).casefold()

    def _is_full_time_1x2(value):
        market = _market_key(value)
        # Explicit period/market qualifiers must never be mistaken for full-time 1X2.
        excluded = (
            "first half", "1st half", "half time", "half-time", "second half",
            "2nd half", "extra time", "penalty", "to qualify", "corners",
            "corner", "cards", "handicap", "asian", "period",
        )
        if any(term in market for term in excluded):
            return False
        exact = {
            "1x2", "match result", "full time result", "fulltime result",
            "match winner", "90 minutes result", "90 min result",
            "result after 90 minutes", "1x2 90 minutes", "1x2 regular time",
        }
        return market in exact | {
            "full time winner", "fulltime winner", "full time match result",
            "full time match winner", "match result full time", "match winner full time",
            "1x2 full time", "full time 1x2", "90 minutes winner", "90 min winner",
        }

    for bet, bookmaker in _sstats_flat_bets(odds_payload):
        market_raw = bet.get("marketName") or bet.get("market") or bet.get("name") or ""
        if isinstance(market_raw, dict):
            market_raw = market_raw.get("name") or market_raw.get("title") or ""
        market_name = str(market_raw).strip()
        price_rows = bet.get("odds") or bet.get("values") or bet.get("outcomes") or []
        if not isinstance(price_rows, list):
            continue

        full_time_1x2 = _is_full_time_1x2(market_name)
        market = _market_key(re.sub(r"\s*\(?\d{1,2}(?:[.,]\d+)?\)?$", "", market_name))
        market = re.sub(r"^(?:full time|fulltime) | (?:full time|fulltime)$", "", market)
        if not full_time_1x2 and market not in _BTTS | _ASIAN | _GOALS | _CORNERS | _CARDS:
            continue
        market_quotes = {}
        for price_row in price_rows:
            if not isinstance(price_row, dict):
                continue
            label = str(
                price_row.get("name") or price_row.get("label")
                or price_row.get("valueName") or price_row.get("outcomeName")
                or price_row.get("selectionName") or price_row.get("outcome") or ""
            ).strip()
            fields = ("value", "odd", "price", "odds")
            if not label and any(price_row.get(k) is not None for k in fields[1:]):
                label = str(price_row.get("value") or "").strip()
                fields = fields[1:]
            label_norm = label.casefold()
            raw_odd = next(
                (price_row.get(field) for field in fields
                 if price_row.get(field) not in (None, "")),
                None,
            )
            odd = _sstats_float(raw_odd)
            if odd is None:
                continue

            # Only a named full-time 1X2 market qualifies; plain "winner" is ambiguous.
            if full_time_1x2:
                selection = None
                label_key = _market_key(label)
                if (
                    label_norm in ("1", "home", "home win", "п1", "1 (home)")
                    or label_key in {"home team", "home side", "home win"}
                ):
                    selection = "П1"
                elif (
                    label_norm in ("x", "х", "draw", "tie", "ничья")
                    or label_key == "the draw"
                ):
                    selection = "X"
                elif (
                    label_norm in ("2", "away", "away win", "п2", "2 (away)")
                    or label_key in {"away team", "away side", "away win"}
                ):
                    selection = "П2"
                if selection:
                    book_key = str(bookmaker or "").strip()
                    one_x_two_by_book.setdefault(book_key, {}).setdefault(selection, []).append(odd)
                    market_quotes.setdefault(selection, set()).add(odd)
                continue

            # Both teams to score.
            if market in _BTTS:
                if label_norm in ("yes", "да", "both", "true"):
                    _record("BTTS Да", odd, bookmaker, "btts_market_odds")
                elif label_norm in ("no", "нет", "false"):
                    _record("BTTS Нет", odd, bookmaker, "btts_market_odds")
                continue

            if market in _ASIAN:
                pick = _asian_pick(label, price_row)
                if pick and bookmaker:
                    _record(pick, odd, bookmaker, "asian_handicap_market_odds")
                continue

            # SStats usually labels totals "Over 2.5"/"Under 2.5",
            # but some feeds put the line first ("2.5 Over") or use
            # the compact Russian forms "ТБ 2.5"/"ТМ 2.5".
            # A bare numeric outcome is never enough to infer a total side.
            is_over = (
                label_norm in ("over", "more", "больше", "o", "тб")
                or label_norm.startswith(("over ", "more ", "больше ", "o ", "тб "))
                or bool(re.match(
                    r"^\s*\d{1,2}(?:[.,]\d{1,2})?\s*(?:[-:]\s*)?(?:over|more|больше|тб)\b",
                    label_norm,
                ))
            )
            is_under = (
                label_norm in ("under", "less", "меньше", "u", "тм")
                or label_norm.startswith(("under ", "less ", "меньше ", "u ", "тм "))
                or bool(re.match(
                    r"^\s*\d{1,2}(?:[.,]\d{1,2})?\s*(?:[-:]\s*)?(?:under|less|меньше|тм)\b",
                    label_norm,
                ))
            )
            if is_over or is_under:
                line = _sstats_line(label)
                if line is None:
                    line = _sstats_line(market_name)
                if line is None:
                    for line_value in (
                        price_row.get("point"), price_row.get("line"),
                        price_row.get("handicap"), price_row.get("total"),
                        price_row.get("points"), price_row.get("param"),
                        bet.get("point"), bet.get("line"),
                        bet.get("handicap"), bet.get("total"),
                        bet.get("points"), bet.get("param"),
                    ):
                        if isinstance(line_value, (int, float)):
                            candidate_line = float(line_value)
                            if 0 <= candidate_line <= 20:
                                line = candidate_line
                                break
                        elif isinstance(line_value, str):
                            candidate_line = _sstats_line(line_value)
                            if candidate_line is not None and 0 <= candidate_line <= 20:
                                line = candidate_line
                                break
                if line is None:
                    continue
                line_text = f"{line:g}"
                key = ("ТБ " if is_over else "ТМ ") + line_text
                if market in _CORNERS:
                    _record("Угл " + key, odd, bookmaker, "stat_market_odds")
                elif market in _CARDS:
                    _record("Карты " + key, odd, bookmaker, "stat_market_odds")
                elif market in _GOALS:
                    _record(key, odd, bookmaker, "total_market_odds")

        # A consensus observation must be a complete market row from this response.
        # Conflicting outcomes or alternate rows without update times are ambiguous.
        book_name = str(bookmaker or "").strip()
        picks = ("П1", "X", "П2")
        if book_name and all(len(market_quotes.get(pick, ())) == 1 for pick in picks):
            triplet = tuple(next(iter(market_quotes[pick])) for pick in picks)
            if all(1.01 < odd <= 100 for odd in triplet) and 0.85 <= sum(1 / odd for odd in triplet) <= 1.35:
                name, lines = complete_by_book.setdefault(_book_key(book_name), (book_name, set()))
                lines.add(triplet)

    result = {
        "total_market_odds": {},
        "total_market_book_count": {},
        "total_market_confirmed": {},
        "btts_market_odds": {},
        "stat_market_odds": {},
        "asian_handicap_market_odds": {},
        "bookmaker_by_pick": bookmaker_by_pick,
        "one_x_two_diagnostics": {},
        "extra_market_source": "sstats",
        "source": "sstats",
    }

    # Preserve raw feed evidence for diagnostics, but publish a market line only
    # when all three outcomes belong to one named bookmaker and pass the sanity gate.
    complete_lines = [
        (sum(1 / odd for odd in triplet), name, dict(zip(("П1", "X", "П2"), triplet)))
        for name, lines in complete_by_book.values()
        if len(lines) == 1
        for triplet in lines
    ]
    complete_lines.sort(key=lambda item: (item[0], _book_key(item[1])))
    diagnostic_books = []
    anonymous_complete = []
    invalid_complete = []
    partial_books = []
    for book, selections in one_x_two_by_book.items():
        line = {
            pick: max(selections[pick])
            for pick in ("П1", "X", "П2")
            if selections.get(pick)
        }
        missing = [pick for pick in ("П1", "X", "П2") if pick not in line]
        implied_sum = (
            sum(1.0 / odd for odd in line.values())
            if len(line) == 3 else None
        )
        diagnostic_books.append({
            "bookmaker": str(book or "").strip() or "Букмекер не указан",
            "quotes": line,
            "missing_outcomes": missing,
            "implied_sum": round(implied_sum, 4) if implied_sum is not None else None,
        })
        if len(line) != 3:
            partial_books.append(diagnostic_books[-1])
        elif not (0.85 <= implied_sum <= 1.35):
            invalid_complete.append(diagnostic_books[-1])
        elif not str(book or "").strip():
            anonymous_complete.append(diagnostic_books[-1])

    if complete_lines:
        _, selected_book, selected_line = complete_lines[0]
        result.update(selected_line)
        result["bookmaker_by_pick"] = {
            pick: selected_book for pick in ("П1", "X", "П2")
        }
        status = "confirmed"
        reason = f"Полная линия П1/X/П2 получена от одного букмекера: {selected_book}."
    elif invalid_complete:
        status = "invalid_overround"
        reason = (
            "Все три исхода получены, но сумма обратных коэффициентов вышла "
            "за допустимый диапазон 0.85–1.35; линия отклонена."
        )
    elif anonymous_complete:
        status = "unverified_bookmaker"
        reason = (
            "Все три исхода присутствуют, но источник не указал букмекера. "
            "Линию нельзя надёжно подтвердить или использовать для de-vig."
        )
    elif partial_books or one_x_two_by_book:
        status = "partial"
        reason = (
            "SStats не прислал однозначную полную линию П1/X/П2 одного букмекера."
        )
    else:
        status = "missing"
        reason = "В ответе SStats не найден отдельный рынок полного времени 1X2."

    # Keep the displayed line as well as validated books in the bounded
    # diagnostics, even if other bookmakers have lower overround.
    diagnostic_lines = complete_lines[:1] + sorted(
        complete_lines[1:], key=lambda item: _book_key(item[1]) not in keep_books,
    )
    result["one_x_two_diagnostics"] = {
        "status": status,
        "reason": reason,
        "quotes_by_bookmaker": diagnostic_books[:8],
        "complete_bookmaker_count": len(complete_lines),
        "complete_lines": [
            {"bookmaker": book, "quotes": line} for _, book, line in diagnostic_lines[:MAX_BOOKMAKERS]
        ],
        "available_market_names": [],
    }

    for group in (
        "total_market_odds", "btts_market_odds", "stat_market_odds",
        "asian_handicap_market_odds",
    ):
        valid_by_key = {}
        for key, values in prices[group].items():
            valid = [
                (float(odd), str(book or "").strip())
                for odd, book in values
                if 1.01 < float(odd) <= 100.0
            ]
            # Every two-way market requires bookmaker identity on both sides.
            # Anonymous compact-feed values can never form a deviggable line.
            if group == "total_market_odds":
                # Totals require identifiable bookmakers even for display;
                # BTTS/stat quotes may remain visible without a book, but they
                # will not form a coherent pair or actionable recommendation.
                valid = [(odd, book) for odd, book in valid if book]
            if not valid:
                continue

            ordered = sorted(odd for odd, _book in valid)
            middle = len(ordered) // 2
            median = (
                ordered[middle] if len(ordered) % 2
                else (ordered[middle - 1] + ordered[middle]) / 2.0
            )
            credible = [
                (odd, book) for odd, book in valid
                if odd <= median * 1.25
            ]
            if group in {"total_market_odds", "stat_market_odds"}:
                credible = [(odd, book) for odd, book in credible if odd <= 8.0]
            if credible:
                valid_by_key[key] = credible

        pair_specs = []
        if group == "asian_handicap_market_odds":
            for key in valid_by_key:
                if key.startswith("Ф1 "):
                    opposite = -float(key.split()[1])
                    other = f"Ф2 {opposite:+g}" if opposite else "Ф2 0"
                    if other in valid_by_key:
                        pair_specs.append((key, other))
        elif group == "btts_market_odds":
            pair_specs.append(("BTTS Да", "BTTS Нет"))
        elif group == "total_market_odds":
            seen_lines = set()
            for key in valid_by_key:
                match = re.fullmatch(r"ТБ\s+(\d+(?:[.,]\d+)?)", key, re.I)
                if not match:
                    continue
                line = f"{float(match.group(1).replace(',', '.')):g}"
                if line not in seen_lines:
                    seen_lines.add(line)
                    pair_specs.append((f"ТБ {line}", f"ТМ {line}"))
        else:
            seen_lines = set()
            for key in valid_by_key:
                match = re.fullmatch(
                    r"(Угл|Карты)\s+ТБ\s+(\d+(?:[.,]\d+)?)", key, re.I
                )
                if not match:
                    continue
                prefix = "Угл" if match.group(1).casefold() == "угл" else "Карты"
                line = f"{float(match.group(2).replace(',', '.')):g}"
                identity = (prefix, line)
                if identity not in seen_lines:
                    seen_lines.add(identity)
                    pair_specs.append((f"{prefix} ТБ {line}", f"{prefix} ТМ {line}"))

        for over_key, under_key in pair_specs:
            by_book = {}
            for side, key in (("over", over_key), ("under", under_key)):
                for odd, book in valid_by_key.get(key, []):
                    book_key = _book_key(book)
                    if not book_key:
                        continue
                    quote = by_book.setdefault(book_key, {"name": book})
                    quote.setdefault(side, set()).add(odd)

            complete_lines = []
            for book_key, quotes in by_book.items():
                if len(quotes.get("over", ())) != 1 or len(quotes.get("under", ())) != 1:
                    continue
                over_odd, under_odd = next(iter(quotes["over"])), next(iter(quotes["under"]))
                overround = (1.0 / over_odd) + (1.0 / under_odd)
                if not (0.85 <= overround <= 1.35):
                    continue
                complete_lines.append((
                    overround, -(over_odd + under_odd), book_key,
                    quotes["name"], over_odd, under_odd,
                ))

            if complete_lines:
                # Pick the most efficient complete bookmaker line. Never mix
                # the best Over from one book with the best Under from another.
                _, _, _, selected_book, over_odd, under_odd = min(
                    complete_lines, key=lambda item: (item[0], item[1], item[2])
                )
                result[group][over_key] = over_odd
                result[group][under_key] = under_odd
                result["bookmaker_by_pick"][over_key] = selected_book
                result["bookmaker_by_pick"][under_key] = selected_book
                if group == "total_market_odds":
                    common_book_count = len(complete_lines)
                    for selection in (over_key, under_key):
                        result["total_market_book_count"][selection] = common_book_count
                        result["total_market_confirmed"][selection] = common_book_count >= 2

        # Keep one-sided lines visible as raw reference prices only.
        for key, credible in valid_by_key.items():
            if key in result[group]:
                continue
            best_odd, best_book = max(credible, key=lambda item: item[0])
            result[group][key] = best_odd
            if group == "total_market_odds":
                result["total_market_book_count"][key] = 0
                result["total_market_confirmed"][key] = False
            # A truly one-sided market has no opposing selection to devig.
            # If its pair was present but invalid, never keep one side's book ID.
            invalid_pair = any(
                key in pair and all(side in valid_by_key for side in pair)
                for pair in pair_specs
            )
            if best_book and not invalid_pair:
                result["bookmaker_by_pick"][key] = best_book
    return result

def _parse_sstats_timed_1x2(
    payload, event_id: str, received_at: datetime, *, reference_lines=(),
) -> tuple[dict | None, str]:
    data = _sstats_unwrap(payload)
    if not isinstance(data, dict):
        return None, "empty"
    if str(data.get("gameId") or "").strip() != event_id:
        return None, "wrong_fixture"
    try:
        updated = datetime.fromisoformat(str(data.get("updated") or "").replace("Z", "+00:00"))
    except ValueError:
        return None, "no_timestamp"
    if updated.utcoffset() is None or updated > received_at:
        return None, "invalid_timestamp"
    markets = data.get("markets")
    if not isinstance(markets, list):
        return None, "empty"

    labels = {
        "home": "1", "homewin": "1", "1": "1", "draw": "X", "tie": "X", "x": "X",
        "away": "2", "awaywin": "2", "2": "2",
    }
    fields = {"team", "winner", "selection", "position", "result", "outcome"}
    picks = {"П1": "1", "X": "X", "П2": "2"}
    referenced = {
        " ".join(str(entry.get("bookmaker") or "").casefold().split()): {
            name: _sstats_float(entry["quotes"].get(pick)) for pick, name in picks.items()
        }
        for entry in reference_lines
        if isinstance(entry, dict) and isinstance(entry.get("quotes"), dict)
    }
    bookmaker_rows = []
    eligible_markets = 0
    for market in markets:
        if not isinstance(market, dict):
            continue
        betting_type = re.sub(r"[^A-Z0-9]", "", str(market.get("bettingType") or "").upper())
        if betting_type not in {"HOMEDRAWAWAY", "1X2"}:
            continue
        period = str(market.get("periodType") or "")
        scope = re.sub(r"[^A-Z0-9]", "", str(market.get("bettingScope") or "").upper())
        if (period, scope) not in {("3", "FULLTIME"), ("3", ""), ("", "FULLTIME")}:
            continue
        outcomes = market.get("outcomes")
        if not isinstance(outcomes, list):
            continue
        eligible_markets += 1
        bookmaker = market.get("bookmakerName")
        selections, unlabeled, labeled_ids = {}, [], {}
        draw_without_key = None
        for outcome in outcomes:
            if not isinstance(outcome, dict) or outcome.get("handicap") not in (None, "", 0, "0", "0.0"):
                continue
            price = _sstats_float(outcome.get("value"))
            if price is None:
                continue
            params = outcome.get("parameters")
            params = params if isinstance(params, dict) else {}
            raw_key = str(outcome.get("key") or "").strip().casefold()
            keys = [str(value or "") for field, value in params.items() if str(field).casefold() in fields]
            if "=" in raw_key:
                keys.extend(
                    value for key, _, value in (part.partition("=") for part in raw_key.split(","))
                    if key.strip() in fields
                )
            else:
                keys.append(raw_key)
            normalized = {re.sub(r"[^a-z0-9]", "", key.casefold()) for key in keys}
            picked = {labels[key] for key in normalized if key in labels}
            outcome_id = str(outcome.get("outcomeId") or "").strip()
            if len(picked) > 1:
                break
            if picked:
                name = picked.pop()
                if name in selections and selections[name] != price:
                    break
                selections[name] = price
                labeled_ids[outcome_id] = name
            else:
                unlabeled.append(price)
                if outcome_id == "3" and not raw_key and not params:
                    draw_without_key = price
        else:
            # Flashfootball's full-time market 1 sends the draw with ID 3 and
            # an empty key. Require the companion home/away IDs in that same market.
            if (str(market.get("marketId")) == "1" and betting_type == "HOMEDRAWAWAY"
                    and len(outcomes) == 3 and labeled_ids == {"1": "1", "2": "2"}
                    and draw_without_key is not None and unlabeled == [draw_without_key]):
                selections["X"] = draw_without_key
            elif len(selections) < 3 and unlabeled:
                anchor = referenced.get(" ".join(str(bookmaker or "").casefold().split()))
                # An exact, distinct three-price match from this same bookmaker can
                # resolve provider label aliases without assuming the order of its outcomes.
                observed_prices = [*selections.values(), *unlabeled]
                if (anchor and len(observed_prices) == len(set(observed_prices)) == 3
                        and set(anchor.values()) == set(observed_prices)
                        and all(anchor[name] == price for name, price in selections.items())):
                    selections = anchor
            bookmaker_rows.append({
                "marketName": "Full Time Result", "bookmakerName": bookmaker,
                "odds": [{"name": name, "value": price} for name, price in selections.items()],
            })
    result = _sstats_parse_markets(bookmaker_rows, keep_books=VALIDATED_1X2_BOOKMAKERS)
    if result["one_x_two_diagnostics"]["status"] != "confirmed":
        return None, "incomplete" if eligible_markets else "no_full_time_market"
    result["odds_received_at"] = received_at.isoformat()
    result["odds_provider_updated_at"] = updated.astimezone(timezone.utc).isoformat()
    return result, "confirmed"
