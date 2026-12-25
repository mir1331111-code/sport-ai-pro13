"""SStats.net football API adapter.

Owns parsing, cache access and request handling for SStats. Public functions
are re-exported from :mod:`data.sources` for backwards compatibility.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests
from requests.adapters import HTTPAdapter

try:
    from urllib3.util.retry import Retry
    _HAS_RETRY = True
except Exception:
    _HAS_RETRY = False

from security import cache_get, cache_put, _cache_path
from data.team_names import normalize_team
from betting.market_consensus import MAX_BOOKMAKERS, VALIDATED_1X2_BOOKMAKERS


def _norm_name(value: str) -> str:
    try:
        return normalize_team(value)
    except Exception:
        return re.sub(r"[^a-zа-я0-9]", "", (value or "").lower())


def _parse_provider_date(value) -> Optional[datetime]:
    """Parse SStats timestamps without dropping their UTC offset."""
    if value is None:
        return None
    source = str(value).strip()
    if not source:
        return None
    try:
        # fromisoformat preserves +00:00 / Z, which is essential when converting
        # the provider kickoff to the app's configured timezone.
        return datetime.fromisoformat(source.replace("Z", "+00:00"))
    except (TypeError, ValueError, OverflowError):
        pass
    for fmt in (
        "%d/%m/%Y %H:%M", "%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d",
        "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
    ):
        try:
            return datetime.strptime(source, fmt)
        except (TypeError, ValueError, OverflowError):
            continue
    return None


def _session(*, retries=True) -> requests.Session:
    session = requests.Session()
    if _HAS_RETRY and retries:
        retry = Retry(
            total=3, connect=3, read=3, backoff_factor=1.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=frozenset(["GET", "HEAD"]),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(
            max_retries=retry, pool_connections=20, pool_maxsize=20
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0 Chrome/120.0"})
    session.trust_env = False
    session.proxies = {"http": None, "https": None}
    return session


_sess = _session()
_timed_odds_session = _session(retries=False)
NO_PROXY = {"http": None, "https": None, "all": None}


# ============ SSTATS.NET FREE FOOTBALL API ============
SSTATS_API_BASE = "https://api.sstats.net"


def _sstats_unwrap(payload):
    """Unwrap the documented ApiResponse envelope without assuming non-null data."""
    if isinstance(payload, dict):
        if str(payload.get("status") or "").casefold() == "error":
            raise ValueError(str(payload.get("message") or "SStats API returned an error"))
        return payload.get("data")
    return payload


def _sstats_timezone():
    """Return app-local date and integer UTC offset required by SStats."""
    zone_name = str(os.environ.get("APP_TIMEZONE") or "").strip()
    if not zone_name:
        try:
            import streamlit as st
            zone_name = str(st.secrets.get("APP_TIMEZONE", "") or "").strip()
        except Exception:
            zone_name = ""
    zone_name = zone_name or "Europe/Warsaw"
    try:
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo(zone_name))
        offset = now.utcoffset()
        offset_hours = int(round(offset.total_seconds() / 3600)) if offset is not None else 3
        return now, max(-12, min(12, offset_hours))
    except Exception:
        return datetime.now(), 3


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

    def _record(selection, odd, bookmaker, group=None):
        target = prices[group] if group else prices
        values = target.setdefault(selection, []) if group else target.setdefault(selection, [])
        values.append((odd, bookmaker))
        
    def _market_key(value):
        return re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()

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
        if market in exact:
            return True
        return bool(re.search(r"\b(full time|fulltime|90 min|90 minutes)\b.*\b(result|winner)\b", market))

    for bet, bookmaker in _sstats_flat_bets(odds_payload):
        market_raw = bet.get("marketName") or bet.get("market") or bet.get("name") or ""
        if isinstance(market_raw, dict):
            market_raw = market_raw.get("name") or market_raw.get("title") or ""
        market_name = str(market_raw).strip()
        market = market_name.casefold()
        price_rows = bet.get("odds") or bet.get("values") or bet.get("outcomes") or []
        if not isinstance(price_rows, list):
            continue

        full_time_1x2 = _is_full_time_1x2(market_name)
        market_quotes = {}
        for price_row in price_rows:
            if not isinstance(price_row, dict):
                continue
            label = str(
                price_row.get("name") or price_row.get("label")
                or price_row.get("valueName") or price_row.get("outcomeName")
                or price_row.get("selectionName") or price_row.get("outcome") or ""
            ).strip()
            label_norm = label.casefold()
            raw_odd = next(
                (price_row.get(field) for field in ("value", "odd", "price", "odds")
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
            if any(term in market for term in ("both teams", "btts", "обе заб", "обе команды забьют")):
                if label_norm in ("yes", "да", "both", "true"):
                    _record("BTTS Да", odd, bookmaker, "btts_market_odds")
                elif label_norm in ("no", "нет", "false"):
                    _record("BTTS Нет", odd, bookmaker, "btts_market_odds")
                continue

            # Totals, including corners/cards. Reject period-specific and handicap
            # markets before looking at the outcome label: "Over 3.5" alone does not
            # prove that the market is full-time goals.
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
            is_period_market = any(term in market for term in (
                "first half", "1st half", "half time", "half-time",
                "second half", "2nd half", "extra time", "period",
                "1st period", "2nd period", "3rd period",
            ))
            is_handicap_market = any(term in market for term in (
                "handicap", "asian", "фора", "spread",
            ))
            if (is_over or is_under) and not is_period_market and not is_handicap_market:
                # Some SStats responses put the line in a structured field while
                # the outcome label is only "Over"/"Under" and marketName is "Total".
                # Read these fields only after rejecting period/handicap markets above.
                line = _sstats_line(label) or _sstats_line(market_name)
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
                if any(term in market for term in ("corner", "corners", "углов")):
                    key = ("Угл ТБ " if is_over else "Угл ТМ ") + line_text
                    _record(key, odd, bookmaker, "stat_market_odds")
                elif any(term in market for term in ("card", "booking", "карточ")):
                    key = ("Карты ТБ " if is_over else "Карты ТМ ") + line_text
                    _record(key, odd, bookmaker, "stat_market_odds")
                elif (
                    any(term in market for term in (
                        "total goals", "goals total", "total goal", "goal total",
                        "over/under goals", "goals over/under", "goals over under",
                        "total goals over under", "total over under goals",
                        "match goals", "match total", "тотал голов", "тотал гола",
                        "голы тотал",
                    ))
                    or (
                        _market_key(market_name) in {
                            "total", "totals", "over under", "over under total",
                            "over under match", "total over under",
                        }
                        and not any(term in market for term in (
                            "team", "home", "away", "player", "corner", "corners",
                            "углов", "card", "booking", "карточ", "half", "period",
                        ))
                    )
                ):
                    key = ("ТБ " if is_over else "ТМ ") + line_text
                    _record(key, odd, bookmaker, "total_market_odds")
                continue

            # Asian/European handicap — kept separately; never treated as 1X2.
            if any(term in market for term in ("handicap", "asian", "фора")):
                line = _sstats_line(label) or _sstats_line(market_name)
                if line is None:
                    continue
                if any(term in label_norm for term in ("home", " хозя", "п1", "1")):
                    key = f"Ф1 {line:g}"
                elif any(term in label_norm for term in ("away", " гост", "п2", "2")):
                    key = f"Ф2 {line:g}"
                else:
                    continue
                _record(key, odd, bookmaker, "asian_handicap_market_odds")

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

        if group == "asian_handicap_market_odds":
            for key, credible in valid_by_key.items():
                best_odd, best_book = max(credible, key=lambda item: item[0])
                result[group][key] = best_odd
                if best_book:
                    result["bookmaker_by_pick"][key] = best_book
            continue

        pair_specs = []
        if group == "btts_market_odds":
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

        paired_keys = set()
        for over_key, under_key in pair_specs:
            paired_keys.update((over_key, under_key))
            by_book = {}
            for side, key in (("over", over_key), ("under", under_key)):
                for odd, book in valid_by_key.get(key, []):
                    book_key = _book_key(book)
                    if not book_key:
                        continue
                    quote = by_book.setdefault(book_key, {"name": book})
                    quote[side] = max(odd, quote.get(side, 0.0))

            complete_lines = []
            for book_key, quotes in by_book.items():
                over_odd, under_odd = quotes.get("over"), quotes.get("under")
                if over_odd is None or under_odd is None:
                    continue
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
            elif over_rows := valid_by_key.get(over_key):
                # Invalid/outlier pairs may be displayed, but deliberately lose
                # bookmaker provenance so they cannot enter the value selector.
                for selection in (over_key, under_key):
                    result["bookmaker_by_pick"].pop(selection, None)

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
                key in pair and pair[0] not in result[group] and pair[1] not in result[group]
                for pair in pair_specs
            )
            if best_book and not invalid_pair:
                result["bookmaker_by_pick"][key] = best_book
    return result


def _sstats_request(path: str, api_key: str, params=None, timeout=(5, 25), *, session=None):
    """GET SStats API using its documented ?apikey= authentication.

    Never include request URLs or exception strings in logs: both can expose
    the query-string API key.
    """
    query = dict(params or {})
    query["apikey"] = str(api_key or "").strip()
    return (session or _sess).get(
        f"{SSTATS_API_BASE}/{str(path).lstrip('/')}",
        params=query,
        headers={"Accept": "application/json"},
        timeout=timeout,
        proxies=NO_PROXY,
    )


def sstats_account_check(api_key: str) -> dict:
    """Verify key, upcoming fixtures endpoint and prematch odds endpoint."""
    key = str(api_key or "").strip()
    if not key:
        return {"ok": False, "message": "SStats API-ключ не найден."}
    try:
        response = _sstats_request("Account/Info", key)
    except Exception as exc:
        return {
            "ok": False,
            "message": f"Не удалось соединиться с SStats: {type(exc).__name__}.",
        }
    if response.status_code != 200:
        return {
            "ok": False, "http_status": response.status_code,
            "message": f"SStats отклонил ключ или запрос: HTTP {response.status_code}.",
        }
    try:
        account_payload = response.json() or {}
        account_data = _sstats_unwrap(account_payload) or {}
    except Exception as exc:
        return {
            "ok": False,
            "http_status": response.status_code,
            "message": f"SStats не подтвердил ключ ({type(exc).__name__}).",
        }
    if not isinstance(account_data, dict) or not account_data.get("userName"):
        message = str(account_payload.get("message") or "SStats не подтвердил аккаунт.")
        return {"ok": False, "message": message[:180]}

    quotas = {}
    for period in ("perMinute", "perDay"):
        raw = account_data.get(period)
        if not isinstance(raw, dict):
            continue
        try:
            limit, remaining = int(raw["limit"]), int(raw["remaining"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= remaining <= limit:
            quotas[period] = {"limit": limit, "remaining": remaining}

    now, timezone_offset = _sstats_timezone()
    params = {
        "From": now.date().isoformat(),
        "To": (now.date() + timedelta(days=14)).isoformat(),
        "Upcoming": "true",
        "Limit": 8,
        "Offset": 0,
        "TimeZone": timezone_offset,
    }
    try:
        games_response = _sstats_request("Games/list", key, params=params)
        if games_response.status_code != 200:
            return {
                "ok": True, "games_ok": False, "quotas": quotas,
                "message": (
                    f"Ключ SStats подтверждён ({account_data.get('userName')}); "
                    f"но /Games/list ответил HTTP {games_response.status_code}."
                ),
            }
        games_payload = games_response.json() or {}
        games = _sstats_unwrap(games_payload) or []
        if not isinstance(games, list):
            games = []
    except Exception as exc:
        return {
            "ok": True, "games_ok": False, "quotas": quotas,
            "message": (
                f"Ключ SStats подтверждён ({account_data.get('userName')}), "
                f"но проверка расписания завершилась ошибкой {type(exc).__name__}."
            ),
        }

    odds_count = 0
    odds_checked = False
    checked_matches = 0
    totals_fixtures = 0
    total_line_count = 0
    total_quote_line_count = 0
    unconfirmed_total_line_count = 0
    btts_fixtures = 0
    handicap_fixtures = 0
    markets_seen = set()
    # The first scheduled match may have no odds yet. Probe several upcoming
    # fixtures so this button measures market coverage, not one random game.
    sample_games = [
        game for game in games
        if isinstance(game, dict) and game.get("id") is not None
    ][:5]
    for game in sample_games:
        try:
            detailed = sstats_odds_fixture(game.get("id"), key)
        except Exception:
            detailed = None
        if not isinstance(detailed, dict):
            continue
        odds_checked = True
        checked_matches += 1
        totals = detailed.get("total_market_odds") or {}
        btts = detailed.get("btts_market_odds") or {}
        handicaps = detailed.get("asian_handicap_market_odds") or {}
        odds_count += sum(
            len(detailed.get(group) or {})
            for group in (
                "total_market_odds", "btts_market_odds",
                "stat_market_odds", "asian_handicap_market_odds",
            )
        )
        total_lines = set()
        for selection in totals:
            line_match = re.fullmatch(
                r"Т[БМ]\s+(\d+(?:[.,]\d+)?)", str(selection), re.I
            )
            if line_match:
                total_lines.add(
                    f"{float(line_match.group(1).replace(',', '.')):g}"
                )
        confirmed_totals = set()
        for selection, is_confirmed in (detailed.get("total_market_confirmed") or {}).items():
            if not is_confirmed:
                continue
            line_match = re.fullmatch(
                r"Т[БМ]\s+(\d+(?:[.,]\d+)?)", str(selection), re.I
            )
            if line_match:
                confirmed_totals.add(
                    f"{float(line_match.group(1).replace(',', '.')):g}"
                )
        total_quote_line_count += len(total_lines)
        unconfirmed_total_line_count += len(total_lines - confirmed_totals)
        if confirmed_totals:
            totals_fixtures += 1
            total_line_count += len(confirmed_totals)
        if btts:
            btts_fixtures += 1
        if handicaps:
            handicap_fixtures += 1
        markets_seen.update(detailed.get("market_names") or [])

    if not sample_games:
        detail_message = "в выборке нет предстоящих матчей для проверки Odds."
    elif not odds_checked:
        detail_message = "не удалось получить успешный ответ Odds ни для одного проверенного матча."
    elif total_line_count:
        detail_message = (
            f"подтверждённые тоталы: {total_line_count} линий на {totals_fixtures} "
            f"из {checked_matches} проверенных матчей."
        )
        if unconfirmed_total_line_count:
            detail_message += (
                f" Ещё {unconfirmed_total_line_count} линий пришли только от одного букмекера."
            )
    elif total_quote_line_count:
        detail_message = (
            f"получено {total_quote_line_count} реальных линий тотала, но каждая "
            "только от одного букмекера; для автоматической ставки нужна вторая независимая котировка."
        )
    else:
        detail_message = (
            f"Odds ответил для {checked_matches} матчей, но котировки на тоталы голов "
            "в этой выборке не найдены."
        )
    other_markets = []
    if btts_fixtures:
        other_markets.append(f"BTTS: {btts_fixtures} матчей")
    if handicap_fixtures:
        other_markets.append(f"форы: {handicap_fixtures} матчей")
    other_hint = (" Другие рынки: " + "; ".join(other_markets) + ".") if other_markets else ""
    market_hint = (
        " Примеры рынков API: " + ", ".join(sorted(markets_seen)[:8]) + "."
        if markets_seen and not total_line_count else ""
    )
    return {
        "ok": True, "games_ok": True, "games_count": len(games), "quotas": quotas,
        "odds_checked": odds_checked, "odds_count": odds_count,
        "checked_matches": checked_matches,
        "totals_fixtures": totals_fixtures,
        "total_line_count": total_line_count,
        "total_quote_line_count": total_quote_line_count,
        "unconfirmed_total_line_count": unconfirmed_total_line_count,
        "btts_fixtures": btts_fixtures,
        "handicap_fixtures": handicap_fixtures,
        "markets_seen": sorted(markets_seen)[:12],
        "message": (
            f"SStats подключён: ключ подтверждён для {account_data.get('userName')}; "
            f"расписание отвечает ({len(games)} матчей). {detail_message}"
            f"{other_hint}{market_hint}"
        ),
    }


def _sstats_mapping_value(source, names):
    if not isinstance(source, dict):
        return None
    normalized = {
        re.sub(r"[^a-z0-9]", "", str(key).casefold()): value
        for key, value in source.items()
    }
    for name in names:
        value = normalized.get(re.sub(r"[^a-z0-9]", "", str(name).casefold()))
        if value not in (None, ""):
            return value
    return None


def _sstats_country_name(value):
    if isinstance(value, dict):
        value = _sstats_mapping_value(
            value, ("name", "title", "countryName", "country"),
        )
    return str(value or "").strip()


def _sstats_team_country(game, side):
    """Read country metadata from a home/away team object when supplied."""
    game = game if isinstance(game, dict) else {}
    team = _sstats_mapping_value(
        game, (side, "home_team" if side.casefold().startswith("home") else "away_team"),
    ) or {}
    if isinstance(team, dict):
        value = _sstats_mapping_value(
            team, ("country", "countryName", "country_name", "nation"),
        )
        country = _sstats_country_name(value)
        if country:
            return country
    side_prefix = "home" if side.casefold().startswith("home") else "away"
    value = _sstats_mapping_value(
        game, (f"{side_prefix}Country", f"{side_prefix}CountryName"),
    )
    return _sstats_country_name(value)


def _sstats_league_info(game):
    """Extract league ID/name/country across SStats Games/list response variants."""
    game = game if isinstance(game, dict) else {}
    season = game.get("season") if isinstance(game.get("season"), dict) else {}
    candidates = []
    for parent, keys in (
        (game, ("league", "competition", "tournament")),
        (season, ("league", "competition", "tournament")),
    ):
        for key in keys:
            value = parent.get(key) if isinstance(parent, dict) else None
            if isinstance(value, dict):
                candidates.append(value)

    league_id = None
    for candidate in candidates:
        league_id = _sstats_mapping_value(
            candidate, (
                "id", "leagueId", "league_id", "leagueID", "LeagueId", "ID",
                "competitionId", "tournamentId",
            ),
        )
        if league_id not in (None, ""):
            break
    if league_id in (None, ""):
        league_id = _sstats_mapping_value(
            game, (
                "leagueId", "league_id", "leagueID", "LeagueId", "LeagueID",
                "competitionId", "tournamentId",
            ),
        )
    if league_id in (None, ""):
        league_id = _sstats_mapping_value(
            season, (
                "leagueId", "league_id", "leagueID", "LeagueId", "LeagueID",
                "competitionId", "tournamentId",
            ),
        )

    league_name = None
    for candidate in candidates:
        league_name = _sstats_mapping_value(
            candidate, ("name", "leagueName", "title", "fullName", "shortName", "Name"),
        )
        if league_name not in (None, ""):
            break
    if league_name in (None, ""):
        league_name = _sstats_mapping_value(
            game, ("leagueName", "competitionName", "tournamentName"),
        )
    if league_name in (None, ""):
        league_value = game.get("league")
        if isinstance(league_value, str):
            league_name = league_value
    if league_name in (None, ""):
        league_name = _sstats_mapping_value(
            season, ("leagueName", "competitionName", "tournamentName"),
        )

    country_value = None
    for source in candidates + [game, season]:
        country_value = _sstats_mapping_value(
            source, ("country", "countryName", "country_name", "nation"),
        )
        if country_value not in (None, ""):
            break
    country = _sstats_country_name(country_value)
    if not country:
        home_country = _sstats_team_country(game, "homeTeam")
        away_country = _sstats_team_country(game, "awayTeam")
        # Only infer the league country when both clubs explicitly agree.
        # Conflicting/missing club countries remain unresolved.
        if (
            home_country and away_country
            and _sstats_league_text_key(home_country)
            == _sstats_league_text_key(away_country)
        ):
            country = home_country
    return (
        str(league_name or "").strip(),
        str(league_id or "").strip(),
        country,
    )


def _sstats_league_text_key(value):
    return _norm_name(str(value or ""))


def _sstats_country_key(value):
    """Normalize common provider country aliases without conflating England and UK."""
    key = _sstats_league_text_key(value)
    aliases = {
        "uae": "unitedarabemirates",
        "unitedarabemirates": "unitedarabemirates",
        "usa": "unitedstates",
        "us": "unitedstates",
        "unitedstatesofamerica": "unitedstates",
        "unitedstates": "unitedstates",
        "republicofkorea": "southkorea",
        "korearepublic": "southkorea",
        "southkorea": "southkorea",
        "czechrepublic": "czechia",
        "czechia": "czechia",
        "turkiye": "turkey",
        "turkey": "turkey",
        "ivorycoast": "cotedivoire",
        "cotedivoire": "cotedivoire",
        "holland": "netherlands",
        "thenetherlands": "netherlands",
        "netherlands": "netherlands",
        "russianfederation": "russia",
        "russia": "russia",
    }
    return aliases.get(key, key)


def _sstats_league_catalog(api_key: str, logs=None) -> list[dict]:
    """Fetch/cache the SStats league directory used to resolve fixture LeagueIds."""
    key = str(api_key or "").strip()
    if not key:
        return []
    cache_key = (
        "sstats_leagues_catalog_v1_"
        + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    )
    cached = cache_get(cache_key, 24 * 60 * 60)
    if isinstance(cached, list):
        return cached

    try:
        response = _sstats_request(
            "Leagues", key, timeout=(5, 30),
        )
    except Exception as exc:
        if logs is not None:
            logs.append(f"⚠️ SStats Leagues: {type(exc).__name__}.")
        return []
    if response.status_code != 200:
        if logs is not None:
            logs.append(f"⚠️ SStats Leagues: HTTP {response.status_code}.")
        return []
    try:
        payload = _sstats_unwrap(response.json() or {})
    except Exception as exc:
        if logs is not None:
            logs.append(f"⚠️ SStats Leagues: {type(exc).__name__}.")
        return []

    records = payload if isinstance(payload, list) else None
    if records is None and isinstance(payload, dict):
        for field in ("leagues", "items", "results", "list", "data"):
            value = payload.get(field)
            if isinstance(value, list):
                records = value
                break
    if not isinstance(records, list):
        if logs is not None:
            logs.append("⚠️ SStats Leagues: каталог вернул неожиданный формат.")
        return []

    catalog = []
    seen = set()
    for item in records:
        if not isinstance(item, dict):
            continue
        league_id = _sstats_mapping_value(
            item, ("id", "leagueId", "league_id", "leagueID", "LeagueId", "ID"),
        )
        name = _sstats_mapping_value(
            item, ("name", "leagueName", "league_name", "title", "fullName", "shortName"),
        )
        country = _sstats_mapping_value(
            item, ("country", "countryName", "country_name", "nation"),
        )
        if isinstance(country, dict):
            country = _sstats_mapping_value(
                country, ("name", "title", "countryName"),
            )
        league_id = str(league_id or "").strip()
        name = str(name or "").strip()
        country = str(country or "").strip()
        if not league_id.isdigit() or not name:
            continue
        identity = (league_id, _sstats_league_text_key(name), _sstats_league_text_key(country))
        if identity in seen:
            continue
        seen.add(identity)
        catalog.append({
            "id": league_id,
            "name": name,
            "country": country,
        })
    if catalog:
        cache_put(cache_key, catalog)
    if logs is not None:
        logs.append(f"📚 SStats Leagues: прочитано {len(catalog)} записей каталога.")
    return catalog


def _sstats_resolve_fixture_league_ids(fixtures, catalog, logs=None) -> dict[str, int]:
    """Resolve missing fixture LeagueIds by exact name/country, refusing ambiguous matches."""
    by_name = {}
    for item in catalog or []:
        if not isinstance(item, dict):
            continue
        name_key = _sstats_league_text_key(item.get("name"))
        league_id = str(item.get("id") or "").strip()
        if not name_key or not league_id.isdigit():
            continue
        by_name.setdefault(name_key, []).append(item)

    resolved = 0
    ambiguous = 0
    unresolved = 0
    for row in fixtures or []:
        if not isinstance(row, dict) or str(row.get("sstats_league_id") or "").strip().isdigit():
            continue
        league_name = str(row.get("League") or row.get("league") or "").strip()
        name_key = _sstats_league_text_key(league_name)
        if not name_key:
            unresolved += 1
            continue
        candidates = by_name.get(name_key, [])
        country_key = _sstats_country_key(
            row.get("league_country") or row.get("country") or row.get("countryName")
        )
        if country_key:
            candidates = [
                item for item in candidates
                if _sstats_country_key(item.get("country")) == country_key
            ]
        candidate_ids = {str(item.get("id")) for item in candidates}
        if len(candidate_ids) != 1:
            if len(candidate_ids) > 1:
                ambiguous += 1
            else:
                unresolved += 1
            continue

        league_id = next(iter(candidate_ids))
        row["sstats_league_id"] = league_id
        selected_catalog_entry = next(
            item for item in candidates if str(item.get("id") or "").strip() == league_id
        )
        catalog_country = str(selected_catalog_entry.get("country") or "").strip()
        if catalog_country:
            # Store the catalogue spelling as the canonical league country.
            # This also lets the division resolver map known competitions such
            # as England's Premier League back to their established Div codes.
            row["league_country"] = catalog_country
        # Keep recognized major divisions (E0, I1, etc.) on their existing
        # validated archive. Unmapped competitions receive a stable ID namespace
        # so two countries with the same display label cannot share team history.
        mapped_division = _sstats_division_for_game(
            {"leagueId": league_id, "country": row.get("league_country") or ""},
            {"id": league_id, "name": league_name,
             "country": row.get("league_country") or ""},
            league_name,
        )
        if mapped_division:
            row["Div"] = mapped_division
            if row.get("div") is not None:
                row["div"] = mapped_division
        resolved += 1

    report = {
        "resolved": resolved,
        "ambiguous": ambiguous,
        "unresolved": unresolved,
        "catalog_entries": len(catalog or []),
    }
    if logs is not None:
        logs.append(
            f"🔗 SStats LeagueId: разрешено по точному каталогу {resolved}; "
            f"неоднозначных названий {ambiguous}; не найдено {unresolved}."
        )
    return report



def _sstats_history_cache_key(league_id, division, from_text, to_text, token_tag):
    return (
        f"sstats_history_v1_{league_id}_{division}_"
        f"{from_text}_{to_text}_{token_tag}"
    )


def _sstats_history_cache_meta_key(cache_key):
    return f"{cache_key}_meta_v1"


def _sstats_history_cache_meta_value(cache_key, row_count):
    """Keep sidecar expiry aligned with the actual FT cache file's mtime."""
    try:
        cached_at = os.path.getmtime(_cache_path(cache_key))
    except OSError:
        cached_at = datetime.now().timestamp()
    return {
        "count": max(0, int(row_count)),
        "expires_at": float(cached_at) + 24 * 60 * 60,
    }


def sstats_history_coverage_for_fixtures(
    fixtures,
    api_key: str,
    *,
    years_back: int = 5,
    max_leagues: int = 30,
) -> dict:
    """Return the cache-backed set of SStats leagues that should gate model reuse.

    Only competitions that have a numeric LeagueId are eligible. The same
    fixture/price ranking and league limit as the historical loader are used.
    A fresh empty FT response is not repeatedly treated as missing history.
    """
    key = str(api_key or "").strip()
    if not key or not isinstance(fixtures, (list, tuple)) or not fixtures:
        return {
            "selected_competitions": 0,
            "required_divisions": [],
            "cache_misses": 0,
            "cached_with_rows": 0,
            "cached_empty": 0,
            "cached_ft_rows": 0,
            "skipped_leagues": 0,
            "unresolved_rows": 0,
            "ambiguous_rows": 0,
            "resolved_rows": 0,
        }

    try:
        year_span = max(1, min(8, int(years_back)))
    except (TypeError, ValueError, OverflowError):
        year_span = 5
    try:
        league_limit = max(1, min(60, int(max_leagues)))
    except (TypeError, ValueError, OverflowError):
        league_limit = 60

    now, _timezone_offset = _sstats_timezone()
    to_date = now.date()
    from_date = to_date - timedelta(days=365 * year_span)
    from_text, to_text = from_date.isoformat(), to_date.isoformat()
    token_tag = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]

    fixtures = list(fixtures)
    missing_ids = [
        row for row in fixtures
        if isinstance(row, dict)
        and not str(row.get("sstats_league_id") or "").strip().isdigit()
        and str(row.get("League") or row.get("league") or "").strip()
    ]
    catalog_report = {
        "resolved": 0, "ambiguous": 0, "unresolved": 0, "catalog_entries": 0,
    }
    if missing_ids:
        catalog = _sstats_league_catalog(key, logs=None)
        catalog_report = _sstats_resolve_fixture_league_ids(
            fixtures, catalog, logs=None,
        )

    competitions = {}
    for fixture in fixtures:
        if not isinstance(fixture, dict):
            continue
        league_id = str(fixture.get("sstats_league_id") or "").strip()
        division = str(fixture.get("Div") or "").strip()
        if not league_id.isdigit() or not division:
            continue
        identity = (league_id, division)
        item = competitions.setdefault(identity, {
            "league_id": league_id,
            "division": division,
            "league": str(fixture.get("League") or division),
            "fixtures": 0,
            "priced": 0,
        })
        item["fixtures"] += 1
        item["priced"] += int(bool(fixture.get("market_odds")))

    ordered = sorted(
        competitions.values(),
        key=lambda item: (
            -(item["fixtures"] + 2 * item["priced"]),
            item["division"],
            item["league_id"],
        ),
    )
    selected = ordered[:league_limit]
    required_divisions = []
    cache_misses = cached_with_rows = cached_empty = cached_ft_rows = 0

    for item in selected:
        cache_key = _sstats_history_cache_key(
            item["league_id"], item["division"],
            from_text, to_text, token_tag,
        )
        meta_key = _sstats_history_cache_meta_key(cache_key)
        meta = cache_get(meta_key, 24 * 60 * 60)
        if isinstance(meta, dict) and "count" in meta and "expires_at" in meta:
            try:
                row_count = max(0, int(meta.get("count") or 0))
                meta_expiry = float(meta.get("expires_at") or 0)
                if meta_expiry <= now.timestamp():
                    row_count = -1
            except (TypeError, ValueError, OverflowError):
                row_count = -1
        else:
            row_count = -1

        if row_count < 0:
            # One-time compatibility path for cache entries written before
            # the compact metadata sidecar was introduced.
            cached_rows = cache_get(cache_key, 24 * 60 * 60)
            if isinstance(cached_rows, list):
                row_count = len(cached_rows)
                cache_put(
                    meta_key,
                    _sstats_history_cache_meta_value(cache_key, row_count),
                )
            else:
                cache_misses += 1
                continue

        if row_count > 0:
            cached_with_rows += 1
            cached_ft_rows += row_count
            required_divisions.append(item["division"])
        else:
            cached_empty += 1

    return {
        "selected_competitions": len(selected),
        "required_divisions": list(dict.fromkeys(required_divisions)),
        "cache_misses": cache_misses,
        "cached_with_rows": cached_with_rows,
        "cached_empty": cached_empty,
        "cached_ft_rows": cached_ft_rows,
        "skipped_leagues": max(0, len(ordered) - len(selected)),
        "unresolved_rows": int(catalog_report.get("unresolved") or 0),
        "ambiguous_rows": int(catalog_report.get("ambiguous") or 0),
        "resolved_rows": int(catalog_report.get("resolved") or 0),
    }


def _sstats_division_for_game(
    game: dict, league_obj: dict, league_name: str,
) -> str:
    """Resolve a league using its country when SStats supplies it separately."""
    game = game if isinstance(game, dict) else {}
    league_obj = league_obj if isinstance(league_obj, dict) else {}
    extracted_name, extracted_id, extracted_country = _sstats_league_info(game)
    league_id = (
        _sstats_mapping_value(league_obj, ("id", "leagueId", "league_id", "leagueID"))
        or _sstats_mapping_value(game, ("leagueId", "league_id", "leagueID", "LeagueId"))
        or extracted_id
    )
    country = extracted_country
    if not country:
        country_value = _sstats_mapping_value(
            league_obj, ("country", "countryName", "country_name", "nation"),
        )
        if isinstance(country_value, dict):
            country_value = _sstats_mapping_value(country_value, ("name", "title"))
        country = str(country_value or "").strip()
    label = str(league_name or extracted_name or "").strip()
    if country and country.casefold() not in label.casefold():
        label = f"{country} {label}".strip()
    # A bare label such as "Premier League", "Ligue 1" or "Serie A" is not
    # enough to identify a country. Do not silently train Mauritania/Egypt/etc.
    # in the English/French/Italian league namespace. SStats LeagueId gives a
    # stable, competition-specific namespace and its own history is loaded below.
    ambiguous_bare_names = {
        "premier league", "serie a", "serie b", "bundesliga",
        "ligue 1", "ligue 2", "la liga", "primera division",
        "segunda division", "division 1", "division 2", "cup",
        "champions league", "europa league", "conference league",
        "super league",
    }
    normalized_label = re.sub(
        r"[^a-z0-9]+", " ",
        "".join(
            char for char in unicodedata.normalize("NFKD", str(league_name or "").casefold())
            if not unicodedata.combining(char)
        ),
    ).strip()
    if not country and normalized_label in ambiguous_bare_names:
        league_id_text = str(league_id or "").strip()
        stable_identity = (
            f"sstats-league:{league_id_text}"
            if league_id_text.isdigit()
            else f"sstats-ambiguous-label:{normalized_label}"
        )
        return "S_" + hashlib.sha1(
            stable_identity.encode("utf-8")
        ).hexdigest()[:10].upper()
    mapped = _sstats_div_code(label)
    if mapped.startswith("S_") and str(league_id or "").strip().isdigit():
        return "S_" + hashlib.sha1(
            f"sstats-league:{str(league_id).strip()}".encode("utf-8")
        ).hexdigest()[:10].upper()
    return mapped


def sstats_upcoming_matches(
    days: int, api_key: str, logs=None, *, force_refresh: bool = False,
    request_results: list[bool] | None = None,
) -> list:
    """Load upcoming fixtures and compact 1X2 odds; totals require corroborated bookmaker quotes."""
    key = str(api_key or "").strip()
    if not key:
        if logs is not None:
            logs.append("ℹ️ SStats: API-ключ SSTATS_API_KEY не задан")
        return []
    if request_results is not None:
        request_results.append(False)
    now, timezone_offset = _sstats_timezone()
    horizon = max(1, min(30, int(days or 3)))
    end_date = now.date() + timedelta(days=horizon)
    cache_key = (
        f"sstats_upcoming_v10_{now.date().isoformat()}_{horizon}_"
        f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"
    )
    cached = None if force_refresh else cache_get(cache_key, 900)
    if cached is not None:
        if logs is not None:
            logs.append(
                f"⚡ SStats расписание: свежий кэш ({len(cached)} матчей), "
                f"окно {now.date().isoformat()} — "
                f"{end_date.isoformat()}."
            )
        if request_results is not None:
            request_results[-1] = isinstance(cached, list)
        return cached if isinstance(cached, list) else []

    params = {
        "From": now.date().isoformat(),
        "To": end_date.isoformat(),
        "Upcoming": "true",
        "Limit": 1000,
        "TimeZone": timezone_offset,
        "Order": 1,
    }
    records = []
    seen_ids = set()
    complete = False
    page_count = 0
    page_size = params["Limit"]
    for offset in range(0, 8 * page_size, page_size):
        try:
            response = _sstats_request(
                "Games/list", key, params={**params, "Offset": offset}, timeout=(5, 30),
            )
            if response.status_code != 200:
                if logs is not None:
                    logs.append(f"⚠️ SStats /Games/list HTTP {response.status_code}, Offset={offset}.")
                break
            page = _sstats_unwrap(response.json() or {})
            if not isinstance(page, list):
                raise ValueError("unexpected page data")
        except Exception as exc:
            if logs is not None:
                logs.append(f"⚠️ SStats /Games/list: {type(exc).__name__}, Offset={offset}.")
            break
        page_ids = {
            str(game["id"]) for game in page
            if isinstance(game, dict) and game.get("id") not in (None, "")
        }
        if page_ids and page_ids.issubset(seen_ids):
            if logs is not None:
                logs.append(f"⚠️ SStats /Games/list: повтор страницы, Offset={offset}.")
            break
        seen_ids.update(page_ids)
        received = datetime.now(timezone.utc).isoformat()
        records.extend((game, received) for game in page if isinstance(game, dict))
        page_count += 1
        if len(page) < page_size:
            complete = True
            break
    if logs is not None:
        logs.append(
            "📅 SStats расписание API: "
            f"From={params['From']} · To={params['To']} · TimeZone={timezone_offset} · "
            f"страниц={page_count} · получено записей={len(records)}."
        )
        if page_count and not complete:
            logs.append("⚠️ SStats: расписание получено частично, остаток выборки не подтверждён.")

    rows = []
    date_coverage = {}
    rejected_invalid_date = 0
    rejected_outside_window = 0
    rejected_started = 0
    for game, quotes_received_at in records:
        home_obj = game.get("homeTeam") or {}
        away_obj = game.get("awayTeam") or {}
        home = str(home_obj.get("name") or game.get("homeTeamName") or "").strip()
        away = str(away_obj.get("name") or game.get("awayTeamName") or "").strip()
        raw_date = str(game.get("date") or "")
        if not home or not away or not raw_date:
            continue
        kickoff = _parse_provider_date(raw_date)
        if not kickoff:
            rejected_invalid_date += 1
            continue
        # Games/list may return either a local wall-clock time (because TimeZone
        # was requested) or an ISO timestamp with an explicit offset. Compare
        # both in the app timezone; stripping the offset used to hide evening
        # international fixtures when UTC and local calendar dates differed.
        if now.tzinfo is not None:
            kickoff_local = (
                kickoff.replace(tzinfo=now.tzinfo)
                if kickoff.tzinfo is None
                else kickoff.astimezone(now.tzinfo)
            )
        else:
            kickoff_local = kickoff.replace(tzinfo=None)
        if kickoff_local <= now:
            rejected_started += 1
            continue
        if not now.date() <= kickoff_local.date() < end_date:
            rejected_outside_window += 1
            continue
        kickoff_utc = (
            kickoff_local.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
            if kickoff_local.tzinfo is not None
            else ""
        )

        league_name, sstats_league_id, league_country = _sstats_league_info(game)
        league_name = league_name or "SStats"
        league_obj = (
            (game.get("season") or {}).get("league")
            if isinstance(game.get("season"), dict) else None
        )
        if not isinstance(league_obj, dict):
            league_obj = game.get("league") if isinstance(game.get("league"), dict) else {}
        div = _sstats_division_for_game(game, league_obj or {}, league_name)
        normalized = _sstats_parse_markets(game.get("odds") or [])
        compact_1x2 = {
            key: normalized[key]
            for key in ("П1", "X", "П2")
            if normalized.get(key) is not None
        }
        start_time = kickoff_local.strftime("%H:%M")
        row = {
            "Date": kickoff_local.strftime("%Y-%m-%d %H:%M:%S"),
            "Time": start_time,
            "kickoff_utc": kickoff_utc,
            "HomeTeam": home,
            "AwayTeam": away,
            "Div": div,
            "League": league_name,
            "league_country": league_country,
            "sstats_league_id": (
                str(sstats_league_id).strip()
                if sstats_league_id not in (None, "") else ""
            ),
            "fixture_id": f"sstats:{game.get('id')}",
            "sstats_game_id": game.get("id"),
            "sstats_event_id": str(game.get("flashId") or "").strip() or None,
            "source": "sstats",
            "odds_source": "sstats" if compact_1x2 else "no_market",
            "odds_received_at": quotes_received_at,
            "market_odds": compact_1x2,
            "bookmaker_by_pick": normalized.get("bookmaker_by_pick") or {},
            "one_x_two_diagnostics": normalized.get("one_x_two_diagnostics") or {},
            "total_market_odds": normalized.get("total_market_odds") or {},
            "btts_market_odds": normalized.get("btts_market_odds") or {},
            "stat_market_odds": normalized.get("stat_market_odds") or {},
            "asian_handicap_market_odds": normalized.get("asian_handicap_market_odds") or {},
            "total_odds_source": (
                "sstats" if normalized.get("total_market_odds") else "no_market"
            ),
            "extra_market_source": (
                "sstats"
                if any(normalized.get(name) for name in (
                    "total_market_odds", "btts_market_odds", "stat_market_odds",
                    "asian_handicap_market_odds",
                ))
                else ""
            ),
            "sstats_status": game.get("status"),
        }
        rows.append(row)
        date_key = kickoff_local.date().isoformat()
        date_coverage[date_key] = date_coverage.get(date_key, 0) + 1

    # Deduplicate repeated records by kickoff date and ordered teams.
    unique = {}
    for row in rows:
        key_tuple = (
            str(row.get("Date") or "")[:10],
            _norm_name(row.get("HomeTeam") or ""),
            _norm_name(row.get("AwayTeam") or ""),
        )
        if key_tuple not in unique:
            unique[key_tuple] = row
            continue
        current = unique[key_tuple]
        current["total_market_odds"].update(row.get("total_market_odds") or {})
        current["btts_market_odds"].update(row.get("btts_market_odds") or {})
        current["stat_market_odds"].update(row.get("stat_market_odds") or {})
        status_rank = {
            "missing": 0, "partial": 1, "unverified_bookmaker": 2,
            "invalid_overround": 3, "confirmed": 4,
        }
        current_diag = current.get("one_x_two_diagnostics") or {}
        incoming_diag = row.get("one_x_two_diagnostics") or {}
        current_confirmed = current_diag.get("status") == "confirmed"
        incoming_confirmed = incoming_diag.get("status") == "confirmed"
        if incoming_confirmed and not current_confirmed:
            current["market_odds"] = dict(row.get("market_odds") or {})
            current["odds_source"] = row["odds_source"]
            current["odds_received_at"] = row["odds_received_at"]
            current["bookmaker_by_pick"] = dict(row.get("bookmaker_by_pick") or {})
            current["one_x_two_diagnostics"] = incoming_diag
        elif not current_confirmed and status_rank.get(incoming_diag.get("status"), 0) > status_rank.get(
            current_diag.get("status"), 0
        ):
            current["one_x_two_diagnostics"] = incoming_diag
    rows = list(unique.values())
    if complete:
        cache_put(cache_key, rows)
    if request_results is not None:
        request_results[-1] = complete
    if logs is not None:
        quoted = sum(bool(row.get("market_odds")) for row in rows)
        totals = sum(bool(row.get("total_market_odds")) for row in rows)
        coverage = " · ".join(
            f"{day}={count}" for day, count in sorted(date_coverage.items())
        ) or "в окне нет матчей"
        logs.append(
            f"✅ SStats: загружено {len(rows)} предстоящих матчей; "
            f"1X2 у {quoted}, тоталы у {totals}."
        )
        logs.append(
            "🧭 SStats покрытие по датам: " + coverage + "; "
            f"без даты/команд={rejected_invalid_date}, "
            f"уже начались={rejected_started}, вне горизонта={rejected_outside_window}."
        )
    return rows


def sstats_historical_matches_for_fixtures(
    fixtures,
    api_key: str,
    *,
    years_back: int = 5,
    max_leagues: int = 30,
    logs=None,
    force_refresh: bool = False,
) -> list[dict]:
    """Load completed results for competitions present in the current SStats scan.

    Historical rows stay in the fixture's own Div namespace. This is especially
    important for local, reserve, women's and youth leagues that are not present
    in the bundled major-league archive. Only normal full-time results (status 8)
    with explicit integer scores are admitted to chronological model training.
    """
    key = str(api_key or "").strip()
    if not key:
        if logs is not None:
            logs.append("ℹ️ SStats history: API key отсутствует; динамическая история пропущена.")
        return []
    if not isinstance(fixtures, (list, tuple)) or not fixtures:
        return []

    try:
        year_span = max(1, min(8, int(years_back)))
    except (TypeError, ValueError, OverflowError):
        year_span = 5
    try:
        league_limit = max(1, min(60, int(max_leagues)))
    except (TypeError, ValueError, OverflowError):
        league_limit = 60

    now, timezone_offset = _sstats_timezone()
    to_date = now.date()
    from_date = to_date - timedelta(days=365 * year_span)
    from_text, to_text = from_date.isoformat(), to_date.isoformat()
    token_tag = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]

    fixtures = list(fixtures)
    missing_ids = [
        row for row in fixtures
        if isinstance(row, dict)
        and not str(row.get("sstats_league_id") or "").strip().isdigit()
        and str(row.get("League") or row.get("league") or "").strip()
    ]
    catalog_report = {"resolved": 0, "ambiguous": 0, "unresolved": 0, "catalog_entries": 0}
    if missing_ids:
        catalog = _sstats_league_catalog(key, logs=logs)
        catalog_report = _sstats_resolve_fixture_league_ids(
            fixtures, catalog, logs=logs,
        )
    competitions = {}
    for fixture in fixtures:
        if not isinstance(fixture, dict):
            continue
        league_id = str(fixture.get("sstats_league_id") or "").strip()
        division = str(fixture.get("Div") or "").strip()
        if not league_id.isdigit() or not division:
            continue
        identity = (league_id, division)
        item = competitions.setdefault(identity, {
            "league_id": league_id,
            "division": division,
            "league": str(fixture.get("League") or division),
            "fixtures": 0,
            "priced": 0,
        })
        item["fixtures"] += 1
        item["priced"] += int(bool(fixture.get("market_odds")))

    if not competitions:
        if logs is not None:
            logs.append(
                "⚠️ SStats history: нет ни одного безопасно определённого LeagueId; "
                f"в скане матчей={len(fixtures)}, с ID=0, "
                f"каталог={catalog_report.get('catalog_entries', 0)}, "
                f"неоднозначных названий={catalog_report.get('ambiguous', 0)}. "
                "История не присоединялась по догадке."
            )
        return []

    ordered = sorted(
        competitions.values(),
        key=lambda item: (
            -(item["fixtures"] + 2 * item["priced"]),
            item["division"],
            item["league_id"],
        ),
    )
    selected = ordered[:league_limit]
    skipped_leagues = max(0, len(ordered) - len(selected))

    def _fetch_competition(item):
        league_id = item["league_id"]
        cache_key = _sstats_history_cache_key(
            league_id, item["division"], from_text, to_text, token_tag,
        )
        meta_key = _sstats_history_cache_meta_key(cache_key)
        cached = None if force_refresh else cache_get(cache_key, 24 * 60 * 60)
        if isinstance(cached, list):
            return item, cached, "cache", {
                "fetched": len(cached), "accepted": len(cached),
            }

        records = []
        # A 20-team league is about 380 matches a season. Five seasons need more
        # than the first two pages; stop on a short page or at 6000 rows.
        for offset in range(0, 6000, 1000):
            params = {
                "LeagueId": league_id,
                "From": from_text,
                "To": to_text,
                "Ended": "true",
                "Limit": 1000,
                "Offset": offset,
                "TimeZone": timezone_offset,
            }
            try:
                response = _sstats_request(
                    "Games/list", key, params=params, timeout=(5, 35)
                )
            except Exception as exc:
                return item, [], type(exc).__name__
            if response.status_code != 200:
                return item, [], f"HTTP {response.status_code}"
            try:
                payload = response.json() or {}
                page = _sstats_unwrap(payload)
            except Exception as exc:
                return item, [], type(exc).__name__
            if not isinstance(page, list):
                return item, [], "unexpected response"
            records.extend(row for row in page if isinstance(row, dict))
            if len(page) < 1000:
                break

        normalized = []
        seen = set()
        parser_counts = {
            "fetched": len(records),
            "accepted": 0,
            "missing_status": 0,
            "rejected_status": 0,
            "invalid_score": 0,
            "missing_date": 0,
            "missing_teams": 0,
        }
        for game in records:
            raw_status = _sstats_mapping_value(
                game, ("status", "gameStatus", "statusId", "gameStatusId"),
            )
            if isinstance(raw_status, dict):
                raw_status = _sstats_mapping_value(
                    raw_status, ("id", "code", "value", "name", "status"),
                )
            status_text = str(raw_status or "").strip().casefold()
            accepted_text_statuses = {
                "ft", "full time", "full-time", "finished", "ended",
                "final", "completed", "match finished",
            }
            if raw_status in (None, ""):
                # The request itself includes Ended=true. Some API response
                # variants omit a per-game status field; explicit final scores
                # below are still required before accepting that row.
                parser_counts["missing_status"] += 1
            elif status_text not in accepted_text_statuses:
                try:
                    status_number = int(float(status_text))
                except (TypeError, ValueError, OverflowError):
                    status_number = None
                if status_number != 8:
                    parser_counts["rejected_status"] += 1
                    continue

            raw_date = _sstats_mapping_value(game, ("date", "gameDate", "kickoff"))
            match_date = _parse_provider_date(raw_date)
            if match_date is None:
                parser_counts["missing_date"] += 1
                continue
            if match_date.tzinfo is not None and now.tzinfo is not None:
                match_date = match_date.astimezone(now.tzinfo)
            day = match_date.date()
            if not from_date <= day <= to_date:
                continue

            home_obj = _sstats_mapping_value(
                game, ("homeTeam", "home_team"),
            ) or {}
            away_obj = _sstats_mapping_value(
                game, ("awayTeam", "away_team"),
            ) or {}
            if not isinstance(home_obj, dict):
                home_obj = {}
            if not isinstance(away_obj, dict):
                away_obj = {}
            home = str(
                _sstats_mapping_value(home_obj, ("name", "teamName", "title"))
                or _sstats_mapping_value(game, ("homeTeamName", "home_team_name"))
                or ""
            ).strip()
            away = str(
                _sstats_mapping_value(away_obj, ("name", "teamName", "title"))
                or _sstats_mapping_value(game, ("awayTeamName", "away_team_name"))
                or ""
            ).strip()
            if not home or not away:
                parser_counts["missing_teams"] += 1
                continue

            def _score(value):
                if value is None or isinstance(value, bool):
                    return None
                try:
                    number = float(str(value).strip().replace(",", "."))
                except (TypeError, ValueError, OverflowError):
                    return None
                if not math.isfinite(number) or number < 0 or not number.is_integer():
                    return None
                return int(number)

            home_goals = _score(_sstats_mapping_value(
                game, ("homeResult", "home_result", "homeGoals", "homeScore"),
            ))
            away_goals = _score(_sstats_mapping_value(
                game, ("awayResult", "away_result", "awayGoals", "awayScore"),
            ))
            if home_goals is None or away_goals is None:
                parser_counts["invalid_score"] += 1
                continue
            identity = (
                day.isoformat(), _norm_name(home), _norm_name(away),
            )
            if identity in seen:
                continue
            seen.add(identity)
            normalized.append({
                "Date": day.isoformat(),
                "HomeTeam": home,
                "AwayTeam": away,
                "FTHG": home_goals,
                "FTAG": away_goals,
                "Div": item["division"],
                "League": item["league"],
                "SStatsLeagueId": league_id,
                "source": "sstats_history",
            })

        parser_counts["accepted"] = len(normalized)
        normalized.sort(key=lambda row: (
            row["Date"], row["HomeTeam"].casefold(), row["AwayTeam"].casefold(),
        ))
        # cache_get enforces the 24-hour freshness window; cache_put writes
        # the atomic payload and intentionally has no TTL argument.
        cache_put(cache_key, normalized)
        cache_put(
            meta_key,
            _sstats_history_cache_meta_value(cache_key, len(normalized)),
        )
        return item, normalized, "api", parser_counts

    results = []
    errors = []
    # A small bounded pool avoids serial 30-request latency while respecting
    # SStats' public API rate limits and reusing its 24-hour cache on repeat scans.
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_fetch_competition, item) for item in selected]
        for future in as_completed(futures):
            try:
                item, rows, source, *extra = future.result()
                results.append((item, rows, source, extra[0] if extra else {}))
            except Exception as exc:
                errors.append(type(exc).__name__)

    results.sort(key=lambda result: (
        result[0]["division"], result[0]["league_id"],
    ))
    output = []
    aggregate_parser_counts = {
        key: 0 for key in (
            "fetched", "accepted", "missing_status", "rejected_status",
            "invalid_score", "missing_date", "missing_teams",
        )
    }
    seen_global = set()
    successful_competitions = 0
    cached_competitions = 0
    for item, rows, source, parser_counts in results:
        if logs is not None:
            if source == "api":
                source_label = "API"
            elif source == "cache":
                source_label = "кэш 24ч"
            else:
                source_label = f"ошибка {source or 'unknown'}"
            fetched_count = int(parser_counts.get("fetched") or 0) if isinstance(parser_counts, dict) else 0
            accepted_count = int(parser_counts.get("accepted") or len(rows or [])) if isinstance(parser_counts, dict) else len(rows or [])
            logs.append(
                f"🏟 SStats FT: {item['league']} · LeagueId={item['league_id']} · "
                f"Div={item['division']} · FT={len(rows or [])} · источник={source_label} · "
                f"получено={fetched_count} · принято={accepted_count}."
            )
        if source in {"api", "cache"}:
            successful_competitions += 1
            cached_competitions += int(source == "cache")
        elif source:
            errors.append(f"{item['league']} [{item['league_id']}]: {source}")
        if isinstance(parser_counts, dict):
            for key in aggregate_parser_counts:
                aggregate_parser_counts[key] += int(parser_counts.get(key) or 0)
        for row in rows:
            identity = (
                row["Div"], row["Date"],
                _norm_name(row["HomeTeam"]), _norm_name(row["AwayTeam"]),
            )
            if identity in seen_global:
                continue
            seen_global.add(identity)
            output.append(row)

    if logs is not None:
        logs.append(
            f"📚 SStats history: загружено {len(output)} FT-матчей за {successful_competitions}/"
            f"{len(selected)} соревнований за {year_span} лет; "
            f"кэш использован для {cached_competitions}, пропущено соревнований по лимиту {skipped_leagues}."
        )
        logs.append(
            "🔎 SStats history parser: "
            f"получено={aggregate_parser_counts['fetched']}, "
            f"принято FT={aggregate_parser_counts['accepted']}, "
            f"без поля Status (Ended=true)={aggregate_parser_counts['missing_status']}, "
            f"отклонено по Status={aggregate_parser_counts['rejected_status']}, "
            f"без валидного счёта={aggregate_parser_counts['invalid_score']}, "
            f"без даты={aggregate_parser_counts['missing_date']}, "
            f"без названий команд={aggregate_parser_counts['missing_teams']}."
        )
        if errors:
            logs.append(
                "⚠️ SStats history: ошибки отдельных соревнований: "
                + "; ".join(errors[:8])
            )
    return output


def _sstats_div_code(league_name: str) -> str:
    """Map SStats competitions without collapsing unknown tournaments into G."""
    raw_name = str(league_name or "").casefold()
    name = "".join(
        char for char in unicodedata.normalize("NFKD", raw_name)
        if not unicodedata.combining(char)
    )
    name = re.sub(r"\s+", " ", name).strip()
    if not name:
        return "SSTATS_UNKNOWN"

    # Gender and age are resolved before competition labels. This keeps women's
    # and youth international football out of men's senior calibration/history.
    women = any(token in name for token in (
        "women", "womens", "ladies", "female", "feminine",
        "femenina", "femminile", "frauen", "serie a fem",
        "liga f", "wsl", "uwcl",
    ))
    age = next(
        (age for age in ("u21", "u-21", "under 21", "u19", "u-19", "under 19",
                         "u23", "u-23", "under 23", "u20", "u-20", "u18", "u-18",
                         "u17", "u-17")
         if age in name),
        "",
    )
    # Do not classify domestic competitions such as England's "National League"
    # as international football. Require an explicit national-team qualifier.
    international = any(token in name for token in (
        "national team", "national teams", "international", "nations league",
        "world cup", "africa cup", "african cup", "afcon",
        "copa america", "asian cup", "asian games", "friendl",
        "qualifier", "qualification",
    ))
    # "Europa League" contains the letters "euro" but is a club
    # competition. Only a standalone "Euro" token denotes the national-team
    # tournament family.
    international = international or bool(re.search(r"\beuro\b", name))
    # Age-group markers describe the age cohort, not whether a competition is
    # a national-team event. Domestic U21/U19 club leagues need their own
    # competition namespace unless the name carries an explicit international
    # or governing-body qualifier.
    age_international = bool(age) and any(token in name for token in (
        "uefa", "fifa", "afc", "caf", "concacaf", "conmebol", "ofc",
    ))
    age_club_competition = bool(age) and any(token in name for token in (
        "youth league", "academy league", "premier league", "elite league",
    ))
    if age_club_competition:
        age_code = re.sub(r"[^0-9]", "", age)
        prefix = "S_WY_" if women else "S_Y_"
        digest = hashlib.sha1(
            f"{age_code}|{name}".encode("utf-8")
        ).hexdigest()[:8].upper()
        return f"{prefix}U{age_code}_{digest}"[:24]

    international = international or age_international
    if "club world cup" in name:
        return "S_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:10].upper()
    if age and not international:
        age_code = re.sub(r"[^0-9]", "", age)
        prefix = "S_WY_" if women else "S_Y_"
        digest = hashlib.sha1(
            f"{age_code}|{name}".encode("utf-8")
        ).hexdigest()[:8].upper()
        return f"{prefix}U{age_code}_{digest}"[:24]
    if international:
        if "nations league" in name:
            competition = "UNL"
        elif "afcon" in name or "africa cup" in name or "african cup" in name:
            competition = "AFCON"
        elif "copa america" in name:
            competition = "COPA"
        elif "asian cup" in name:
            competition = "ASIAN"
        elif any(token in name for token in (
            "world cup qualification europe", "world cup qualifiers europe",
            "world cup qualifying europe", "world cup qualifiers - europe",
        )):
            competition = "WCE"
        elif any(token in name for token in (
            "world cup qualification south america", "world cup qualification conmebol",
            "world cup qualifiers conmebol", "world cup qualifying south america",
        )):
            competition = "WCC"
        elif any(token in name for token in (
            "world cup qualification asia", "world cup qualification afc",
            "world cup qualifiers afc", "world cup qualifying asia",
        )):
            competition = "WCA"
        elif any(token in name for token in (
            "world cup qualification africa", "world cup qualification caf",
            "world cup qualifiers caf", "world cup qualifying africa",
        )):
            competition = "WCF"
        elif any(token in name for token in (
            "world cup qualification north america", "world cup qualification concacaf",
            "world cup qualifiers concacaf", "world cup qualifying north america",
        )):
            competition = "WCN"
        elif any(token in name for token in (
            "world cup", "world cup qualif", "world cup qualification",
        )):
            competition = "WC"
        elif any(token in name for token in ("euro qualifier", "euro qualification", "euro qualifying")):
            competition = "EQ"
        elif "euro" in name:
            competition = "EURO"
        elif "friendl" in name:
            competition = "FR"
        elif any(x in name for x in ("qualifier", "qualification")):
            competition = "QUAL"
        else:
            competition = "INTL_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:7].upper()
        age_code = re.sub(r"[^0-9]", "", age)
        prefix = "W_NT" if women else "NT"
        return f"{prefix}_{'U' + age_code + '_' if age_code else ''}{competition}"[:24]

    if women:
        women_mappings = (
            (("women's super league", "womens super league", "fa wsl", "wsl"), "W_E0"),
            (("liga f", "primera division femenina"), "W_SP1"),
            (("d1 feminine", "division 1 feminine"), "W_F1"),
            (("frauen bundesliga", "frauen-bundesliga", "frauen-bl"), "W_D1"),
            (("serie a women", "serie a femminile", "serie a fem"), "W_I1"),
            (("women's champions league", "womens champions league", "uwcl"), "W_C1"),
        )
        for tokens, code in women_mappings:
            if any(token in name for token in tokens):
                return code
        return "W_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:10].upper()

    # Exact, unqualified league labels retain their conventional home
    # competition. Qualified names are handled below so a Brazilian Serie B
    # or Austrian Bundesliga cannot be mistaken for an Italian/German league.
    bare_names = {
        "premier league": "E0",
        "serie a": "I1",
        "serie b": "I2",
        "bundesliga": "D1",
        "ligue 1": "F1",
        "ligue 2": "F2",
        "la liga": "SP1",
        "primera division": "SP1",
        "segunda division": "SP2",
        "eredivisie": "N1",
        "primeira liga": "P1",
        "jupiler pro league": "B1",
        "super lig": "T1",
        "champions league": "C1",
        "europa league": "EL",
        "conference league": "EC",
        "major league soccer": "MLS1",
        "mls": "MLS1",
    }
    if name in bare_names:
        return bare_names[name]

    # Country-specific competitions must precede generic labels such as
    # "Premier League", "Serie A" and "Bundesliga". SStats uses different
    # display names from football-data.co.uk; mapping to the trained division
    # is required for venue history and xG features to be found.
    mappings = (
        (("brazilian serie a", "brasileirao serie a", "brasileiro serie a",
          "campeonato brasileiro serie a", "brasil serie a", "brazil serie a"), "BR1"),
        (("argentina primera division", "argentine primera division",
          "primera division argentina", "liga profesional argentina",
          "liga profesional de futbol", "argentina liga profesional"), "AR1"),
        (("austrian bundesliga", "austria bundesliga", "admiral bundesliga"), "AT1"),
        (("swiss super league", "switzerland super league"), "CH1"),
        (("norway eliteserien", "eliteserien"), "NO1"),
        (("sweden allsvenskan", "allsvenskan"), "SE1"),
        (("denmark superliga", "danish superliga", "superligaen"), "DK1"),
        (("poland ekstraklasa", "ekstraklasa"), "PL1"),
        (("japan j1 league", "j1 league", "meiji yasuda j1"), "JP1"),
        (("k league 1", "south korea k league 1", "korea republic k league 1"), "KR1"),
        (("liga mx", "mexico liga mx", "mexican primera division"), "MX1"),
        (("colombia primera a", "primera a colombia", "categoria primera a",
          "categoría primera a", "liga betplay", "colombia primera division"), "CO1"),
        (("scottish premiership", "scotland premiership",
          "scottish premier league", "cinch premiership"), "SC1"),
        (("greek super league", "greece super league",
          "super league greece", "stoiximan super league"), "G1"),
        (("russian premier league", "russia premier league",
          "rossiyskaya premier liga", "rpl"), "R1"),
        (("major league soccer", "usa mls", "united states mls"), "MLS1"),
        (("english premier league", "premier league of england", "england premier", "epl"), "E0"),
        (("efl championship", "english championship", "sky bet championship"), "E1"),
        (("league one", "england league one", "efl league one"), "E2"),
        (("league two", "england league two", "efl league two"), "E3"),
        (("la liga spain", "spain primera", "spain primera division"), "SP1"),
        (("la liga 2", "spain segunda", "spain segunda division"), "SP2"),
        (("italy serie a", "italian serie a", "serie a italy"), "I1"),
        (("italy serie b", "italian serie b", "serie b italy"), "I2"),
        # The second tier contains the generic "bundesliga" token, so it
        # must be matched before the top-flight label.
        (("2. bundesliga", "2 bundesliga"), "D2"),
        (("germany bundesliga", "german bundesliga"), "D1"),
        (("france ligue 1", "french ligue 1"), "F1"),
        (("france ligue 2", "french ligue 2"), "F2"),
        (("netherlands eredivisie",), "N1"),
        (("portugal primeira liga", "portugal primeira"), "P1"),
        (("belgian pro league",), "B1"),
        (("turkey super lig", "turkish super lig"), "T1"),
        (("uefa champions league",), "C1"),
        (("uefa europa league",), "EL"),
        (("uefa conference league",), "EC"),
        (("usl", "united soccer league"), "US_USL"),
        (("mls", "major league soccer"), "MLS1"),
    )
    for tokens, code in mappings:
        if any(token in name for token in tokens):
            return code

    # Stable per-competition namespace: no unknown league may fall back to the
    # shared "G" bucket and contaminate another competition's team samples.
    return "S_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:10].upper()


def sstats_find_match_id(
    date_iso: str, home_team: str, away_team: str, api_key: str,
    logs=None,
) -> Optional[int]:
    """Resolve legacy portfolio entries only when date and ordered teams match uniquely."""
    key = str(api_key or "").strip()
    date_text = str(date_iso or "")[:10]
    try:
        datetime.strptime(date_text, "%Y-%m-%d")
    except ValueError:
        return None
    home_key, away_key = _norm_name(home_team), _norm_name(away_team)
    if not key or not home_key or not away_key:
        return None
    cache_key = (
        f"sstats_match_id_v1_{date_text}_{home_key}_{away_key}_"
        f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"
    )
    cached = cache_get(cache_key, 6 * 60 * 60)
    if cached is not None:
        try:
            return int(cached) if cached else None
        except (TypeError, ValueError):
            return None
    _now, timezone_offset = _sstats_timezone()
    try:
        response = _sstats_request(
            "Games/list", key,
            params={
                "Date": date_text, "Ended": "true", "Limit": 1000,
                "Offset": 0, "TimeZone": timezone_offset,
            },
            timeout=(5, 25),
        )
        if response.status_code != 200:
            if logs is not None:
                logs.append(f"⚠️ SStats match lookup: HTTP {response.status_code}")
            return None
        records = _sstats_unwrap(response.json() or {})
    except Exception as exc:
        if logs is not None:
            logs.append(f"⚠️ SStats match lookup: {type(exc).__name__}")
        return None
    if not isinstance(records, list):
        return None
    matches = []
    for game in records:
        if not isinstance(game, dict):
            continue
        game_date = str(game.get("date") or "")[:10]
        h = game.get("homeTeam") or {}
        a = game.get("awayTeam") or {}
        if not isinstance(h, dict) or not isinstance(a, dict):
            continue
        if (
            game_date == date_text
            and _norm_name(str(h.get("name") or game.get("homeTeamName") or "")) == home_key
            and _norm_name(str(a.get("name") or game.get("awayTeamName") or "")) == away_key
            and game.get("id") not in (None, "")
        ):
            try:
                matches.append(int(game["id"]))
            except (TypeError, ValueError):
                continue
    # Multiple same-team fixtures on the same date are ambiguous, so do not guess.
    resolved = matches[0] if len(set(matches)) == 1 else None
    cache_put(cache_key, resolved)
    return resolved


def _sstats_completed_games_for_day(
    date_text: str, api_key: str, logs=None,
) -> Optional[list]:
    """Fetch/cache the completed SStats schedule once per date and credential."""
    key = str(api_key or "").strip()
    if not key:
        return None
    day = datetime.strptime(date_text, "%Y-%m-%d")
    next_day = (day + timedelta(days=1)).date().isoformat()
    local_now, timezone_offset = _sstats_timezone()
    local_zone = local_now.tzinfo if local_now is not None else None
    if local_zone is not None:
        offset = day.replace(hour=12, tzinfo=local_zone).utcoffset()
        timezone_offset = max(-12, min(12, round(offset.total_seconds() / 3600)))
    token_tag = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    cache_key = f"sstats_ft_day_v2_{date_text}_{timezone_offset}_{token_tag}"
    cached = cache_get(cache_key, 15 * 60)
    if isinstance(cached, list):
        return cached

    records = []
    for offset in range(0, 4000, 1000):
        try:
            response = _sstats_request(
                "Games/list", key,
                params={"From": date_text, "To": next_day, "Ended": "true",
                        "Limit": 1000, "Offset": offset, "TimeZone": timezone_offset,
                        "Order": 1},
                timeout=(4, 12),
            )
            if response.status_code != 200:
                if logs is not None:
                    logs.append(f"⚠️ SStats result lookup: HTTP {response.status_code}")
                return None
            page = _sstats_unwrap(response.json() or {})
        except Exception as exc:
            if logs is not None:
                logs.append(f"⚠️ SStats result lookup: {type(exc).__name__}")
            return None
        if not isinstance(page, list):
            return None
        for game in page:
            if not isinstance(game, dict):
                continue
            kickoff = _parse_provider_date(_sstats_mapping_value(game, ("date", "gameDate", "kickoff")))
            if kickoff is None:
                continue
            if kickoff.tzinfo is not None and local_zone is not None:
                kickoff = kickoff.astimezone(local_zone)
            if kickoff.date() == day.date():
                records.append(game)
        if len(page) < 1000:
            break
    cache_put(cache_key, records)
    return records


def _sstats_verified_game_result(game: dict) -> Optional[dict]:
    game_id = str(_sstats_mapping_value(game, ("id",)) or "").strip()
    if not game_id or str(_sstats_mapping_value(game, ("status",)) or "").strip() != "8":
        return None
    goals = []
    for fields in (("homeResult", "homeGoals", "homeScore"), ("awayResult", "awayGoals", "awayScore")):
        raw = _sstats_mapping_value(game, fields)
        if raw is None or isinstance(raw, bool):
            return None
        try:
            value = float(str(raw).strip().replace(",", "."))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            return None
        goals.append(int(value))
    return {"home": goals[0], "away": goals[1], "status": "FT", "regulation_time": True,
            "source": "sstats", "fixture_id": game_id}


def sstats_completed_result_index(date_iso: str, api_key: str, logs=None) -> Optional[dict]:
    """Index trusted results, keeping conflicting IDs and ambiguous names unmatched."""
    records = _sstats_completed_games_for_day(date_iso, api_key, logs=logs)
    if records is None:
        return None
    games, teams, conflicts = {}, {}, set()
    for game in records:
        game_id = str(_sstats_mapping_value(game, ("id",)) or "").strip()
        if not game_id:
            continue
        result = _sstats_verified_game_result(game)
        if game_id in games and games[game_id] != result:
            conflicts.add(game_id)
        games[game_id] = result
        home, away = game.get("homeTeam") or {}, game.get("awayTeam") or {}
        if not isinstance(home, dict) or not isinstance(away, dict):
            continue
        names = (_norm_name(str(home.get("name") or game.get("homeTeamName") or "")),
                 _norm_name(str(away.get("name") or game.get("awayTeamName") or "")))
        if all(names):
            teams.setdefault(names, set()).add(game_id)
    by_id = {game_id: score for game_id, score in games.items() if score and game_id not in conflicts}
    by_teams = {names: by_id.get(next(iter(ids))) for names, ids in teams.items() if len(ids) == 1}
    return {"by_id": by_id, "by_teams": by_teams}


def sstats_game_result(game_id: str, api_key: str) -> Optional[dict]:
    """Resolve a known SStats fixture directly when a daily page missed it."""
    if not str(game_id).isdigit() or not api_key:
        return None
    try:
        response = _sstats_request(f"Games/{game_id}", api_key, timeout=(4, 9))
        data = _sstats_unwrap(response.json()) if response.status_code == 200 else None
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    game = data.get("game", data)
    if not isinstance(game, dict) or str(_sstats_mapping_value(game, ("id",))) != str(game_id):
        return None
    return _sstats_verified_game_result(game)


def sstats_match_result(
    date_iso: str, home_team: str, away_team: str, api_key: str, logs=None,
) -> Optional[dict]:
    """Return a verified regulation-time result from SStats Games/list.

    The response is filtered to one local calendar date. A
    result is accepted only for one exact ordered home/away name match with
    SStats status 8 (normal full time) and two explicit non-negative integer
    homeResult/awayResult fields. Ambiguous, live, extra-time and incomplete
    rows are never settled.
    """
    key = str(api_key or "").strip()
    date_text = str(date_iso or "")[:10]
    try:
        datetime.strptime(date_text, "%Y-%m-%d")
    except ValueError:
        return None
    home_key, away_key = _norm_name(home_team), _norm_name(away_team)
    if not key or not home_key or not away_key:
        return None

    cache_key = (
        f"sstats_ft_result_v1_{date_text}_{home_key}_{away_key}_"
        f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"
    )
    cached = cache_get(cache_key, 24 * 60 * 60)
    if isinstance(cached, dict):
        return cached

    index = sstats_completed_result_index(date_text, key, logs=logs)
    result = index["by_teams"].get((home_key, away_key)) if index is not None else None
    if result is None:
        return None
    cache_put(cache_key, result)
    if logs is not None:
        logs.append(
            f"SStats FT найден: {date_text} · "
            f"{home_team} {result['home']}:{result['away']} {away_team}."
        )
    return result


def sstats_match_statistics(game_id, api_key: str, logs=None) -> Optional[dict]:
    """Fetch final verified corners/cards from the SStats full-match endpoint.

    SStats status 8 is a normal full-time result. Extra-time/penalty statuses are
    deliberately not accepted because these pre-match total markets are settled
    on regulation-time statistics. Missing fields stay None; they are never zero.
    """
    key = str(api_key or "").strip()
    if not key or game_id in (None, ""):
        return None
    try:
        game_id_text = str(int(game_id))
    except (TypeError, ValueError):
        game_id_text = str(game_id).strip()
    if not game_id_text or not re.fullmatch(r"\d+", game_id_text):
        return None

    cache_key = (
        f"sstats_match_stats_v1_{game_id_text}_"
        f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"
    )
    cached = cache_get(cache_key, 10 * 60)
    if isinstance(cached, dict):
        return cached

    try:
        response = _sstats_request(
            f"Games/{game_id_text}", key, timeout=(5, 25)
        )
    except Exception as exc:
        if logs is not None:
            logs.append(f"⚠️ SStats Game/{game_id_text}: {type(exc).__name__}")
        return None
    if response.status_code != 200:
        if logs is not None:
            logs.append(
                f"⚠️ SStats Game/{game_id_text}: HTTP {response.status_code}"
            )
        return None

    try:
        payload = response.json() or {}
        data = _sstats_unwrap(payload)
    except Exception as exc:
        if logs is not None:
            logs.append(f"⚠️ SStats Game/{game_id_text}: {type(exc).__name__}")
        return None
    if not isinstance(data, dict):
        return None
    game = data.get("game") or {}
    stats = data.get("statistics") or {}
    if not isinstance(game, dict) or not isinstance(stats, dict):
        return None
    try:
        status = int(game.get("status"))
    except (TypeError, ValueError):
        status = None

    result = {
        "game_id": game_id_text,
        "status": status,
        "status_name": str(game.get("statusName") or ""),
        "finished": status == 8,
        "corners": None,
        "cards": None,
        "source": "sstats",
    }
    if status != 8:
        return result

    def _count(field):
        value = stats.get(field)
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(str(value).replace(",", "."))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number) or number < 0 or not number.is_integer():
            return None
        return int(number)

    corners_home = _count("cornerKicksHome")
    corners_away = _count("cornerKicksAway")
    if corners_home is not None and corners_away is not None:
        result["corners"] = corners_home + corners_away

    yellow_home = _count("yellowCardsHome")
    yellow_away = _count("yellowCardsAway")
    red_home = _count("redCardsHome")
    red_away = _count("redCardsAway")
    if all(value is not None for value in (
        yellow_home, yellow_away, red_home, red_away
    )):
        result["cards"] = (
            yellow_home + yellow_away + red_home + red_away
        )

    # A completed-but-uncovered competition is cached briefly to avoid hammering
    # the source; the next normal retry can fill fields that arrive later.
    cache_put(cache_key, result)
    if logs is not None:
        logs.append(
            f"SStats Game/{game_id_text}: FT; "
            f"угловые={'есть' if result['corners'] is not None else 'нет'}, "
            f"карточки={'есть' if result['cards'] is not None else 'нет'}."
        )
    return result



def _sstats_context_cache_get(endpoint: str, api_key: str, params=None, *, ttl: int = 900):
    """Cached SStats GET for context endpoints; credentials never enter cache values."""
    query = dict(params or {})
    key_tag = hashlib.sha256(str(api_key or "").encode("utf-8")).hexdigest()[:12]
    params_tag = hashlib.sha256(
        repr(sorted((str(k), str(v)) for k, v in query.items())).encode("utf-8")
    ).hexdigest()[:12]
    cache_key = f"sstats_context_v3_{str(endpoint).strip('/').replace('/', '_')}_{key_tag}_{params_tag}"
    cached = cache_get(cache_key, ttl)
    if isinstance(cached, dict):
        return cached
    response = _sstats_request(endpoint, api_key, params=query, timeout=(4, 12))
    if response.status_code != 200:
        raise RuntimeError(f"SStats context HTTP {response.status_code}")
    payload = response.json() or {}
    if not isinstance(payload, dict) or str(payload.get("status") or "").casefold() == "error":
        raise ValueError("SStats context returned an API error")
    result = {"data": payload.get("data")}
    cache_put(cache_key, result)
    return result


def _sstats_context_data(payload):
    try:
        return _sstats_unwrap(payload)
    except Exception:
        return None


def _sstats_context_name(value):
    if isinstance(value, dict):
        for field in ("name", "teamName", "team_name", "participantName", "playerName", "player_name", "fullName", "shortName", "displayName", "title"):
            candidate = value.get(field)
            if candidate not in (None, "") and not isinstance(candidate, (dict, list)):
                return str(candidate).strip()
        return ""
    if value is None:
        return ""
    return str(value).strip()


def _sstats_context_find_value(value, wanted_keys):
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = re.sub(r"[^a-z]", "", str(key).casefold())
            if normalized in wanted_keys:
                if isinstance(item, dict):
                    found = _sstats_context_name(item)
                    if found:
                        return found
                elif isinstance(item, (str, int, float)) and str(item).strip():
                    return str(item).strip()
        for item in value.values():
            found = _sstats_context_find_value(item, wanted_keys)
            if found:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _sstats_context_find_value(item, wanted_keys)
            if found:
                return found
    return ""


def _sstats_context_player_rows(value):
    """Extract starters from common Ls/GameLineups response shapes.

    Generic squad/player collections are accepted only when each record marks
    the player as a starter. Dedicated starting-XI arrays need no extra flag.
    """
    player_fields = {
        "player", "playername", "fullname", "shortname", "displayname",
    }
    starter_arrays = {
        "lineup", "startingxi", "startxi", "startingplayers",
        "startinglineup", "starters",
    }
    generic_arrays = {"players", "squad"}

    def _walk(node, require_starter_marker=False):
        if isinstance(node, list):
            result = []
            for item in node:
                if isinstance(item, dict):
                    player_obj = item.get("player") if isinstance(item.get("player"), dict) else item
                    name = _sstats_context_name(player_obj)
                    if name:
                        is_starter = None
                        for flag in ("isStarting", "isStarter", "starting", "starter"):
                            if flag in item:
                                raw = item.get(flag)
                                is_starter = (
                                    raw is True
                                    or str(raw).strip().casefold() in {"1", "true", "yes", "starter", "starting"}
                                )
                                break
                        if is_starter is False:
                            continue
                        if require_starter_marker and is_starter is not True:
                            continue
                        result.append(name)
                    else:
                        result.extend(_walk(item, require_starter_marker))
                elif isinstance(item, str) and item.strip() and not require_starter_marker:
                    result.append(item.strip())
            return result
        if isinstance(node, dict):
            for key, item in node.items():
                normalized = re.sub(r"[^a-z]", "", str(key).casefold())
                if normalized in starter_arrays and isinstance(item, (dict, list)):
                    found = _walk(item, False)
                    if found:
                        return found
            for key, item in node.items():
                normalized = re.sub(r"[^a-z]", "", str(key).casefold())
                if normalized in generic_arrays and isinstance(item, (dict, list)):
                    found = _walk(item, True)
                    if found:
                        return found
            result = []
            for key, item in node.items():
                normalized = re.sub(r"[^a-z]", "", str(key).casefold())
                if normalized in player_fields:
                    name = _sstats_context_name(item)
                    if name:
                        result.append(name)
            if result:
                return result
            for key, item in node.items():
                normalized = re.sub(r"[^a-z]", "", str(key).casefold())
                # Dedicated and generic roster arrays have already been handled
                # above. Do not revisit a generic players/squad array without
                # its starter-marker requirement, or an unconfirmed squad of
                # eleven can be mistaken for a confirmed starting XI.
                if normalized in starter_arrays or normalized in generic_arrays:
                    continue
                found = _walk(item, require_starter_marker)
                if found:
                    return found
        return []

    names = _walk(value)
    unique = []
    seen = set()
    for name in names:
        key = re.sub(r"[^a-zа-я0-9]", "", str(name).casefold())
        if key and key not in seen:
            seen.add(key)
            unique.append(str(name))
    return unique


def _sstats_context_side_lineup(payload, side: str, team_name: str):
    data = _sstats_context_data(payload)
    if isinstance(data, dict):
        side_keys = (
            {"home", "hometeam", "homelineup", "homeplayers", "local"}
            if side == "home" else
            {"away", "awayteam", "awaylineup", "awayplayers", "visitor"}
        )
        for key, value in data.items():
            normalized = re.sub(r"[^a-z]", "", str(key).casefold())
            if normalized in side_keys:
                players = _sstats_context_player_rows(value)
                if players:
                    return players
    # Some feeds return a teams[] array; identify each team by its name.
    target = _norm_name(team_name)
    def _find_team(node):
        if isinstance(node, dict):
            team = node.get("team") if isinstance(node.get("team"), dict) else node
            label = _sstats_context_name(team)
            if label and _norm_name(label) == target:
                players = _sstats_context_player_rows(node)
                if players:
                    return players
            for child in node.values():
                found = _find_team(child)
                if found:
                    return found
        elif isinstance(node, list):
            for child in node:
                found = _find_team(child)
                if found:
                    return found
        return []
    return _find_team(data)


def _ls_lineups(payload, event_id, observed, *, predicted=False):
    """Parse the documented side/kind fields; player profiles are not starters."""
    data = _sstats_context_data(payload)
    lineups = data.get("lineups") if isinstance(data, dict) else None
    sides = {}
    absences = []
    if not isinstance(lineups, list):
        return sides, absences
    for row in lineups:
        if not isinstance(row, dict) or str(row.get("gameId") or "") != event_id:
            continue
        side = {"1": "home", "2": "away"}.get(str(row.get("side")))
        if not side or side in sides:
            continue
        updated = _parse_provider_date(row.get("updatedAt"))
        if updated is not None and (updated.tzinfo is None or updated > observed):
            continue
        if predicted and (updated is None or row.get("hasOfficialLineup") is True):
            continue
        players = row.get("players")
        if not isinstance(players, list):
            continue
        starters = {}
        for player in players:
            if not isinstance(player, dict):
                continue
            name = _sstats_context_name(player)
            player_id = str(player.get("playerId") or "").strip()
            kind = str(player.get("kind"))
            if name and (predicted or kind == "0"):
                starters.setdefault(player_id or name.casefold(), (name, player_id))
            if name and not predicted and kind in {"3", "4"}:
                absences.append({
                    "player_name": name, "player_id": player_id, "side": side,
                    "type": "missing" if kind == "3" else "doubtful",
                    "reason": str(player.get("missingReason") or ""),
                })
        if starters:
            sides[side] = {
                "starting_xi": [name for name, _ in starters.values()],
                "player_ids": [player_id for _, player_id in starters.values()],
                "formation": row.get("formation"),
                "confirmed": not predicted and len(starters) == 11,
                "source": "sstats-flashscore",
                "source_updated_at": updated.isoformat() if updated else None,
                "timestamp": observed.isoformat(),
            }
    return sides, absences


def _sstats_numeric_context(payload, game_id):
    data = _sstats_context_data(payload)
    game = data.get("game") if isinstance(data, dict) else None
    if not isinstance(game, dict) or str(game.get("id") or "") != game_id:
        return {}, ""
    players = data.get("lineupPlayers")
    players = players if isinstance(players, list) else []
    sides = {}
    for side in ("home", "away"):
        team = game.get(f"{side}Team")
        team_id = str(team.get("id") or "") if isinstance(team, dict) else ""
        names = {
            _sstats_context_name(player) for player in players
            if isinstance(player, dict) and team_id and str(player.get("teamId") or "") == team_id
            and player.get("startXI") is True
        } - {""}
        if len(names) == 11:
            sides[side] = {"starting_xi": sorted(names), "confirmed": True, "source": "sstats"}
    return sides, _sstats_context_name(data.get("refereeName"))


def _sstats_context_injuries_confirmed(data):
    """Only treat a documented list payload as a confirmed injury-feed response."""
    if isinstance(data, list):
        return True
    if isinstance(data, dict):
        return any(
            isinstance(data.get(field), list)
            for field in ("injuries", "players", "home", "away", "items", "results")
        )
    return False


def _sstats_context_injuries(payload):
    data = _sstats_context_data(payload)
    if data is None:
        return []
    if isinstance(data, dict):
        collected = []
        for field in ("injuries", "players", "home", "away", "items", "results"):
            value = data.get(field)
            if isinstance(value, list):
                collected.extend(value)
        data = collected
    if not isinstance(data, list):
        return []
    result = []
    for item in data:
        if not isinstance(item, dict):
            continue
        player = item.get("player") if isinstance(item.get("player"), dict) else item
        team = item.get("team") if isinstance(item.get("team"), dict) else {}
        name = _sstats_context_name(player)
        if not name:
            continue
        result.append({
            "player_id": player.get("id"),
            "player_name": name,
            "team_id": team.get("id"),
            "team_name": _sstats_context_name(team),
            "type": str(item.get("type") or player.get("type") or ""),
            "reason": str(item.get("reason") or player.get("reason") or ""),
        })
    return result


def _sstats_ls_event_key(event: dict):
    """Extract the ordered teams, match date and string event ID from Ls/List."""
    if not isinstance(event, dict):
        return None, ""
    info = event.get("matchInfo") if isinstance(event.get("matchInfo"), dict) else {}
    game = event.get("game") if isinstance(event.get("game"), dict) else {}
    nested_event = event.get("event") if isinstance(event.get("event"), dict) else {}
    merged = {**game, **nested_event, **event, **info}
    teams = merged.get("teams") if isinstance(merged.get("teams"), dict) else {}

    home = (
        merged.get("homeTeam") or merged.get("home") or merged.get("home_team")
        or teams.get("home") or teams.get("homeTeam") or ""
    )
    away = (
        merged.get("awayTeam") or merged.get("away") or merged.get("away_team")
        or teams.get("away") or teams.get("awayTeam") or ""
    )

    # Some Ls responses expose participants[] instead of homeTeam/awayTeam.
    participants = merged.get("participants")
    if (not home or not away) and isinstance(participants, list):
        for participant in participants:
            if not isinstance(participant, dict):
                continue
            role = " ".join(str(participant.get(field) or "") for field in (
                "side", "position", "homeAway", "venueRole", "participantType", "role",
            )).casefold()
            is_home = any(token in role for token in ("home", "host", "local"))
            is_away = any(token in role for token in ("away", "visitor"))
            if is_home and not home:
                home = participant.get("team") or participant
            elif is_away and not away:
                away = participant.get("team") or participant

    home_name = _sstats_context_name(home)
    away_name = _sstats_context_name(away)
    raw_date_value = next(
        (merged.get(field) for field in (
            "date", "startTime", "kickoff", "dateTime", "matchDate", "startDate",
        ) if merged.get(field) not in (None, "")),
        "",
    )
    if isinstance(raw_date_value, (int, float)):
        try:
            timestamp = float(raw_date_value)
            if timestamp > 10_000_000_000:
                timestamp /= 1000.0
            raw_date = datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            raw_date = ""
    else:
        raw_date = str(raw_date_value or "").strip()
    date_key = raw_date[:10]

    # Ls/GameInfo and Ls/GameLineups require the Flashscore string event ID.
    # A numeric SStats game ID must never be sent to those endpoints by mistake.
    external_id = ""
    for source in (info, nested_event, event, game):
        for field in (
            "eventId", "event_id", "flashscoreId", "flashScoreId",
            "stringId", "matchId", "id",
        ):
            candidate = source.get(field)
            if isinstance(candidate, str) and candidate.strip():
                external_id = candidate.strip()
                break
        if external_id:
            break
    if not (date_key and home_name and away_name):
        return None, external_id
    return (
        date_key, _norm_name(home_name), _norm_name(away_name)
    ), external_id


def _sstats_ls_event_keys(event: dict, timezone_offset: int = 0):
    """Return exact home/away team keys for both source and local/UTC dates."""
    match_key, external_id = _sstats_ls_event_key(event)
    if not match_key:
        return [], external_id
    days = {match_key[0]}
    info = event.get("matchInfo") if isinstance(event.get("matchInfo"), dict) else {}
    game = event.get("game") if isinstance(event.get("game"), dict) else {}
    nested_event = event.get("event") if isinstance(event.get("event"), dict) else {}
    merged = {**game, **nested_event, **event, **info}
    raw_date = next(
        (merged.get(field) for field in (
            "date", "startTime", "kickoff", "dateTime", "matchDate", "startDate",
        ) if merged.get(field) not in (None, "")),
        "",
    )
    parsed = _parse_provider_date(raw_date)
    local_tz = timezone(timedelta(hours=int(timezone_offset)))
    if parsed is not None:
        if parsed.tzinfo is None:
            days.add(parsed.date().isoformat())
            days.add(parsed.replace(tzinfo=local_tz).astimezone(timezone.utc).date().isoformat())
        else:
            days.add(parsed.astimezone(timezone.utc).date().isoformat())
            days.add(parsed.astimezone(local_tz).date().isoformat())
    return [
        (day, match_key[1], match_key[2])
        for day in sorted(days)
    ], external_id


SSTATS_CONTEXT_LINEUP_LIMIT = 20
_CONTEXT_PRIORITY_DIVISIONS = {"E0", "D1", "SP1", "I1", "F1", "C1", "EL", "EC"}


def sstats_context_enrich(
    rows: list[dict],
    api_key: str,
    *,
    date_from: str,
    date_to: str,
    now: datetime | None = None,
    max_injury_checks: int = 20,
    max_lineup_checks: int = SSTATS_CONTEXT_LINEUP_LIMIT,
    max_detail_checks: int = 4,
    timezone_offset: int | None = None,
) -> tuple[dict[tuple[str, str, str], dict], list[str]]:
    """Enrich SStats Games/list fixtures using SStats injuries and Flashscore Ls endpoints.

    Games/list remains the only fixture/odds source. Ls/List is queried only to
    resolve the provider's own string event IDs for GameInfo/GameLineups; it is
    never used to add or replace matches. Missing provider fields remain unknown.
    """
    key = str(api_key or "").strip()
    logs = []
    if not key:
        return {}, ["SStats context: API key отсутствует; контекст недоступен."]
    now = now or datetime.now()
    started = time.monotonic()
    if timezone_offset is None:
        _clock, timezone_offset = _sstats_timezone()

    valid_rows = [
        row for row in (rows or [])
        if isinstance(row, dict)
        and row.get("sstats_game_id") not in (None, "")
        and row.get("HomeTeam") and row.get("AwayTeam")
    ]
    if not valid_rows:
        return {}, ["SStats context: нет матчей с SStats game ID."]

    local_tz = timezone(timedelta(hours=int(timezone_offset)))
    current_utc = now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)
    forecast_horizon = timedelta(hours=48)
    official_horizon = timedelta(hours=24)

    def _kickoff(row):
        parsed = _parse_provider_date(row.get("kickoff_utc") or row.get("Date"))
        if parsed is None:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=local_tz)
        return parsed.astimezone(timezone.utc)

    kickoff_by_identity = {id(row): _kickoff(row) for row in valid_rows}
    within_horizon = [
        row for row in valid_rows
        if (kickoff := kickoff_by_identity[id(row)])
        and timedelta(0) < kickoff - current_utc <= forecast_horizon
    ]
    ls_by_key = {}
    ls_event_count = 0
    ls_events_with_string_id = 0
    try:
        local_now = current_utc.astimezone(local_tz)
        lookup_from = max(date_from, local_now.date().isoformat())
        last_day = (local_now + forecast_horizon).date()
        if date_to:
            last_day = min(last_day, datetime.fromisoformat(date_to).date())
        lookup_to = (last_day + timedelta(days=1)).isoformat()
        ls_payload = (
            _sstats_context_cache_get(
                "Ls/List", key, {
                    "Upcoming": "true", "Limit": 1000, "From": lookup_from,
                    "To": lookup_to, "TimeZone": timezone_offset, "Order": 1,
                }, ttl=1800,
            )
            if max_lineup_checks and any(not row.get("sstats_event_id") for row in within_horizon)
            else {"data": []}
        )
        ls_records = _sstats_context_data(ls_payload)
        if isinstance(ls_records, dict):
            ls_records = next(
                (ls_records.get(field) for field in (
                    "games", "matches", "events", "items", "results", "list", "fixtures",
                ) if isinstance(ls_records.get(field), list)),
                [],
            )
        if isinstance(ls_records, list):
            ls_event_count = len(ls_records)
            for event in ls_records:
                event_keys, external_id = _sstats_ls_event_keys(
                    event, timezone_offset=timezone_offset
                )
                if event_keys and external_id:
                    ls_events_with_string_id += 1
                    referee_name = _sstats_context_find_value(
                        event, {"referee", "refereename", "mainreferee", "refereefullname"}
                    )
                    for match_key in event_keys:
                        ls_by_key.setdefault(match_key, (external_id, referee_name))
        else:
            logs.append(
                "⚠️ SStats Ls/List: ответ не содержит ожидаемый список событий; "
                "составы и судьи оставлены неизвестными."
            )
    except Exception as exc:
        logs.append(f"⚠️ SStats Ls/List: {type(exc).__name__}; XI/судьи могут быть недоступны.")

    fixture_keys = {
        id(row): (
            str(row.get("date_iso") or row.get("Date") or row.get("date") or "")[:10],
            _norm_name(str(row["HomeTeam"])),
            _norm_name(str(row["AwayTeam"])),
        )
        for row in valid_rows
    }
    injury_candidates = sorted(
        [
            row for row in valid_rows
            if kickoff_by_identity[id(row)] is not None
            and timedelta(0) < kickoff_by_identity[id(row)] - current_utc <= timedelta(hours=24)
        ],
        key=lambda row: kickoff_by_identity[id(row)],
    )[:max(0, int(max_injury_checks))]
    # Prioritize the competitions where Flashscore usually publishes expected XIs.
    lineup_candidates = sorted(
        [
            row for row in within_horizon
            if row.get("sstats_event_id") or fixture_keys[id(row)] in ls_by_key
        ],
        key=lambda row: (row.get("Div") not in _CONTEXT_PRIORITY_DIVISIONS, kickoff_by_identity[id(row)]),
    )[:max(0, int(max_lineup_checks))]
    injury_candidate_ids = {id(row) for row in injury_candidates}
    lineup_candidate_ids = {id(row) for row in lineup_candidates}
    detail_rows = sorted(
        (row for row in valid_rows if kickoff_by_identity[id(row)] is not None
         and timedelta(0) < kickoff_by_identity[id(row)] - current_utc <= timedelta(minutes=90)
         and str(row.get("sstats_game_id")).isdigit()),
        key=lambda row: kickoff_by_identity[id(row)],
    )
    detail_candidate_ids = {id(row) for row in detail_rows[:max(0, int(max_detail_checks))]}

    context_by_fixture = {}
    injury_checked = injury_found = info_checked = lineup_checked = lineup_confirmed = referee_confirmed = 0
    linked_fixtures = predicted_checked = predicted_count = 0

    for row in valid_rows:
        home = str(row.get("HomeTeam") or "")
        away = str(row.get("AwayTeam") or "")
        fixture_key_value = fixture_keys[id(row)]
        ls_match = ls_by_key.get(fixture_key_value)
        ls_id = str(row.get("sstats_event_id") or "").strip() or (ls_match[0] if ls_match else "")
        linked_fixtures += int(bool(ls_id))
        kickoff = kickoff_by_identity[id(row)]
        if kickoff is not None and kickoff <= current_utc:
            continue
        referee = ls_match[1] if ls_match and ls_match[0] == ls_id else ""
        context = {
            "provider": "sstats",
            "sstats_game_id": str(row.get("sstats_game_id")),
            "sstats_event_id": ls_id or None,
            "kickoff_at": str(row.get("kickoff_utc") or row.get("Date") or "") or None,
            "timestamp": current_utc.isoformat(),
            "referee": {
                "id": None, "name": referee or None, "is_confirmed": bool(referee),
                "timestamp": current_utc.isoformat() if referee else None,
                "source_reliability": None, "source": "sstats-flashscore" if referee else None,
            },
            "lineup": {
                "home": {"starting_xi": [], "confirmed": False},
                "away": {"starting_xi": [], "confirmed": False},
                "is_confirmed": False, "timestamp": None, "source_reliability": None,
            },
            "injuries": [], "injuries_is_confirmed": False,
            "injuries_timestamp": None, "injuries_source_reliability": None,
        }

        if id(row) in injury_candidate_ids:
            try:
                injury_payload = _sstats_context_cache_get(
                    "Games/injuries", key,
                    {"gameId": row.get("sstats_game_id")}, ttl=4 * 60 * 60,
                )
                injury_data = _sstats_context_data(injury_payload)
                injuries_confirmed = _sstats_context_injuries_confirmed(injury_data)
                context["injuries"] = _sstats_context_injuries(injury_payload)
                context["injuries_is_confirmed"] = injuries_confirmed
                context["injuries_timestamp"] = current_utc.isoformat() if injuries_confirmed else None
                injury_checked += int(injuries_confirmed)
                injury_found += len(context["injuries"])
                if not injuries_confirmed:
                    logs.append(
                        f"ℹ️ SStats injuries game={row.get('sstats_game_id')}: "
                        "структура ответа не подтверждает полный injury feed."
                    )
            except Exception as exc:
                logs.append(
                    f"⚠️ SStats injuries game={row.get('sstats_game_id')}: {type(exc).__name__}"
                )

        lineup = context["lineup"]

        def detail(endpoint, *, ttl):
            try:
                return _sstats_context_cache_get(
                    endpoint, key, {"id": ls_id} if endpoint.startswith("Ls/") else {}, ttl=ttl,
                )
            except Exception as exc:
                logs.append(f"⚠️ SStats {endpoint}: {type(exc).__name__}")
                return None

        def observed_now():
            return current_utc + timedelta(seconds=time.monotonic() - started)

        def confirm_referee(name, source):
            if name and not context["referee"]["is_confirmed"]:
                context["referee"].update({
                    "name": name, "is_confirmed": True, "source": source,
                    "timestamp": observed_now().isoformat(),
                })

        near_kickoff = kickoff is not None and kickoff - current_utc <= timedelta(minutes=90)
        if id(row) in lineup_candidate_ids and ls_id and kickoff - current_utc <= official_horizon:
            info = _sstats_context_data(detail("Ls/GameInfo", ttl=180 if near_kickoff else 3600))
            if isinstance(info, dict):
                game = info.get("game")
                info_id = str(game.get("id") or "") if isinstance(game, dict) else ""
                if not info_id or info_id == ls_id:
                    info_checked += 1
                    confirm_referee(_sstats_context_name(info.get("referee")), "sstats-flashscore")
            official = detail("Ls/GameLineups", ttl=120 if near_kickoff else 600)
            if official is not None:
                lineup_checked += 1
                sides, absences = _ls_lineups(official, ls_id, observed_now())
                lineup.update(sides)
                if absences:
                    context["lineup_absences"] = absences
                official_data = _sstats_context_data(official)
                if isinstance(official_data, dict) and "lineups" not in official_data:
                    for side, team in (("home", home), ("away", away)):
                        names = _sstats_context_side_lineup(official, side, team)
                        lineup[side] = {
                            "starting_xi": names, "confirmed": len(names) == 11,
                            "source": "sstats-flashscore",
                        }

        if id(row) in detail_candidate_ids and (
            not all(lineup[side].get("confirmed") for side in ("home", "away"))
            or not context["referee"]["is_confirmed"]
        ):
            game_id = context["sstats_game_id"]
            sides, name = _sstats_numeric_context(detail(f"Games/{game_id}", ttl=180), game_id)
            for side, result in sides.items():
                if not lineup[side].get("confirmed"):
                    lineup[side] = result
            confirm_referee(name, "sstats")

        lineup["is_confirmed"] = all(lineup[side].get("confirmed") for side in ("home", "away"))
        if any(lineup[side].get("starting_xi") for side in ("home", "away")):
            lineup["timestamp"] = observed_now().isoformat()
        if (id(row) in lineup_candidate_ids and not lineup["is_confirmed"]
                and re.fullmatch(r"[A-Za-z0-9]{8}", ls_id)):
            predicted_payload = detail("Ls/GamePredictedLineups", ttl=900)
            predicted_checked += int(predicted_payload is not None)
            predicted, _ = _ls_lineups(
                predicted_payload, ls_id, observed_now(), predicted=True,
            )
            if predicted:
                context["predicted_lineup"] = predicted
                predicted_count += 1

        observed = observed_now()
        if kickoff is not None and observed >= kickoff:
            continue
        context["timestamp"] = observed.isoformat()
        lineup_confirmed += int(lineup["is_confirmed"])
        referee_confirmed += int(context["referee"]["is_confirmed"])

        context_by_fixture[fixture_key_value] = context

    logs.append(
        "SStats context: "
        f"Ls/List events={ls_event_count}, with string ID={ls_events_with_string_id}, "
        f"linked fixtures={linked_fixtures}/{len(valid_rows)}; "
        f"injuries checked={injury_checked}, entries={injury_found}; "
        f"GameInfo={info_checked}; lineups checked={lineup_checked}, "
        f"confirmed XI={lineup_confirmed}; expected XI={predicted_count}/{predicted_checked}; "
        f"confirmed referees={referee_confirmed}."
    )
    if linked_fixtures == 0:
        logs.append(
            "ℹ️ Ни один матч не связан с Flashscore ID; доступные сведения проверяются по SStats game ID."
        )
    return context_by_fixture, logs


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


def sstats_timed_1x2(event_id, api_key: str, *, reference_lines=()) -> tuple[dict | None, str]:
    """Fetch the provider's dated full-time 1X2 response for an exact Flashscore ID."""
    event_id = str(event_id or "").strip()
    key = str(api_key or "").strip()
    if not key or not re.fullmatch(r"[a-zA-Z0-9]{8}", event_id):
        return None, "no_fixture"
    key_tag = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    cache_key = f"sstats_prematch_timed_v3_{event_id}_{key_tag}"
    cached = cache_get(cache_key, 300)
    try:
        if not isinstance(cached, dict):
            response = _sstats_request(
                "Ls/GameOdds", key, params={"id": event_id}, timeout=(3, 5), session=_timed_odds_session,
            )
            if response.status_code != 200:
                return None, f"HTTP {response.status_code}"
            snapshot = _sstats_unwrap(response.json())
            cached = {"payload": {"data": snapshot}, "received_at": datetime.now(timezone.utc).isoformat()}
            cache_put(cache_key, cached)
        return _parse_sstats_timed_1x2(
            cached["payload"], event_id, datetime.fromisoformat(cached["received_at"]),
            reference_lines=reference_lines,
        )
    except requests.RequestException:
        return None, "unavailable"
    except (ValueError, KeyError, TypeError):
        return None, "provider_error"


def sstats_odds_fixture(game_id, api_key: str, logs=None, *, timeout=(5, 25)) -> Optional[dict]:
    """Fetch full prematch bookmaker markets for one SStats fixture."""
    key = str(api_key or "").strip()
    if not key or game_id in (None, ""):
        return None
    cache_key = (
        f"sstats_full_odds_v8_{game_id}_"
        f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"
    )
    cached = cache_get(cache_key, 1800)
    if cached is not None:
        return cached if isinstance(cached, dict) else None
    try:
        response = _sstats_request(
            f"Odds/{game_id}", key, params={"opening": "false"}, timeout=timeout
        )
        if response.status_code != 200:
            if logs is not None:
                logs.append(f"⚠️ SStats Odds/{game_id}: HTTP {response.status_code}")
            return None
        payload = response.json() or {}
        data = _sstats_unwrap(payload)
        if not isinstance(data, list):
            return None
        result = _sstats_parse_markets(data)
        result["odds_received_at"] = datetime.now(timezone.utc).isoformat()
        result["market_names"] = sorted({
            str(
                (bet.get("marketName") or bet.get("market") or bet.get("name") or "")
                if not isinstance(bet.get("market"), dict)
                else (
                    bet.get("market", {}).get("name")
                    or bet.get("market", {}).get("title") or ""
                )
            ).strip()
            for bet, _book in _sstats_flat_bets(data)
            if str(bet.get("marketName") or bet.get("market") or bet.get("name") or "").strip()
        })
        result["bookmakers"] = sorted({
            book for _bet, book in _sstats_flat_bets(data) if book
        })
        result.setdefault("one_x_two_diagnostics", {})["available_market_names"] = (
            result.get("market_names") or []
        )
        market_count = sum(
            len(result.get(group) or {})
            for group in (
                "total_market_odds", "btts_market_odds", "stat_market_odds",
                "asian_handicap_market_odds",
            )
        ) + sum(key_name in result for key_name in ("П1", "X", "П2"))
        cache_put(cache_key, result)
        if logs is not None:
            group_counts = {
                "тоталы": (
                    f"{len(result.get('total_market_odds') or {})} "
                    f"(подтверждены {sum(bool(x) for x in (result.get('total_market_confirmed') or {}).values())})"
                ),
                "BTTS": len(result.get("btts_market_odds") or {}),
                "статистика": len(result.get("stat_market_odds") or {}),
                "форы": len(result.get("asian_handicap_market_odds") or {}),
                "1X2": sum(result.get(key_name) is not None for key_name in ("П1", "X", "П2")),
            }
            market_names = result.get("market_names") or []
            logs.append(
                f"SStats Odds/{game_id}: {len(data)} букмекеров, "
                f"{market_count} исходов/линий; " +
                ", ".join(f"{name}={count}" for name, count in group_counts.items()) + "."
            )
            if result.get("one_x_two_diagnostics", {}).get("status") != "confirmed":
                diagnostic = result.get("one_x_two_diagnostics") or {}
                logs.append(
                    "⚠️ SStats 1X2 не подтверждена: "
                    + str(diagnostic.get("reason") or "полная линия не найдена")
                )
            if group_counts["тоталы"] == 0 and market_names:
                logs.append(
                    "SStats: названия рынков в ответе API: "
                    + " | ".join(market_names[:30])
                )
                # Market labels and JSON field names are sufficient to diagnose
                # parser/schema mismatches. Never log request URLs or API keys.
                outcome_samples = []
                for bet, _book in _sstats_flat_bets(data):
                    market_label = str(
                        bet.get("marketName") or bet.get("name") or "без названия"
                    ).strip()
                    rows = bet.get("odds") or bet.get("values") or bet.get("outcomes") or []
                    for row in rows[:3] if isinstance(rows, list) else []:
                        if not isinstance(row, dict):
                            continue
                        label = str(
                            row.get("name") or row.get("label")
                            or row.get("valueName") or "без подписи"
                        ).strip()
                        fields = ",".join(sorted(str(key) for key in row.keys()))
                        outcome_samples.append(f"{market_label} → {label} [{fields}]")
                        if len(outcome_samples) >= 12:
                            break
                    if len(outcome_samples) >= 12:
                        break
                if outcome_samples:
                    logs.append(
                        "SStats: примеры исходов и полей: "
                        + " | ".join(outcome_samples)
                    )
            if all(result.get(key) is not None for key in ("П1", "X", "П2")):
                selected_book = (result.get("bookmaker_by_pick") or {}).get("П1")
                logs.append(
                    "✅ SStats 1X2: проверенная полная линия"
                    + (f" от {selected_book}" if selected_book else " без подтверждённого букмекера")
                    + "."
                )
            else:
                logs.append(
                    "⚠️ SStats 1X2 отклонён/не найден: проверьте название рынка, "
                    "полноту линии и сумму обратных коэффициентов."
                )
        return result
    except Exception as exc:
        if logs is not None:
            logs.append(f"⚠️ SStats Odds/{game_id}: {type(exc).__name__}")
        return None
