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
from threading import Lock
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


from data.sstats_common import _norm_name, _parse_provider_date, _sstats_unwrap
from data.sstats_markets import (
    _ASIAN, _BTTS, _CARDS, _CORNERS, _GOALS, _asian_pick, _parse_sstats_timed_1x2,
    _sstats_flat_bets, _sstats_float, _sstats_line, _sstats_parse_markets
)
from data.sstats_leagues import (
    _sstats_country_key, _sstats_country_name, _sstats_div_code, _sstats_division_for_game,
    _sstats_league_info, _sstats_league_text_key, _sstats_mapping_value, _sstats_team_country
)
from data.sstats_context import (
    SSTATS_CONTEXT_LINEUP_LIMIT, _CONTEXT_PRIORITY_DIVISIONS, _ls_lineups,
    _sstats_context_cache_get, _sstats_context_data, _sstats_context_find_value,
    _sstats_context_injuries, _sstats_context_injuries_confirmed, _sstats_context_name,
    _sstats_context_player_rows, _sstats_context_side_lineup, _sstats_ls_event_key,
    _sstats_ls_event_keys, _sstats_numeric_context, sstats_context_enrich
)
from data.sstats_results import (
    _sstats_completed_games_for_day, _sstats_verified_game_result,
    sstats_completed_result_index, sstats_find_match_id, sstats_game_result,
    sstats_match_result, sstats_match_statistics
)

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
        f"sstats_upcoming_v11_{now.date().isoformat()}_{horizon}_"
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
            "total_market_book_count": normalized.get("total_market_book_count") or {},
            "total_market_confirmed": normalized.get("total_market_confirmed") or {},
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

    def row_coverage(item):
        return (bool(item.get("market_odds")), bool(item.get("sstats_game_id")),
                len(item.get("bookmaker_by_pick") or {}))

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
        # Keep a complete row. Combining separate records can move a price
        # to a different game ID, receipt time or bookmaker.
        if row_coverage(row) > row_coverage(unique[key_tuple]):
            unique[key_tuple] = row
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


def sstats_timed_1x2(event_id, api_key: str, *, reference_lines=(), received_since=None) -> tuple[dict | None, str]:
    """Fetch the provider's dated full-time 1X2 response for an exact Flashscore ID."""
    event_id = str(event_id or "").strip()
    key = str(api_key or "").strip()
    if not key or not re.fullmatch(r"[a-zA-Z0-9]{8}", event_id):
        return None, "no_fixture"
    key_tag = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    cache_key = f"sstats_prematch_timed_v3_{event_id}_{key_tag}"
    cached = cache_get(cache_key, 300)
    if isinstance(cached, dict) and received_since is not None:
        try:
            if datetime.fromisoformat(cached["received_at"]) < received_since:
                cached = None
        except (TypeError, KeyError, ValueError):
            cached = None
    try:
        if not isinstance(cached, dict):
            _pace_odds_request()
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


# Pace actual network requests across scanner and dashboard sessions.
_detail_lock = Lock()
_next_detail = 0.0


def _pace_odds_request():
    global _next_detail
    with _detail_lock:
        delay = _next_detail - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        _next_detail = time.monotonic() + 0.4


def _detail_request(game_id, key, timeout):
    _pace_odds_request()
    return _sstats_request(
        f"Odds/{game_id}", key, params={"opening": "false"}, timeout=timeout,
        session=_timed_odds_session,
    )


def sstats_odds_fixture(game_id, api_key: str, logs=None, *, timeout=(5, 25)) -> Optional[dict]:
    """Fetch full prematch bookmaker markets for one SStats fixture."""
    key = str(api_key or "").strip()
    if not key or game_id in (None, ""):
        return None
    cache_key = (
        f"sstats_full_odds_v9_{game_id}_"
        f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"
    )
    cached = cache_get(cache_key, 15 * 60)
    if cached is not None:
        return cached if isinstance(cached, dict) else None
    try:
        response = _detail_request(game_id, key, timeout)
        if response.status_code in (204, 404):
            # A missing /Odds resource is local to this game. It says
            # nothing about the next game or the account's access.
            data = []
        elif response.status_code != 200:
            if logs is not None:
                logs.append(f"⚠️ SStats Odds/{game_id}: HTTP {response.status_code}")
            return None
        else:
            payload = response.json()
            data = _sstats_unwrap(payload)
            # Nullable properties can be omitted from the SStats envelope.
            if (data is None and isinstance(payload, dict) and str(payload.get("count")) in {"0", "None"}
                    and (str(payload.get("count")) == "0"
                         or str(payload.get("status")).casefold() in {"success", "ok"})):
                data = []
            if not isinstance(data, list):
                if logs is not None:
                    reason = "EmptyResponse" if data is None else "InvalidPayload"
                    logs.append(f"⚠️ SStats Odds/{game_id}: {reason}")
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
