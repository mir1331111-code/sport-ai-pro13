"""Fixture feeds, legacy odds parsers and team logos.

The live scanner uses SStats as its only bookmaker-odds provider. Historical
Highlightly/other odds adapters remain for backward-compatible parsing and tests,
but they are not imported by the automatic scanner.
"""
from __future__ import annotations
import csv, io, re, logging, os, hashlib, math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib.robotparser import RobotFileParser
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter

try:
    from urllib3.util.retry import Retry
    _HAS_RETRY = True
except Exception:
    _HAS_RETRY = False

from config import (CACHE_TTL, FOOTBALL_DATA_ORG_HOST,
                    DIV_TO_FDORG, FDORG_TO_DIV)
from security import cache_get, cache_put
from storage import usage


log = logging.getLogger(__name__)

MSK_OFFSET_HOURS = 3


# ============ ВРЕМЯ ============
def _msk_date(utc_iso: str) -> str:
    try:
        dt = datetime.strptime(utc_iso[:19], "%Y-%m-%dT%H:%M:%S")
        msk = dt + timedelta(hours=MSK_OFFSET_HOURS)
        return msk.strftime("%Y-%m-%d")
    except Exception:
        return utc_iso[:10] if utc_iso else ""


def _msk_time(utc_iso: str) -> str:
    try:
        dt = datetime.strptime(utc_iso[:19], "%Y-%m-%dT%H:%M:%S")
        msk = dt + timedelta(hours=MSK_OFFSET_HOURS)
        return msk.strftime("%H:%M")
    except Exception:
        return utc_iso[11:16] if len(utc_iso) >= 16 else ""


def parse_date(s) -> Optional[datetime]:
    """Парсит дату из строки. Нужна для App.py и scanner."""
    if s is None:
        return None
    src = str(s).strip()
    if not src:
        return None
    for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d",
                "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            sc = src[:19] if "%z" in fmt or "T" in fmt else src
            return datetime.strptime(sc, fmt)
        except Exception:
            continue
    return None


def season_str(year: int) -> str:
    return f"{year % 100:02d}{(year + 1) % 100:02d}"


def _norm_name(s: str) -> str:
    try:
        from data.team_names import normalize_team
        return normalize_team(s)
    except Exception:
        return re.sub(r"[^a-zа-я0-9]", "", (s or "").lower())


# ============ SESSION ============
def _session() -> requests.Session:
    s = requests.Session()
    if _HAS_RETRY:
        r = Retry(total=3, connect=3, read=3, backoff_factor=1.5,
                  status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=frozenset(["GET", "HEAD"]),
                  raise_on_status=False)
        ad = HTTPAdapter(max_retries=r, pool_connections=20, pool_maxsize=20)
        s.mount("https://", ad)
        s.mount("http://", ad)
    s.headers.update({"User-Agent": "Mozilla/5.0 Chrome/120.0"})
    s.trust_env = False
    s.proxies = {"http": None, "https": None}
    return s


_sess = _session()
NO_PROXY = {"http": None, "https": None, "all": None}

# Circuit breaker: Basic-plan 401 means odds are unavailable for this process.
# Avoid issuing one guaranteed-to-fail odds request per fixture.
_HIGHLIGHTLY_ODDS_DISABLED_REASON = ""
_HIGHLIGHTLY_ODDS_401_LOGGED = False
_HIGHLIGHTLY_ODDS_DISABLED_KEY = ""


def _f(v):
    try:
        return float(v)
    except Exception:
        return None


# ============ FOOTBALL API xG (COMPLIMENTARY PREMIER LEAGUE) ============
FOOTBALLAPI_BASE = "https://api.footballapi.org/v1"


def _footballapi_request(path: str, api_key: str, params=None, timeout=(4, 12)):
    """Call Football API using its documented X-API-Key header; never log secrets."""
    return _sess.get(
        f"{FOOTBALLAPI_BASE}/{str(path).lstrip('/')}",
        headers={"X-API-Key": str(api_key or "").strip(), "Accept": "application/json"},
        params=dict(params or {}),
        timeout=timeout,
        proxies=NO_PROXY,
    )


def footballapi_xg_connection_check(api_key: str) -> dict:
    """Check key status and quota via /usage, which the provider says is not counted."""
    key = str(api_key or "").strip()
    if not key:
        return {"ok": False, "message": "FOOTBALLAPI_KEY не задан."}
    try:
        response = _footballapi_request("usage", key, timeout=(4, 10))
    except Exception as exc:
        return {
            "ok": False,
            "message": f"Football API недоступен: {type(exc).__name__}.",
        }
    if response.status_code != 200:
        if response.status_code == 401:
            message = (
                "Football API отклонил ключ (HTTP 401 Unauthorized). "
                "Проверьте FOOTBALLAPI_KEY в настройках Streamlit → Secrets "
                "или заново введите ключ в поле Football API."
            )
        elif response.status_code == 403:
            message = (
                "Football API вернул HTTP 403: ключ распознан, но доступ к тарифу "
                "или endpoint /usage запрещён."
            )
        elif response.status_code == 429:
            message = "Football API вернул HTTP 429: достигнут лимит запросов."
        else:
            message = f"Football API отклонил проверку ключа: HTTP {response.status_code}."
        return {"ok": False, "http_status": response.status_code, "message": message}
    try:
        payload = response.json() or {}
        data = payload.get("data") or payload
        if not isinstance(data, dict):
            raise ValueError("unexpected usage response")
    except Exception:
        return {"ok": False, "message": "Football API вернул неожиданный формат /usage."}
    if str(data.get("key_status") or "").casefold() != "active":
        return {
            "ok": False,
            "message": "Ключ Football API не активен или был заменён.",
        }
    calls = data.get("calls_today")
    limit = data.get("limit_per_day")
    reads = str(data.get("reads") or "не указано")
    plan = str(data.get("plan") or "Football API")
    return {
        "ok": True,
        "plan": plan,
        "reads": reads,
        "calls_today": calls,
        "limit_per_day": limit,
        "limit_per_minute": data.get("limit_per_minute"),
        "resets_at": data.get("resets_at"),
        "message": (
            f"Football API подключён: {plan}; доступ: {reads}; "
            f"запросов сегодня: {calls}/{limit if limit is not None else 'без лимита'}."
        ),
    }


def _footballapi_num(value, *, maximum=8.0):
    try:
        number = float(str(value).strip().replace(",", "."))
        return number if math.isfinite(number) and 0.0 <= number <= maximum else None
    except (TypeError, ValueError):
        return None


def _footballapi_team_key(value):
    import unicodedata
    raw = unicodedata.normalize("NFKD", str(value or "").casefold())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = re.sub(r"[^a-z0-9]+", "", raw)
    for suffix in ("footballclub", "fc", "afc", "cf", "sc"):
        if raw.endswith(suffix) and len(raw) > len(suffix) + 3:
            raw = raw[:-len(suffix)]
            break
    return raw


def parse_footballapi_xg_match(match: dict, stats_payload: dict) -> dict | None:
    """Convert one completed Football API match + its two team-stat rows to model schema."""
    if not isinstance(match, dict) or not isinstance(stats_payload, dict):
        return None
    status = str(match.get("match_status") or "").casefold()
    if status != "finished":
        return None
    home = str(match.get("home_club_name") or "").strip()
    away = str(match.get("away_club_name") or "").strip()
    if not home or not away:
        return None
    date_text = str(
        match.get("kickoff_local_date") or match.get("kickoff_date")
        or str(match.get("kickoff_utc") or "")[:10]
    )[:10]
    parsed_date = parse_date(date_text)
    if not parsed_date:
        return None
    try:
        home_goals = int(match.get("regular_time_home_goals")
                          if match.get("regular_time_home_goals") is not None
                          else match.get("home_goals"))
        away_goals = int(match.get("regular_time_away_goals")
                          if match.get("regular_time_away_goals") is not None
                          else match.get("away_goals"))
    except (TypeError, ValueError):
        return None
    if home_goals < 0 or away_goals < 0:
        return None

    data = stats_payload.get("data") or stats_payload
    if not isinstance(data, dict):
        return None
    stat_rows = data.get("stats") or []
    if not isinstance(stat_rows, list):
        return None
    home_key, away_key = _footballapi_team_key(home), _footballapi_team_key(away)
    xg_by_team = {}
    for team_row in stat_rows:
        if not isinstance(team_row, dict):
            continue
        team_key = _footballapi_team_key(team_row.get("club_name"))
        team_stats = team_row.get("stats") or {}
        if team_key and isinstance(team_stats, dict):
            value = _footballapi_num(team_stats.get("expected_goals"))
            if value is not None:
                xg_by_team[team_key] = value
    home_xg, away_xg = xg_by_team.get(home_key), xg_by_team.get(away_key)
    if home_xg is None or away_xg is None:
        return None
    return {
        "Date": parsed_date.strftime("%Y-%m-%d"),
        "Div": "E0",
        "HomeTeam": home,
        "AwayTeam": away,
        "FTHG": home_goals,
        "FTAG": away_goals,
        "HxG": home_xg,
        "AxG": away_xg,
        "xg_source": "footballapi.org",
        "xg_match_id": str(match.get("match_id") or ""),
    }


def _footballapi_take_rate_slot() -> bool:
    """Keep below the complimentary plan's 10 requests/minute ceiling."""
    key = "footballapi_xg_request_times_v1"
    now = datetime.now().timestamp()
    previous = cache_get(key, 60) or []
    if not isinstance(previous, list):
        previous = []
    recent = []
    for item in previous:
        try:
            stamp = float(item)
            if 0 <= now - stamp < 60:
                recent.append(stamp)
        except (TypeError, ValueError):
            continue
    # Leave one request/minute of headroom for a concurrent UI check or other user.
    if len(recent) >= 9:
        return False
    recent.append(now)
    cache_put(key, recent)
    return True


def footballapi_xg_history(
    api_key: str, logs=None, *, max_detail_calls: int = 8,
    force_refresh: bool = False,
) -> list:
    """Fetch completed current-season Premier League xG gradually within the free quota.

    The complimentary key only reads the current Premier League season. /usage
    is not counted; this function reserves quota and rate-limit headroom, caches
    individual match statistics, and never invents xG when the provider omits it.
    """
    key = str(api_key or "").strip()
    if not key:
        if logs is not None:
            logs.append("ℹ️ Football API xG: FOOTBALLAPI_KEY не задан; xG-фид не подключён.")
        return []

    try:
        usage_response = _footballapi_request("usage", key, timeout=(4, 10))
        if usage_response.status_code != 200:
            if logs is not None:
                if usage_response.status_code == 401:
                    logs.append(
                        "⚠️ Football API /usage: HTTP 401 — ключ FOOTBALLAPI_KEY отклонён. "
                        "Проверьте его в Streamlit → Settings → Secrets или в поле Football API. "
                        "xG-фид не загружен; базовые прогнозы продолжают работать."
                    )
                elif usage_response.status_code == 403:
                    logs.append(
                        "⚠️ Football API /usage: HTTP 403 — у ключа нет доступа к тарифу или endpoint."
                    )
                elif usage_response.status_code == 429:
                    logs.append(
                        "⚠️ Football API /usage: HTTP 429 — достигнут лимит запросов."
                    )
                else:
                    logs.append(
                        f"⚠️ Football API /usage: HTTP {usage_response.status_code}"
                    )
            return []
        usage_payload = usage_response.json() or {}
        usage_data = usage_payload.get("data") or usage_payload
        if not isinstance(usage_data, dict) or str(usage_data.get("key_status") or "").casefold() != "active":
            if logs is not None:
                logs.append("⚠️ Football API xG: ключ не активен.")
            return []
    except Exception as exc:
        if logs is not None:
            logs.append(f"⚠️ Football API /usage: {type(exc).__name__}")
        return []

    today = datetime.now()
    season_start = today.year if today.month >= 7 else today.year - 1
    key_tag = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    daily_batch_key = f"footballapi_xg_daily_batch_{season_start}_{key_tag}"
    daily_batch = None if force_refresh else cache_get(daily_batch_key, 18 * 3600)
    if isinstance(daily_batch, list):
        if logs is not None:
            logs.append(
                f"📈 Football API xG: дневная порция из кэша — "
                f"{len(daily_batch)} матчей; повторная загрузка не требуется."
            )
        return daily_batch

    daily_limit = usage_data.get("limit_per_day")
    calls_today = usage_data.get("calls_today")
    try:
        daily_remaining = (
            max(0, int(daily_limit) - int(calls_today or 0) - 1)
            if daily_limit is not None else 35
        )
    except (TypeError, ValueError):
        daily_remaining = 0
    stats_budget = min(max(0, int(max_detail_calls)), 8, daily_remaining)
    if stats_budget <= 0:
        if logs is not None:
            logs.append(
                "ℹ️ Football API xG: дневная квота почти исчерпана; "
                f"использовано {calls_today}/{daily_limit} запросов."
            )
        return []

    matches_cache_key = f"footballapi_epl_matches_{season_start}"
    matches = None if force_refresh else cache_get(matches_cache_key, 6 * 3600)
    if not isinstance(matches, list):
        if not _footballapi_take_rate_slot():
            if logs is not None:
                logs.append("ℹ️ Football API xG: минутный лимит запросов достигнут.")
            return []
        try:
            response = _footballapi_request(
                "matches",
                key,
                params={
                    "competition": "premier-league",
                    "season": season_start,
                    "status": "finished",
                    "per_page": 1000,
                },
                timeout=(5, 20),
            )
            if response.status_code != 200:
                if logs is not None:
                    logs.append(f"⚠️ Football API /matches: HTTP {response.status_code}")
                return []
            payload = response.json() or {}
            matches = payload.get("data") or []
            if not isinstance(matches, list):
                if logs is not None:
                    logs.append("⚠️ Football API /matches: неожиданный формат data.")
                return []
            cache_put(matches_cache_key, matches)
        except Exception as exc:
            if logs is not None:
                logs.append(f"⚠️ Football API /matches: {type(exc).__name__}")
            return []

    matches = [
        item for item in matches
        if isinstance(item, dict)
        and str(item.get("match_status") or "").casefold() == "finished"
        and item.get("match_id")
    ]
    matches.sort(key=lambda item: str(item.get("kickoff_utc") or item.get("kickoff_date") or ""))

    rows = []
    fetched = 0
    cached_count = 0
    rate_limited = False
    for match in matches:
        match_id = str(match.get("match_id") or "").strip()
        cache_key = f"footballapi_xg_match_v1_{match_id}"
        cached = cache_get(cache_key, 365 * 86400)
        if isinstance(cached, dict):
            row = cached.get("row")
            if isinstance(row, dict):
                cached_count += 1
                rows.append(row)
                continue
            # Missing/incomplete xG is only a short negative cache. Re-check later
            # because providers can publish match statistics after full time.
            if cache_get(cache_key, 6 * 3600) is not None:
                cached_count += 1
                continue
        if fetched >= stats_budget:
            break
        if not _footballapi_take_rate_slot():
            rate_limited = True
            break
        try:
            response = _footballapi_request(
                f"matches/{match_id}/stats", key, timeout=(4, 12)
            )
            fetched += 1
            if response.status_code == 429:
                rate_limited = True
                break
            if response.status_code != 200:
                if logs is not None and response.status_code not in (403, 404):
                    logs.append(
                        f"⚠️ Football API stats {match_id}: HTTP {response.status_code}"
                    )
                if response.status_code in (401, 403, 429):
                    rate_limited = response.status_code == 429
                    break
                # Short negative cache for missing/temporarily unavailable stats.
                cache_put(cache_key, {"row": None})
                continue
            payload = response.json() or {}
            row = parse_footballapi_xg_match(match, payload)
            cache_put(cache_key, {"row": row} if row else {"row": None})
            if row:
                rows.append(row)
        except Exception as exc:
            if logs is not None:
                logs.append(f"⚠️ Football API stats {match_id}: {type(exc).__name__}")
            continue

    cache_put(daily_batch_key, rows)
    if logs is not None:
        logs.append(
            f"📈 Football API xG: завершённых матчей в сезоне={len(matches)}, "
            f"xG-матчей в кэше/ответе={len(rows)}, новых запросов stats={fetched}, "
            f"лимит скана={stats_budget}"
            + ("; достигнут минутный/дневной лимит." if rate_limited else ".")
        )
    return rows


# ============ FOOTBALL-DATA.CO.UK ============
def load_seasonal(
    div: str, season: str, *, force_refresh: bool = False, cache_age: int | None = None,
) -> list:
    """Load one historical CSV; normal callers reuse the durable source cache."""
    ck = f"fd_{div}_{season}"
    ttl = CACHE_TTL["seasonal"] if cache_age is None else cache_age
    cached = None if force_refresh else cache_get(ck, ttl)
    if cached is not None:
        return cached if isinstance(cached, list) else []
    url = f"https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
    try:
        r = _sess.get(url, timeout=25, proxies=NO_PROXY)
        if r.status_code != 200 or not r.content:
            return []
        text = r.content.decode("utf-8", errors="ignore").lstrip("\ufeff")
        out = []
        for row in csv.DictReader(io.StringIO(text)):
            if not isinstance(row, dict):
                continue
            if not row.get("HomeTeam") or not row.get("AwayTeam"):
                continue
            if row.get("FTHG") in (None, "") or row.get("FTAG") in (None, ""):
                continue
            out.append(row)
        cache_put(ck, out)
        return out
    except Exception:
        return []


# ============ THESPORTSDB ============
def _tsdb_league_meta(league_name: str):
    """Classify TSDB competitions by competition, gender and youth level."""
    if not league_name:
        return ("TSDB_UNKNOWN", "club", False, False)
    ln = str(league_name).casefold().strip()
    age = next(
        (value for value in ("u21", "u-21", "under 21", "u19", "u-19", "under 19",
                             "u23", "u-23", "under 23", "u20", "u-20",
                             "u18", "u-18", "u17", "u-17") if value in ln),
        "",
    )
    age_code = re.sub(r"[^0-9]", "", age)
    women = any(token in ln for token in ("women", "womens", "ladies", "female", "женск"))
    # Do not infer national-team status from the broad word "national": for
    # example, England's National League is a domestic club competition.
    # "Europa" also contains the substring "euro", so only a standalone
    # "Euro" token is a national-team marker.
    # FIFA Club World Cup is a club competition despite containing both
    # "FIFA" and "World Cup" markers. Keep it out of national-team histories.
    if "club world cup" in ln:
        return ("CLUB_WC", "club", False, False)

    # Some UEFA youth competitions are inter-club tournaments, not
    # national-team fixtures. Explicit club youth league names take priority
    # over the governing-body marker (e.g. UEFA U19 Youth League).
    age_club_competition = bool(age) and any(token in ln for token in (
        "youth league", "academy league", "premier league", "elite league",
    ))
    if age_club_competition:
        digest = hashlib.sha1(ln.encode("utf-8")).hexdigest()[:8].upper()
        if women:
            return (f"W_Y_U{age_code}_{digest}"[:24], "women_youth", True, False)
        return (f"Y_U{age_code}_{digest}"[:24], "youth_club", False, False)

    age_international = bool(age) and any(token in ln for token in (
        "uefa", "fifa", "afc", "caf", "concacaf", "conmebol", "ofc",
    ))
    national = age_international or any(token in ln for token in (
        "national team", "national teams", "international", "world cup",
        "nations league", "friendl", "fifa", "copa america", "africa cup",
        "afcon", "afc asian", "qualifier", "qualification",
    )) or bool(re.search(r"\beuro\b", ln))

    # An age marker alone does not mean a national-team tournament:
    # domestic U21/U19 club leagues have their own stable competition namespace.
    if age and not national:
        digest = hashlib.sha1(ln.encode("utf-8")).hexdigest()[:8].upper()
        if women:
            return (f"W_Y_U{age_code}_{digest}"[:24], "women_youth", True, False)
        return (f"Y_U{age_code}_{digest}"[:24], "youth_club", False, False)

    if women:
        if national:
            if "nations league" in ln:
                competition = "UNL"
            elif "world cup" in ln:
                competition = "WCQ" if any(x in ln for x in ("qualif", "qualification")) else "WC"
            elif re.search(r"\beuro\b", ln):
                competition = "EURO"
            elif "friendl" in ln:
                competition = "FR"
            elif "africa cup" in ln or "afcon" in ln:
                competition = "AFCON"
            else:
                competition = hashlib.sha1(ln.encode("utf-8")).hexdigest()[:8].upper()
            div = f"W_NT_{'U' + age_code + '_' if age_code else ''}{competition}"[:24]
            return (div, "women_national", True, True)
        women_mappings = (
            (("women's super league", "womens super league", "fa wsl"), "W_E0"),
            (("liga f", "primera division femenina"), "W_SP1"),
            (("d1 feminine", "division 1 feminine"), "W_F1"),
            (("frauen bundesliga", "frauen-bundesliga"), "W_D1"),
            (("serie a women", "serie a femminile"), "W_I1"),
            (("women's champions league", "womens champions league"), "W_C1"),
        )
        for tokens, code in women_mappings:
            if any(token in ln for token in tokens):
                return (code, "women", True, False)
        div = "W_" + hashlib.sha1(ln.encode("utf-8")).hexdigest()[:10].upper()
        return (div, "women", True, False)

    if national:
        if age_code:
            competition = "U" + age_code
        elif "nations league" in ln:
            competition = "UNL"
        elif "world cup" in ln:
            competition = "WCQ" if any(x in ln for x in ("qualif", "qualification")) else "WC"
        elif re.search(r"\beuro\b", ln):
            competition = "EURO"
        elif "friendl" in ln:
            competition = "FR"
        elif "copa america" in ln:
            competition = "COPA"
        elif "africa cup" in ln or "afcon" in ln:
            competition = "AFCON"
        elif "asian" in ln:
            competition = "ASIAN"
        else:
            competition = hashlib.sha1(ln.encode("utf-8")).hexdigest()[:10].upper()
        return (f"NT_{competition}"[:24], "national", False, True)

    # Non-English "Championship" leagues must be classified before generic mappings.
    if "usl" in ln or "united soccer league" in ln:
        return ("US_L1" if "league one" in ln else "US_USL", "club", False, False)
    if "mls" in ln or "major league soccer" in ln or "usa major" in ln:
        return ("US_MLS", "club", False, False)
    if "scottish" in ln or "scotland" in ln:
        return ("SC_", "club", False, False)
    if re.search(r"\ba[- ]league\b", ln) or "australia" in ln:
        return ("AU_", "club", False, False)
    if "j1" in ln or "j-league" in ln or "jleague" in ln or "japan" in ln:
        return ("JP_", "club", False, False)
    if "k league" in ln or "k-league" in ln or "korea" in ln:
        return ("KR_", "club", False, False)
    if "chinese super" in ln or "china" in ln:
        return ("CN_", "club", False, False)
    if "liga mx" in ln or "mexico" in ln:
        return ("MX_", "club", False, False)
    if "brasileir" in ln or "brazil" in ln:
        return ("BR_", "club", False, False)
    if "argentina" in ln or "primera division arg" in ln:
        return ("AR_", "club", False, False)

    mapping = [
        (("english premier league", "epl"), "E0"),
        (("efl championship", "english championship", "sky bet championship"), "E1"),
        (("efl league one", "english league one", "sky bet league one"), "E2"),
        (("efl league two", "english league two", "sky bet league two"), "E3"),
        (("spanish la liga", "la liga", "laliga"), "SP1"),
        (("spanish segunda", "segunda division", "laliga 2"), "SP2"),
        (("italian serie a", "serie a"), "I1"),
        (("italian serie b", "serie b"), "I2"),
        (("german bundesliga", "bundesliga"), "D1"),
        (("2. bundesliga", "german 2"), "D2"),
        (("3. liga", "german 3"), "D3"),
        (("french ligue 1", "ligue 1"), "F1"),
        (("french ligue 2", "ligue 2"), "F2"),
        (("dutch eredivisie", "eredivisie"), "N1"),
        (("belgian pro league", "belgian first division"), "B1"),
        (("portuguese primeira", "primeira liga"), "P1"),
        (("turkish super", "super lig"), "T1"),
        (("greek super", "super league greece", "super league 1"), "G1"),
        (("russian premier", "russian football"), "R1"),
        # Europa Conference is a distinct competition and contains "Europa";
        # classify it before the broader Europa League aliases.
        (("uefa conference", "europa conference", "conference league"), "EC"),
        (("uefa champions", "champions league"), "C1"),
        (("uefa europa", "europa league"), "EL"),
    ]
    for keys, code in mapping:
        if any(key in ln for key in keys):
            return (code, "club", False, False)

    div = "TS_" + hashlib.sha1(ln.encode("utf-8")).hexdigest()[:10].upper()
    return (div, "club", False, False)


def _tsdb_venue_metadata(venue_id: str, logs=None) -> dict:
    """Return venue name and its own stadium image, cached to avoid repeat requests."""
    venue_id = str(venue_id or "").strip()
    if not venue_id:
        return {}
    key = "tsdb_venue_v1_" + venue_id
    cached = cache_get(key, 86400 * 14)
    if isinstance(cached, dict):
        return cached
    try:
        response = _sess.get(
            "https://www.thesportsdb.com/api/v1/json/123/lookupvenue.php",
            params={"id": venue_id}, timeout=(3, 6), proxies=NO_PROXY,
        )
        if response.status_code != 200:
            return {}
        venues = (response.json() or {}).get("venues") or []
        venue = venues[0] if venues and isinstance(venues[0], dict) else {}
        result = {
            "venue": str(venue.get("strVenue") or ""),
            "stadium_image": str(venue.get("strThumb") or venue.get("strFanart1") or ""),
        }
        if result.get("venue") or result.get("stadium_image"):
            cache_put(key, result)
        return result
    except Exception as exc:
        if logs is not None:
            logs.append(f"TSDB venue {venue_id}: {type(exc).__name__}")
        return {}


def _tsdb_kickoff_utc(value) -> str:
    """Normalize TheSportsDB absolute timestamps without trusting naive local clocks."""
    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    except (TypeError, ValueError, OverflowError):
        pass
    try:
        stamp = float(raw)
        if not math.isfinite(stamp) or stamp <= 0:
            return ""
        # Feeds may encode Unix timestamps in seconds or milliseconds.
        if stamp >= 1_000_000_000_000:
            stamp /= 1000.0
        parsed = datetime.fromtimestamp(stamp, timezone.utc)
        if not 2000 <= parsed.year <= 2100:
            return ""
        return parsed.isoformat().replace("+00:00", "Z")
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def tsdb_matches(days: int = 7, logs=None, *, request_results: list[bool] | None = None) -> list:
    """Сбор матчей из TheSportsDB на N дней вперёд."""
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    out = []
    total_days = min(max(1, int(days)), 14)
    venue_lookup_budget = 6

    for off in range(total_days):
        d = today + timedelta(days=off)
        dstr = d.strftime("%Y-%m-%d")
        if request_results is not None:
            request_results.append(False)
        ck = f"tsdb_day_v14_{dstr}"
        cached = cache_get(ck, 1800)
        if cached is not None:
            if isinstance(cached, list):
                out += cached
                if request_results is not None:
                    request_results[-1] = True
                if logs:
                    logs.append(f"TSDB {dstr}: {len(cached)} (cached)")
            continue
        try:
            r = _sess.get(
                "https://www.thesportsdb.com/api/v1/json/123/eventsday.php",
                params={"d": dstr, "s": "Soccer"},
                timeout=15, proxies=NO_PROXY)
            if r.status_code != 200:
                if logs:
                    logs.append(f"TSDB {dstr}: HTTP {r.status_code}")
                continue
            payload = r.json()
            if not isinstance(payload, dict) or "events" not in payload:
                raise ValueError("unexpected TheSportsDB schedule response")
            ev = payload["events"]
            if ev is not None and not isinstance(ev, list):
                raise ValueError("unexpected TheSportsDB events")
            ev = ev or []
            rows = []
            for e in ev:
                if not isinstance(e, dict):
                    continue
                h = e.get("strHomeTeam")
                a = e.get("strAwayTeam")
                if not h or not a:
                    continue
                # Validate sport explicitly before retaining event metadata.
                sport_name = str(e.get("strSport") or "").strip().lower()
                league = str(e.get("strLeague") or "Матч")
                league_lower = league.lower()
                if sport_name and sport_name not in ("soccer", "football"):
                    continue
                if any(marker in league_lower for marker in (
                    "basketball", "ncaa", "ncaab", "nba", "wnba",
                    "college basketball", "march madness",
                )):
                    continue
                div, kind, women, national = _tsdb_league_meta(league)
                rows.append({
                    "Div": div,
                    "League": league,
                    "Date": (e.get("dateEvent") or "")[:10],
                    "Time": (e.get("strTime") or "")[:5],
                    "kickoff_utc": _tsdb_kickoff_utc(e.get("strTimestamp")),
                    "HomeTeam": h,
                    "AwayTeam": a,
                    "fixture_id": e.get("idEvent"),
                    "home_team_tsdb_id": str(e.get("idHomeTeam") or "").strip(),
                    "away_team_tsdb_id": str(e.get("idAwayTeam") or "").strip(),
                    "venue": e.get("strVenue") or "",
                    "stadium_image": e.get("strVenueThumb") or "",
                    "home_badge": e.get("strHomeTeamBadge"),
                    "away_badge": e.get("strAwayTeamBadge"),
                    "league_badge": e.get("strLeagueBadge"),
                    "women": women,
                    "national": national,
                    "kind": kind,
                })
            # Index provider events once. The previous per-fixture scan through
            # the full events list made venue enrichment O(fixtures × events).
            events_by_id = {
                str(event.get("idEvent")): event
                for event in ev
                if isinstance(event, dict) and event.get("idEvent") not in (None, "")
            }

            # Enrich a small number of unique venues per scan with official stadium photos.
            # Successful results are cached for 14 days; the limit keeps the free feed responsive.
            enriched_venues = 0
            for row in rows:
                source_event = events_by_id.get(str(row.get("fixture_id") or ""))
                venue_id = str((source_event or {}).get("idVenue") or "")
                if venue_id and not row.get("stadium_image") and venue_lookup_budget > 0:
                    venue_meta = _tsdb_venue_metadata(venue_id, logs)
                    row.update({k: v for k, v in venue_meta.items() if v and not row.get(k)})
                    enriched_venues += 1
                    venue_lookup_budget -= 1
            out += rows
            cache_put(ck, rows)
            if request_results is not None:
                request_results[-1] = True
            if logs:
                logos_count = sum(bool(x.get("home_badge")) + bool(x.get("away_badge")) for x in rows)
                stadium_count = sum(bool(x.get("stadium_image")) for x in rows)
                logs.append(f"TSDB {dstr}: {len(rows)} | team badges={logos_count} | stadium photos={stadium_count}")
        except Exception as e:
            if logs:
                logs.append(f"TSDB {dstr}: ошибка {type(e).__name__}")
    return out


# ============ ESPN SOCCER FALLBACK ============
_ESPN_DIVS = {
    "eng.1": "E0", "esp.1": "SP1", "ita.1": "I1",
    "ger.1": "D1", "fra.1": "F1", "eng.2": "E1",
    "esp.2": "SP2", "ita.2": "I2", "ger.2": "D2",
    "fra.2": "F2", "uefa.champions": "C1",
    "uefa.europa": "EL", "uefa.europa.conf": "EC",
}

def espn_matches(days: int, logs=None, *, request_results: list[bool] | None = None) -> list:
    out = []
    start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    for i in range(max(1, min(int(days), 14))):
        d = start + timedelta(days=i)
        dstr = d.strftime("%Y%m%d")
        if request_results is not None:
            request_results.append(False)
        ck = f"espn_soccer_v5_{dstr}"
        cached = cache_get(ck, 900)
        if cached is not None:
            if isinstance(cached, list):
                out += cached
                if request_results is not None:
                    request_results[-1] = True
                if logs:
                    logs.append(f"ESPN {dstr}: {len(cached)} (cached)")
            continue
        try:
            r = _sess.get(
                "https://site.api.espn.com/apis/site/v2/sports/soccer/all/scoreboard",
                params={"dates": dstr}, timeout=15, proxies=NO_PROXY,
            )
            if r.status_code != 200:
                if logs:
                    logs.append(f"⚠️ ESPN {dstr}: HTTP {r.status_code}")
                continue
            payload = r.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
                raise ValueError("unexpected ESPN schedule response")
            rows = []
            for event in payload.get("events") or []:
                comp = (event.get("competitions") or [{}])[0]
                competitors = comp.get("competitors") or []
                if len(competitors) < 2:
                    continue
                home = next((x for x in competitors if x.get("homeAway") == "home"), competitors[0])
                away = next((x for x in competitors if x.get("homeAway") == "away"), competitors[1])
                hn = ((home.get("team") or {}).get("displayName") or home.get("displayName") or "").strip()
                an = ((away.get("team") or {}).get("displayName") or away.get("displayName") or "").strip()
                if not hn or not an:
                    continue
                league_obj = event.get("league") or {}
                league = league_obj.get("name") or league_obj.get("abbreviation") or "Soccer"
                slug = str(league_obj.get("slug") or "")
                # Fail closed on contaminated/stale non-soccer ESPN payloads.
                sport_obj = event.get("sport") or {}
                sport_name = str(sport_obj.get("name") or sport_obj.get("slug") or "").lower()
                league_text = f"{league} {slug} {event.get('name') or ''}".lower()
                non_soccer_markers = (
                    "basketball", "ncaa", "ncaab", "nba", "wnba",
                    "college basketball", "march madness", "euroleague",
                    "volleyball", "baseball", "ice hockey", "american football",
                )
                if any(marker in league_text for marker in non_soccer_markers):
                    continue
                if sport_name and sport_name not in ("soccer", "football"):
                    continue
                logos = league_obj.get("logos") or []
                mapped_div, mapped_kind, mapped_women, mapped_national = _tsdb_league_meta(
                    f"{league} {slug} {event.get('name') or ''}"
                )
                # Prefer the stable existing ESPN competition mapping for major
                # club leagues; use shared gender/age-aware classification for
                # internationals and competitions absent from that small table.
                div_code = (
                    mapped_div if (mapped_women or mapped_national)
                    else _ESPN_DIVS.get(slug, mapped_div)
                )
                rows.append({
                    "Div": div_code,
                    "League": league, "competition": slug,
                    "Date": _msk_date(event.get("date") or ""),
                    "Time": _msk_time(event.get("date") or ""),
                    "kickoff_utc": event.get("date") or "",
                    "HomeTeam": hn, "AwayTeam": an,
                    "fixture_id": f"espn:{event.get('id')}",
                    "home_badge": (home.get("team") or {}).get("logo") or "",
                    "away_badge": (away.get("team") or {}).get("logo") or "",
                    "league_badge": logos[0].get("href", "") if logos else "",
                    "status": ((event.get("status") or {}).get("type") or {}).get("name", ""),
                    "women": mapped_women, "national": mapped_national, "kind": mapped_kind,
                })
            out += rows
            cache_put(ck, rows)
            if request_results is not None:
                request_results[-1] = True
            if logs:
                logs.append(f"ESPN {dstr}: {len(rows)}")
        except Exception as exc:
            if logs:
                logs.append(f"⚠️ ESPN {dstr}: {type(exc).__name__}")
    return out

def tsdb_match_result(match_id, logs=None) -> Optional[dict]:
    """Return a score only when TSDB explicitly labels ordinary full time."""
    if not match_id:
        return None
    # v3 invalidates v2 entries that incorrectly cached extra-time scores as FT.
    ck = f"tsdb_result_v3_{match_id}"
    cached = cache_get(ck, 86400)
    if cached is not None:
        return cached or None
    try:
        r = _sess.get(
            "https://www.thesportsdb.com/api/v1/json/123/lookupevent.php",
            params={"id": str(match_id)}, timeout=15, proxies=NO_PROXY,
        )
        if r.status_code != 200:
            return None
        event = ((r.json() or {}).get("events") or [None])[0]
        if not event:
            return None
        status = str(event.get("strStatus") or "").strip().casefold()
        if status in {"after extra time", "after penalties"}:
            result_status = "AET"
        elif status in {"match finished", "finished", "ft"}:
            result_status = "FT"
        else:
            # Missing/unknown status is not proof that a match is complete.
            return None
        hg, ag = event.get("intHomeScore"), event.get("intAwayScore")
        if hg is None or ag is None:
            return None
        home_score, away_score = int(hg), int(ag)
        if home_score < 0 or away_score < 0:
            return None
        result = {"home": home_score, "away": away_score, "status": result_status}
        cache_put(ck, result)
        return result
    except Exception as exc:
        if logs:
            logs.append(f"TSDB result: {type(exc).__name__}")
        return None


def _source_espn_non_regulation_status(status_type: dict) -> bool:
    """Recognize ESPN extra-time and shootout states in event-ID lookups."""
    if not isinstance(status_type, dict):
        return False
    try:
        status_id = int(str(status_type.get("id") or "").strip())
    except (TypeError, ValueError, OverflowError):
        status_id = None
    if status_id in {44, 45, 46, 47, 48, 49}:
        return True
    details = " ".join(
        str(status_type.get(field) or "")
        for field in (
            "name", "description", "detail", "shortDetail", "abbreviation", "text",
        )
    ).casefold()
    return any(token in details for token in (
        "aet", "after extra", "extra time", "after golden",
        "after penalty", "after penalties", "penalty shootout",
        "penalties", "shootout", "ft-pens", "ft pens",
    ))


def espn_match_result(fixture_id, date_iso="", logs=None) -> Optional[dict]:
    """Find an ESPN score by event ID without confusing ET/shootouts with 90-min FT."""
    event_id = str(fixture_id or "")
    if event_id.startswith("espn:"):
        event_id = event_id.split(":", 1)[1]
    if not event_id:
        return None
    # v3 invalidates v2 entries that labeled every completed event as FT.
    ck = f"espn_result_v3_{event_id}"
    cached = cache_get(ck, 86400)
    if cached is not None:
        return cached or None
    dates = []
    if date_iso:
        try:
            base = datetime.strptime(str(date_iso)[:10], "%Y-%m-%d")
            dates = [(base + timedelta(days=i)).strftime("%Y%m%d") for i in (-1, 0, 1)]
        except Exception:
            pass
    if not dates:
        dates = [datetime.now().strftime("%Y%m%d")]
    try:
        for day_text in dates:
            response = _sess.get(
                "https://site.api.espn.com/apis/site/v2/sports/soccer/all/scoreboard",
                params={"dates": day_text}, timeout=15, proxies=NO_PROXY,
            )
            if response.status_code != 200:
                continue
            for event in (response.json() or {}).get("events") or []:
                if str(event.get("id")) != event_id:
                    continue
                status = ((event.get("status") or {}).get("type") or {})
                if not status.get("completed"):
                    return None
                competition = (event.get("competitions") or [{}])[0]
                competitors = competition.get("competitors") or []
                home = next((item for item in competitors if item.get("homeAway") == "home"), None)
                away = next((item for item in competitors if item.get("homeAway") == "away"), None)
                if not home or not away:
                    return None
                home_score, away_score = home.get("score"), away.get("score")
                if home_score is None or away_score is None:
                    return None
                result_status = (
                    "AET" if _source_espn_non_regulation_status(status) else "FT"
                )
                result = {
                    "home": int(float(home_score)),
                    "away": int(float(away_score)),
                    "status": result_status,
                }
                if result["home"] < 0 or result["away"] < 0:
                    return None
                cache_put(ck, result)
                return result
    except Exception as exc:
        if logs:
            logs.append(f"ESPN result: {type(exc).__name__}")
    return None


# ============ GROK WEB MARKET ODDS ============
def grok_web_odds(home: str, away: str, league: str, api_key: str,
                  logs=None) -> dict:
    """Ищет текущие bookmaker odds через xAI Web Search.

    Возвращает только структурированные decimal odds для модельных рынков.
    Это экспериментальный источник: UI явно помечает его как GROK WEB.
    """
    if not api_key or not home or not away:
        return {}

    ck = f"grok_odds_v1_{_norm_name(home)}_{_norm_name(away)}"
    cached = cache_get(ck, 600)
    if isinstance(cached, dict):
        if logs:
            logs.append(f"GROK WEB: {home} — {away} (cached)")
        return cached

    prompt = f"""Find current bookmaker football odds for this match:
{home} vs {away}
League: {league}

Use web search. Prefer current bookmaker/odds pages and identify the bookmaker
and timestamp/date when available. Return ONLY valid JSON, no markdown:
{{"bookmaker":"name or unknown","updated":"date/time or unknown",
"odds":{{"П1":0,"X":0,"П2":0,"ТБ 2.5":0,"ТМ 2.5":0,
"BTTS да":0,"BTTS нет":0}},
"comment":"one short Russian comment about the found price/value, max 240 chars"}}

Use decimal odds. Put 0 when a market is not found. Do not invent odds.
Only return odds that are explicitly visible in the searched web results."""

    try:
        r = _sess.post(
            "https://api.x.ai/v1/responses",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "grok-4.7",
                "input": prompt,
                "tools": [{"type": "web_search"}],
            },
            timeout=45,
            proxies=NO_PROXY,
        )
        usage.llm_increment(1)
        if r.status_code != 200:
            if logs:
                logs.append(f"GROK WEB: HTTP {r.status_code}")
            return {}

        data = r.json() or {}
        content = data.get("output_text") or ""
        if not content:
            # Responses API may expose text inside output content blocks.
            parts = []
            for item in data.get("output") or []:
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("text"):
                        parts.append(str(part["text"]))
            content = "".join(parts).strip()

        match = re.search(r"\{.*\}", content, re.S)
        if not match:
            if logs:
                logs.append("GROK WEB: JSON не найден")
            return {}

        parsed = __import__("json").loads(match.group(0))
        raw_odds = parsed.get("odds") or {}
        odds = {}
        for key in ("П1", "X", "П2", "ТБ 2.5", "ТМ 2.5", "BTTS да", "BTTS нет"):
            try:
                value = float(raw_odds.get(key) or 0)
            except (TypeError, ValueError):
                value = 0.0
            if value > 1.01:
                odds[key] = value

        if not odds:
            if logs:
                logs.append("GROK WEB: подходящих кэфов не найдено")
            return {}

        result = {
            "odds": odds,
            "bookmaker": str(parsed.get("bookmaker") or "unknown"),
            "updated": str(parsed.get("updated") or "unknown"),
            "comment": str(parsed.get("comment") or "").strip()[:240],
            "source": "grok_web",
        }
        cache_put(ck, result)
        if logs:
            logs.append(
                f"GROK WEB: {len(odds)} рынков · "
                f"{result['bookmaker']} · {result['updated']}"
            )
        return result
    except Exception as exc:
        if logs:
            logs.append(f"GROK WEB: {type(exc).__name__}")
        return {}


# ============ FOOTBALL-DATA.ORG ============
def _fdorg_get(endpoint: str, params: dict, token: str) -> Optional[dict]:
    if not token:
        return None
    if usage.fdorg_remaining() <= 0:
        return None
    url = f"https://{FOOTBALL_DATA_ORG_HOST}/v4/{endpoint}"
    headers = {"X-Auth-Token": token}
    try:
        r = _sess.get(url, headers=headers, params=params,
                      timeout=15, proxies=NO_PROXY)
        usage.fdorg_increment(1)
        if r.status_code == 429:
            log.warning("fdorg HTTP 429 — rate limit")
            return None
        if r.status_code == 403:
            log.warning("fdorg HTTP 403 — token rejected or limit")
            return None
        if r.status_code != 200:
            log.warning("fdorg HTTP %s", r.status_code)
            return None
        return r.json()
    except Exception as exc:
        log.warning("fdorg network error: %s", type(exc).__name__)
        return None


def fdorg_matches(days: int, token: str, logs=None, *, request_results: list[bool] | None = None) -> list:
    if not token:
        return []
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    d_from = today.strftime("%Y-%m-%d")
    d_to = (today + timedelta(days=days)).strftime("%Y-%m-%d")

    out = []
    for comp in list(DIV_TO_FDORG.values()):
        if usage.fdorg_remaining() <= 0:
            if request_results is not None:
                request_results.append(False)
            if logs:
                logs.append("fdorg: soft-лимит исчерпан")
            break
        div_code = FDORG_TO_DIV.get(comp, "G")
        if request_results is not None:
            request_results.append(False)
        ck = f"fdorg_v14_{comp}_{d_from}_{d_to}"
        cached = cache_get(ck, 1800)
        if cached is not None:
            if isinstance(cached, list):
                out += cached
                if request_results is not None:
                    request_results[-1] = True
                if logs:
                    logs.append(f"fdorg {comp}: {len(cached)} (cached)")
            continue
        data = _fdorg_get("matches",
                          {"dateFrom": d_from, "dateTo": d_to,
                           "competitions": comp},
                          token)
        if not isinstance(data, dict) or not isinstance(data.get("matches"), list):
            if logs:
                logs.append(f"fdorg {comp}: request failed (not cached)")
            continue
        if not data.get("matches"):
            if logs:
                logs.append(f"fdorg {comp}: 0")
            cache_put(ck, [])
            if request_results is not None:
                request_results[-1] = True
            continue
        rows = []
        for m in data["matches"]:
            try:
                home = (m.get("homeTeam") or {}).get("name")
                away = (m.get("awayTeam") or {}).get("name")
                if not home or not away:
                    continue
                utc_date = m.get("utcDate") or ""
                rows.append({
                    "Div": div_code,
                    "League": (m.get("competition") or {}).get("name") or comp,
                    "competition": comp,
                    "Date": _msk_date(utc_date),
                    "Time": _msk_time(utc_date),
                    "kickoff_utc": utc_date,
                    "HomeTeam": home,
                    "AwayTeam": away,
                    "fixture_id": m.get("id"),
                    "home_badge": (m.get("homeTeam") or {}).get("crest") or "",
                    "away_badge": (m.get("awayTeam") or {}).get("crest") or "",
                    "league_badge": (m.get("competition") or {}).get("emblem") or "",
                    "status": m.get("status", ""),
                    "women": False,
                    "national": False,
                    "kind": "club",
                    "referee": ((m.get("referees") or [{}])[0].get("name", "")
                                if m.get("referees") else ""),
                    # football-data.org exposes average pre-match 1X2 odds
                    # when the account has the Odds Add-On enabled.
                    "odds": {
                        "П1": _f((m.get("odds") or {}).get("homeWin")),
                        "X": _f((m.get("odds") or {}).get("draw")),
                        "П2": _f((m.get("odds") or {}).get("awayWin")),
                    },
                    "odds_source": "fdorg" if any(
                        _f((m.get("odds") or {}).get(k)) is not None
                        for k in ("homeWin", "draw", "awayWin")
                    ) else "",
                })
            except Exception:
                continue
        out += rows
        cache_put(ck, rows)
        if request_results is not None:
            request_results[-1] = True
        if logs:
            logs.append(f"fdorg {comp}: {len(rows)}")
    return out


def fdorg_match_result(match_id, token: str) -> Optional[dict]:
    """Финальный результат для авто-сеттла. App.py v13 требует эту функцию."""
    if not match_id or not token:
        return None
    ck = f"fdorg_result_v11_{match_id}"
    cached = cache_get(ck, 86400)
    if cached is not None:
        return cached or None
    data = _fdorg_get(f"matches/{match_id}", {}, token)
    if not data or not data.get("match"):
        # Do not cache transient failures: a later retry may succeed.
        return None
    m = data["match"]
    if m.get("status") != "FINISHED":
        # A live/scheduled fixture can become final later the same day.
        # Caching None for 24 hours prevented forecast reconciliation.
        return None
    score = m.get("score") or {}
    if (score.get("duration") or "REGULAR") != "REGULAR":
        reg = score.get("regularTime") or {}
        hg = reg.get("home")
        ag = reg.get("away")
        if hg is None or ag is None:
            res = {"home": 0, "away": 0, "status": "AET"}
            cache_put(ck, res)
            return res
    else:
        full = score.get("fullTime") or {}
        hg = full.get("home")
        ag = full.get("away")
    if hg is None or ag is None:
        cache_put(ck, None)
        return None
    res = {"home": int(hg), "away": int(ag), "status": "FT"}
    cache_put(ck, res)
    return res



# ============ PROGNOZIST / MARATHON LINE ============
_PROGNOZIST_URL = "https://prognozist.ru/line/marathon/out.php"
_PROGNOZIST_MATCH_CENTRE = "https://prognozist.ru/mc/football/"


class _PrognozistHTMLParser(__import__("html.parser", fromlist=["HTMLParser"]).HTMLParser):
    """Collect table rows, keeping match-detail links attached to their odds."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows, self.row, self.cell = [], None, None
        self.row_hrefs = []
        self.links, self.link = [], None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "tr":
            self.row = []
            self.row_hrefs = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = []
        if tag == "a":
            href = str(attrs.get("href", "") or "").strip()
            self.link = {"href": href, "text": []}
            # Keep the event detail URL with its parent table row. Odds often
            # live in sibling cells, not inside the anchor text itself.
            if self.row is not None and (
                href.startswith("/mc/football/")
                or href.startswith("https://prognozist.ru/mc/football/")
            ):
                self.row_hrefs.append(href)

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        if self.link is not None:
            self.link["text"].append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(" ".join(" ".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.row:
                # Put the match-detail URL first so the fixture parser can
                # fetch the H1 for authoritative team names and kickoff date.
                self.rows.append(list(dict.fromkeys(self.row_hrefs)) + self.row)
            self.row = None
            self.row_hrefs = []
        elif tag == "a" and self.link is not None:
            self.link["text"] = " ".join(" ".join(self.link["text"]).split())
            self.links.append(self.link)
            self.link = None


def _prognozist_num(value):
    value = str(value or "").strip().replace(",", ".")
    if not re.fullmatch(r"\d{1,3}(?:\.\d{1,4})?", value):
        return None
    try:
        number = float(value)
        return number if 1.01 <= number <= 100 else None
    except (TypeError, ValueError):
        return None


def _prognozist_rows(body):
    body = (body or "").lstrip("\ufeff")
    rows = []
    try:
        payload = __import__("json").loads(body)
        if isinstance(payload, dict):
            payload = payload.get("matches") or payload.get("events") or payload.get("data") or []
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict):
                    rows.append([str(v) for v in item.values() if v is not None])
    except Exception:
        pass
    if not rows and ("<tr" in body.lower() or "<a" in body.lower()):
        parser = _PrognozistHTMLParser()
        parser.feed(body)
        rows.extend(parser.rows)
        rows.extend([[x.get("href", ""), x.get("text", "")] for x in parser.links])
    if not rows:
        try:
            rows = list(csv.reader(io.StringIO(body), delimiter=";"))
            if not any(len(row) > 1 for row in rows):
                rows = list(csv.reader(io.StringIO(body)))
        except Exception:
            rows = []
    return rows


def _prognozist_extract_1x2(text):
    """Extract only explicitly labelled P1/X/P2 decimal prices."""
    patterns = (
        r"П1\s*([0-9]{1,3}(?:[.,][0-9]{1,4})?)\s*X\s*([0-9]{1,3}(?:[.,][0-9]{1,4})?)\s*П2\s*([0-9]{1,3}(?:[.,][0-9]{1,4})?)",
        r"П1\s*([0-9]{1,3}(?:[.,][0-9]{1,4})?).{0,12}?X\s*([0-9]{1,3}(?:[.,][0-9]{1,4})?).{0,12}?П2\s*([0-9]{1,3}(?:[.,][0-9]{1,4})?)",
    )
    for pattern in patterns:
        m = re.search(pattern, text or "", flags=re.I | re.S)
        if m:
            vals = [_prognozist_num(x) for x in m.groups()]
            if all(v is not None for v in vals):
                return {"П1": vals[0], "X": vals[1], "П2": vals[2]}
    return None


def _prognozist_match(row, home, away):
    """Match home/away order across English provider names and Russian public-page labels."""
    joined = " ".join(str(x) for x in row).lower()
    raw = re.sub(r"[^a-zа-я0-9]", "", joined)
    if not raw or not home or not away:
        return False

    try:
        from data.team_names import ALIASES, normalize_team
        from config import TEAM_TRANSLATIONS

        def clean(value):
            return re.sub(r"[^a-zа-я0-9]", "", str(value or "").casefold())

        def variants(team):
            canonical = normalize_team(team)
            values = {clean(team)}
            values.update(
                clean(alias)
                for alias, target in ALIASES.items() if target == canonical
            )
            # The public Prognozist match-centre is Russian, while ESPN/TSDB
            # fixture names are commonly English. Add both sides of every
            # configured translation whose English alias maps to this club.
            for english, russian in TEAM_TRANSLATIONS.items():
                try:
                    english_key = normalize_team(english)
                    russian_key = normalize_team(russian)
                except Exception:
                    english_key, russian_key = clean(english), clean(russian)
                if canonical in (english_key, russian_key):
                    values.add(clean(english))
                    values.add(clean(russian))
            # Longest names first; short aliases are prone to false positives.
            return sorted((v for v in values if len(v) >= 5), key=len, reverse=True)

        home_variants, away_variants = variants(home), variants(away)
    except Exception:
        home_variants = [re.sub(r"[^a-zа-я0-9]", "", str(home).casefold())]
        away_variants = [re.sub(r"[^a-zа-я0-9]", "", str(away).casefold())]

    home_positions = [(raw.find(v), len(v)) for v in home_variants if raw.find(v) >= 0]
    away_positions = [(raw.find(v), len(v)) for v in away_variants if raw.find(v) >= 0]
    # Odds are side-specific. Presence alone is insufficient: reversed fixtures
    # must not be accepted because that swaps home and away prices.
    return any(hpos + hlen <= apos for hpos, hlen in home_positions
               for apos, _ in away_positions)


def _prognozist_extract_row_odds(row):
    """Read 1X2 odds from a single structured table row, even without labels."""
    text = " ".join(str(x) for x in row)
    labelled = _prognozist_extract_1x2(text)
    if labelled:
        return labelled
    # The public line often renders team names and three prices in separate
    # table cells, while the P1/X/P2 labels live in a different header row.
    # Only accept a row that contains at least two textual team-like cells.
    cells = [str(x).strip() for x in row if str(x).strip()]
    textual = [x for x in cells if re.search(r"[A-Za-zА-Яа-я]", x)]
    if len(textual) < 2:
        return None
    prices = []
    for cell in cells:
        value = _prognozist_num(cell)
        if value is not None:
            prices.append(value)
    if len(prices) < 3:
        # Some feeds put multiple prices in one cell.
        nums = re.findall(r"(?<![\w.])\d{1,3}(?:[.,]\d{1,4})(?![\w.])", text)
        prices = [_prognozist_num(x) for x in nums]
        prices = [x for x in prices if x is not None]
    if len(prices) < 3:
        return None
    return {"П1": prices[-3], "X": prices[-2], "П2": prices[-1]}


def prognozist_permission_enabled() -> bool:
    """Read explicit opt-in from the app toggle, environment, or Streamlit Secrets."""
    try:
        import streamlit as st
        # Once the UI opt-in exists, it is the operator's current choice and
        # can turn even a configured source off for this session.
        if "prognozist_permission_input" in st.session_state:
            return bool(st.session_state.get("prognozist_permission_input", False))
        data = st.session_state.get("data") or {}
        meta = data.get("meta") if isinstance(data, dict) else {}
        if isinstance(meta, dict) and bool(meta.get("prognozist_permission_enabled", False)):
            return True
        if os.environ.get("PROGNOZIST_PERMISSION", "").strip() == "1":
            return True
        return str(st.secrets.get("PROGNOZIST_PERMISSION", "") or "").strip() == "1"
    except Exception:
        return os.environ.get("PROGNOZIST_PERMISSION", "").strip() == "1"


def _prognozist_allowed(url: str, permission_granted: bool = False) -> bool:
    """Require explicit permission and robots.txt allowance; cache robots rules once.

    permission_granted is captured on the Streamlit main thread before worker
    threads start; worker threads cannot safely read st.session_state.
    """
    if not permission_granted and not prognozist_permission_enabled():
        log.info("Prognozist odds disabled: explicit permission is off.")
        return False
    decision_key = "prognozist_robots_decision_" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]
    cached_decision = cache_get(decision_key, 180)
    if isinstance(cached_decision, bool):
        return cached_decision
    try:
        parsed_url = urlparse(url)
        robots_url = f"{parsed_url.scheme}://{parsed_url.netloc}/robots.txt"
        robots_text = cache_get("prognozist_robots_body_v1", 3600)
        if not isinstance(robots_text, str) or not robots_text.strip():
            response = _sess.get(robots_url, timeout=(3, 6), proxies=NO_PROXY)
            if response.status_code != 200 or not response.text:
                log.warning("Prognozist robots.txt unavailable (HTTP %s); disabling source.", response.status_code)
                cache_put(decision_key, False)
                return False
            robots_text = response.text
            cache_put("prognozist_robots_body_v1", robots_text)
        parser = RobotFileParser()
        parser.set_url(robots_url)
        parser.parse(robots_text.splitlines())
        agent = "Sport-AI-Pro13/1.0 (+contact the repository maintainer; research client)"
        allowed = bool(parser.can_fetch(agent, url))
        cache_put(decision_key, allowed)
        return allowed
    except Exception as exc:
        log.warning("Prognozist robots.txt check failed (%s); disabling source.", type(exc).__name__)
        cache_put(decision_key, False)
        return False

def prognozist_source_status() -> str:
    """Return an operator-facing status without scraping match data."""
    if not prognozist_permission_enabled():
        return "disabled_permission"
    allowed = [
        url for url in (_PROGNOZIST_URL, _PROGNOZIST_MATCH_CENTRE)
        if _prognozist_allowed(url)
    ]
    return "ready" if allowed else "blocked_or_unavailable"


def _prognozist_parse_russian_date(text, fallback_year=None):
    months = {"января":1,"февраля":2,"марта":3,"апреля":4,"мая":5,"июня":6,
              "июля":7,"августа":8,"сентября":9,"октября":10,"ноября":11,"декабря":12}
    m = re.search(r"\b(\d{1,2})\s+(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)(?:\s+(20\d{2}))?\b", str(text or "").casefold())
    if not m:
        return None
    day, month, year = m.groups()
    try:
        result = datetime(int(year or fallback_year or datetime.now().year), months[month], int(day)).date()
        if not year and result < datetime.now().date() - timedelta(days=180):
            result = result.replace(year=result.year + 1)
        return result
    except (ValueError, OverflowError):
        return None


def _prognozist_parse_detail_heading(heading, odds=None, today=None):
    heading = " ".join(str(heading or "").split())
    m = re.search(r"^\s*(.+?)\s+[—–-]\s+(.+?)\s+прогноз\s+на\s+(.+?)\s*$", heading, re.I)
    if not m:
        return None
    home, away, date_time = (x.strip() for x in m.groups())
    match_date = _prognozist_parse_russian_date(date_time, fallback_year=(today or datetime.now().date()).year)
    if not match_date or not home or not away or _norm_name(home) == _norm_name(away):
        return None
    tm = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", date_time)
    fixture = {
        "Div":"G", "League":"Prognozist / Marathon", "Date":match_date.isoformat(),
        "Time":f"{int(tm.group(1)):02d}:{tm.group(2)}" if tm else "",
        "HomeTeam":home, "AwayTeam":away,
        "fixture_id":"prognozist:" + hashlib.sha256(f"{match_date.isoformat()}|{home}|{away}".casefold().encode("utf-8")).hexdigest()[:20],
        "women":"(ж)" in f"{home} {away}".casefold(), "national":False, "kind":"club",
    }
    if isinstance(odds, dict):
        try:
            prices = {k:float(odds[k]) for k in ("П1","X","П2")}
            if all(1.01 < v <= 100 for v in prices.values()):
                fixture["prognozist_odds"] = prices
        except (KeyError, TypeError, ValueError):
            pass
    return fixture


def _prognozist_extract_extra_markets(html):
    """Extract only explicitly labelled prices for the exact full-match market."""
    from html import unescape

    # Keep boundaries between HTML elements so headings and adjacent odds do not
    # get accidentally concatenated into unrelated numbers.
    text = unescape(str(html or ""))
    text = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1>", " ", text)
    text = re.sub(r"(?i)<br\s*/?>|</(?:p|div|tr|td|th|li|h[1-6])\s*>", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    found = {"btts_market_odds": {}, "total_market_odds": {}, "stat_market_odds": {}}

    # Parse prices only inside one explicitly labelled bookmaker block. Never
    # collect prices page-wide and then attach an unrelated bookmaker name to them.
    source_headings = list(re.finditer(
        r"Коэффициенты\s+(Winline|Марафон|Marathon)\b", text, re.I
    ))
    bookmaker_sections = []
    for idx, heading in enumerate(source_headings):
        section_end = source_headings[idx + 1].start() if idx + 1 < len(source_headings) else len(text)
        section = text[heading.end():section_end]
        has_prices = bool(re.search(
            r"\b(?:Больше|Меньше|Бол\.?|Мен\.?|Да|Нет)\b.{0,24}\b\d{1,3}[.,]\d{1,4}\b",
            section, re.I
        ) or re.search(
            r"\b\d{1,3}[.,]\d{1,4}\b.{0,24}\b(?:Больше|Меньше|Бол\.?|Мен\.?)\b",
            section, re.I
        ))
        if has_prices:
            source = ("prognozist_winline" if heading.group(1).casefold() == "winline"
                      else "prognozist_marathon")
            bookmaker_sections.append((source, section))
    # The requested source is Marathon. If both bookmaker blocks are present,
    # prefer the explicitly labelled Marathon block regardless of page order.
    bookmaker_section = next(
        (section for source, section in bookmaker_sections if source == "prognozist_marathon"),
        None,
    )
    source_label = "prognozist_marathon" if bookmaker_section is not None else "prognozist_unverified"
    if bookmaker_section is None and bookmaker_sections:
        source_label, bookmaker_section = bookmaker_sections[0]
    if bookmaker_section is None:
        found["extra_market_source"] = "prognozist_unverified"
        return found
    text = bookmaker_section

    def valid_price(raw):
        odd = _prognozist_num(raw)
        return odd if odd is not None and 1.01 < odd <= 100 else None

    # Only pair the explicit Да/Нет prices belonging to the BTTS label.
    btts = re.search(
        r"Обе\s+забьют\??\s*.{0,140}?\bДа\b\s*([0-9]{1,3}(?:[.,][0-9]{1,4})?)"
        r".{0,80}?\bНет\b\s*([0-9]{1,3}(?:[.,][0-9]{1,4})?)",
        text, re.I,
    )
    if btts:
        yes, no = (valid_price(x) for x in btts.groups())
        if yes and no:
            found["btts_market_odds"] = {"BTTS Да": yes, "BTTS Нет": no}

    # Work within the relevant market section, not across the whole page. This
    # prevents first/second-half prices being attached to full-match totals.
    def collect_totals(section, target, prefix, lines):
        for line in lines:
            line_pattern = re.escape(str(line)).replace(r"\.5", r"[.,]5")
            # Support both common layouts:
            # "Тотал 2.5 Больше 1.90 Меньше 1.90" and
            # "Больше 2.5 1.90 Меньше 2.5 1.90".
            for side, label in (("Больше", "ТБ"), ("Меньше", "ТМ")):
                patterns = (
                    rf"\b{side}\b\s*\(?\s*{line_pattern}\s*\)?\s*[:\-]?\s*([0-9]{{1,3}}(?:[.,][0-9]{{1,4}})?)",
                    rf"\b{side}\b\s*[:\-]?\s*([0-9]{{1,3}}(?:[.,][0-9]{{1,4}})?)\s*\(?\s*{line_pattern}\s*\)?",
                )
                for pattern in patterns:
                    match = re.search(pattern, section, re.I)
                    if match:
                        odd = valid_price(match.group(1))
                        if odd:
                            target[f"{prefix} {label} {line}"] = odd
                            break

    # Main goals total, explicitly stop at period-specific or next-market headings.
    total_sections = list(re.finditer(
        r"\bТотал(?:\s+голов)?\b(?!\s*(?:угловых|углов|карточек|желтых|жёлтых))"
        r"(?P<body>.{0,900}?)(?=\b(?:1-й?\s*тайм|1\s*тайм|2-й?\s*тайм|2\s*тайм|"
        r"Обе\s+забьют|Угловые|Тотал\s+угловых|Карточки|Желтые карточки|Жёлтые карточки|"
        r"1X2|Двойной шанс|Фора|Точный счет)\b|$)",
        text, re.I,
    ))
    for section_match in total_sections:
        preceding = text[max(0, section_match.start() - 100):section_match.start()]
        if re.search(r"(?:1\s*[-.]?\s*тайм|перв(?:ый|ого)\s+тайм|2\s*[-.]?\s*тайм|втор(?:ой|ого)\s+тайм|перв(?:ая|ого)\s*половин|втор(?:ая|ого)\s*половин)", preceding, re.I):
            continue
        body = section_match.group("body")
        body = re.split(r"\b(?:1\s*[-.]?\s*тайм|перв(?:ый|ого)\s+тайм|2\s*[-.]?\s*тайм|втор(?:ой|ого)\s+тайм|перв(?:ая|ого)\s*половин|втор(?:ая|ого)\s*половин)\b", body, maxsplit=1, flags=re.I)[0]
        collect_totals(body, found["total_market_odds"], "", (0.5, 1.5, 2.5, 3.5, 4.5, 5.5))
    # Clean keys after using a shared helper.
    found["total_market_odds"] = {
        key.strip(): value for key, value in found["total_market_odds"].items()
    }

    # Total corners and cards are separate markets from corner 1X2. Parse only
    # explicit totals/lines and store keys identical to those used by the scanner.
    market_specs = (
        (r"(?:Тотал\s+угловых|Угловые\s*[-:]?\s*Тотал|Угловые\s+тотал)", "Угл", (8.5, 9.5, 10.5)),
        (r"(?:Тотал\s+(?:желтых|жёлтых)\s+карточек|Тотал\s+карточек|Желтые карточки\s*[-:]?\s*Тотал|Жёлтые карточки\s*[-:]?\s*Тотал)", "Карты", (3.5, 4.5, 5.5)),
    )
    for heading_pattern, prefix, lines in market_specs:
        for heading in re.finditer(heading_pattern, text, re.I):
            section = text[heading.end():heading.end() + 800]
            section = re.split(
                r"\b(?:Обе\s+забьют|Тотал\s+голов|1X2|Двойной шанс|Фора|Точный счет|"
                r"Угловые\s*[-:]?\s*Тотал|Тотал\s+угловых|Тотал\s+карточек|"
                r"Тотал\s+(?:желтых|жёлтых)\s+карточек)\b",
                section, maxsplit=1, flags=re.I,
            )[0]
            collect_totals(section, found["stat_market_odds"], prefix, lines)

    # Prognozist/Marathon's betting-line page often renders additional totals
    # as compact labels, e.g. "Дополнительный тотал: (2.5) Бол. 1.181; Мен. 3.95".
    # Parse those explicit paired quotes as well as the prose-style detail page.
    compact_total = re.compile(
        r"(?:Дополнительный\s+)?Тотал(?:\s+голов)?\s*[:,-]?\s*"
        r"\(?\s*(?P<line>\d{1,2}[.,]\d)\s*\)?\s*"
        r"(?:Бол(?:ьше)?\.?|ТБ)\s*[:=]?\s*(?P<over>\d{1,3}(?:[.,]\d{1,4})?)"
        r"\s*[;,|]?\s*(?:Мен(?:ьше)?\.?|ТМ)\s*[:=]?\s*(?P<under>\d{1,3}(?:[.,]\d{1,4})?)",
        re.I,
    )
    for match in compact_total.finditer(text):
        start = max(0, match.start() - 90)
        context = text[start:match.start()]
        # Do not assign first/second-half totals to the full-match market.
        if re.search(r"(?:1\s*[-.]?\s*(?:й\s*)?тайм|перв(?:ый|ого)\s+тайм|2\s*[-.]?\s*(?:й\s*)?тайм|втор(?:ой|ого)\s+тайм)", context, re.I):
            continue
        line = match.group("line").replace(",", ".")
        over, under = valid_price(match.group("over")), valid_price(match.group("under"))
        if over:
            found["total_market_odds"][f"ТБ {line}"] = over
        if under:
            found["total_market_odds"][f"ТМ {line}"] = under

    # A common layout puts "Больше/Меньше" before the line and price, while
    # another uses "Тотал бол. (3.5) 2.375; Тотал мен. (3.5) 1.60".
    compact_side = re.compile(
        r"Тотал\s*(?:голов\s*)?(?P<side>бол(?:ьше)?\.?|мен(?:ьше)?\.?|ТБ|ТМ)"
        r"\s*\(?\s*(?P<line>\d{1,2}[.,]\d)\s*\)?\s*"
        r"[:=]?\s*(?P<price>\d{1,3}(?:[.,]\d{1,4})?)",
        re.I,
    )
    for match in compact_side.finditer(text):
        context = text[max(0, match.start() - 100):match.start()]
        if re.search(r"(?:1\s*[-.]?\s*(?:й\s*)?тайм|перв(?:ый|ого)\s+тайм|2\s*[-.]?\s*(?:й\s*)?тайм|втор(?:ой|ого)\s+тайм)", context, re.I):
            continue
        line = match.group("line").replace(",", ".")
        side = match.group("side").casefold()
        key = f"ТБ {line}" if side.startswith(("бол", "тб")) else f"ТМ {line}"
        price = valid_price(match.group("price"))
        if price:
            found["total_market_odds"][key] = price

    # The source also offers corner 1X2 on some matches. Do not confuse this
    # with a total-corners market.
    corners = re.search(
        r"1X2\s+Угловые\s*1\s*([0-9]{1,3}(?:[.,][0-9]{1,4})?)"
        r"\s*X\s*([0-9]{1,3}(?:[.,][0-9]{1,4})?)"
        r"\s*2\s*([0-9]{1,3}(?:[.,][0-9]{1,4})?)",
        text, re.I,
    )
    if corners:
        values = [valid_price(x) for x in corners.groups()]
        if all(values):
            found["stat_market_odds"].update({
                "Угл П1": values[0], "Угл X": values[1], "Угл П2": values[2],
            })

    # Keep a stable response schema: downstream callers and tests expect every
    # market key to exist even when that market is absent from this bookmaker block.
    found["extra_market_source"] = source_label
    return found

def _prognozist_fetch_detail_fixture(href, odds=None, today=None, permission_granted=False):
    href = str(href or "").strip()
    if href.startswith("/"):
        from urllib.parse import urljoin
        href = urljoin("https://prognozist.ru", href)
    parsed = urlparse(href)
    if parsed.scheme != "https" or parsed.netloc.casefold() != "prognozist.ru" or not parsed.path.startswith("/mc/football/"):
        return None
    if not _prognozist_allowed(href, permission_granted=permission_granted):
        return None
    # Versioned cache: old builds cached fixtures without extra market prices.
    cache_key = "prognozist_detail_v2_" + hashlib.sha256(href.encode("utf-8")).hexdigest()[:24]
    cached = cache_get(cache_key, 1800)
    if isinstance(cached, dict):
        fixture = dict(cached)
        if isinstance(odds, dict):
            fixture["prognozist_odds"] = dict(odds)
        return fixture
    headers = {"User-Agent":"Sport-AI-Pro13/1.0 (+contact the repository maintainer; research client)",
               "Accept":"text/html,application/xhtml+xml", "Referer":_PROGNOZIST_MATCH_CENTRE}
    try:
        response = _sess.get(href, headers=headers, timeout=(3,6), proxies=NO_PROXY)
        if response.status_code != 200 or not response.text:
            log.warning("Prognozist detail HTTP %s: %s", response.status_code, href)
            return None
        m = re.search(r"<h1\b[^>]*>(.*?)</h1>", response.text, re.I | re.S)
        if not m:
            return None
        heading = re.sub(r"<[^>]+>", " ", m.group(1))
        from html import unescape
        fixture = _prognozist_parse_detail_heading(unescape(heading), odds, today=today)
        if fixture:
            extra = _prognozist_extract_extra_markets(response.text)
            fixture.update(extra)
            market_counts = {
                "totals": len(fixture.get("total_market_odds") or {}),
                "btts": len(fixture.get("btts_market_odds") or {}),
                "stats": len(fixture.get("stat_market_odds") or {}),
            }
            log.info("Prognozist detail markets %s: %s", href, market_counts)
            cache_put(cache_key, {k:v for k,v in fixture.items() if k != "prognozist_odds"})
        return fixture
    except Exception as exc:
        log.warning("Prognozist detail fetch failed (%s)", type(exc).__name__)
        return None


def _prognozist_line_index(days=1, logs=None):
    """Download and parse the line only when explicitly permitted by the operator and robots.txt."""
    if not prognozist_permission_enabled():
        if logs is not None:
            logs.append("Prognozist: источник выключен переключателем разрешения.")
        _prognozist_allowed(_PROGNOZIST_URL)
        return []
    # Check the current permission/robots decision before consulting the
    # odds cache; a previously cached line must not bypass a newly blocked source.
    today = datetime.now().date()
    page_urls = [_PROGNOZIST_URL, "https://prognozist.ru/line/marathon/output_line.php", _PROGNOZIST_MATCH_CENTRE]
    for offset in range(1, max(1, min(int(days), 14))):
        if offset == 1:
            page_urls.append("https://prognozist.ru/mc/football/tomorrow/")
        else:
            page_urls.append(f"https://prognozist.ru/mc/football/{(today + timedelta(days=offset)).isoformat()}/")
    allowed_urls = list(dict.fromkeys(url for url in page_urls if _prognozist_allowed(url)))
    if not allowed_urls:
        if logs is not None:
            logs.append("Prognozist: все адреса заблокированы robots.txt или недоступны.")
        return []
    key = f"prognozist_marathon_line_index_v8_{max(1, min(int(days), 14))}"
    cached = cache_get(key, 180)
    if isinstance(cached, list):
        if logs is not None:
            logs.append(f"Prognozist: кэш линии содержит {len(cached)} строк с коэффициентами.")
        return cached
    headers = {
        "User-Agent": "Sport-AI-Pro13/1.0 (+contact the repository maintainer; research client)",
        "Accept": "text/html,application/json,text/plain,*/*",
        "Referer": _PROGNOZIST_URL,
    }
    indexed = []
    for url in allowed_urls:
        try:
            response = _sess.get(url, headers=headers, timeout=(3, 6), proxies=NO_PROXY)
            if response.status_code != 200 or not response.text:
                msg = f"Prognozist: HTTP {response.status_code} на {url}, body={len(response.text or '')} bytes."
                log.warning(msg)
                if logs is not None:
                    logs.append(msg)
                continue
            body = response.text
            parser = _PrognozistHTMLParser()
            if "<" in body:
                parser.feed(body)
            candidates = _prognozist_rows(body)
            candidates.extend([[x.get("href", ""), x.get("text", "")] for x in parser.links])
            before_count = len(indexed)
            for row in candidates:
                text = " ".join(str(x) for x in row)
                odds = _prognozist_extract_row_odds(row)
                # Preserve only rows that have explicit 1X2 labels or a table-row
                # shape with team text plus three plausible decimal prices.
                if odds:
                    indexed.append({
                        "text": text,
                        "cells": [str(cell) for cell in row],
                        "odds": odds,
                    })
            parsed_count = len(indexed) - before_count
            if parsed_count == 0:
                msg = f"Prognozist: HTTP 200 на {url}, HTML={len(body)} bytes, строк={len(candidates)}, 1X2=0."
                log.warning(msg)
            else:
                msg = f"Prognozist: HTTP 200 на {url}, строк={len(candidates)}, 1X2={parsed_count}."
                log.info(msg)
            if logs is not None:
                logs.append(msg)
            # Keep rows from both feeds: the first endpoint can return a partial
            # line that does not include the fixture being searched.
        except Exception as exc:
            msg = f"Prognozist: запрос {url} завершился ошибкой {type(exc).__name__}."
            log.warning(msg)
            if logs is not None:
                logs.append(msg)
    cache_put(key, indexed)
    return indexed


def _prognozist_fixture_from_item(item, today=None, permission_granted=False):
    if not isinstance(item, dict):
        return None
    cells = item.get("cells")
    href = str(item.get("href") or (cells[0] if isinstance(cells, list) and cells else "")).strip()
    odds = item.get("odds")
    # Match-centre entries are compact anchors, not separate team/date cells.
    if href.startswith("/mc/football/") or href.startswith("https://prognozist.ru/mc/football/"):
        if not isinstance(odds, dict) or not all(k in odds for k in ("П1", "X", "П2")):
            return None
        try:
            prices = {k: float(odds[k]) for k in ("П1", "X", "П2")}
        except (TypeError, ValueError):
            return None
        if not all(1.01 < v <= 100 for v in prices.values()):
            return None
        return _prognozist_fetch_detail_fixture(href, prices, today=today, permission_granted=permission_granted)

    """Convert a parsed Prognozist 1X2 row into a fixture only when teams/date are clear."""
    if not isinstance(item, dict):
        return None
    cells = item.get("cells")
    if not isinstance(cells, list) or len(cells) < 3:
        return None
    odds = item.get("odds")
    if not isinstance(odds, dict) or not all(k in odds for k in ("П1", "X", "П2")):
        return None
    prices = []
    for key in ("П1", "X", "П2"):
        try:
            prices.append(float(odds[key]))
        except (TypeError, ValueError):
            return None

    price_indexes = []
    for idx, cell in enumerate(cells):
        number = _prognozist_num(cell)
        if number is not None and any(abs(number - price) < 0.0001 for price in prices):
            price_indexes.append(idx)
    cutoff = min(price_indexes) if price_indexes else len(cells)
    candidates = []
    generic = {
        "футбол", "soccer", "матч", "линия", "прогноз", "событие",
        "п1", "x", "п2", "1", "2", "коэффициенты", "коэф.",
        "скоро", "live", "prematch", "предматч",
    }
    for cell in cells[:cutoff]:
        value = " ".join(str(cell or "").split()).strip(" —–-")
        if not value or value.casefold() in generic:
            continue
        if re.search(r"\b\d{1,2}:\d{2}\b", value):
            continue
        if re.search(r"(?<!\d)\d{1,2}[./-]\d{1,2}(?:[./-]\d{2,4})?(?!\d)", value):
            continue
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{1,4})?", value):
            continue
        if not re.search(r"[A-Za-zА-Яа-я]", value):
            continue
        candidates.append(value)
    if len(candidates) < 2:
        # Compact rows may concatenate both teams and odds into one cell;
        # do not guess a split: a missing fixture is safer than wrong odds.
        return None
    home, away = candidates[-2], candidates[-1]
    if _norm_name(home) == _norm_name(away):
        return None

    text = " ".join(str(x or "") for x in cells)
    iso_dates = re.findall(r"(?<!\d)(20\d{2})-(\d{1,2})-(\d{1,2})(?!\d)", text)
    dates = []
    for yy, mm, dd in iso_dates:
        try:
            dates.append(datetime(int(yy), int(mm), int(dd)).date())
        except ValueError:
            pass
    if not dates:
        for dd, mm, yy in re.findall(
            r"(?<!\d)(\d{1,2})[./-](\d{1,2})(?:[./-](\d{2,4}))?(?!\d)", text
        ):
            year = int(yy) if yy else (today or datetime.now().date()).year
            if year < 100:
                year += 2000
            try:
                dates.append(datetime(year, int(mm), int(dd)).date())
            except ValueError:
                pass
    if not dates:
        return None
    match_date = dates[0]
    now_date = today or datetime.now().date()
    if match_date < now_date - timedelta(days=180):
        try:
            match_date = match_date.replace(year=match_date.year + 1)
        except ValueError:
            pass
    time_match = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", text)
    match_time = f"{int(time_match.group(1)):02d}:{time_match.group(2)}" if time_match else ""
    return {
        "Div": "G",
        "League": "Prognozist / Marathon",
        "Date": match_date.isoformat(),
        "Time": match_time,
        "HomeTeam": home,
        "AwayTeam": away,
        "fixture_id": "prognozist:" + hashlib.sha256(
            f"{match_date.isoformat()}|{home}|{away}".casefold().encode("utf-8")
        ).hexdigest()[:20],
        "women": False,
        "national": False,
        "kind": "club",
        "prognozist_odds": {"П1": prices[0], "X": prices[1], "П2": prices[2]},
    }


def prognozist_matches(days: int = 7, logs=None) -> list:
    """Use Prognozist's own parsed 1X2 line as the scanner's fixture list."""
    if not prognozist_permission_enabled():
        if logs is not None:
            logs.append("Prognozist: сбор матчей выключен — требуется явное разрешение/opt-in.")
        return []
    # Capture Streamlit-controlled permission on the main thread. Worker threads
    # receive this explicit snapshot and never touch st.session_state.
    permission_granted = prognozist_permission_enabled()
    today = datetime.now().date()
    end_date = today + timedelta(days=max(1, min(int(days), 14)) - 1)
    line_index = _prognozist_line_index(days=days, logs=logs)
    fixtures, seen = [], set()
    compact_items, structured_items = [], []
    for item in line_index:
        cells = item.get("cells") if isinstance(item, dict) else None
        href = str(item.get("href") or (cells[0] if isinstance(cells, list) and cells else "")).strip()
        if href.startswith("/mc/football/") or href.startswith("https://prognozist.ru/mc/football/"):
            # Only detail-fetch upcoming rows with a full line; avoid needless requests for live/finished events.
            label = str(item.get("text") or " ".join(str(x) for x in cells or [])).casefold()
            if "скоро" in label and isinstance(item.get("odds"), dict):
                compact_items.append(item)
        else:
            structured_items.append(item)

    # Match pages are fetched concurrently with a conservative cap; all URLs still pass robots.txt checks.
    parsed_fixtures = []
    for item in structured_items:
        fixture = _prognozist_fixture_from_item(item, today=today, permission_granted=permission_granted)
        if fixture:
            parsed_fixtures.append(fixture)
    if compact_items:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(_prognozist_fixture_from_item, item, today, permission_granted) for item in compact_items]
            for future in futures:
                try:
                    fixture = future.result(timeout=12)
                except Exception:
                    fixture = None
                if fixture:
                    parsed_fixtures.append(fixture)

    for fixture in parsed_fixtures:
        try:
            match_date = datetime.strptime(fixture["Date"], "%Y-%m-%d").date()
        except Exception:
            continue
        if not today <= match_date <= end_date:
            continue
        key = (match_date.isoformat(), _norm_name(fixture["HomeTeam"]), _norm_name(fixture["AwayTeam"]))
        if key in seen:
            continue
        seen.add(key)
        fixtures.append(fixture)
    fixtures.sort(key=lambda row: (row["Date"], row["Time"], row["HomeTeam"], row["AwayTeam"]))
    if logs is not None:
        logs.append(f"📡 Prognozist/Marathon: строк с коэффициентами {len(line_index)}; матчей распознано {len(fixtures)}.")
        if line_index and not fixtures:
            logs.append("⚠️ Коэффициенты найдены, но карточки матчей не разобраны. Проверьте доступ к страницам матчей и заголовки H1.")
        elif not line_index:
            logs.append("⚠️ В ответе Prognozist не распознано ни одной строки 1X2.")
    return fixtures


def prognozist_marathon_odds(
    home: str, away: str, kickoff=None, logs=None
) -> Optional[dict]:
    """Return a complete, unambiguous real 1X2 line; never use cache to bypass permission."""
    if not home or not away:
        return None
    # Check permission before reading match or line caches, so disabling the
    # source takes effect immediately and cached data cannot bypass the gate.
    if not prognozist_permission_enabled():
        if logs is not None:
            logs.append("Prognozist: отключён — включите opt-in переключатель в боковой панели (только если разрешено правилами сайта).")
        return None
    hn, an = _norm_name(home), _norm_name(away)
    if not hn or not an:
        return None
    day = ""
    if kickoff:
        try:
            day = kickoff.strftime("%Y-%m-%d") if hasattr(kickoff, "strftime") else str(kickoff)[:10]
        except Exception:
            day = ""
    # Re-check source access before the fixture-level cache too.
    if not any(_prognozist_allowed(url)
               for url in (_PROGNOZIST_URL, _PROGNOZIST_MATCH_CENTRE)):
        if logs is not None:
            logs.append("Prognozist: доступ заблокирован robots.txt или robots.txt недоступен; линия не загружается.")
        return None
    cache_key = f"prognozist_marathon_v5_{day}_{hn}_{an}"
    cached = cache_get(cache_key, 180)
    if cached is not None:
        return cached or None
    try:
        matches = []
        matched_items = []
        line_index = _prognozist_line_index()
        for item in line_index:
            row_text = item.get("text", "")
            if not _prognozist_match([row_text], home, away):
                continue
            odds = item.get("odds")
            if not isinstance(odds, dict) or not all(k in odds for k in ("П1", "X", "П2")):
                continue
            if not all(1.01 < float(odds[k]) <= 100 for k in ("П1", "X", "П2")):
                continue
            # If the line contains a parseable date and a kickoff was supplied,
            # do not accept a different calendar date. Rows without dates remain
            # eligible, but multiple matching rows are rejected below.
            if day:
                # Parse dates from cells after removing odds. Compact labels such as
                # "П1 2.12" resemble "12.12"; in separate-cell rows, prices like
                # "3.10" can also look like a day/month date.
                row_cells = item.get("cells")
                if not isinstance(row_cells, list) or not row_cells:
                    row_cells = [row_text]
                date_cells = []
                prices = []
                for value in odds.values():
                    try:
                        prices.append(float(value))
                    except (TypeError, ValueError):
                        continue
                for cell in row_cells:
                    cell_text = str(cell or "")
                    cell_number = _prognozist_num(cell_text)
                    if cell_number is not None and any(
                        abs(cell_number - price) < 0.0001 for price in prices
                    ):
                        continue
                    cell_text = re.sub(
                        r"(?:П1|П2|X)\s*\d{1,3}(?:[.,]\d{1,4})?",
                        " ",
                        cell_text,
                        flags=re.IGNORECASE,
                    )
                    date_cells.append(cell_text)
                date_text = " ".join(date_cells)
                date_tokens = re.findall(
                    r"(?<!\d)(\d{1,2})[./-](\d{1,2})(?:[./-](\d{2,4}))?(?!\d)",
                    date_text,
                )
                dated = []
                for dd, mm, yy in date_tokens:
                    year = int(yy) if yy else int(day[:4])
                    if year < 100:
                        year += 2000
                    try:
                        dated.append(datetime(year, int(mm), int(dd)).strftime("%Y-%m-%d"))
                    except ValueError:
                        continue
                if dated and day not in dated:
                    continue
            matches.append({"П1": float(odds["П1"]), "X": float(odds["X"]), "П2": float(odds["П2"])})
            matched_items.append(item)
        # Same team names can occur in youth/cup/league fixtures. Without a
        # unique fixture identity, fail closed instead of attaching the wrong line.
        unique = {tuple(round(item[k], 4) for k in ("П1", "X", "П2")) for item in matches}
        if len(unique) == 1 and matches:
            result = dict(matches[0])
            # Fetch the detail page linked to this exact 1X2 row.
            matched_item = matched_items[0] if matched_items else {}
            href = str(matched_item.get("href") or "").strip()
            cells = matched_item.get("cells")
            if not href and isinstance(cells, list) and cells:
                href = str(cells[0] or "").strip()
            if href.startswith("/mc/football/") or href.startswith("https://prognozist.ru/mc/football/"):
                detail = _prognozist_fetch_detail_fixture(
                    href, odds=result,
                    today=datetime.strptime(day, "%Y-%m-%d").date() if day else None,
                    permission_granted=True,
                )
                if isinstance(detail, dict):
                    for market_key in ("total_market_odds", "btts_market_odds", "stat_market_odds"):
                        market_values = detail.get(market_key)
                        if isinstance(market_values, dict) and market_values:
                            result[market_key] = market_values
                    if detail.get("extra_market_source"):
                        result["extra_market_source"] = str(detail["extra_market_source"])
            cache_put(cache_key, result)
            return result
        if len(unique) > 1:
            log.warning("Prognozist: ambiguous fixture match for %s — %s; refusing to attach odds", home, away)
            if logs is not None:
                logs.append(f"Prognozist: найдено несколько разных линий для {home} — {away}; безопасно пропускаю.")
        elif not matches and logs is not None:
            if line_index:
                logs.append(
                    f"Prognozist: получено строк с коэффициентами 1X2: {len(line_index)}, "
                    f"но совпадение для {home} — {away} не найдено."
                )
            else:
                logs.append(
                    "Prognozist: источник доступен, но парсер не извлёк строки с коэффициентами; "
                    "проверьте журнал источника/изменение HTML."
                )
    except Exception as exc:
        log.debug("Prognozist lookup failed: %s", type(exc).__name__)
    cache_put(cache_key, None)
    return None


# ============ THERUNDOWN FREE SOCCER ODDS ============
THERUNDOWN_SPORT_BY_DIV = {
    "E0": 11, "SP1": 14, "I1": 15, "D1": 13, "F1": 12,
    "C1": 16, "EL": 33, "MLS": 10, "J1": 19,
}


def _american_to_decimal(value):
    """Convert American moneyline prices to decimal odds."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if value == 0:
        return None
    decimal = 1.0 + (value / 100.0 if value > 0 else 100.0 / abs(value))
    return decimal if 1.01 < decimal <= 100 else None


def therundown_odds_fixture(home: str, away: str, match_date: str,
                            div_code: str, api_key: str, logs=None, league_name: str = "") -> Optional[dict]:
    """Get a real pre-match 1X2 line and report why a lookup failed."""
    sport_id = THERUNDOWN_SPORT_BY_DIV.get((div_code or "").upper())
    if not sport_id:
        league = (league_name or "").lower()
        league_aliases = (
            (("premier league", "english premier", "epl"), "E0"),
            (("la liga", "laliga", "spanish la liga"), "SP1"),
            (("serie a", "italian serie a"), "I1"),
            (("bundesliga", "german bundesliga"), "D1"),
            (("ligue 1", "french ligue 1"), "F1"),
            (("champions league", "uefa champions"), "C1"),
            (("europa league", "uefa europa league"), "EL"),
            (("major league soccer", "mls"), "MLS"),
            (("j1 league", "j-league", "japan"), "J1"),
        )
        for markers, code in league_aliases:
            if any(marker in league for marker in markers):
                sport_id = THERUNDOWN_SPORT_BY_DIV.get(code)
                if sport_id:
                    break
    if not api_key:
        if logs is not None:
            logs.append("TheRundown: пропущен запрос — API-ключ пустой")
        return None
    if not sport_id:
        if logs is not None:
            logs.append(f"TheRundown: лига не поддерживается (Div={div_code!r}); для неё не запрашивались коэффициенты")
        return None
    if not match_date:
        if logs is not None:
            logs.append("TheRundown: пропущен запрос — дата матча не распознана")
        return None

    ck = f"therundown_v2_{sport_id}_{match_date}"
    events = cache_get(ck, 300)
    if events is None:
        try:
            response = _sess.get(
                f"https://therundown.io/api/v2/sports/{sport_id}/events/{match_date}",
                headers={"X-TheRundown-Key": api_key, "Accept": "application/json"},
                params={"market_ids": "1,2,3,41,42,43", "affiliate_ids": "3,19,23",
                        "main_line": "true", "hide_closed": "true"},
                timeout=(5, 15), proxies=NO_PROXY,
            )
            if response.status_code != 200:
                detail = (response.text or "").replace("\\n", " ")[:160]
                message = f"TheRundown HTTP {response.status_code} (sport={sport_id}, date={match_date})"
                if detail:
                    message += f": {detail}"
                log.warning(message)
                if logs is not None:
                    logs.append("⚠️ " + message)
                # Do not cache failures: a transient 429/5xx must not poison the next scan.
                return None
            payload = response.json()
            events = payload.get("events", []) if isinstance(payload, dict) else []
            events = events if isinstance(events, list) else []
            cache_put(ck, events)
            if logs is not None:
                logs.append(f"TheRundown: API ответил успешно, событий {len(events)} (sport={sport_id}, {match_date})")
        except Exception as exc:
            message = f"TheRundown request failed: {type(exc).__name__}: {str(exc)[:100]}"
            log.warning(message)
            if logs is not None:
                logs.append("⚠️ " + message)
            return None

    try:
        from data.marathon import _find_team_match
        hn, an = _norm_name(home), _norm_name(away)
        for event in events or []:
            teams = event.get("teams") or []
            home_name = next((t.get("name", "") for t in teams if t.get("is_home")), "")
            away_name = next((t.get("name", "") for t in teams if not t.get("is_home")), "")
            if not home_name or not away_name:
                continue
            if not (_find_team_match(home, home_name) and _find_team_match(away, away_name)):
                eh, ea = _norm_name(home_name), _norm_name(away_name)
                if not (hn == eh and an == ea):
                    continue
            # Use one sportsbook's complete 1X2 market, never combine books.
            for book_markets in (event.get("lines") or {}).values():
                moneyline = book_markets.get("moneyline") or {}
                p1 = _american_to_decimal(moneyline.get("home"))
                draw = _american_to_decimal(moneyline.get("draw", moneyline.get("tie")))
                p2 = _american_to_decimal(moneyline.get("away"))
                if p1 and draw and p2:
                    return {"П1": p1, "X": draw, "П2": p2, "source": "therundown"}
            if logs is not None:
                logs.append(f"TheRundown: матч найден ({home_name} — {away_name}), но полной линии 1X2 нет")
            return None
        if logs is not None:
            logs.append(f"TheRundown: среди {len(events or [])} событий не найден матч {home} — {away}")
    except Exception as exc:
        message = f"TheRundown parse failed: {type(exc).__name__}: {str(exc)[:100]}"
        log.warning(message)
        if logs is not None:
            logs.append("⚠️ " + message)
    return None


# ============ THE ODDS API ============
def odds_api_fixture(sport_key: str, home: str, away: str,
                     api_key: str, logs=None) -> Optional[dict]:
    """Fetch real market odds and explain misses in the scanner diagnostics."""
    if not api_key or not sport_key:
        if logs:
            logs.append("⚠️ The Odds API: отсутствует ключ или sport key")
        return None
    # Odds move much faster than historical fixtures; a two-hour cache
    # can make a visible "real" price misleadingly stale. Keep live lines short.
    odds_cache_ttl = 300
    ck = f"odds_v3_{sport_key}_{_norm_name(home)}_{_norm_name(away)}"
    cached = cache_get(ck, odds_cache_ttl)
    if cached is not None:
        if logs:
            logs.append(f"The Odds API: матч найден в кэше ({sport_key})" if cached else f"The Odds API: пустой кэш матча ({sport_key})")
        return cached or None
    # Check the per-sport cache before the local quota: one API request provides
    # the whole league's events, so every fixture must reuse that response.
    events_key = f"odds_events_v3_{sport_key}"
    events = cache_get(events_key, odds_cache_ttl)
    if events is None:
        if usage.odds_remaining() <= 0:
            if logs:
                logs.append("⚠️ The Odds API: локальный лимит запросов исчерпан")
            return None
        try:
            odds_url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
            # /sports/{sport}/odds supports featured markets. BTTS is an additional
            # market on event-specific endpoints and made the entire league request
            # fail with HTTP 422, including the otherwise valid 1X2 prices.
            params = {"apiKey": api_key, "regions": "eu",
                      "markets": "h2h,totals", "oddsFormat": "decimal"}
            r = _sess.get(odds_url, params=params, timeout=20, proxies=NO_PROXY)
            usage.odds_increment(1)
            if r.status_code == 422 and "INVALID_MARKET" in (r.text or ""):
                if logs is not None:
                    logs.append(
                        f"ℹ️ The Odds API ({sport_key}): featured markets h2h/totals rejected; "
                        "повторяю запрос только с h2h для восстановления линии 1X2."
                    )
                if usage.odds_remaining() <= 0:
                    if logs is not None:
                        logs.append("⚠️ The Odds API: лимит исчерпан до fallback-запроса h2h")
                    return None
                r = _sess.get(
                    odds_url,
                    params={"apiKey": api_key, "regions": "eu",
                            "markets": "h2h", "oddsFormat": "decimal"},
                    timeout=20, proxies=NO_PROXY,
                )
                usage.odds_increment(1)
            if r.status_code != 200:
                if logs:
                    detail = (r.text or "").replace("\\n", " ")[:180]
                    logs.append(f"⚠️ The Odds API HTTP {r.status_code} ({sport_key}): {detail}")
                return None
            events = r.json() or []
            if isinstance(events, list):
                cache_put(events_key, events)
                if logs:
                    logs.append(f"The Odds API: получено событий {len(events)} ({sport_key})")
            else:
                events = []
        except Exception as exc:
            if logs:
                logs.append(f"⚠️ The Odds API network/JSON error: {type(exc).__name__}: {str(exc)[:100]}")
            return None
    try:
        hn, an = _norm_name(home), _norm_name(away)
        target = None
        for ev in events:
            eh = _norm_name(ev.get("home_team", ""))
            ea = _norm_name(ev.get("away_team", ""))
            # Require canonical equality: substring matching can attach
            # senior-team odds to U21/reserve fixtures with similar names.
            if eh and ea and eh == hn and ea == an:
                target = ev
                break
        if not target:
            if logs:
                logs.append(f"The Odds API: матч не найден среди {len(events)} событий ({sport_key}) — {home} / {away}")
            return None
        acc = defaultdict(list)
        for bmk in target.get("bookmakers") or []:
            for mkt in bmk.get("markets") or []:
                name = mkt.get("key")
                for out in mkt.get("outcomes") or []:
                    on = out.get("name") or ""
                    odd = _f(out.get("price"))
                    if odd is None or odd <= 1.0:
                        continue
                    if name == "h2h":
                        if on == target.get("home_team"):
                            acc["П1"].append(odd)
                        elif on == target.get("away_team"):
                            acc["П2"].append(odd)
                        elif on == "Draw":
                            acc["X"].append(odd)
                    elif name == "totals":
                        pt = _f(out.get("point"))
                        # Preserve the exact line supplied by the bookmaker API;
                        # never collapse alternate totals into the 2.5 market.
                        if pt is not None and 0.5 <= pt <= 10.5:
                            line = f"{pt:g}"
                            if on == "Over":
                                acc[f"ТБ {line}"].append(odd)
                            elif on == "Under":
                                acc[f"ТМ {line}"].append(odd)
                    elif name == "btts":
                        if on == "Yes":
                            acc["BTTS да"].append(odd)
                        elif on == "No":
                            acc["BTTS нет"].append(odd)
        out = {k: sum(v) / len(v) for k, v in acc.items() if v}
        # Keep any complete exact totals line, not only 2.5: otherwise a
        # valid market such as 3.5 would be silently discarded by this guard.
        has_totals_pair = any(
            key.startswith("ТБ ") and f"ТМ {key[3:]}" in out
            for key in out
        )
        if not (("П1" in out and "X" in out and "П2" in out) or
                has_totals_pair or
                ("BTTS да" in out and "BTTS нет" in out)):
            out = {}
        cache_put(ck, out or None)
        if logs:
            logs.append(
                f"The Odds API: {len(out)} рынков для {home} — {away}"
                if out else
                f"The Odds API: матч найден, но нужные рынки не пришли — {home} / {away}"
            )
        return out or None
    except Exception as exc:
        if logs:
            logs.append(f"⚠️ The Odds API parse error: {type(exc).__name__}: {str(exc)[:100]}")
        return None


# ============ LOGOS ============
# The free TheSportsDB plan restricts searchteams.php to a limited team-name query.
# The scanner therefore resolves crests only from exact team IDs exposed by eventsday.php.
_TEAM_LOGO_CACHE_TTL = 30 * 24 * 60 * 60
_TEAM_LOGO_MISS_TTL = 24 * 60 * 60


_TSDB_TEAM_LOOKUP_URL = "https://www.thesportsdb.com/api/v1/json/123/lookupteam.php"


def team_badge_url_by_id(team_id: str | int, logs=None) -> Optional[str]:
    """Resolve a team crest through its TheSportsDB ID (free-tier-safe).

    Search-by-name is restricted on TheSportsDB's free tier; lookup-by-ID
    returns exactly one team and its strBadge URL. IDs come from the event feed,
    not from fuzzy text matching.
    """
    requested_id = str(team_id or "").strip()
    if not requested_id or not requested_id.isdigit():
        return None

    def note(message):
        if isinstance(logs, list):
            logs.append(f"🖼 TheSportsDB team ID {requested_id}: {message}")

    found_key = f"tsdb_team_id_badge_v1_found_{requested_id}"
    cached = cache_get(found_key, _TEAM_LOGO_CACHE_TTL)
    if isinstance(cached, dict):
        url = str(cached.get("url") or "").strip()
        if url.startswith("https://"):
            note("эмблема найдена в кэше")
            return url

    miss_key = f"tsdb_team_id_badge_v1_miss_{requested_id}"
    if cache_get(miss_key, _TEAM_LOGO_MISS_TTL) is not None:
        note("подходящая эмблема ранее не найдена")
        return None

    try:
        response = _sess.get(
            _TSDB_TEAM_LOOKUP_URL,
            params={"id": requested_id},
            timeout=(3, 8),
            proxies=NO_PROXY,
        )
        if response.status_code != 200:
            note(f"lookupteam HTTP {response.status_code}; повторный запрос не блокируется кэшем")
            return None
        payload = response.json() or {}
        teams = payload.get("teams") or []
        team = next(
            (
                item for item in teams
                if isinstance(item, dict)
                and str(item.get("idTeam") or "").strip() == requested_id
                and str(item.get("strSport") or "").strip().casefold() in {"soccer", "football"}
            ),
            None,
        )
        badge = str(
            (team or {}).get("strBadge")
            or (team or {}).get("strTeamBadge")
            or ""
        ).strip()
        if badge.startswith("https://"):
            cache_put(
                found_key,
                {"url": badge, "team": str((team or {}).get("strTeam") or "")},
            )
            note(f"эмблема найдена: {(team or {}).get('strTeam') or 'команда'}")
            return badge

        cache_put(miss_key, {"missing": True})
        note("API не вернул strBadge для этого ID")
        return None
    except Exception as exc:
        note(f"ошибка запроса: {type(exc).__name__}")
        log.debug(
            "TheSportsDB team lookup failed for ID %s: %s",
            requested_id, type(exc).__name__,
        )
        return None


def league_logo_url(div_code: str) -> Optional[str]:
    return None


# ============ HIGHLIGHTLY ODDS API ============
def _highlightly_base_urls():
    """Try the dedicated Football API first, then the All Sports football route."""
    configured = str(os.environ.get("HIGHLIGHTLY_BASE_URL", "") or "").strip().rstrip("/")
    if configured:
        return [configured]
    return [
        "https://soccer.highlightly.net",
        "https://sports.highlightly.net/football",
    ]


def _highlightly_api_get(path: str, params: dict, api_key: str, preferred_base: str = ""):
    """GET through the dedicated Football API, with All Sports fallback."""
    bases = _highlightly_base_urls()
    if preferred_base:
        bases = [preferred_base] + [base for base in bases if base != preferred_base]
    headers = {"x-rapidapi-key": api_key, "Accept": "application/json"}
    last_response = None
    last_base = bases[0] if bases else ""
    for base in bases:
        last_base = base
        try:
            response = _sess.get(
                f"{base.rstrip('/')}/{path.lstrip('/')}",
                params=params,
                headers=headers,
                timeout=(5, 20),
                proxies=NO_PROXY,
            )
            if response.status_code == 200:
                return response, base
            last_response = response
            body = (response.text or "").casefold()
            # A Basic/Free plan denial is subscription-wide; another host will not
            # unlock odds, so stop rather than spending another request.
            if "not available in basic plan" in body or "not available on basic" in body:
                return response, base
            if response.status_code not in (401, 403, 404):
                return response, base
        except requests.RequestException:
            continue
        except Exception:
            continue
    return last_response, last_base


def _highlightly_fetch_pages(path: str, params: dict, api_key: str,
                             preferred_base: str = "", max_pages: int = 15):
    """Fetch paginated Highlightly data without silently dropping later pages."""
    all_items = []
    current = dict(params or {})
    limit = int(current.get("limit", 100) or 100)
    offset = int(current.get("offset", 0) or 0)
    selected_base = preferred_base
    first_payload = None
    last_response = None
    for _ in range(max_pages):
        page_params = dict(current)
        page_params["limit"] = limit
        page_params["offset"] = offset
        response, used_base = _highlightly_api_get(
            path, page_params, api_key, preferred_base=selected_base
        )
        selected_base = used_base or selected_base
        last_response = response
        if response is None or response.status_code != 200:
            return all_items, first_payload, selected_base, response
        try:
            payload = response.json() or {}
        except Exception:
            return all_items, first_payload, selected_base, response
        if first_payload is None:
            first_payload = payload
        data = payload.get("data", []) if isinstance(payload, dict) else []
        if not isinstance(data, list):
            data = []
        all_items.extend(item for item in data if isinstance(item, dict))
        pagination = payload.get("pagination") or {}
        try:
            total_count = int(pagination.get("totalCount"))
        except (TypeError, ValueError, AttributeError):
            total_count = None
        if not data:
            break
        offset += len(data)
        if total_count is not None:
            if offset >= total_count:
                break
        elif len(data) < limit:
            break
    return all_items, first_payload or {}, selected_base, last_response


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


def highlightly_connection_check(api_key: str) -> dict:
    """Check key authentication and real /odds access without exposing the key.

    Also clears a previous Basic-plan circuit breaker after a successful
    post-upgrade check using the same API key.
    """
    global _HIGHLIGHTLY_ODDS_DISABLED_REASON, _HIGHLIGHTLY_ODDS_401_LOGGED
    global _HIGHLIGHTLY_ODDS_DISABLED_KEY

    api_key = str(api_key or "").strip()
    if not api_key:
        return {"ok": False, "matches_ok": False, "message": "API-ключ не найден."}

    key_fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    timezone_name = str(os.environ.get("APP_TIMEZONE", "Europe/Warsaw") or "Europe/Warsaw")
    today = datetime.now().strftime("%Y-%m-%d")
    match_response, match_base = _highlightly_api_get(
        "matches",
        {"date": today, "timezone": timezone_name, "limit": 1, "offset": 0},
        api_key,
    )
    matches_ok = bool(match_response is not None and match_response.status_code == 200)

    odds_response, odds_base = _highlightly_api_get(
        "odds",
        {"date": today, "timezone": timezone_name, "oddsType": "prematch", "limit": 1, "offset": 0},
        api_key,
        preferred_base=match_base,
    )
    if odds_response is None:
        return {
            "ok": False, "matches_ok": matches_ok,
            "message": "Не удалось соединиться с Highlightly. Проверь доступность API-хоста.",
        }

    if odds_response.status_code != 200:
        body = (odds_response.text or "").strip().replace("\n", " ")[:220]
        is_basic_denial = (
            odds_response.status_code in (401, 403)
            and any(term in body.casefold() for term in (
                "not available in basic plan", "not available on basic",
                "not available in free plan", "upgrade your plan",
            ))
        )
        if is_basic_denial:
            _HIGHLIGHTLY_ODDS_DISABLED_REASON = "basic_plan"
            _HIGHLIGHTLY_ODDS_DISABLED_KEY = key_fingerprint
            _HIGHLIGHTLY_ODDS_401_LOGGED = True
            return {
                "ok": False, "matches_ok": matches_ok,
                "http_status": odds_response.status_code,
                "base": odds_base,
                "message": (
                    "Ключ дошёл до Highlightly, но тариф Basic/Free не разрешает /odds. "
                    "Нужен платный план, где доступ к bookmaker odds явно включён. "
                    "После активации нажми эту проверку ещё раз."
                ),
            }
        return {
            "ok": False, "matches_ok": matches_ok,
            "http_status": odds_response.status_code,
            "base": odds_base,
            "message": f"Доступ к /odds не подтверждён (HTTP {odds_response.status_code}). {body}",
        }

    try:
        payload = odds_response.json() or {}
    except Exception:
        payload = {}
    plan = payload.get("plan") or {} if isinstance(payload, dict) else {}
    tier = str(plan.get("tier") or "не указан")
    data = payload.get("data", []) if isinstance(payload, dict) else []
    count = len(data) if isinstance(data, list) else 0
    if tier.casefold() in ("free", "basic"):
        _HIGHLIGHTLY_ODDS_DISABLED_REASON = "basic_plan"
        _HIGHLIGHTLY_ODDS_DISABLED_KEY = key_fingerprint
        _HIGHLIGHTLY_ODDS_401_LOGGED = True
        return {
            "ok": False, "matches_ok": matches_ok, "http_status": 200,
            "base": odds_base, "tier": tier, "odds_count": count,
            "message": f"Ключ работает, но тариф {tier} не открывает коэффициенты /odds.",
        }

    # A successful post-upgrade check unlocks fetching again even when the
    # API key itself did not change.
    _HIGHLIGHTLY_ODDS_DISABLED_REASON = ""
    _HIGHLIGHTLY_ODDS_401_LOGGED = False
    _HIGHLIGHTLY_ODDS_DISABLED_KEY = key_fingerprint

    return {
        "ok": True, "matches_ok": matches_ok, "http_status": 200,
        "base": odds_base, "tier": tier, "odds_count": count,
        "message": (
            f"Highlightly подключён; /odds отвечает HTTP 200, тариф {tier}, "
            f"записей на сегодня в первой странице: {count}."
        ),
    }

def highlightly_odds_fixture(match_date: str, home: str, away: str,
                             api_key: str, logs=None) -> Optional[dict]:
    """Fetch prematch odds for one exact fixture from Highlightly Football API."""
    global _HIGHLIGHTLY_ODDS_DISABLED_REASON, _HIGHLIGHTLY_ODDS_401_LOGGED
    global _HIGHLIGHTLY_ODDS_DISABLED_KEY

    if not api_key or not match_date or not home or not away:
        if logs is not None and not api_key:
            logs.append("ℹ️ Highlightly: API-ключ не задан")
        return None

    # If the user changes the API key in Streamlit Secrets or the sidebar, do
    # not keep a circuit-breaker state created by the previous credential.
    key_fingerprint = hashlib.sha256(str(api_key).encode("utf-8")).hexdigest()
    if _HIGHLIGHTLY_ODDS_DISABLED_KEY != key_fingerprint:
        _HIGHLIGHTLY_ODDS_DISABLED_REASON = ""
        _HIGHLIGHTLY_ODDS_401_LOGGED = False
        _HIGHLIGHTLY_ODDS_DISABLED_KEY = key_fingerprint
    if _HIGHLIGHTLY_ODDS_DISABLED_REASON:
        return None

    hn, an = _norm_name(home), _norm_name(away)
    timezone_name = str(os.environ.get("APP_TIMEZONE", "Europe/Warsaw") or "Europe/Warsaw")

    matches_key = f"highlightly_matches_v2_{match_date}_{timezone_name}"
    matches = cache_get(matches_key, 900)
    matches_base = ""
    if matches is None:
        matches, _match_payload, matches_base, match_response = _highlightly_fetch_pages(
            "matches",
            {"date": match_date, "timezone": timezone_name, "limit": 100, "offset": 0},
            api_key,
        )
        if match_response is None or match_response.status_code != 200:
            status = getattr(match_response, "status_code", "connection error")
            body = (getattr(match_response, "text", "") or "")[:140]
            if logs is not None:
                logs.append(f"⚠️ Highlightly matches HTTP {status}: {body}")
            return None
        cache_put(matches_key, matches)
    else:
        matches_base = "https://soccer.highlightly.net"

    match_ids = []
    for match in matches:
        if not isinstance(match, dict):
            continue
        home_obj = match.get("homeTeam") or {}
        away_obj = match.get("awayTeam") or {}
        home_name = home_obj.get("name") or match.get("homeTeamName") or ""
        away_name = away_obj.get("name") or match.get("awayTeamName") or ""
        if home_name and away_name and _norm_name(home_name) == hn and _norm_name(away_name) == an:
            match_id = match.get("id", match.get("matchId"))
            if match_id is not None:
                match_ids.append(str(match_id))

    if not match_ids:
        if logs is not None:
            logs.append(f"Highlightly: матч не найден в /matches за {match_date}: {home} — {away}")
        return None

    odds_key = f"highlightly_odds_v4_{match_date}_{timezone_name}"
    odds_entries = cache_get(odds_key, 900)
    if odds_entries is None:
        odds_entries, odds_payload, odds_base, odds_response = _highlightly_fetch_pages(
            "odds",
            {"date": match_date, "timezone": timezone_name,
             "oddsType": "prematch", "limit": 100, "offset": 0},
            api_key,
            preferred_base=matches_base,
        )
        if odds_response is None or odds_response.status_code != 200:
            status = getattr(odds_response, "status_code", "connection error")
            body = (getattr(odds_response, "text", "") or "")[:180]
            if status in (401, 403) or (
                odds_response is not None and
                "not available in basic plan" in (getattr(odds_response, "text", "") or "").casefold()
            ):
                _HIGHLIGHTLY_ODDS_DISABLED_REASON = "odds_access_denied"
            if logs is not None and not _HIGHLIGHTLY_ODDS_401_LOGGED:
                logs.append(f"⛔ Highlightly /odds не дал доступ (HTTP {status}): {body}")
                _HIGHLIGHTLY_ODDS_401_LOGGED = True
            return None
        plan = (odds_payload or {}).get("plan") or {}
        tier = str(plan.get("tier") or "")
        if tier.casefold() in ("free", "basic"):
            _HIGHLIGHTLY_ODDS_DISABLED_REASON = "basic_plan"
            if logs is not None and not _HIGHLIGHTLY_ODDS_401_LOGGED:
                logs.append(f"⛔ Highlightly: тариф {tier} не предоставляет /odds.")
                _HIGHLIGHTLY_ODDS_401_LOGGED = True
            return None
        cache_put(odds_key, odds_entries)

    wanted_ids = set(match_ids)
    returned_ids = {
        str(entry.get("matchId", ""))
        for entry in odds_entries
        if isinstance(entry, dict) and entry.get("matchId") is not None
    }
    for missing_id in sorted(wanted_ids - returned_ids):
        per_match_key = f"highlightly_odds_match_v2_{missing_id}"
        per_match = cache_get(per_match_key, 900)
        if per_match is None:
            per_match, per_payload, _per_base, per_response = _highlightly_fetch_pages(
                "odds",
                {"matchId": missing_id, "oddsType": "prematch", "limit": 100, "offset": 0},
                api_key,
                preferred_base=matches_base,
            )
            if per_response is not None and per_response.status_code in (401, 403):
                _HIGHLIGHTLY_ODDS_DISABLED_REASON = "odds_access_denied"
                if logs is not None and not _HIGHLIGHTLY_ODDS_401_LOGGED:
                    body = (per_response.text or "")[:180]
                    logs.append(
                        f"⛔ Highlightly /odds matchId={missing_id}: "
                        f"HTTP {per_response.status_code}: {body}"
                    )
                    _HIGHLIGHTLY_ODDS_401_LOGGED = True
                return None
            if per_response is None or per_response.status_code != 200:
                if logs is not None:
                    status = getattr(per_response, "status_code", "connection error")
                    logs.append(f"⚠️ Highlightly odds matchId={missing_id}: HTTP {status}")
                continue
            per_plan = (per_payload or {}).get("plan") or {}
            if str(per_plan.get("tier") or "").casefold() in ("free", "basic"):
                _HIGHLIGHTLY_ODDS_DISABLED_REASON = "basic_plan"
                return None
            cache_put(per_match_key, per_match)
        odds_entries.extend(
            entry for entry in per_match
            if isinstance(entry, dict) and str(entry.get("matchId", "")) == missing_id
        )

    result = _parse_highlightly_odds(odds_entries, wanted_ids, logs=logs)
    if not result:
        if logs is not None:
            logs.append(f"Highlightly: в ответе нет коэффициентов для {home} — {away}")
        return None
    if logs is not None:
        markets = (
            len(result.get("total_market_odds") or {})
            + len(result.get("btts_market_odds") or {})
            + len(result.get("stat_market_odds") or {})
            + len(result.get("asian_handicap_market_odds") or {})
        )
        has_1x2 = all(key in result for key in ("П1", "X", "П2"))
        logs.append(
            f"✅ Highlightly: {home} — {away} | "
            f"{'П1/X/П2 + ' if has_1x2 else ''}{markets} доп. рынков/линий"
        )
    return result

# SStats is maintained as a dedicated provider adapter. Re-export the
# previous names here so App.py, scanner.py and existing integrations remain compatible.
from data.sstats import (
    SSTATS_API_BASE,
    NO_PROXY as SSTATS_NO_PROXY,
    _sess as _sstats_session,
    _sstats_unwrap,
    _sstats_timezone,
    _sstats_float,
    _sstats_line,
    _sstats_flat_bets,
    _sstats_parse_markets,
    _sstats_request,
    _sstats_div_code,
    sstats_account_check,
    sstats_upcoming_matches,
    sstats_historical_matches_for_fixtures,
    sstats_history_coverage_for_fixtures,
    sstats_find_match_id,
    sstats_match_result,
    sstats_match_statistics,
    sstats_context_enrich,
    sstats_odds_fixture,
)
