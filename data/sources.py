"""Live fixture feeds, historical results and team logos. SStats supplies all live prices."""
from __future__ import annotations
import csv, io, re, logging, hashlib, math
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests
from requests.adapters import HTTPAdapter

try:
    from urllib3.util.retry import Retry
    _HAS_RETRY = True
except Exception:
    _HAS_RETRY = False

from config import (CACHE_TTL, DIV_NAMES, FOOTBALL_DATA_ORG_HOST,
                    DIV_TO_FDORG, FDORG_TO_DIV)
from data.fixture_time import app_timezone
from data.seasonal import COUNTRY_FILES, SEASON_FILES, country_seasons
from data.score_status import espn_result_status
from data.public_http import public_ca_bundle, public_proxies
from security import cache_get, cache_put
from storage import usage


log = logging.getLogger(__name__)


def _local_kickoff(utc_iso):
    """Use the configured display day even when the fixture crosses midnight."""
    try:
        stamp = datetime.fromisoformat(str(utc_iso).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        local = stamp.astimezone(app_timezone())
        return local.date().isoformat(), local.strftime("%H:%M")
    except (ValueError, TypeError, OverflowError):
        return "", ""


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
        # A rate-limited public feed must not block independent schedule providers.
        for host in ("www.thesportsdb.com", "site.api.espn.com"):
            s.mount(f"https://{host}/", HTTPAdapter(max_retries=0))
    s.headers.update({"User-Agent": "Mozilla/5.0 Chrome/120.0"})
    s.trust_env = False
    s.proxies = {"http": None, "https": None}
    return s


_sess = _session()
NO_PROXY = {"http": None, "https": None, "all": None}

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
def load_country_archive(div, *, force_refresh=False, cache_age=None):
    """Fetch one verified multi-season country file, including on forced refresh."""
    code, country, league = COUNTRY_FILES[div]
    key = f"fd_country_v1_{code}_{div}"
    ttl = CACHE_TTL["seasonal"] if cache_age is None else cache_age
    cached = None if force_refresh else cache_get(key, ttl)
    if isinstance(cached, dict) and cached.get("source") == [country, league]:
        return cached.get("seasons") or {}
    try:
        r = _public_get(f"https://www.football-data.co.uk/new/{code}.csv", params=None, timeout=25)
        if r.status_code != 200 or not r.content:
            return {}
        seasons = country_seasons(div, csv.DictReader(io.StringIO(r.content.decode("utf-8-sig", errors="replace"))))
        if seasons:
            cache_put(key, {"source": [country, league], "seasons": seasons})
        return seasons
    except (requests.RequestException, csv.Error, ValueError, TypeError):
        log.warning("Country archive unavailable for %s", div)
        return {}


def load_seasonal(
    div: str, season: str, *, force_refresh: bool = False, cache_age: int | None = None,
) -> list:
    """Only accept explicitly mapped competitions with matching provider identity."""
    if not re.fullmatch(r"[0-9]{4}", str(season)):
        return []
    year = 2000 + int(str(season)[:2])
    if season_str(year) != str(season):
        return []
    if div in COUNTRY_FILES:
        seasons = load_country_archive(div, force_refresh=force_refresh, cache_age=cache_age)
        return seasons.get(str(year), [])
    code = SEASON_FILES.get(div)
    if not code:
        return []
    # Do not reuse old entries keyed by the application's unrelated division IDs.
    ck = f"fd_season_v2_{code}_{season}"
    ttl = CACHE_TTL["seasonal"] if cache_age is None else cache_age
    records = None if force_refresh else cache_get(ck, ttl)
    try:
        if records is None:
            url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
            r = _public_get(url, params=None, timeout=25)
            if r.status_code != 200 or not r.content:
                return []
            text = r.content.decode("utf-8-sig", errors="replace")
            rows = csv.DictReader(io.StringIO(text))
        else:
            rows = records if isinstance(records, list) else []
        out = []
        for row in rows:
            if not isinstance(row, dict) or not row.get("HomeTeam") or not row.get("AwayTeam"):
                continue
            if row.get("FTHG") in (None, "") or row.get("FTAG") in (None, ""):
                continue
            if str(row.get("Div") or "").strip() != code:
                log.warning("Rejected seasonal archive for %s: competition mismatch", div)
                return []
            stamp = parse_date(row.get("Date"))
            if not stamp or stamp.year not in (year, year + 1):
                continue
            out.append(row)
        if records is None and out:
            cache_put(ck, out)
        if div != code:
            return [dict(row, Div=div) for row in out]
        return out
    except (requests.RequestException, csv.Error, ValueError, TypeError):
        log.warning("Seasonal archive unavailable for %s", div)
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
    if not age and not women:
        if "club friendl" in ln:
            return ("CLUB_FR", "club", False, False)
        if "europa conference league" in ln:
            return ("EC", "club", False, False)
        if "uefa europa league" in ln:
            return ("EL", "club", False, False)
    national = bool(age) or bool(re.search(r"\beuro(?:\s|$)", ln)) or any(token in ln for token in (
        "national team", "international", "world cup", "uefa euro ", "european championship", "nations league",
        "friendl", "fifa", "copa america", "africa cup", "afcon",
        "afc asian", "qualifier", "qualification",
    ))

    if women:
        if national:
            if "nations league" in ln:
                competition = "UNL"
            elif "world cup" in ln:
                competition = "WCQ" if any(x in ln for x in ("qualif", "qualification")) else "WC"
            elif "euro" in ln:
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
        elif "euro" in ln:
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

    # Specific competitions precede generic tags, e.g. "2. Bundesliga".
    exact = {
        "scottish premiership": "SC1", "scottish premier league": "SC1",
        "austrian bundesliga": "AT1", "swiss super league": "CH1",
        "norwegian eliteserien": "NO1", "swedish allsvenskan": "SE1",
        "danish superliga": "DK1", "polish ekstraklasa": "PL1",
        "brazilian serie a": "BR1", "brazilian campeonato brasileiro serie a": "BR1",
        "argentine liga profesional": "AR1", "japanese j1 league": "JP1",
        "mexican liga mx": "MX1", "liga mx": "MX1", "mls": "MLS1",
        "american major league soccer": "MLS1", "major league soccer": "MLS1",
    }
    if ln in exact:
        return (exact[ln], "club", False, False)
    # Non-English "Championship" leagues must be classified before generic mappings.
    if "usl" in ln or "united soccer league" in ln:
        return ("US_L1" if "league one" in ln else "US_USL", "club", False, False)
    if "mls" in ln or "major league soccer" in ln or "usa major" in ln:
        return ("US_MLS", "club", False, False)
    if "scottish" in ln or "scotland" in ln:
        return ("SC_", "club", False, False)
    if "a-league" in ln or "a league" in ln or "australia" in ln:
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
        (("spanish segunda", "segunda division", "laliga 2", "la liga 2", "laliga2"), "SP2"),
        (("spanish la liga", "la liga", "laliga"), "SP1"),
        (("italian serie a", "serie a"), "I1"),
        (("italian serie b", "serie b"), "I2"),
        (("2. bundesliga", "2 bundesliga", "german 2"), "D2"),
        (("german bundesliga", "bundesliga"), "D1"),
        (("3. liga", "german 3"), "D3"),
        (("french ligue 1", "ligue 1"), "F1"),
        (("french ligue 2", "ligue 2"), "F2"),
        (("dutch eredivisie", "eredivisie"), "N1"),
        (("belgian pro league", "belgian first division"), "B1"),
        (("portuguese primeira", "primeira liga"), "P1"),
        (("turkish super", "super lig"), "T1"),
        (("greek super", "super league greece", "super league 1"), "G1"),
        (("russian premier", "russian football"), "R1"),
        (("uefa champions", "champions league"), "C1"),
        (("uefa europa", "europa league"), "EL"),
        (("uefa conference", "conference league"), "EC"),
    ]
    for keys, code in mapping:
        if any(key in ln for key in keys):
            return (code, "club", False, False)

    div = "TS_" + hashlib.sha1(ln.encode("utf-8")).hexdigest()[:10].upper()
    return (div, "club", False, False)


def _public_get(url, *, params, timeout, fast=False):
    """Allow a host proxy only for public fixtures and venues, without account credentials."""
    proxies = public_proxies(url)
    verify = public_ca_bundle()
    if fast:
        # Keep the dashboard independent of the full scanner's retry policy.
        with requests.Session() as session:
            session.trust_env = False
            return session.get(url, params=params, timeout=(2, 4), proxies=proxies, verify=verify)
    return _sess.get(url, params=params, timeout=timeout, proxies=proxies, verify=verify)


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
        response = _public_get(
            "https://www.thesportsdb.com/api/v1/json/123/lookupvenue.php",
            params={"id": venue_id}, timeout=(3, 6),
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


def tsdb_matches(days: int = 7, logs=None, *, request_results: list[bool] | None = None,
                 scan_now: datetime | None = None) -> list:
    """Fetch UTC provider dates intersecting the remaining local scan window."""
    now = scan_now if scan_now is not None else datetime.now(app_timezone())
    if now.utcoffset() is None:
        raise ValueError("TheSportsDB scan time must be timezone-aware")
    out = []
    total_days = min(max(1, int(days)), 14)
    local_end = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=total_days)
    first_utc_day = now.astimezone(timezone.utc).date()
    last_utc_day = (local_end.astimezone(timezone.utc) - timedelta(microseconds=1)).date()
    venue_lookup_budget = 6
    rate_limited = False

    # Cache keys remain UTC provider dates. The scanner applies its local
    # calendar and kickoff filter after merging providers.
    for off in range((last_utc_day - first_utc_day).days + 1):
        d = first_utc_day + timedelta(days=off)
        dstr = d.strftime("%Y-%m-%d")
        if request_results is not None:
            request_results.append(False)
        ck = f"tsdb_day_v16_{dstr}"
        cached = cache_get(ck, 1800)
        if cached is not None:
            if isinstance(cached, list):
                out += cached
                if request_results is not None:
                    request_results[-1] = True
                if logs:
                    logs.append(f"TSDB {dstr}: {len(cached)} (cached)")
            continue
        if rate_limited:
            continue
        try:
            r = _public_get(
                "https://www.thesportsdb.com/api/v1/json/123/eventsday.php",
                params={"d": dstr, "s": "Soccer"},
                timeout=(3, 6))
            if r.status_code != 200:
                rate_limited = r.status_code == 429
                if logs is not None:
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
                if str(e.get("strStatus") or "").upper() in {
                    "FT", "AET", "PEN", "PST", "CANC", "ABD", "SUSP", "POSTPONED", "CANCELLED",
                }:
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
                    # dateEvent and strTime are the UTC pair. The separate
                    # dateEventLocal / strTimeLocal fields refer to the venue.
                    "kickoff_utc": _tsdb_kickoff_utc(e.get("strTimestamp")) or _tsdb_kickoff_utc(
                        f"{e.get('dateEvent')}T{e.get('strTime')}Z"
                    ),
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
    "eng.3": "E2", "eng.4": "E3", "ned.1": "N1", "bel.1": "B1",
    "por.1": "P1", "tur.1": "T1", "gre.1": "G1", "sco.1": "SC1",
    "rus.1": "R1", "usa.1": "MLS1", "bra.1": "BR1", "arg.1": "AR1",
    "aut.1": "AT1", "sui.1": "CH1", "nor.1": "NO1", "swe.1": "SE1",
    "den.1": "DK1", "jpn.1": "JP1", "mex.1": "MX1",
}

# The all-competitions feed often exposes the league only in s:600~l:<id>~e:<id>.
# These IDs come from each competition's own ESPN scoreboard.
_ESPN_LEAGUE_SLUGS = {
    "700": "eng.1", "710": "fra.1", "720": "ger.1", "730": "ita.1", "740": "esp.1",
    "3914": "eng.2", "3921": "esp.2", "3931": "ita.2", "3927": "ger.2", "3926": "fra.2",
    "3915": "eng.3", "3916": "eng.4", "725": "ned.1", "3901": "bel.1",
    "715": "por.1", "3946": "tur.1", "3955": "gre.1", "735": "sco.1",
    "3939": "rus.1", "770": "usa.1", "630": "bra.1", "745": "arg.1",
    "3907": "aut.1", "3944": "sui.1", "3960": "nor.1", "3945": "swe.1",
    "3913": "den.1", "750": "jpn.1", "760": "mex.1",
    "775": "uefa.champions", "776": "uefa.europa", "20296": "uefa.europa.conf",
}


def espn_matches(days: int, logs=None, *, request_results: list[bool] | None = None,
                 start_date=None, preview=False) -> list:
    out = []
    start = start_date or datetime.now(app_timezone()).date()
    for i in range(max(1, min(int(days), 14))):
        d = start + timedelta(days=i)
        dstr = d.strftime("%Y%m%d")
        if request_results is not None:
            request_results.append(False)
        ck = f"espn_soccer_v10_{app_timezone()}_{dstr}"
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
            r = _public_get(
                "https://site.api.espn.com/apis/site/v2/sports/soccer/all/scoreboard",
                params={"dates": dstr, "limit": 500}, timeout=(3, 6), fast=preview,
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
                status = (event.get("status") or comp.get("status") or {}).get("type") or {}
                if (status.get("state") not in (None, "pre") or status.get("completed")
                        or status.get("name") not in (None, "STATUS_SCHEDULED")
                        or comp.get("timeValid") is False):
                    continue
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
                uid = re.match(r"^s:600~l:(\d+)~", str(event.get("uid") or ""))
                slug = str(league_obj.get("slug") or (_ESPN_LEAGUE_SLUGS.get(uid[1]) if uid else "") or "")
                season = str((event.get("season") or {}).get("slug") or "")
                season_name = ""
                if re.match(r"^\d{4}-", season):
                    season_name = re.sub(r"^\d{4}(?:-\d{2})?-", "", season).replace("-", " ")
                division_name = DIV_NAMES.get(_ESPN_DIVS.get(slug), "").partition(" ")[2]
                league = (league_obj.get("name") or league_obj.get("abbreviation")
                          or division_name or season_name.title() or "Soccer")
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
                # Team names can contain competition words (e.g. Internacional).
                # Use only the competition and explicit youth/women markers.
                markers = re.findall(r"\b(?:women|ladies|u-?\d{2})\b", str(event.get("name") or ""), re.I)
                label = league if league != "Soccer" else (slug or (f"ESPN league {uid[1]}" if uid else league))
                mapped_div, mapped_kind, mapped_women, mapped_national = _tsdb_league_meta(
                    " ".join([label, *markers])
                )
                # Prefer the stable existing ESPN competition mapping for major
                # club leagues; use shared gender/age-aware classification for
                # internationals and competitions absent from that small table.
                div_code = (
                    mapped_div if (mapped_women or mapped_national)
                    else _ESPN_DIVS.get(slug, mapped_div)
                )
                # ESPN shortens this name to a generic word in the Spanish top flight.
                if div_code == "SP1":
                    hn, an = ("Deportivo La Coruña" if name == "Deportivo" else name for name in (hn, an))
                local_day, local_time = _local_kickoff(event.get("date"))
                rows.append({
                    "Div": div_code,
                    "League": league, "competition": slug,
                    "Date": local_day, "Time": local_time,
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
        r = _public_get(
            "https://www.thesportsdb.com/api/v1/json/123/lookupevent.php",
            params={"id": str(match_id)}, timeout=15,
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


def espn_match_result(fixture_id, date_iso="", logs=None) -> Optional[dict]:
    """Find an ESPN score by event ID without confusing ET/shootouts with 90-min FT."""
    event_id = str(fixture_id or "")
    if event_id.startswith("espn:"):
        event_id = event_id.split(":", 1)[1]
    if not event_id:
        return None
    # Only explicitly recognized final statuses can settle a prediction.
    ck = f"espn_result_v4_{event_id}"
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
            response = _public_get(
                "https://site.api.espn.com/apis/site/v2/sports/soccer/all/scoreboard",
                params={"dates": day_text, "limit": 500}, timeout=15,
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
                result_status = espn_result_status(status)
                if not result_status:
                    return None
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
    today = datetime.now(app_timezone()).date()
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
        ck = f"fdorg_v15_{app_timezone()}_{comp}_{d_from}_{d_to}"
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
                local_day, local_time = _local_kickoff(utc_date)
                rows.append({
                    "Div": div_code,
                    "League": (m.get("competition") or {}).get("name") or comp,
                    "competition": comp,
                    "Date": local_day, "Time": local_time,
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
        response = _public_get(
            _TSDB_TEAM_LOOKUP_URL,
            params={"id": requested_id},
            timeout=(3, 8),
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
