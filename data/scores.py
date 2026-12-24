"""data/scores.py — ESPN + football-data.org + OpenLigaDB (v3).

Что изменено:
  * _same_team: мягкий матчинг (Brooklyn FC ↔ Brooklyn, Rhode Island FC ↔ Rhode Island)
  * _find_espn: логирование near-miss (для диагностики NOT FOUND)
  * Сохранены все защиты v2: токены, диакритика, алиасы, женские/юношеские
  * football-data.org: 1 запрос /v4/matches на дату
  * AET: отдельный статус (не путается со FT)
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time as _time
import unicodedata
from datetime import datetime, timedelta
from typing import Iterator, Optional

import requests

from security import cache_get, cache_put
from data.fixture_time import app_timezone
from data.score_status import espn_result_status
from data.public_http import public_ca_bundle, public_proxies

log = logging.getLogger("scores")

NO_PROXY = {"http": None, "https": None, "all": None}
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/all/scoreboard"
FDORG_URL = "https://api.football-data.org/v4/matches"

FDORG_COMPETITIONS = ["PL", "ELC", "PD", "SA", "BL1", "FL1", "DED", "PPL", "CL"]


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json",
    })
    s.trust_env = False
    s.proxies = {"http": None, "https": None}
    return s


_sess = _session()


def _get_token() -> str:
    """Resolve the active UI credential without depending on stripped portfolio metadata."""
    env_token = os.environ.get("FDORG_TOKEN", "").strip()
    try:
        import streamlit as st
        widget_token = str(
            st.session_state.get("fdorg_token_input", "") or ""
        ).strip()
        legacy_token = str(
            st.session_state.get("data", {}).get("meta", {}).get("fdorg_token", "")
            or ""
        ).strip()
        configured_token = ""
        try:
            configured_token = str(
                st.secrets.get("FDORG_TOKEN", "")
                or st.secrets.get("fdorg_token", "")
                or ""
            ).strip()
        except Exception:
            pass
        return widget_token or env_token or configured_token or legacy_token
    except Exception:
        return env_token


# ============ СОПОСТАВЛЕНИЕ КОМАНД ============
_TR = str.maketrans({"ß": "ss", "ø": "o", "æ": "ae", "œ": "oe", "ł": "l",
                     "đ": "d", "ð": "d", "þ": "th", "ı": "i"})
_STOP = {"fc", "cf", "afc", "sc", "ac", "as", "ssc", "cd", "ud", "rcd",
         "sv", "fk", "bv", "1"}
_FLAGS = {"women", "w", "wfc", "fem", "feminin", "femenino", "femeni", "frauen",
          "u17", "u18", "u19", "u20", "u21", "u23", "ii", "b", "reserves",
          "res", "youth", "castilla"}
_ALIASES = {
    "man utd": "manchester united", "man united": "manchester united",
    "manchester utd": "manchester united", "man city": "manchester city",
    "spurs": "tottenham", "tottenham hotspur": "tottenham",
    "wolves": "wolverhampton wanderers", "internazionale": "inter",
    "inter milan": "inter", "paris saint germain": "psg", "paris sg": "psg",
    "bayern munich": "bayern", "bayern munchen": "bayern",
    "nott m forest": "nottingham forest",
    # USL (для тех, что не матчились)
    "brooklyn": "brooklyn fc",
    "rhode island": "rhode island fc",
    "detroit city": "detroit city fc",
    "birmingham legion": "birmingham legion fc",
}


def _tokens(name: str) -> tuple[frozenset, frozenset]:
    s = unicodedata.normalize("NFKD", name or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = s.translate(_TR).replace("&", " and ")
    words = re.findall(r"[a-zа-яё0-9]+", s)
    flags = frozenset(w for w in words if w in _FLAGS)
    core = [w for w in words if w not in _STOP and w not in _FLAGS]
    phrase = " ".join(core)
    phrase = _ALIASES.get(phrase, phrase)
    return frozenset(phrase.split()), flags


def _same_team(a: str, b: str) -> bool:
    """Мягкий матчинг: ESPN часто даёт короткие названия USL-команд."""
    ca, fa = _tokens(a)
    cb, fb = _tokens(b)
    if not ca or not cb or fa != fb:
        return False
    if ca == cb:
        return True

    # Одно подмножество другого
    small, big = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
    if small <= big:
        return True

    # 60% общих слов + хотя бы одно длинное (>=4)
    common = small & big
    if len(common) / max(1, len(small)) >= 0.6:
        if any(len(t) >= 4 for t in common):
            return True
    return False


def _parse_day(date_iso: str) -> Optional[datetime]:
    try:
        return datetime.strptime((date_iso or "")[:10], "%Y-%m-%d")
    except ValueError:
        return None


def _source_local_day(value: object) -> Optional[str]:
    """Normalize provider date/timestamp to the app's calendar day.

    UTC-offset-aware provider timestamps are converted before extracting the
    day. Date-only and timezone-naive values retain their supplied date because
    there is no reliable offset to apply.
    """
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is not None and parsed.utcoffset() is not None:
            parsed = parsed.astimezone(app_timezone())
        return parsed.date().isoformat()
    except (TypeError, ValueError, OverflowError):
        parsed_day = _parse_day(raw)
        return parsed_day.date().isoformat() if parsed_day else None


def _day_offsets(date_iso: str) -> Iterator[str]:
    d = _parse_day(date_iso)
    if d is None:
        return
    for off in (0, -1, 1):
        yield (d + timedelta(days=off)).strftime("%Y-%m-%d")


def _ttl(date_iso: str) -> int:
    d = _parse_day(date_iso)
    if d is None or (datetime.now() - d).days <= 2:
        return 600
    return 7 * 86400


# ============ ESPN ============
def _espn_day(date_iso: str) -> list:
    # Invalidate old results without a verified full-time status.
    ck = f"espn_day_v6_{date_iso}"
    cached = cache_get(ck, _ttl(date_iso))
    if isinstance(cached, list):
        return cached
    try:
        r = _sess.get(ESPN_URL,
                      params={"dates": date_iso.replace("-", ""), "limit": 500},
                      timeout=15, proxies=public_proxies(ESPN_URL) or NO_PROXY,
                      verify=public_ca_bundle(), allow_redirects=False)
    except requests.RequestException as e:
        log.warning("espn error %s: %s", date_iso, type(e).__name__)
        return []
    if r.status_code != 200:
        log.warning("espn HTTP %s %s", r.status_code, date_iso)
        return []
    out = []
    for e in (r.json() or {}).get("events") or []:
        try:
            comp = (e.get("competitions") or [{}])[0]
            stype = (comp.get("status") or {}).get("type") or {}
            status = espn_result_status(stype)
            if not status:
                continue
            home = away = None
            for t in comp.get("competitors") or []:
                name = (t.get("team") or {}).get("displayName") or ""
                if t.get("homeAway") == "home":
                    home = (name, t.get("score"))
                elif t.get("homeAway") == "away":
                    away = (name, t.get("score"))
            if not home or not away or home[1] is None or away[1] is None:
                continue
            league_meta = e.get("league") or {}
            event_day = _source_local_day(e.get("date")) or date_iso
            out.append({
                "home": home[0], "away": away[0],
                "hs": int(home[1]), "as": int(away[1]),
                "status": status,
                "date": event_day,
                "kickoff_at": e.get("date"),
                "league": str(league_meta.get("name") or "ESPN Soccer"),
                "fixture_id": str(e.get("id") or ""),
                "source": "ESPN",
            })
        except Exception:
            continue
    log.info("espn %s: %d events", date_iso, len(out))
    cache_put(ck, out)
    return out


def _unique_exact_day_fixture(
    candidates: list[dict], home: str, away: str, date_iso: str,
) -> Optional[dict]:
    """Return one unambiguous, ordered-team fixture on the exact local day.

    Adjacent provider-day requests are used to account for UTC/local midnight,
    but a row is eligible only when its normalized event date equals the
    requested fixture date. Multiple distinct fixture IDs are treated as
    ambiguous rather than selecting the first score from a different match.
    """
    matches = []
    for event in candidates or []:
        if not isinstance(event, dict):
            continue
        event_day = _source_local_day(event.get("date"))
        if event_day != date_iso:
            continue
        if not _same_team(home, str(event.get("home") or "")):
            continue
        if not _same_team(away, str(event.get("away") or "")):
            continue
        matches.append(event)

    by_identity = {}
    for event in matches:
        fixture_id = str(event.get("fixture_id") or "").strip()
        if fixture_id:
            identity = ("id", fixture_id)
        else:
            # Old cached rows may lack provider IDs. Deduplicate only exact
            # copies; differing scores/leagues remain ambiguous and fail closed.
            identity = (
                "row",
                str(event.get("league") or "").casefold(),
                str(event.get("home") or "").casefold(),
                str(event.get("away") or "").casefold(),
                event.get("hs", event.get("home")),
                event.get("as", event.get("away")),
            )
        existing = by_identity.get(identity)
        if existing is not None:
            old_score = (
                existing.get("hs", existing.get("home")),
                existing.get("as", existing.get("away")),
                str(existing.get("status") or "").upper(),
            )
            new_score = (
                event.get("hs", event.get("home")),
                event.get("as", event.get("away")),
                str(event.get("status") or "").upper(),
            )
            if old_score != new_score:
                return None
        else:
            by_identity[identity] = event

    if len(by_identity) != 1:
        return None
    return next(iter(by_identity.values()))


def _find_espn(home: str, away: str, date_iso: str) -> Optional[dict]:
    """Find one exact-local-date ESPN fixture; reject adjacent-day/ambiguous matches."""
    candidates = []
    target_day_events = []
    for d_str in _day_offsets(date_iso):
        events = _espn_day(d_str) or []
        candidates.extend(events)
        if d_str == date_iso:
            target_day_events = events

    match = _unique_exact_day_fixture(candidates, home, away, date_iso)
    if match is not None:
        return {
            "home": match["hs"],
            "away": match["as"],
            "status": match["status"],
            "source": "espn",
            "fixture_id": str(match.get("fixture_id") or ""),
            "date": date_iso,
        }

    # Diagnostics inspect only the requested day and never influence matching.
    try:
        ht, _ = _tokens(home)
        at, _ = _tokens(away)
        near = []
        for event in target_day_events:
            if not isinstance(event, dict):
                continue
            eh_t, _ = _tokens(str(event.get("home") or ""))
            ea_t, _ = _tokens(str(event.get("away") or ""))
            if (ht & eh_t) or (at & ea_t):
                near.append(
                    f"{event.get('home', '')} vs {event.get('away', '')}"
                )
        if near:
            log.info(
                "NEAR MISS: want '%s vs %s' | ESPN has: %s",
                home, away, "; ".join(near[:5]),
            )
    except Exception:
        pass
    return None


# ============ FOOTBALL-DATA.ORG ============
_LAST_FDORG_CALL = [0.0]
_FDORG_COOLDOWN_UNTIL = [0.0]
_FDORG_RATE_LOCK = threading.Lock()


def _fdorg_rate_limit() -> None:
    """Serialize calls so concurrent Streamlit sessions cannot bypass the quota gap."""
    with _FDORG_RATE_LOCK:
        now = _time.monotonic()
        delta = now - _LAST_FDORG_CALL[0]
        if delta < 6.5:
            _time.sleep(6.5 - delta)
        _LAST_FDORG_CALL[0] = _time.monotonic()


def _fdorg_range(date_iso: str, token: str | None = None) -> list:
    token = str(token or _get_token()).strip()
    d = _parse_day(date_iso)
    if not token or d is None or _time.time() < _FDORG_COOLDOWN_UNTIL[0]:
        return []
    # v6 refreshes cached UTC calendar dates into app-local fixture dates.
    token_tag = hashlib.sha256(token.encode("utf-8")).hexdigest()[:10]
    ck = f"fdorg_rng_v7_{token_tag}_{d:%Y-%m-%d}"
    cached = cache_get(ck, _ttl(date_iso))
    if isinstance(cached, list):
        return cached
    _fdorg_rate_limit()
    try:
        r = _sess.get(
            FDORG_URL, headers={"X-Auth-Token": token},
            params={"dateFrom": (d - timedelta(days=1)).strftime("%Y-%m-%d"),
                    "dateTo": (d + timedelta(days=1)).strftime("%Y-%m-%d"),
                    "competitions": ",".join(FDORG_COMPETITIONS)},
            timeout=15, proxies=NO_PROXY)
    except requests.RequestException as e:
        log.warning("fdorg error: %s", type(e).__name__)
        return []
    if r.status_code == 429:
        _FDORG_COOLDOWN_UNTIL[0] = _time.time() + 120
        log.warning("fdorg 429 — пауза 120с")
        return []
    if r.status_code != 200:
        log.warning("fdorg HTTP %s", r.status_code)
        return []
    out = []
    for m in (r.json() or {}).get("matches") or []:
        try:
            if m.get("status") != "FINISHED":
                continue
            h = (m.get("homeTeam") or {}).get("name") or ""
            a = (m.get("awayTeam") or {}).get("name") or ""
            score = m.get("score") or {}
            duration = str(score.get("duration") or "REGULAR").upper()
            official = score.get("fullTime") or {}
            regular = official
            regulation_time_available = duration == "REGULAR"
            tag = "FT"
            if duration != "REGULAR":
                # fullTime is the post-extra-time score; regularTime is the
                # 90-minute score required by standard 1X2 settlement.
                tag = "AET"
                regular_time = score.get("regularTime") or {}
                if (
                    regular_time.get("home") is not None
                    and regular_time.get("away") is not None
                ):
                    regular = regular_time
                    regulation_time_available = True
            if (
                not h or not a
                or regular.get("home") is None or regular.get("away") is None
            ):
                continue
            official_score = (
                official if official.get("home") is not None
                and official.get("away") is not None else regular
            )
            competition = m.get("competition") or {}
            out.append({
                "home": h, "away": a, "hs": int(regular["home"]),
                "as": int(regular["away"]), "official_hs": int(official_score["home"]),
                "official_as": int(official_score["away"]), "status": tag,
                "duration": duration,
                "regulation_time": bool(regulation_time_available),
                "date": _source_local_day(m.get("utcDate")) or "",
                "kickoff_at": m.get("utcDate"),
                "league": str(competition.get("name") or "football-data.org"),
                "fixture_id": str(m.get("id") or ""),
                "source": "football-data.org",
            })
        except Exception:
            continue
    log.info("fdorg %s: %d events", date_iso, len(out))
    cache_put(ck, out)
    return out


def _find_fdorg(
    home: str, away: str, date_iso: str, token: str | None = None,
) -> Optional[dict]:
    """Match a date-scoped football-data.org result with the caller's token."""
    cands = _fdorg_range(date_iso, token=token)
    e = _unique_exact_day_fixture(cands, home, away, date_iso)
    if not e:
        return None
    return {
        "home": e["hs"], "away": e["as"],
        "status": e["status"], "source": "fdorg",
        "regulation_time": bool(e.get("regulation_time")),
    }


# ============ OPENLIGADB ============
def _olb_season(date_iso: str) -> Optional[int]:
    d = _parse_day(date_iso)
    if d is None:
        return None
    return d.year if d.month >= 7 else d.year - 1


def _olb_league(league: str, season: int) -> list:
    # v6 refreshes cached timestamps normalized to the app's timezone.
    ck = f"olb_{league}_{season}_v6"
    cached = cache_get(ck, 1800)
    if isinstance(cached, list):
        return cached
    try:
        url = f"https://api.openligadb.de/getmatchdata/{league}/{season}"
        r = _sess.get(url, timeout=20, proxies=public_proxies(url) or NO_PROXY,
                      verify=public_ca_bundle(), allow_redirects=False)
    except requests.RequestException as e:
        log.warning("olb %s error: %s", league, type(e).__name__)
        return []
    if r.status_code != 200:
        log.warning("olb %s HTTP %s", league, r.status_code)
        return []
    out = []
    for m in r.json() or []:
        try:
            if not m.get("matchIsFinished"):
                continue
            h = (m.get("team1") or {}).get("teamName") or ""
            a = (m.get("team2") or {}).get("teamName") or ""
            results = [
                result for result in (m.get("matchResults") or [])
                if isinstance(result, dict)
                and result.get("pointsTeam1") is not None
                and result.get("pointsTeam2") is not None
            ]
            if not results:
                continue
            # Use the latest result stage, not unconditionally the 90-minute
            # score (resultTypeID=2). Cup ties can add extra-time/penalty stages.
            final_result = max(
                results,
                key=lambda result: (
                    int(result.get("resultOrderID") or result.get("resultTypeID") or 0),
                    int(result.get("resultTypeID") or 0),
                ),
            )
            result_type = int(final_result.get("resultTypeID") or 0)
            result_kind = str(final_result.get("resultTypeKind") or "").lower()
            duration = (
                "PENALTY_SHOOTOUT"
                if "penalt" in result_kind or result_type == 5 else
                "EXTRA_TIME" if "extra" in result_kind or result_type in {3, 4} else
                "REGULAR"
            )
            hs, ags = final_result.get("pointsTeam1"), final_result.get("pointsTeam2")
            if not h or not a or hs is None or ags is None:
                continue
            regulation = next((result for result in results if result.get("resultTypeID") in (2, "2")), None)
            out.append({
                "home": h, "away": a, "hs": int(hs), "as": int(ags),
                "status": "AET" if duration != "REGULAR" else "FT",
                "duration": duration,
                "score_90_minutes": [int(regulation["pointsTeam1"]), int(regulation["pointsTeam2"])]
                if regulation else None,
                "date": _source_local_day(
                    m.get("matchDateTimeUTC") or m.get("matchDateTime")
                ) or "",
                "kickoff_at": m.get("matchDateTimeUTC"),
                "league": {"bl1": "Bundesliga", "bl2": "2. Bundesliga",
                           "bl3": "3. Liga"}.get(league, league.upper()),
                "fixture_id": str(m.get("matchID") or ""),
                "source": "OpenLigaDB",
            })
        except Exception:
            continue
    log.info("olb %s/%s: %d finished", league, season, len(out))
    cache_put(ck, out)
    return out


def _find_olb(home: str, away: str, date_iso: str) -> Optional[dict]:
    season = _olb_season(date_iso)
    if season is None:
        return None
    candidates = []
    for league in ("bl1", "bl2", "bl3"):
        candidates.extend(_olb_league(league, season) or [])
    event = _unique_exact_day_fixture(candidates, home, away, date_iso)
    if event is None:
        return None
    return {
        "home": event["hs"],
        "away": event["as"],
        "status": event["status"],
        "source": "openligadb",
        "fixture_id": str(event.get("fixture_id") or ""),
        "date": date_iso,
    }


# ============ ПУБЛИЧНАЯ ФУНКЦИЯ ============
def find_match_score(
    home: str, away: str, date_iso: str, *,
    token: str | None = None,
    providers: tuple[str, ...] | list[str] | None = None,
) -> Optional[dict]:
    """Find a regulation-time score with explicit provider order and token.

    The default remains ESPN → football-data.org → OpenLigaDB.
    """
    if not home or not away or not date_iso:
        return None
    handlers = {
        "espn": lambda: _find_espn(home, away, date_iso),
        "fdorg": lambda: _find_fdorg(home, away, date_iso, token=token),
        "olb": lambda: _find_olb(home, away, date_iso),
    }
    order = tuple(
        str(name).strip().casefold()
        for name in (providers or ("espn", "fdorg", "olb"))
    )
    for name in order:
        fn = handlers.get(name)
        if fn is None:
            continue
        try:
            result = fn()
        except Exception as exc:
            log.warning("%s fail: %s", name, type(exc).__name__)
            continue
        if result:
            log.info(
                "FOUND %s: %s vs %s = %s:%s (%s)",
                result.get("source", name), home, away,
                result["home"], result["away"], result.get("status"),
            )
            return result
    log.info("NOT FOUND: %s vs %s @ %s", home, away, date_iso)
    return None


def _calendar_kickoff(value):
    try:
        stamp = datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
        return stamp if stamp.utcoffset() is not None else None
    except (TypeError, ValueError):
        return None


def _score_90_minutes(row, *, source_row=False):
    # Old archive entries store the official score only. Full-time results
    # can be reused, but an extra-time result needs explicit regulation data.
    score = row.get("score_90_minutes")
    if score is None:
        if row.get("status") != "FT" and not (source_row and row.get("regulation_time")):
            return None
        fields = ("hs", "as") if source_row else ("home_score", "away_score")
        score = [row.get(field) for field in fields]
    if not isinstance(score, (list, tuple)) or len(score) != 2:
        return None
    try:
        home, away = map(int, score)
    except (TypeError, ValueError, OverflowError):
        return None
    return [home, away] if min(home, away) >= 0 else None


def archive_1x2_score(row):
    """Return a regulation-time score suitable for evaluating a 1X2 pick."""
    return None if row.get("score_conflict") else _score_90_minutes(row)


def completed_matches_for_day(
    date_iso: str, *, token: str | None = None,
    sstats_api_key: str | None = None,
) -> dict:
    """Return deduplicated completed football matches for one calendar day.

    Coverage is intentionally explicit: ESPN broad soccer scoreboard,
    football-data.org's configured competition set when a token is available,
    and OpenLigaDB's German leagues (BL1/BL2/BL3). This is a match-results
    archive, not a betting ledger or a claim of exhaustive worldwide coverage.
    """
    day = str(date_iso or "").strip()[:10]
    parsed_day = _parse_day(day)
    if parsed_day is None or parsed_day.strftime("%Y-%m-%d") != day:
        raise ValueError("date_iso must be YYYY-MM-DD")

    candidates: list[dict] = []
    source_counts = {
        "ESPN": 0,
        "football-data.org": 0,
        "OpenLigaDB": 0,
        "SStats": 0,
    }
    source_errors: dict[str, str] = {}

    source_seen: dict[str, set[str]] = {name: set() for name in source_counts}

    def _add(rows, source: str, *, fallback_date: str | None = None):
        for original in rows or []:
            if not isinstance(original, dict):
                continue
            provider_day = _source_local_day(original.get("date")) or fallback_date
            if provider_day != day:
                continue
            try:
                home = str(original.get("home") or "").strip()
                away = str(original.get("away") or "").strip()
                home_score = int(original.get("official_hs", original.get("hs")))
                away_score = int(original.get("official_as", original.get("as")))
                status = str(original.get("status") or "").upper()
                if (
                    not home or not away or home.casefold() == away.casefold()
                    or home_score < 0 or away_score < 0
                    or status not in {"FT", "AET"}
                ):
                    continue
            except (TypeError, ValueError, OverflowError):
                continue
            home_key = " ".join(sorted(_tokens(home)[0]))
            away_key = " ".join(sorted(_tokens(away)[0]))
            unique_key = str(original.get("fixture_id") or f"{home_key}>{away_key}")
            if unique_key in source_seen[source]:
                continue
            source_seen[source].add(unique_key)
            kickoff = _calendar_kickoff(original.get("kickoff_at") or original.get("date"))
            item = {
                "date": day,
                "home": home,
                "away": away,
                "home_score": home_score,
                "away_score": away_score,
                "score": f"{home_score}:{away_score}",
                "status": status,
                "kickoff_at": kickoff.isoformat() if kickoff else None,
                "score_90_minutes": _score_90_minutes({**original, "status": status}, source_row=True),
                "duration": str(original.get("duration") or ""),
                "league": str(original.get("league") or source),
                "fixture_id": str(original.get("fixture_id") or ""),
                "sources": [source],
                "score_conflict": False,
                "alternate_scores": [],
            }
            candidates.append(item)
            source_counts[source] += 1

    # Query adjacent provider days as timestamps close to UTC midnight can
    # belong to a different calendar day in the app's configured timezone.
    # Only the exact requested-day query may use a legacy date-less row's day
    # as a fallback; adjacent-day rows must carry a real event date.
    for request_day in _day_offsets(day):
        try:
            _add(
                _espn_day(request_day), "ESPN",
                fallback_date=day if request_day == day else None,
            )
        except Exception as exc:
            source_errors["ESPN"] = type(exc).__name__
            log.warning("daily results ESPN %s: %s", request_day, type(exc).__name__)

    if str(token or _get_token() or "").strip():
        try:
            _add(_fdorg_range(day, token=token), "football-data.org")
        except Exception as exc:
            source_errors["football-data.org"] = type(exc).__name__
            log.warning("daily results football-data.org %s: %s", day, type(exc).__name__)
    else:
        source_errors["football-data.org"] = "API token not configured"

    for league_code in ("bl1", "bl2", "bl3"):
        try:
            _add(_olb_league(league_code, _olb_season(day)), "OpenLigaDB")
        except Exception as exc:
            source_errors["OpenLigaDB"] = type(exc).__name__
            log.warning("daily results OpenLigaDB %s/%s: %s", league_code, day, type(exc).__name__)

    # SStats is the same source used for the live fixture slate and bookmaker
    # prices. Query its completed day endpoint so the archive includes the
    # user's scanned competitions instead of only ESPN/European provider coverage.
    sstats_key = str(sstats_api_key or "").strip()
    if sstats_key:
        try:
            from data.sstats import _sstats_completed_games_for_day, _sstats_league_info

            sstats_rows = _sstats_completed_games_for_day(day, sstats_key)
            if sstats_rows is None:
                source_errors["SStats"] = "Источник не вернул список завершённых матчей"
            else:
                normalized_sstats = []
                for game in sstats_rows:
                    if not isinstance(game, dict):
                        continue
                    try:
                        status = int(game.get("status"))
                        home_score = int(game.get("homeResult"))
                        away_score = int(game.get("awayResult"))
                    except (TypeError, ValueError, OverflowError):
                        continue
                    # SStats status 8 is normal full-time. Do not infer 1X2
                    # results from live, extra-time or penalty statuses.
                    if status != 8 or min(home_score, away_score) < 0:
                        continue
                    home_obj = game.get("homeTeam") or {}
                    away_obj = game.get("awayTeam") or {}
                    if not isinstance(home_obj, dict):
                        home_obj = {}
                    if not isinstance(away_obj, dict):
                        away_obj = {}
                    home = str(
                        home_obj.get("name") or game.get("homeTeamName") or ""
                    ).strip()
                    away = str(
                        away_obj.get("name") or game.get("awayTeamName") or ""
                    ).strip()
                    if not home or not away:
                        continue
                    try:
                        league_name = _sstats_league_info(game)[0] or "SStats"
                    except Exception:
                        league_name = str(game.get("leagueName") or "SStats")
                    normalized_sstats.append({
                        "home": home,
                        "away": away,
                        "hs": home_score,
                        "as": away_score,
                        "official_hs": home_score,
                        "official_as": away_score,
                        "status": "FT",
                        "date": _source_local_day(game.get("date")) or day,
                        "kickoff_at": game.get("date"),
                        "league": str(league_name),
                        "fixture_id": str(game.get("id") or ""),
                        "source": "SStats",
                    })
                _add(normalized_sstats, "SStats", fallback_date=day)
        except Exception as exc:
            source_errors["SStats"] = type(exc).__name__
            log.warning("daily results SStats %s: %s", day, type(exc).__name__)
    else:
        source_errors["SStats"] = "API key not configured"

    # Merge only exact-date, directionally matched fixtures. If two providers
    # disagree on a score, retain the first result but expose the discrepancy.
    merged: list[dict] = []
    for item in candidates:
        existing = next(
            (
                row for row in merged
                if _same_team(row["home"], item["home"])
                and _same_team(row["away"], item["away"])
            ),
            None,
        )
        if existing is None:
            merged.append(item)
            continue
        for source in item["sources"]:
            if source not in existing["sources"]:
                existing["sources"].append(source)
        if not existing["kickoff_at"]:
            existing["kickoff_at"] = item["kickoff_at"]
        score_90 = item["score_90_minutes"]
        old_score_90 = existing["score_90_minutes"]
        if old_score_90 is None:
            existing["score_90_minutes"] = score_90
        if (
            existing["home_score"] != item["home_score"]
            or existing["away_score"] != item["away_score"]
            or (old_score_90 is not None and score_90 is not None and old_score_90 != score_90)
        ):
            existing["score_conflict"] = True
            alternative = {
                "score": item["score"],
                "source": item["sources"][0],
            }
            if alternative not in existing["alternate_scores"]:
                existing["alternate_scores"].append(alternative)
        if existing["league"] in {"ESPN Soccer", "football-data.org"} and item["league"]:
            if item["league"] not in {"ESPN Soccer", "football-data.org"}:
                existing["league"] = item["league"]

    merged.sort(key=lambda row: (
        str(row.get("league") or "").casefold(),
        str(row.get("home") or "").casefold(),
        str(row.get("away") or "").casefold(),
    ))
    return {
        "date": day,
        "matches": merged,
        "source_counts": source_counts,
        "source_errors": source_errors,
        "total": len(merged),
        "goals": sum(row["home_score"] + row["away_score"] for row in merged),
        "home_wins": sum(row["home_score"] > row["away_score"] for row in merged),
        "draws": sum(row["home_score"] == row["away_score"] for row in merged),
        "away_wins": sum(row["home_score"] < row["away_score"] for row in merged),
        "score_conflicts": sum(bool(row["score_conflict"]) for row in merged),
    }
