from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timedelta
from typing import Optional

from data.sstats_common import _norm_name, _parse_provider_date, _sstats_unwrap
from data.sstats_leagues import _sstats_mapping_value
from security import cache_get, cache_put


def sstats_find_match_id(
    date_iso: str, home_team: str, away_team: str, api_key: str,
    logs=None,
) -> Optional[int]:
    """Resolve legacy portfolio entries only when date and ordered teams match uniquely."""
    from data.sstats import _sstats_request, _sstats_timezone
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
    from data.sstats import _sstats_request, _sstats_timezone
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
    from data.sstats import _sstats_request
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
    from data.sstats import _sstats_request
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
        f"sstats_match_stats_v2_{game_id_text}_"
        f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"
    )
    cached = cache_get(cache_key, 10 * 60)
    if isinstance(cached, dict) and str(cached.get("game_id")) == game_id_text:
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
    if str(game.get("id") or "").strip() != game_id_text:
        return None
    status_raw = str(game.get("status") or "").strip()
    status = int(status_raw) if re.fullmatch(r"[0-9]{1,3}", status_raw) else None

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
