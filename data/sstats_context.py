from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime, timedelta, timezone

from data.sstats_common import _norm_name, _parse_provider_date, _sstats_unwrap
from security import cache_get, cache_put


def _sstats_context_cache_get(endpoint: str, api_key: str, params=None, *, ttl: int = 900):
    """Cached SStats GET for context endpoints; credentials never enter cache values."""
    from data.sstats import _sstats_request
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
    from data.sstats import _sstats_timezone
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
