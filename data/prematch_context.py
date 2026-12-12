"""Fixture-verified enrichment from the configured pre-match feeds."""
from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from datetime import datetime, timedelta

from config import DIV_TO_FDORG
from data.context_data import fixture_row_key
from data.fixture_time import fixture_kickoff_local
from data.sources import _fdorg_get
from data.sstats import SSTATS_CONTEXT_LINEUP_LIMIT, sstats_context_enrich
from data.team_names import normalize_team
from security import cache_get, cache_put


_SIDES = ("home", "away")


def _official_id(value):
    value = str(value or "").strip()
    return value if value.isascii() and value.isdigit() else ""


def _teams(home, away):
    return normalize_team(str(home or "")), normalize_team(str(away or ""))


def _utc(value):
    try:
        parsed = datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
        return parsed if parsed.utcoffset() is not None else None
    except ValueError:
        return None


def link_fdorg_context_ids(rows, provider_rows):
    """Keep only unambiguous exact matches within the same competition."""
    references = defaultdict(list)
    for row in provider_rows:
        teams = _teams(row.get("HomeTeam"), row.get("AwayTeam"))
        kickoff = _utc(row.get("kickoff_utc"))
        match_id = _official_id(row.get("fixture_id"))
        competition = row.get("competition")
        if all(teams) and kickoff and match_id and competition:
            references[(competition, teams)].append((kickoff, match_id))
    for row in rows:
        kickoff = _utc(row.get("kickoff_utc"))
        if not kickoff:
            continue
        teams = _teams(row.get("HomeTeam"), row.get("AwayTeam"))
        matches = {
            match_id for start, match_id in references.get((DIV_TO_FDORG.get(row.get("Div")), teams), [])
            if abs(start - kickoff) <= timedelta(minutes=5)
        }
        if len(matches) == 1:
            row["fdorg_match_id"] = matches.pop()


def context_fixture_row(card):
    return {
        "Date": f"{card.get('date_iso') or ''} {card.get('time') or ''}".strip(),
        "date_iso": card.get("date_iso"),
        "kickoff_utc": card.get("kickoff_utc"),
        "HomeTeam": card.get("home_team"),
        "AwayTeam": card.get("away_team"),
        "Div": card.get("div"),
        "sstats_game_id": card.get("sstats_game_id"),
        "sstats_event_id": card.get("sstats_event_id"),
        "fdorg_match_id": card.get("fdorg_match_id"),
    }


def _fdorg_context(payload, row, observed, kickoff):
    if not isinstance(payload, dict) or _official_id(payload.get("id")) != _official_id(row.get("fdorg_match_id")):
        return {}
    if payload.get("status") not in {"SCHEDULED", "TIMED"}:
        return {}
    provider_start = _utc(payload.get("utcDate"))
    if not provider_start or observed >= min(provider_start, kickoff) or abs(provider_start - kickoff) > timedelta(minutes=5):
        return {}
    competition = payload.get("competition") or {}
    if competition.get("code") != DIV_TO_FDORG.get(row.get("Div")):
        return {}
    home, away = (payload.get(f"{side}Team") or {} for side in _SIDES)
    if _teams(home.get("name"), away.get("name")) != _teams(row.get("HomeTeam"), row.get("AwayTeam")):
        return {}

    stamp = observed.isoformat()
    lineup = {}
    for side, team in zip(_SIDES, (home, away)):
        names = {
            str(player.get("name") or "").strip() for player in team.get("lineup") or []
            if isinstance(player, dict)
        } - {""}
        if len(names) == 11:
            lineup[side] = {
                "starting_xi": sorted(names), "confirmed": True, "source": "football-data.org",
                "formation": team.get("formation"), "timestamp": stamp,
            }
    referee_names = {
        str(ref.get("name") or "").strip() for ref in payload.get("referees") or []
        if isinstance(ref, dict) and ref.get("type") == "REFEREE"
    } - {""}
    referee = {
        "name": referee_names.pop(), "is_confirmed": True,
        "source": "football-data.org", "timestamp": stamp,
    } if len(referee_names) == 1 else {}
    if not lineup and not referee:
        return {}
    lineup.update({"is_confirmed": all(side in lineup for side in _SIDES), "timestamp": stamp})
    return {
        "lineup": lineup, "referee": referee, "provider": "football-data.org",
        "timestamp": stamp, "kickoff_at": kickoff.isoformat(),
    }


def has_match_context(context):
    lineup = context.get("lineup") or {}
    return bool(
        any((lineup.get(side) or {}).get("confirmed") for side in _SIDES)
        or (context.get("referee") or {}).get("is_confirmed")
        or context.get("predicted_lineup") or context.get("lineup_absences")
        or context.get("injuries_is_confirmed")
    )


def enrich_match_context(
    rows, sstats_key, fdorg_token, *, now, max_injury_checks=20,
    max_lineup_checks=SSTATS_CONTEXT_LINEUP_LIMIT,
):
    mapping, logs = {}, []
    started = time.monotonic()
    if sstats_key:
        try:
            mapping, logs = sstats_context_enrich(
                rows, sstats_key, date_from=now.date().isoformat(),
                date_to=max((str(row.get("date_iso") or row.get("Date") or "")[:10] for row in rows), default=""),
                now=now, max_injury_checks=max_injury_checks, max_lineup_checks=max_lineup_checks,
                timezone_offset=round(now.utcoffset().total_seconds() / 3600),
            )
        except Exception as exc:
            logs.append(f"⚠️ SStats context: {type(exc).__name__}.")
    if not fdorg_token:
        return mapping, logs

    candidates = []
    for row in rows:
        match_id = _official_id(row.get("fdorg_match_id"))
        kickoff = fixture_kickoff_local(row)
        if not match_id or not kickoff or not timedelta(0) < kickoff - now <= timedelta(minutes=90):
            continue
        key = fixture_row_key(row.get("HomeTeam"), row.get("AwayTeam"), row.get("date_iso") or row.get("Date"))
        current = mapping.get(key) or {}
        if (current.get("lineup") or {}).get("is_confirmed") and (current.get("referee") or {}).get("is_confirmed"):
            continue
        candidates.append((kickoff, match_id, row, key))
    token_tag = hashlib.sha256(fdorg_token.encode()).hexdigest()[:12]
    enriched = 0
    for kickoff, match_id, row, key in sorted(candidates, key=lambda item: item[0])[:min(4, max_lineup_checks)]:
        cache_key = f"fdorg_match_context_v1_{token_tag}_{match_id}"
        payload = cache_get(cache_key, 180)
        if payload is None:
            payload = _fdorg_get(f"matches/{match_id}", {}, fdorg_token)
            if isinstance(payload, dict):
                cache_put(cache_key, {name: payload.get(name) for name in (
                    "id", "status", "utcDate", "competition", "homeTeam", "awayTeam", "referees",
                )})
        observed = now + timedelta(seconds=time.monotonic() - started)
        try:
            fallback = _fdorg_context(payload, row, observed, kickoff)
        except (AttributeError, TypeError):
            continue
        if not fallback:
            continue
        current = mapping.get(key)
        if current:
            lineup = current["lineup"]
            for side in _SIDES:
                if not lineup[side].get("confirmed") and side in fallback["lineup"]:
                    lineup[side] = fallback["lineup"][side]
                    lineup["timestamp"] = observed.isoformat()
            lineup["is_confirmed"] = all(lineup[side].get("confirmed") for side in _SIDES)
            if not current["referee"].get("is_confirmed") and fallback["referee"]:
                current["referee"] = fallback["referee"]
            current["timestamp"] = observed.isoformat()
        else:
            mapping[key] = fallback
        enriched += 1
    if candidates:
        logs.append(f"football-data.org · резервный контекст: доступен для {enriched} из {len(candidates)} матчей перед стартом.")
    return mapping, logs
