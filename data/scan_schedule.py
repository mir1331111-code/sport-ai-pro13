"""Fetch and merge the live schedule for one scanner run."""
from dataclasses import dataclass
from datetime import timedelta

from data.fixture_time import fixture_kickoff_local
from data.sources import parse_date

from data.fixture_merge import (
    enforce_sstats_odds_only, enrich_fixture_visual_metadata, merge_fixture_sources,
)
from data.prematch_context import link_fdorg_context_ids


class ScheduleUnavailable(RuntimeError):
    """An incomplete feed cannot confirm an empty schedule."""

    def __init__(self, source_status):
        super().__init__("Incomplete schedule")
        self.source_status = dict(source_status)
        self.partial = any(s in {"ok", "partial"} for s in source_status.values())


@dataclass
class ScanSchedule:
    rows: list[dict]
    source_rows: int
    source_counts: dict[str, int]
    source_status: dict[str, str]

    def require_coverage(self, fixtures):
        configured = set(self.source_status.values()) - {"not_configured"}
        if not fixtures and configured != {"ok"}:
            raise ScheduleUnavailable(self.source_status)


def load_scan_schedule(days, logs, *, scan_now, sstats_key, fdorg_token,
                       sstats_matches, tsdb_matches, espn_matches, fdorg_matches):
    counts = dict.fromkeys(("SStats", "TheSportsDB", "ESPN", "football-data.org"), 0)
    status = dict.fromkeys(counts, "not_configured")

    def fetch(name, provider, *args, **kwargs):
        requests = []
        try:
            rows = provider(days, *args, logs, request_results=requests, **kwargs)
            if not isinstance(rows, list):
                raise ValueError("unexpected schedule type")
        except Exception as exc:
            logs.append(f"⚠️ {name}: {type(exc).__name__}.")
            status[name] = "unavailable"
            return []
        counts[name] = len(rows)
        if requests and all(requests):
            status[name] = "ok"
        elif rows or any(requests):
            status[name] = "partial"
        else:
            status[name] = "unavailable"
        return rows

    primary = (
        fetch("SStats", sstats_matches, sstats_key, force_refresh=True)
        if sstats_key else []
    )
    tsdb = fetch("TheSportsDB", tsdb_matches, scan_now=scan_now)
    espn = fetch("ESPN", espn_matches)
    fdorg = fetch("football-data.org", fdorg_matches, fdorg_token) if fdorg_token else []
    if primary:
        try:
            primary, visual = enrich_fixture_visual_metadata(primary, [*tsdb, *espn, *fdorg])
            logs.append(
                f"🖼 Дополнены метаданные SStats: {visual['fixtures_matched']}/"
                f"{visual['primary_fixtures']} матчей, {visual['assets_added']} полей."
            )
        except Exception as exc:
            logs.append(f"ℹ️ Объединение визуальных данных: {type(exc).__name__}.")

    source_rows = [*primary, *fdorg, *tsdb, *espn]
    logs.append("📡 Источники расписания: " + " · ".join(
        f"{name} {counts[name]} ({state})" for name, state in status.items()
    ))
    try:
        merged = merge_fixture_sources(source_rows)
    except Exception as exc:
        logs.append(f"⚠️ Дедупликация расписания: {type(exc).__name__}.")
        merged = source_rows
    rows = enforce_sstats_odds_only([
        row for row in merged
        if isinstance(row, dict) and row.get("HomeTeam") and row.get("AwayTeam")
    ])
    if fdorg:
        link_fdorg_context_ids(rows, fdorg)
    return ScanSchedule(rows, len(source_rows), counts, status)


def _scan_fixture_window(rows, scan_now, days):
    """Choose local calendar dates before context fetching and prediction."""
    today = scan_now.date()
    end = today + timedelta(days=days)
    timezone_name = getattr(scan_now.tzinfo, "key", None)
    counts = dict.fromkeys((
        "invalid_date", "outside_horizon", "past_kickoff",
        "unknown_same_day_kickoff", "missing_teams", "inside_horizon",
    ), 0)
    selected = []
    for row in rows:
        kickoff = fixture_kickoff_local(row, timezone_name=timezone_name)
        if kickoff is not None:
            if kickoff <= scan_now:
                counts["past_kickoff"] += 1
                continue
            match_date = kickoff.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
            kickoff_text = kickoff.strftime("%H:%M")
        else:
            match_date = parse_date(row.get("Date") or row.get("date"))
            if match_date is None:
                counts["invalid_date"] += 1
                continue
            if match_date.date() == today:
                counts["unknown_same_day_kickoff"] += 1
                continue
            kickoff_text = str(row.get("Time") or "").strip()
        if not today <= match_date.date() < end:
            counts["outside_horizon"] += 1
            continue
        if not all(str(row.get(key) or "").strip() for key in ("HomeTeam", "AwayTeam")):
            counts["missing_teams"] += 1
            continue
        row["date_iso"] = match_date.date().isoformat()
        selected.append((row, match_date, kickoff, kickoff_text))
    counts["inside_horizon"] = len(selected)
    return selected, counts
