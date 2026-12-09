"""Fetch and merge the live schedule for one scanner run."""
from dataclasses import dataclass

from data.fixture_merge import (
    enforce_sstats_odds_only, enrich_fixture_visual_metadata, merge_fixture_sources,
)
from data.prematch_context import link_fdorg_context_ids


class ScheduleUnavailable(RuntimeError):
    """No provider confirmed an empty schedule for the requested window."""


@dataclass
class ScanSchedule:
    rows: list[dict]
    source_rows: int
    source_counts: dict[str, int]
    source_status: dict[str, str]


def load_scan_schedule(days, logs, *, sstats_key, fdorg_token,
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
    tsdb = fetch("TheSportsDB", tsdb_matches)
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
