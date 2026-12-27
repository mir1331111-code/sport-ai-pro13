"""Publish the scanner's durable run and its Dashboard snapshot."""
import json
from datetime import datetime

from storage import sqlite_store, usage


SCHEDULE_KEY = "latest_scanner_schedule"


def save_scan_schedule(run_id, fetched_at, fixtures):
    """Save the live fixture feed independently of model training and forecasts."""
    snapshot = {
        "run_id": run_id,
        "fetched_at": fetched_at.isoformat(),
        "fixtures": [{
            "kickoff": kickoff.isoformat(),
            "home": row["HomeTeam"],
            "div": row.get("Div") or "",
            "away": row["AwayTeam"],
            "league": row.get("League") or row.get("Div") or "",
        } for row, _, kickoff, _ in fixtures if kickoff is not None],
    }
    sqlite_store.set_meta(SCHEDULE_KEY, json.dumps(snapshot, ensure_ascii=False))
    return snapshot


def load_scan_schedule_snapshot():
    raw = sqlite_store.get_meta(SCHEDULE_KEY)
    return json.loads(raw) if raw else None


def schedule_preview_rows(snapshot, *, now):
    """Keep only eligible future kickoffs from the most recent schedule."""
    if not snapshot:
        return []
    items = []
    for row in snapshot["fixtures"]:
        kickoff = datetime.fromisoformat(row["kickoff"]).astimezone(now.tzinfo)
        if kickoff > now:
            items.append((kickoff, row))
    return sorted(items, key=lambda item: item[0])


def publish_scan_results(ledger, run_id: str, data: dict, *, timezone_name: str) -> dict:
    """Commit the run index, cards and active snapshot together, then mirror."""
    snapshot = None

    def publish(conn, links):
        nonlocal snapshot
        data["report"].append(
            f"🔗 Реестр сканирования: {links['fixtures']} матчей, "
            f"{links['forecasts']} связей с прогнозами, {links['decisions']} решений по рынкам."
        )
        snapshot = usage.set_local_data(data, transaction=conn)
        if not snapshot:
            raise RuntimeError("scan state persistence failed")

    ledger.record_run(
        run_id,
        metadata={**data["scan_meta"], "timezone_name": timezone_name, "funnel": data["funnel"]},
        cards=data["cards"], report=data["report"], before_commit=publish,
    )
    if snapshot:
        try:
            usage._mirror_app_state(snapshot)
        except Exception as exc:
            usage.log.warning("Scan committed, mirror failed (%s).", type(exc).__name__)
        return snapshot["data"]
    return data
