"""Publish the scanner's durable run and its Dashboard snapshot."""
from storage import usage


def publish_scan_results(ledger, run_id: str, data: dict, *, timezone_name: str) -> dict:
    logs = data["report"]
    links = ledger.record_run(
        run_id,
        metadata={**data["scan_meta"], "timezone_name": timezone_name, "funnel": data["funnel"]},
        cards=data["cards"],
        report=logs,
    )
    logs.append(
        f"🔗 Реестр сканирования: {links['fixtures']} матчей, "
        f"{links['forecasts']} связей с прогнозами, {links['decisions']} решений по рынкам."
    )
    if not usage.set_local_data(data):
        raise RuntimeError("scan state persistence failed")
    return usage.latest_portfolio(data)
