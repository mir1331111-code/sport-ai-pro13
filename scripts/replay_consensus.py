"""Chronological evaluation on a copy of the pre-match ledger. No deployment or bets."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo
from storage.sqlite_session import sqlite_session

from model.consensus_selection import BASE, MIN_PROBABILITY, favorite, replay, scores
from model.forecast_ledger import ForecastLedger
from storage.remote_backup import restore_sqlite_backup_bytes


def report(rows, label):
    rows = [r for r in rows if r["result"]]
    selected = [r for r in rows if r["reason"] == "selected"]
    print(f"\n{label} · FT {len(rows)} · движение {sum(bool(r['movement']) for r in rows)} · отбор {len(selected)}")
    print("Выборка / метод / верно / точность / ROI / Brier / Brier X / Log Loss")
    for group, items, methods in (
        ("Все", rows, ("base", "calibrated", "market", "blend")),
        ("База 65%+", [r for r in rows if max(r["base"].values()) >= MIN_PROBABILITY], ("base",)),
        ("Отбор", selected, ("base", "market", "blend")),
        ("Отбор 1.50+", [r for r in selected if r["odds"][favorite(r["blend"])] >= 1.5], ("blend",)),
    ):
        for variant in methods:
            s = scores(items, variant)
            if s["n"]:
                print(f"{group} / {variant} / {s['hits']}/{s['n']} / {s['accuracy']:.2%} / {s['roi']:+.2%} / "
                      f"{s['brier']:.5f} / {s['draw_brier']:.5f} / {s['log_loss']:.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--split", type=datetime.fromisoformat, required=True, help="Local date of first evaluation decision")
    parser.add_argument("--timezone", default="UTC")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "copy.db"
        if args.database.suffix == ".gz":
            restore_sqlite_backup_bytes(args.database.read_bytes(), copy)
        else:
            with sqlite_session(args.database.resolve().as_uri() + "?mode=ro", uri=True) as src, sqlite_session(copy) as dst:
                src.backup(dst)
        ledger = ForecastLedger(copy)
        rows = replay(ledger.rows(model_version=BASE), ledger.market_snapshot_rows(model_version=BASE),
                      now=datetime.now(timezone.utc))
    cutoff = args.split.replace(tzinfo=ZoneInfo(args.timezone))
    report(rows, "Весь архив")
    report([r for r in rows if r["recorded"] < cutoff], "До границы")
    report([r for r in rows if r["recorded"] >= cutoff], "После границы")


if __name__ == "__main__":
    main()
