import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from betting.market_math import PRODUCTION_MODEL_WEIGHT
from model.audit_export import build_audit_export
from model.audit_restore import restore_audit_export_bytes
from model.forecast_ledger import ForecastLedger
from model.independent_forecasts import record_scan_forecasts, settle_due_forecasts
from model.prematch_benchmark import evaluate_prematch_cohort, prematch_cohorts


class PrematchBenchmarkTests(unittest.TestCase):
    kickoff = datetime(2026, 12, 5, 18, tzinfo=timezone.utc)
    picks = ("П1", "X", "П2")

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "forecasts.sqlite"

    def scan(self, stamp, **card_changes):
        card = {
            "match": "Home FC vs Away FC", "div": "E0", "league": "Premier League",
            "date_iso": "2026-12-05", "kickoff_utc": self.kickoff.isoformat(),
            "model_forecast_at": stamp.isoformat(),
            "raw_model_probabilities": {"H": .75, "D": .15, "A": .10},
            "market_odds": {"П1": 2.0, "X": 3.4, "П2": 4.0},
            "odds_source": "sstats", "one_x_two_diagnostics": {"status": "confirmed"},
            "bookmaker_by_pick": dict.fromkeys(self.picks, "Named Book"),
            "odds_received_at_by_pick": dict.fromkeys(self.picks, stamp.isoformat()),
            **card_changes,
        }
        return record_scan_forecasts(
            [card], db_path=self.path, now=stamp + timedelta(minutes=1), timezone_name="UTC",
        )

    def test_scans_deduplicate_and_share_one_confirmed_score_across_windows(self):
        early = self.kickoff - timedelta(hours=4)
        late = self.kickoff - timedelta(minutes=50)
        self.assertEqual(self.scan(early)["market_snapshots_recorded"], 1)
        self.assertEqual(self.scan(late - timedelta(minutes=10))["market_snapshots_recorded"], 1)
        self.assertEqual(self.scan(late)["market_snapshots_recorded"], 1)
        self.assertEqual(self.scan(late, market_odds={"П1": 2.1, "X": 3.4, "П2": 4.0})[
            "market_snapshots_recorded"], 0)
        ledger = ForecastLedger(self.path)
        self.assertEqual(len(ledger.rows()), 1)
        before = evaluate_prematch_cohort(prematch_cohorts(ledger.market_snapshot_rows())["До 2 часов"])
        self.assertEqual((before["observed"], before["settled"]), (1, 0))

        with patch("data.scores.find_match_score", return_value={
            "home": 2, "away": 0, "status": "FT", "source": "test",
        }) as lookup:
            settle_due_forecasts(db_path=self.path, now=self.kickoff + timedelta(hours=3), timezone_name="UTC")
            lookup.assert_called_once()
        rows = ledger.market_snapshot_rows()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["home_score"] == 2 for row in rows))
        cohorts = prematch_cohorts(rows)
        self.assertEqual(len(cohorts["От 2 до 6 часов"]), 1)
        latest, = cohorts["До 2 часов"]
        self.assertEqual(latest["model_at"], late.isoformat())
        self.assertAlmostEqual(latest["market"]["H"], .5 / (.5 + 1 / 3.4 + .25))
        report = evaluate_prematch_cohort([latest])
        self.assertEqual((report["settled"], report["matchdays"]), (1, 1))
        self.assertLess(report["scores"][PRODUCTION_MODEL_WEIGHT]["log_loss"], report["scores"][0.0]["log_loss"])
        self.assertIsNone(report["reliability"][0]["observed"])

        restored = self.path.with_name("restored.sqlite")
        payload = build_audit_export({"forecasts": ledger.rows(), "forecast_market_snapshots": rows})
        restore_audit_export_bytes(payload, restored)
        self.assertEqual(ForecastLedger(restored).market_snapshot_rows(), rows)

    def test_only_confirmed_prematch_lines_are_observed(self):
        stamp = self.kickoff - timedelta(hours=3)
        invalid_lines = (
            {"bookmaker_by_pick": {"П1": "Named Book", "X": "Other Book", "П2": "Named Book"}},
            {"odds_received_at_by_pick": {"П1": stamp.isoformat(), "X": stamp.isoformat()}},
            {"odds_received_at_by_pick": dict.fromkeys(self.picks, (stamp - timedelta(minutes=31)).isoformat())},
            {"odds_received_at_by_pick": dict.fromkeys(self.picks, (stamp + timedelta(minutes=2)).isoformat())},
            {"odds_received_at_by_pick": dict.fromkeys(self.picks, stamp.replace(tzinfo=None).isoformat())},
            {"odds_source": "unverified"},
        )
        for changes in invalid_lines:
            with self.subTest(changes=changes):
                self.assertEqual(self.scan(stamp, **changes)["market_snapshots_recorded"], 0)
        result = self.scan(self.kickoff - timedelta(minutes=1))
        self.assertEqual(result["market_snapshots_recorded"], 0)
        self.assertEqual(ForecastLedger(self.path).market_snapshot_rows(), [])
