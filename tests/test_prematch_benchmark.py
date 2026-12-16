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
from model.prematch_benchmark import evaluate_prematch_cohort, pooled_prematch_cohort, prematch_cohorts
from model.prematch_selection import verified_snapshot_line
from model.scan_ledger import ScanLedger


class PrematchBenchmarkTests(unittest.TestCase):
    kickoff = datetime(2026, 12, 5, 18, tzinfo=timezone.utc)
    picks = ("П1", "X", "П2")

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "forecasts.sqlite"

    def scan(self, stamp, *, recorded_at=None, **card_changes):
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
            [card], db_path=self.path, now=recorded_at or stamp + timedelta(minutes=1), timezone_name="UTC",
        )

    def test_scans_deduplicate_and_share_one_confirmed_score_across_windows(self):
        early = self.kickoff - timedelta(hours=4)
        late = self.kickoff - timedelta(minutes=50)
        first_group = {"status": "confirmed", "complete_lines": [
            {"bookmaker": "Named Book", "quotes": {"П1": 2.0, "X": 3.4, "П2": 4.0}},
            {"bookmaker": "Second Book", "quotes": {"П1": 2.15, "X": 3.4, "П2": 3.7}},
        ]}
        later_group = {"status": "confirmed", "complete_lines": [
            first_group["complete_lines"][0],
            {"bookmaker": "SECOND BOOK", "quotes": {"П1": 1.95, "X": 3.6, "П2": 4.1}},
            {"bookmaker": "Third Book", "quotes": {"П1": 4.2, "X": 3.4, "П2": 1.85}},
        ]}
        self.assertEqual(self.scan(early, one_x_two_diagnostics=first_group)["market_snapshots_recorded"], 1)
        self.assertEqual(self.scan(late - timedelta(minutes=10))["market_snapshots_recorded"], 1)
        self.assertEqual(self.scan(late, one_x_two_diagnostics=later_group)["market_snapshots_recorded"], 1)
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
        self.assertIsNotNone(latest["settled_at"])
        self.assertEqual(latest["consensus"]["books"], 3)
        self.assertEqual(latest["movement"]["books"], 2)
        self.assertGreater(latest["movement"]["delta"]["H"], 0)
        self.assertEqual(latest["movement"]["supporting"]["H"], 1)
        self.assertEqual(latest["division"], "E0")
        self.assertEqual(pooled_prematch_cohort(cohorts), [latest])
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

    def test_slow_scan_preserves_a_fresh_old_pair_for_benchmark_only(self):
        stamp = self.kickoff - timedelta(minutes=80)
        recorded_at = stamp + timedelta(minutes=50)
        lines = {"status": "confirmed", "complete_lines": [
            {"bookmaker": "Bet365", "quotes": {"П1": 2.0, "X": 3.4, "П2": 4.0}},
        ]}
        fields = {"one_x_two_diagnostics": lines, "bookmaker_by_pick": dict.fromkeys(self.picks, "Bet365")}
        stale = self.scan(stamp, recorded_at=recorded_at, **fields,
                          odds_provider_updated_at=(stamp - timedelta(minutes=31)).isoformat())
        self.assertEqual(stale["market_snapshots_recorded"], 0)
        accepted = self.scan(stamp, recorded_at=recorded_at, **fields,
                             odds_provider_updated_at=(stamp - timedelta(minutes=5)).isoformat())
        self.assertEqual(accepted["market_snapshots_recorded"], 1)
        row, = ForecastLedger(self.path).market_snapshot_rows()
        self.assertEqual(row["odds_received_at"], stamp.isoformat())
        self.assertEqual(row["recorded_at"], recorded_at.isoformat())
        cohort = prematch_cohorts([row], provider_time_only=True)
        self.assertEqual(len(cohort["До 2 часов"]), 1)
        self.assertIsNone(verified_snapshot_line(row))

    def test_bulk_scores_recover_backlog_by_scanner_id_without_per_match_calls(self):
        fixtures = ScanLedger(self.path)
        ledger = ForecastLedger(self.path)
        kickoff = self.kickoff
        stamp = kickoff - timedelta(hours=1)
        now = kickoff + timedelta(hours=4)
        day = kickoff.date().isoformat()
        prices = {"H": 2.0, "D": 3.4, "A": 4.0}
        probs = {"H": .75, "D": .15, "A": .10}
        fixtures.start_run("run", started_at=stamp.isoformat(), timezone_name="UTC",
                           horizon_days=1, date_from=day, date_to_inclusive=day)
        for game_id in range(1, 14):
            key = f"ind:{day}:fixture-{game_id}"
            ledger.record_prediction(
                forecast_key=key, fixture_id=key, home_team=f"Scan home {game_id}", away_team="Away",
                model_version="main-model-test", probabilities=probs, forecast_at=stamp, kickoff_at=kickoff,
            )
            fixtures.save_fixture_snapshot("run", {"fixture_id": f"sstats:{game_id}",
                                                   "forecast_fixture_id": key})
            ledger.record_market_snapshots([{
                "forecast_key": key, "bookmaker": "Book", "model_at": stamp, "odds_received_at": stamp,
                "recorded_at": stamp, "kickoff_at": kickoff, "odds": prices, "probabilities": probs,
            }])

        with patch("data.scores.find_match_score", return_value=None):
            settle_due_forecasts(db_path=self.path, now=now - timedelta(minutes=5), max_fixtures=20)
        games = [{"id": game_id, "status": 8, "homeResult": 2, "awayResult": 1,
                  "homeTeam": {"name": f"Different provider name {game_id}"}, "awayTeam": {"name": "Away"}}
                 for game_id in range(1, 13)]
        games.append({"id": 77, "status": 8, "homeResult": 4, "awayResult": 0,
                      "homeTeam": {"name": "Scan home 13"}, "awayTeam": {"name": "Away"}})
        with (
            patch("data.sstats._sstats_completed_games_for_day", return_value=games) as request,
            patch("data.scores.find_match_score") as public_lookup,
            patch("data.sstats.sstats_game_result") as individual_sstats,
        ):
            status = settle_due_forecasts(
                db_path=self.path, now=now, max_fixtures=1, sstats_api_key="key", max_sstats_days=1,
            )
        request.assert_called_once()
        public_lookup.assert_not_called()
        individual_sstats.assert_not_called()
        self.assertEqual(status["sstats_bulk_matched"], 12)
        self.assertEqual(status["forecasts_settled"], 12)
        self.assertEqual(status["eligible_fixtures_remaining"], 1)
        cohort = prematch_cohorts(ledger.market_snapshot_rows())["До 2 часов"]
        self.assertEqual(evaluate_prematch_cohort(cohort)["settled"], 12)
