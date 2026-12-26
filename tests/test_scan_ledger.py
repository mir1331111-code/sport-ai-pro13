import tempfile
import unittest
from pathlib import Path

from model.forecast_ledger import ForecastLedger
from model.independent_forecasts import _sstats_fixture_ids
from model.scan_ledger import ScanLedger


class ScanLedgerTests(unittest.TestCase):
    def test_recover_idle_scans_preserves_recent_activity_and_partial_cards(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = ScanLedger(Path(directory) / "scan.sqlite")
            for key in ("empty", "partial", "active"):
                ledger.start_run(key, started_at="2026-12-01T10:00:00Z",
                                 timezone_name="UTC", horizon_days=1,
                                 date_from="2026-12-01", date_to_inclusive="2026-12-01")
            card = {"fixture_id": "game", "match": "Home vs Away"}
            ledger.save_fixture_snapshot("partial", card, saved_at="2026-12-01T10:01:00Z")
            ledger.save_fixture_snapshot("active", card, saved_at="2026-12-01T17:01:00Z")
            self.assertEqual(ledger.finish_interrupted(inactive_before="2026-12-01T17:00:00Z"), 2)
            self.assertEqual(ledger.get_run("empty")["status"], "failed")
            self.assertEqual(ledger.get_run("partial")["status"], "partial")
            self.assertEqual(len(ledger.cards_for_run("partial")), 1)
            self.assertEqual(ledger.get_run("active")["status"], "running")
            self.assertEqual(ledger.finish_interrupted(run_id="active"), 1)
            self.assertEqual(ledger.finish_interrupted(run_id="active"), 0)

    def test_completed_scans_rotate_by_completion_and_keep_result_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.sqlite"
            ledger, forecasts = ScanLedger(path), ForecastLedger(path)
            forecasts.record_prediction(
                forecast_key="old-forecast", fixture_id="old-fixture", model_version="test",
                home_team="Home", away_team="Away", probabilities={"H": .55, "D": .25, "A": .20},
                forecast_at="2026-11-02T12:00:00Z",
                scan_run_id="old",
            )
            forecasts.settle("old-forecast", "H", home_score=2, away_score=1)
            card = {
                "fixture_id": "old-fixture", "provider_fixture_id": "sstats:42",
                "main_forecast_key": "old-forecast",
            }

            def finish(run_id, day):
                ledger.record_run(run_id, metadata={
                    "horizon_days": 1, "scan_started_at": "2026-11-01T10:00:00Z",
                    "scan_completed_at": f"2026-11-{day:02d}T12:00:00Z", "forecast_cards": 1,
                }, cards=[card], report=["details"])

            finish("old", 2)
            for day in range(3, 12):
                finish(f"run-{day}", day)
            self.assertEqual(len(ledger.recoverable_runs()), 10)
            self.assertTrue(ledger.cards_for_run("old"))

            ledger.start_run("partial", started_at="2026-11-12T13:00:00Z",
                             timezone_name="UTC", horizon_days=1,
                             date_from="2026-11-12", date_to_inclusive="2026-11-12")
            ledger.save_fixture_snapshot("partial", card)
            ledger.mark_run_failed("partial", "interrupted")
            finish("new", 12)
            finish("old", 13)  # A retry cannot reintroduce an evicted scan.
            ledger.mark_run_failed("new", "dashboard publishing interrupted")
            self.assertEqual(ledger.get_run("new")["status"], "completed")
            self.assertEqual(ledger.get_run("old")["forecast_cards"], 1)
            self.assertEqual(ledger.get_run("old")["report"], [])
            self.assertFalse(ledger.cards_for_run("old"))
            self.assertFalse(ledger.decisions("old"))
            self.assertTrue(ledger.cards_for_run("partial"))
            self.assertEqual(len([r for r in ledger.recoverable_runs() if r["status"] == "completed"]), 10)
            self.assertEqual(_sstats_fixture_ids(path)["old-fixture"], "42")
            self.assertEqual(ledger.forecast_links("old")[0]["forecast_key"], "old-forecast")
            saved = forecasts.rows(settled_only=True)[0]
            self.assertEqual((saved["result"], saved["home_score"], saved["away_score"]), ("H", 2, 1))

    def test_fixture_snapshots_survive_an_interrupted_scan_and_are_recoverable(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ledger = ScanLedger(tmp.name + "/scan.sqlite")
        run_id = "run-interrupted"
        ledger.start_run(
            run_id,
            started_at="2026-11-27T10:00:00+00:00",
            timezone_name="Europe/Helsinki",
            horizon_days=3,
            date_from="2026-11-27",
            date_to_inclusive="2026-11-29",
        )
        first = {
            "fixture_id": "sstats:101",
            "forecast_fixture_id": "ind:2026-11-28:first",
            "match": "Home FC vs Away FC",
            "match_ru": "Home — Away",
            "league": "Test League",
            "kickoff_utc": "2026-11-28T16:00:00Z",
            "p1": 0.61,
        }
        second = {
            "fixture_id": "sstats:102",
            "forecast_fixture_id": "ind:2026-11-28:second",
            "match": "Other FC vs Third FC",
            "match_ru": "Other — Third",
            "league": "Test League",
            "kickoff_utc": "2026-11-28T18:00:00Z",
            "p1": 0.58,
        }
        ledger.save_fixture_snapshot(run_id, first)
        ledger.save_fixture_snapshot(run_id, second)
        # The second write enriches the same fixture rather than creating a duplicate.
        ledger.save_fixture_snapshot(run_id, {**first, "deep_analysis": {"summary": "saved AI"}})
        ledger.mark_run_failed(run_id, "simulated interrupted scan")

        recovered = ledger.latest_cards(prefer_completed=True)
        self.assertEqual(len(recovered), 2)
        self.assertEqual(
            next(card for card in recovered if card["forecast_fixture_id"] == first["forecast_fixture_id"])
            ["deep_analysis"]["summary"],
            "saved AI",
        )
        runs = ledger.runs(limit=5)
        self.assertEqual(runs[0]["scan_run_id"], run_id)
        self.assertEqual(runs[0]["status"], "failed")
        self.assertEqual(runs[0]["saved_card_count"], 2)

    def test_get_run_does_not_depend_on_recent_archive_page(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = ScanLedger(directory + "/scan.sqlite")
            for run_id, date in (("old", "2026-11-26"), ("new", "2026-11-27")):
                ledger.start_run(
                    run_id, started_at=date + "T10:00:00Z",
                    timezone_name="UTC", horizon_days=1,
                    date_from=date, date_to_inclusive=date,
                )
            ledger.save_fixture_snapshot("old", {"fixture_id": "f123"})
            ledger.mark_run_failed("old", "interrupted")
            self.assertEqual(ledger.runs(limit=1)[0]["scan_run_id"], "new")
            self.assertEqual(ledger.get_run("old")["status"], "failed")
            self.assertEqual(ledger.get_run("old")["saved_card_count"], 1)
            self.assertIsNone(ledger.get_run("missing"))

    def test_completed_scan_prefers_complete_snapshot_over_newer_partial_run(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ledger = ScanLedger(tmp.name + "/scan.sqlite")
        older = "run-complete"
        newer = "run-partial"
        for run_id, stamp in ((older, "2026-11-26T10:00:00+00:00"),
                              (newer, "2026-11-27T10:00:00+00:00")):
            ledger.start_run(
                run_id, started_at=stamp, timezone_name="Europe/Helsinki",
                horizon_days=1, date_from="2026-11-26", date_to_inclusive="2026-11-26",
            )
            card = {
                "fixture_id": run_id,
                "forecast_fixture_id": run_id,
                "match": f"{run_id} Home vs Away",
                "p1": 0.60,
            }
            if run_id == older:
                ledger.record_run(
                    run_id,
                    metadata={
                        "scan_started_at": stamp,
                        "scan_completed_at": stamp,
                        "horizon_days": 1,
                        "date_from": "2026-11-26",
                        "date_to_inclusive": "2026-11-26",
                        "source_rows": 1,
                        "unique_fixtures": 1,
                        "analysed_matches": 1,
                        "forecast_cards": 1,
                    },
                    cards=[card],
                )
            else:
                ledger.save_fixture_snapshot(run_id, card)
        ledger.mark_run_failed(newer, "interrupted")
        result = ledger.latest_cards(prefer_completed=True)
        self.assertEqual(result[0]["forecast_fixture_id"], older)

    def test_one_scan_links_fixtures_forecasts_and_market_decisions(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ledger = ScanLedger(tmp.name + "/scan.sqlite")
        run_id = "run-2026-11-23-001"
        card = {
            "fixture_id": "ind:2026-11-24:abc",
            "forecast_fixture_id": "ind:2026-11-24:abc",
            "provider_fixture_id": "sstats:12345",
            "scan_run_id": run_id,
            "match": "Home FC vs Away FC",
            "match_ru": "Home FC — Away FC",
            "league": "Premier League",
            "date_iso": "2026-11-24",
            "time": "18:00",
            "kickoff_utc": "2026-11-24T17:00:00Z",
            "model_support_status": "team_supported",
            "p1": .55, "px": .25, "p2": .20,
            "lam_h": 1.2, "lam_a": 1.1, "over": .52, "btts": .48,
            "games": 10,
            "independent_features": {
                "home_home_sample": 10,
                "away_away_sample": 10,
            },
            "main_forecast_key": "main-key",
            "ai_forecast_key": "ai-key",
            "market_forecast_keys": {
                "winner": "market-winner-key",
                "goals": "market-goals-key",
            },
            "market_odds": {"П1": 2.1, "X": 3.4, "П2": 4.0},
            "best_by_market": {},
        }
        result = ledger.record_run(
            run_id,
            metadata={
                "scan_started_at": "2026-11-23T09:00:00+01:00",
                "scan_completed_at": "2026-11-23T09:02:00+01:00",
                "timezone_name": "Europe/Paris",
                "horizon_days": 1,
                "date_from": "2026-11-23",
                "date_to_inclusive": "2026-11-23",
                "source_rows": 3,
                "unique_fixtures": 1,
                "analysed_matches": 1,
                "forecast_cards": 1,
                "source_counts": {"SStats": 1, "ESPN": 2},
                "funnel": {"team_supported": 1},
            },
            cards=[card],
            report=["test scan"],
        )
        self.assertEqual(result, {"fixtures": 1, "forecasts": 4, "decisions": 5})
        latest = ledger.latest_run()
        self.assertEqual(latest["scan_run_id"], run_id)
        self.assertEqual(latest["horizon_days"], 1)
        self.assertEqual(latest["source_counts"], {"SStats": 1, "ESPN": 2})
        self.assertEqual(len(ledger.forecast_links(run_id)), 4)
        decisions = ledger.decisions(run_id)
        self.assertEqual(len(decisions), 5)
        self.assertEqual({item["market_family"] for item in decisions},
                         {"winner", "goals", "btts", "corners", "cards"})
        self.assertTrue(all(isinstance(item["gates"], list) for item in decisions))
        quality = ledger.quality_rows(run_id)
        self.assertEqual(len(quality), 1)
        self.assertEqual(quality[0]["quality"]["match"], "Home FC — Away FC")
        api_check = next(
            item for item in quality[0]["quality"]["checks"]
            if item["name"] == "API-Football"
        )
        self.assertEqual(api_check["state"], "not_configured")


if __name__ == "__main__":
    unittest.main()
