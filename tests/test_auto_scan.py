from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from data.scan_schedule import ScanSchedule
from model.scan_ledger import ScanLedger
from storage import maintenance, sqlite_store, usage
from ui import auto_scan, scan_runtime, selection_report
from ui.tabs import scanner


class ScheduledScanTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = str(Path(temp.name) / "scan.db")
        for module, attr, value in (
            (auto_scan, "DB_FILE", self.path), (scanner, "DB_FILE", self.path),
            (sqlite_store, "DB_FILE", self.path), (sqlite_store, "SQLITE_BOOT_OK", False),
            (sqlite_store, "_WAL_INITIALIZED_PATH", ""), (usage, "LOCAL_FILE", self.path + ".json"),
            (usage, "_gist_write", Mock()),
        ):
            self.enterContext(patch.object(module, attr, value))
        self.assertTrue(sqlite_store.db_init())
        self.now = datetime.now(timezone.utc)
        self.worker = auto_scan.Scheduler({"sstats_api_key_input": "test"})

    def test_only_completed_published_snapshot_has_timestamp(self):
        meta = {"scan_completed_at": self.now.isoformat(), "status": "completed"}
        self.assertEqual(auto_scan._published(meta, self.now), self.now)
        for override in ({"partial_run": True}, {"status": "failed"}, {"scan_completed_at": "bad"},
                         {"scan_completed_at": (self.now + timedelta(hours=1)).isoformat()}):
            self.assertIsNone(auto_scan._published({**meta, **override}, self.now))

    def test_deadline_restart_and_manual_lock(self):
        ScanLedger(self.path).record_run("manual", metadata={
            "scan_started_at": self.now.isoformat(), "scan_completed_at": self.now.isoformat(),
            "horizon_days": 3}, cards=[])
        work = Mock(return_value=True)
        self.worker.tick(self.now + timedelta(hours=5, minutes=59), work)
        due = self.now + timedelta(hours=6)
        with maintenance.scan_lock:
            self.worker.tick(due, work)
        work.assert_not_called()
        self.worker.tick(due, work)
        work.assert_called_once()

    def test_retry_backoff_and_no_widget_fallback(self):
        work = Mock(return_value=False)
        self.worker.tick(self.now, work)
        self.worker.tick(self.now + timedelta(minutes=29), work)
        work.assert_called_once()
        self.worker.tick(self.now + timedelta(minutes=31), work)
        self.assertEqual(work.call_count, 2)
        with scan_runtime.background({}, self.worker.settings):
            self.assertEqual(scanner._runtime_secret("sstats_api_key_input", "SSTATS_API_KEY"), "test")
            self.assertEqual(scanner._runtime_secret("fdorg_token_input", "SSTATS_API_KEY"), "")
        self.assertFalse(scan_runtime.scheduled())

    def test_full_scheduled_scan_publishes_without_ui_and_preserves_bank(self):
        usage.set_local_data({"cards": [], "bank": 321, "bets": [], "meta": {}})
        with (
            patch.object(auto_scan.user_datasets, "load_user_dataset", return_value=[]),
            patch.object(scanner, "load_scan_schedule", return_value=ScanSchedule([], 0, {}, {"SStats": "ok"})),
            patch.object(scanner, "enrich_match_context", return_value=({}, [])),
            patch.object(scanner, "_load_engine", return_value=Mock(trained_n=10)),
            patch.object(scanner, "latest_league_dates", return_value={}),
            patch.object(scanner, "comparison_models", return_value=(None, None)),
            patch.object(scanner, "_checkpoint_scan"),
            patch.object(scanner, "st") as streamlit,
            patch("ui.tabs.scan_analysis._provider_api_key") as llm,
        ):
            self.worker.tick(self.now)
            self.assertFalse(streamlit.mock_calls)
            llm.assert_not_called()
        self.assertEqual(self.worker.status[0], "waiting", ScanLedger(self.path).latest_run())
        data = sqlite_store.load_app_state()["data"]
        self.assertEqual(data["bank"], 321)
        self.assertTrue(data["scan_meta"]["automatic"])
        self.assertEqual(data["scan_meta"]["horizon_days"], 3)
        work = Mock()
        auto_scan.Scheduler(self.worker.settings).tick(self.now + timedelta(minutes=5), work)
        work.assert_not_called()

    def test_confidence_filter_uses_first_saved_pick_and_exact_kickoff(self):
        kickoff = self.now + timedelta(hours=2)
        fixtures = {"k": {"card": {"fixture_id": "x"}, "kickoff": kickoff, "market_only": True}}
        row = dict(fixture_id="x", timing_verified=True, kickoff_at=kickoff.isoformat(),
                   forecast_at=(self.now - timedelta(minutes=3)).isoformat(),
                   created_at=(self.now - timedelta(minutes=2)).isoformat(),
                   probabilities={"H": .65, "D": .15, "A": .20})
        def group(rows):
            return selection_report.confident_forecasts(fixtures, rows, self.now)
        self.assertEqual(group([row])["k"]["forecast"]["П1"], .65)
        later = dict(row, created_at=self.now.isoformat())
        self.assertFalse(group([later, dict(row, probabilities={"H": .55, "D": .25, "A": .20})]))
        self.assertFalse(group([dict(row, timing_verified=False)]))
        self.assertFalse(group([dict(row, kickoff_at=(kickoff + timedelta(minutes=1)).isoformat())]))


class ExternalCheckTests(unittest.TestCase):
    def test_job_waits_for_due_work_and_reports_failure(self):
        now = datetime.now(timezone.utc)
        worker = Mock()
        with patch.object(sqlite_store, "SQLITE_BOOT_OK", True):
            for state, due, expected in (
                ("waiting", None, "pending"), ("waiting", now, "pending"),
                ("running", None, "pending"), ("error", now + auto_scan.RETRY, "failed"),
                ("waiting", now + auto_scan.INTERVAL, "ready"),
            ):
                worker.status = state, due, None
                self.assertEqual(auto_scan.scheduler_health(worker, now), expected)

    def test_prices_require_recent_successful_cycle(self):
        from model import trial_prices
        now = datetime.now(timezone.utc)
        worker = Mock(status="idle", last=now)
        with patch.dict(trial_prices._collectors, {"test": worker}):
            self.assertEqual(trial_prices.cycle_health("test", now), "ready")
            self.assertEqual(trial_prices.cycle_health("test", now + timedelta(minutes=3)), "pending")
            worker.status = "HTTP 429"
            self.assertEqual(trial_prices.cycle_health("test", now), "failed")
