import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ui.tabs.scanner import _failed_scan_state, _scan_snapshot_metadata


class ScanUIRecoveryTests(unittest.TestCase):
    def test_failure_before_first_card_preserves_previous_snapshot(self):
        previous = {
            "cards": [{"fixture_id": "previous"}],
            "scan_meta": {"status": "completed", "scan_run_id": "previous"},
            "report": ["previous diagnostics"],
            "bank": 70,
        }
        state = _failed_scan_state(
            previous, "scan failed", run={"scan_run_id": "failed"},
            recovered_cards=[], logs=["new diagnostics"], days=2,
        )
        self.assertEqual(state["cards"], previous["cards"])
        self.assertEqual(state["scan_meta"], previous["scan_meta"])
        self.assertEqual(state["report"], previous["report"])
        self.assertEqual(state["bank"], 70)
        self.assertEqual(state["scan_failure"], {"message": "scan failed", "recovered_cards": 0})
        self.assertNotIn("scan_failure", previous)

    def test_partial_failure_uses_new_cards_and_diagnostics_without_touching_portfolio(self):
        recovered = [{"fixture_id": "new"}]
        state = _failed_scan_state(
            {"report": ["old log"], "bets": [{"id": 1}], "bank": 70},
            "scan failed", run={"scan_run_id": "new", "date_from": "2026-12-05"},
            recovered_cards=recovered, logs=["new log"], days=3,
        )
        self.assertEqual(state["cards"], recovered)
        self.assertEqual(state["report"], ["new log", "scan failed"])
        self.assertEqual(state["scan_meta"]["status"], "failed")
        self.assertTrue(state["scan_meta"]["partial_run"])
        self.assertEqual(state["scan_meta"]["scan_run_id"], "new")
        self.assertEqual(state["scan_meta"]["horizon_days"], 3)
        self.assertEqual(state["scan_meta"]["forecast_cards"], 1)
        self.assertEqual(state["scan_failure"]["recovered_cards"], 1)
        self.assertEqual(state["bets"], [{"id": 1}])
        self.assertEqual(state["bank"], 70)

    def test_archive_restoration_distinguishes_running_and_completed_scans(self):
        for status in ("running", "failed", "completed"):
            with self.subTest(status=status):
                meta = _scan_snapshot_metadata({"status": status, "scan_run_id": "a"}, 2)
                self.assertEqual(meta["status"], status)
                self.assertEqual(meta["partial_run"], status != "completed")
                self.assertEqual(meta["forecast_cards"], 2)

    def test_dashboard_offers_exactly_one_refresh_button_for_empty_or_stale_schedule(self):
        for cards in ([], [{"fixture_id": "old", "kickoff_utc": "2020-01-01T15:00:00Z"}]):
            with self.subTest(cards=cards):
                app = AppTest.from_string(
                    "import streamlit as st\nfrom ui.tabs.dashboard import render\nrender()"
                )
                app.session_state["data"] = {"cards": cards}
                app.run()
                self.assertFalse(app.exception)
                actions = [button for button in app.button
                           if (button.key or "").startswith("dashboard_start_fresh_schedule_scan")]
                self.assertEqual(len(actions), 1)
                actions[0].click().run()
                self.assertFalse(app.exception)
                self.assertTrue(app.session_state["_scanner_autostart_next"])

    def test_failed_scan_is_visible_after_rerun_and_does_not_claim_recovery(self):
        previous = [{"fixture_id": "old", "kickoff_utc": "2020-01-01T15:00:00Z"}]
        app = AppTest.from_string(
            "from ui.tabs.scanner import render\nrender(.65, .25, 9)"
        )
        app.session_state["data"] = {"cards": previous, "scan_meta": {"status": "completed"}}
        app.session_state["_scanner_autostart_next"] = True
        with patch("ui.tabs.scanner.ScanLedger") as ledger, \
                patch("ui.tabs.scanner.usage.set_local_data", return_value=True):
            ledger.return_value.runs.return_value = []
            ledger.return_value.start_run.side_effect = RuntimeError("internal provider details")
            app.run()
            self.assertFalse(app.exception)
            ledger.return_value.start_run.assert_called_once()
        self.assertEqual([card["fixture_id"] for card in app.session_state["data"]["cards"]], ["old"])
        self.assertFalse(app.session_state["_scan_in_progress"])
        self.assertTrue(any("Сканирование прервано: RuntimeError" in error.value for error in app.error))
        self.assertTrue(any("Показан предыдущий набор" in info.value for info in app.info))


if __name__ == "__main__":
    unittest.main()
