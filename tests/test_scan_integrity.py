"""End-to-end guards for scan publication, display history and fresh prices."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from model.audit_export import build_audit_export
from model.audit_restore import restore_audit_export_bytes
from model.display_audit import board_rows, record_board, compare_board
from betting.market_consensus import fresh_quote

from streamlit.testing.v1 import AppTest
from model.forecast_ledger import ForecastLedger, MarketForecastLedger
from model.independent_forecasts import record_scan_forecasts
from model.prematch_refresh import _quote_fields
from model.scan_ledger import ScanLedger
from storage import sqlite_store, usage
from storage.scan_state import publish_scan_results
from ui.tabs import dashboard, scanner


def empty_schedule(*args, request_results, **kwargs):
    request_results.append(True)
    return []


def quotes(prices, stamp):
    lines = [{"bookmaker": "Bet365", "quotes": prices}]
    return _quote_fields(prices, dict.fromkeys(prices, "Bet365"),
                         {"status": "confirmed", "complete_lines": lines},
                         stamp.isoformat(), stamp.isoformat())


class SportAudit(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.old = self.now - timedelta(hours=2)
        self.future = self.now + timedelta(minutes=40)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = str(Path(temp.name) / "check.sqlite")
        for module, key, value in (
            (scanner, "DB_FILE", self.db), (sqlite_store, "DB_FILE", self.db),
            (usage, "LOCAL_FILE", self.db + ".json"), (usage, "_gist_write", Mock()),
            (sqlite_store, "SQLITE_BOOT_OK", False), (sqlite_store, "_WAL_INITIALIZED_PATH", ""),
        ):
            self.enterContext(patch.object(module, key, value))
        self.assertTrue(sqlite_store.db_init(), sqlite_store.SQLITE_BOOT_ERROR)
        self.bet = dict(fixture_id="x", match="ABC vs DEF", market="1X2", pick="П1",
                        odds=1.85, prob=.655, odds_received_at=self.old.isoformat(),
                        kickoff_utc=self.future.isoformat(), date_iso=self.future.date().isoformat())
        self.previous = {"cards": [{"fixture_id": "previous", "kickoff_utc": self.future.isoformat()}],
                         "scan_meta": {"status": "completed", "scan_run_id": "previous"}}

    def test_refreshed_value(self):
        """При новой цене ниже порога 1,70 прежний EV должен исчезнуть."""
        card = {
            **self.bet, **quotes({"П1": 1.85, "X": 3.50, "П2": 4.50}, self.old),
            "home_team": "ABC", "away_team": "DEF", "p1": .86, "px": .09, "p2": .05,
            "div": "E0", "model_support_status": "team_supported", "model_forecast_at": self.old.isoformat(),
            "context_quality": {"strong_value_eligible": True}, "winner_market_validation": True,
            "winner_market_validation_report": {"n": 520},
            "independent_features": {"home_home_sample": 14, "away_away_sample": 12},
            "best_by_market": {"winner": {
                "best": ("1X2", "П1", 1.85, .21, .655, 10.),
                "verdict": {"real_odds": True, "value_passed": True, "is_bet": True,
                            "prob": .655, "ev": .21, "edge": .14, "stake": 10.},
            }},
        }
        updates = {"x": {"kickoff": self.future, "rank": (self.now, self.now), "model_at": self.old,
                         "fields": quotes({"П1": 1.40, "X": 4.90, "П2": 8.00}, self.now)}}
        fixtures = dashboard._focus_fixtures([card], self.now, updates)
        signals = dashboard._board_value_signals(fixtures, self.now)
        shown = {k: dashboard._preferred_board_forecast(v, self.now) for k, v in fixtures.items()}
        row, = dashboard._board_rows(shown, signals, self.now)
        self.assertEqual(row["Коэф."], 1.40)
        self.assertIsNone(row["Value"], row)

    def test_late_write(self):
        """Общая и дневная точность должны исключать позднюю запись."""
        start = self.now - timedelta(hours=3)
        card = dict(date_iso=start.date().isoformat(), kickoff_utc=start.isoformat(),
                    match="Home vs Away", div="E0", model_support_status="team_supported",
                    p1=.7, px=.2, p2=.1, model_forecast_at=(start - timedelta(minutes=2)).isoformat())
        record_scan_forecasts([card], db_path=self.db)
        ledger = ForecastLedger(self.db)
        for row in ledger.rows():
            ledger.settle(row["forecast_key"], "H", home_score=1, away_score=0)
        rows = ledger.rows()
        daily = dashboard._daily_model_accuracy(rows, datetime.now(timezone.utc))
        self.assertEqual((dashboard._forecast_metrics(rows)["n"], sum(n for _, n in daily.values())), (0, 0))

    def test_old_quote(self):
        """Не добавлять виртуальную ставку по двухчасовой котировке без обновления."""
        _, placed = sqlite_store.add_portfolio_bets({"bank": 1000, "bets": []}, [self.bet], event="scan")
        self.assertEqual(len(placed), 0)

    def test_outage_in_an_old_tab_preserves_new_scan_from_another_tab(self):
        current = {"cards": [{"fixture_id": "new"}], "scan_meta": {"scan_run_id": "new"}}
        self.assertTrue(usage.set_local_data(current))
        stale = {**self.previous, "scan_failure": {"status": "partial"}}
        saved = usage.set_local_data(stale, schedule_failure_only=True)
        self.assertEqual(saved["data"]["scan_meta"], current["scan_meta"])
        self.assertEqual(sqlite_store.load_app_state()["data"]["cards"], current["cards"])
        self.assertEqual(saved["data"]["scan_failure"], stale["scan_failure"])

    def test_partial_schedule(self):
        """Пустой ответ резервного источника при двух тайм-аутах не должен стирать карточки."""
        self.assertTrue(usage.set_local_data(self.previous))
        app = AppTest.from_string("from ui.tabs.scanner import render; render(.65, .25, 9)")
        app.session_state["data"] = self.previous
        app.session_state["_scanner_autostart_next"] = True
        with (
            patch.object(scanner, "_runtime_secret", side_effect=lambda _, key, *a: "mock" if key == "SSTATS_API_KEY" else ""),
            patch.object(scanner, "sstats_upcoming_matches", side_effect=TimeoutError()),
            patch.object(scanner, "tsdb_matches", side_effect=empty_schedule),
            patch.object(scanner, "espn_matches", side_effect=TimeoutError()),
            patch.object(scanner, "enrich_match_context", return_value=({}, [])),
            patch.object(scanner, "_load_engine", return_value=Mock(trained_n=0)),
            patch("storage.remote_backup.backup_database_to_gist", return_value={"ok": True}),
            patch.object(scanner, "ContextStore"),
        ):
            app.run(timeout=20)
        self.assertFalse(app.exception)
        saved = sqlite_store.load_app_state()["data"]
        self.assertEqual([card["fixture_id"] for card in saved["cards"]], ["previous"])
        self.assertEqual(saved["scan_failure"]["status"], "partial")
        self.assertEqual(ScanLedger(self.db).latest_run()["status"], "partial")

    def test_publish_failure(self):
        """При сбое записи состояния журнал не должен заявлять об успешной публикации."""
        self.assertTrue(usage.set_local_data(self.previous))
        ledger = ScanLedger(self.db)
        data = {"report": [], "scan_meta": {"horizon_days": 1, "scan_run_id": "new"},
                "cards": [{"fixture_id": "x", "match": "Home vs Away"}], "funnel": {}}
        with patch.object(usage, "set_local_data", return_value=False):
            try:
                publish_scan_results(ledger, "new", data, timezone_name="UTC")
            except RuntimeError as err:
                ledger.mark_run_failed("new", str(err))
        active = sqlite_store.load_app_state()["data"]["scan_meta"]["scan_run_id"]
        self.assertEqual(active, "previous")
        self.assertNotEqual((ledger.get_run("new") or {}).get("status"), "completed")
        publish_scan_results(ledger, "new", data, timezone_name="UTC")
        self.assertEqual(ledger.get_run("new")["status"], "completed")
        self.assertEqual(sqlite_store.load_app_state()["data"]["scan_meta"]["scan_run_id"], "new")

    def test_expiry_and_provider_time(self):
        self.assertTrue(fresh_quote(self.now - timedelta(minutes=30), self.now))
        self.assertFalse(fresh_quote(self.now - timedelta(minutes=31), self.now))
        self.assertFalse(fresh_quote(self.now, self.now, self.old))
        self.assertFalse(fresh_quote(self.now, self.now, self.future))
        self.assertFalse(fresh_quote(self.now.replace(tzinfo=None), self.now))

    def test_display_replays_first_prediction_on_shared_timed_line(self):
        card = {
            "match": "Arsenal vs Liverpool", "date_iso": self.future.date().isoformat(),
            "kickoff_utc": self.future.isoformat(), "model_forecast_at": self.now.isoformat(),
            "div": "E0", "model_support_status": "team_supported", "p1": .20, "px": .20, "p2": .60,
            **quotes({"П1": 1.85, "X": 3.50, "П2": 4.50}, self.now),
        }
        record_scan_forecasts([card], db_path=self.db)
        ledger = ForecastLedger(self.db)
        at = self.now + timedelta(seconds=5)
        fixtures = dashboard._focus_fixtures([card], at)
        shown = {k: dashboard._preferred_board_forecast(v, at) for k, v in fixtures.items()}
        for fixture in shown.values():
            fixture["form_v1"] = {"H": .80, "D": .10, "A": .10}
        self.assertEqual(record_board(ledger, shown, now=at), 1)
        self.assertEqual(record_board(ledger, shown, now=at), 0)
        self.assertEqual(record_board(ledger, fixtures, now=at + timedelta(minutes=1)), 1)
        self.assertEqual(record_board(ledger, fixtures, now=self.future), 0)
        self.assertEqual(len(board_rows(ledger)), 2)
        names = ["base", "display", "market"]
        self.assertEqual(compare_board(ledger, names)[0]["n"], 0)
        end = self.future + timedelta(hours=2)
        ledger.settle(card["main_forecast_key"], "H", home_score=2, away_score=1, settled_at=end)
        base, display, market = compare_board(ledger, names, now=end)
        self.assertEqual([r["accuracy"] for r in (base, display, market)], [0., 1., 1.])
        self.assertAlmostEqual(base["roi"], -1.)
        self.assertAlmostEqual(display["roi"], .85)
        self.assertEqual(display["n"], 1)
        form, mix = compare_board(ledger, ["form_v1", "form_mix_v1"], now=end)
        self.assertEqual(form["accuracy"], 1.)
        self.assertAlmostEqual(mix["brier"], .50**2 + .15**2 + .35**2)
        archive = build_audit_export({"forecasts": ledger.rows(), "board_forecasts": board_rows(ledger)})
        target = self.db + ".restore"
        restored = restore_audit_export_bytes(archive, target)
        self.assertEqual(restored["board_forecasts"], 2)
        self.assertEqual(compare_board(ForecastLedger(target), names, now=end), [base, display, market])
        self.assertEqual(compare_board(ledger, names + ["ai"], now=end)[0]["n"], 0)

    def test_first_form_view_after_release_never_replaces_original_display(self):
        card = {
            "match": "Arsenal vs Liverpool", "date_iso": self.future.date().isoformat(),
            "kickoff_utc": self.future.isoformat(), "model_forecast_at": self.now.isoformat(),
            "div": "E0", "model_support_status": "team_supported", "p1": .20, "px": .20, "p2": .60,
        }
        record_scan_forecasts([card], db_path=self.db)
        ledger = ForecastLedger(self.db)
        at = self.now + timedelta(seconds=5)
        fixtures = dashboard._focus_fixtures([card], at)
        self.assertEqual(record_board(ledger, fixtures, now=at), 1)
        fixture = next(iter(fixtures.values()))
        fixture.update(form_v1={"H": .18, "D": .22, "A": .60},
                       forecast={"П1": .70, "X": .10, "П2": .20})
        first = at + timedelta(minutes=1)
        self.assertEqual(record_board(ledger, fixtures, now=first), 1)
        fixture.update(form_v1={"H": .80, "D": .10, "A": .10},
                       forecast={"П1": .20, "X": .20, "П2": .60})
        self.assertEqual(record_board(ledger, fixtures, now=first + timedelta(minutes=1)), 1)
        names = ["display", "form_v1", "form_mix_v1"]
        self.assertEqual(compare_board(ledger, names, now=at)[0]["observed"], 0)
        pending = compare_board(ledger, names, now=first)[0]
        self.assertEqual((pending["observed"], pending["n"]), (1, 0))
        end = self.future + timedelta(hours=2)
        ledger.settle(card["main_forecast_key"], "H", home_score=2, away_score=1, settled_at=end)
        scores = compare_board(ledger, names, now=end)
        self.assertEqual([r["accuracy"] for r in scores], [1., 0., 0.])
        self.assertEqual(compare_board(ledger, ["display"], now=end)[0]["accuracy"], 0.)
        self.assertEqual(compare_board(ledger, names + ["market"], now=end)[0]["observed"], 0)

    def test_legacy_and_late_results_excluded_from_all_time_and_daily_accuracy(self):
        start = self.now - timedelta(hours=4)
        row = dict(fixture_id="a", kickoff_at=start.isoformat(), forecast_at=(start-timedelta(hours=1)).isoformat(),
                   created_at=(start-timedelta(minutes=40)).isoformat(), timing_verified=True,
                   result="H", home_score=1, away_score=0, settled_at=self.now.isoformat(),
                   probabilities={"H": .75, "D": .15, "A": .10})
        rows = [row, row, dict(row, fixture_id="b", timing_verified=False),
                dict(row, fixture_id="c", created_at=self.now.isoformat()),
                dict(row, fixture_id="d", settled_at=self.future.isoformat())]
        self.assertEqual(dashboard._forecast_metrics(rows, now=self.now)["n"], 1)
        self.assertEqual(sum(n for _, n in dashboard._daily_model_accuracy(rows, self.now).values()), 1)

    def test_market_metrics_require_fresh_receipt_and_timely_entry(self):
        ledger = MarketForecastLedger(self.db)
        for key, receipt, kickoff in (
            ("valid", self.now, self.future),
            ("stale", self.old, self.future),
            ("late", self.old, self.old + timedelta(minutes=10)),
        ):
            ledger.record_recommendation(
                forecast_key=key, fixture_id=key, home_team="A", away_team="B", model_version="v1",
                market="1X2", selection="П1", probability=.6, entry_odds=1.85,
                forecast_at=self.old if key == "late" else self.now,
                odds_received_at=receipt, kickoff_at=kickoff,
            )
        report = ledger.metrics(verified_only=True)
        self.assertEqual(report["unverified_rows_excluded"], 2)
        self.assertEqual(report["overall"]["pending"], 1)
        self.assertEqual(ledger.metrics()["raw_rows"], 3)

    def test_live_batch_rechecks_kickoff_at_write_time(self):
        ledger = ForecastLedger(self.db)
        early = dict(fixture_id="a", forecast_key="a", kickoff_at=self.future,
                     forecast_at=self.now, timing_verified=True, home_team="A", away_team="B",
                     model_version="test", probabilities={"H": .5, "D": .3, "A": .2})
        late = dict(early, fixture_id="b", forecast_key="b", kickoff_at=self.now, forecast_at=self.old)
        self.assertEqual(len(ledger.record_predictions_batch([early, late], live=True)), 1)
        self.assertEqual([row["fixture_id"] for row in ledger.rows()], ["a"])
