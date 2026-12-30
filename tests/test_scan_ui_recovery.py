import sqlite3
from contextlib import closing
import tempfile
from pathlib import Path
import unittest
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from ui.tabs.scanner import _failed_scan_state, _scan_fixture_window, _scan_snapshot_metadata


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

    def test_dashboard_recovers_stale_schedule_and_only_scans_on_click(self):
        from ui.tabs import dashboard
        now = datetime.now(timezone.utc)
        cards = [{"fixture_id": str(i), "kickoff_utc": "2020-01-01T15:00:00Z"} for i in range(376)]
        matches = [
            {"kickoff_utc": (now + timedelta(minutes=offset)).isoformat(),
             "HomeTeam": home, "AwayTeam": "Away", "League": "League"}
            for offset, home in ((-1, "Expired"), (60, "Next"))
        ]
        app = AppTest.from_string("from ui.tabs.dashboard import render\nrender()")
        app.session_state["data"] = {"cards": cards}
        with patch.object(dashboard, "load_scan_schedule_snapshot", return_value=None), \
                patch.object(dashboard, "_public_schedule", return_value=(matches, True)):
            app.run(timeout=15)
            self.assertFalse(app.exception)
            self.assertTrue(any("376" in item.value for item in app.info))
            self.assertEqual(list(app.dataframe[0].value["Матч"]), ["Next — Away"])
            self.assertNotIn("Прогноз", app.dataframe[0].value)
            self.assertNotIn("_scanner_autostart_next", app.session_state)
            app.button(key="mc_scan_now").click().run()
            self.assertTrue(app.session_state["_scanner_autostart_next"])
            self.assertEqual(app.session_state["_pending_terminal_navigation_v16"], "🏟 Сканер матчей")
            self.assertEqual(app.session_state["data"]["cards"], cards)

    def test_no_fixtures_distinguishes_empty_from_offline(self):
        from ui.tabs import dashboard
        for ok in (True, False):
            with self.subTest(ok=ok), patch.object(dashboard, "load_scan_schedule_snapshot", return_value=None), \
                    patch.object(dashboard, "_public_schedule", return_value=([], ok)):
                app = AppTest.from_string("from ui.tabs.dashboard import render\nrender()")
                app.session_state["data"] = {"cards": []}
                app.run(timeout=15)
                self.assertFalse(app.exception)
                self.assertFalse(app.dataframe)
                self.assertEqual(bool(app.warning), not ok)
                self.assertFalse(app.button(key="mc_scan_now").disabled)

    def test_schedule_preview_prefers_local_fixtures_and_never_promotes_a_generic_prior(self):
        from ui.tabs import dashboard
        now = datetime.now(timezone.utc)
        later = (now + timedelta(hours=1)).isoformat()
        cards = [dict(fixture_id="a", kickoff_utc=later, match="A vs B",
                      model_support_status="prior_only", p1=.42, px=.29, p2=.29)]
        self.assertFalse(dashboard._focus_fixtures(cards, now))
        snapshot = {"fixtures": [{"kickoff": later, "home": "C", "away": "D", "league": "E0"}]}
        with patch.object(dashboard, "_public_schedule") as api, \
                patch.object(dashboard, "load_scan_schedule_snapshot", return_value=snapshot):
            self.assertEqual(dashboard._preview_schedule(cards, now)[0][0][1], "A — B")
            self.assertEqual(dashboard._preview_schedule([], now)[0][0][1], "C — D")
            api.assert_not_called()

    def test_scanner_calendar_window_includes_day_seven_but_not_day_eight(self):
        now = datetime(2026, 12, 5, 12, tzinfo=ZoneInfo("Asia/Yekaterinburg"))
        rows = [
            {"HomeTeam": f"day-{day}", "AwayTeam": "Away", "kickoff_utc":
                (now + timedelta(days=day, hours=1)).isoformat()}
            for day in range(-1, 8)
        ]
        for days, expected in ((1, ["day-0"]), (7, [f"day-{day}" for day in range(7)])):
            window, counts = _scan_fixture_window(rows, now, days)
            self.assertEqual([item[0]["HomeTeam"] for item in window], expected)
            self.assertEqual(counts["inside_horizon"], days)
            self.assertEqual(counts["past_kickoff"], 1)
            self.assertEqual(counts["outside_horizon"], 8 - days)
            self.assertEqual(window[-1][0]["date_iso"], (now.date() + timedelta(days=days - 1)).isoformat())

    def test_dashboard_displays_forecasts_and_prices_without_match_context(self):
        from ui.tabs import dashboard

        now = datetime(2026, 12, 5, 18, tzinfo=ZoneInfo("Asia/Yekaterinburg"))
        kickoff = (now + timedelta(hours=1)).isoformat()
        prices = {
            "market_odds": {"П1": 1.90, "X": 3.40, "П2": 4.10},
            "odds_source": "sstats",
            "bookmaker_by_pick": {pick: "Pinnacle" for pick in ("П1", "X", "П2")},
        }
        app = AppTest.from_string("from ui.tabs.dashboard import render\nrender()")
        app.session_state["data"] = {"cards": [
            {"fixture_id": "today", "kickoff_utc": kickoff, "match_ru": "Хозяева — Гости",
             "p1": .70, "px": .15, "p2": .15, "model_support_status": "team_supported", **prices},
            {"fixture_id": "market-only", "kickoff_utc": kickoff, "match_ru": "Клуб A — Клуб B", **prices},
        ]}
        with patch.object(dashboard, "datetime", wraps=datetime) as clock:
            clock.now.return_value = now
            app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.button)
            markup = "".join(el.proto.body for el in app.get("html"))
            self.assertIn("70.0%", markup)
            self.assertIn("Коэф. 1.90", markup)
            self.assertIn("Нет подтверждения", markup)
            table = app.dataframe[0]
            self.assertEqual(list(table.value["Матч"]), ["Хозяева — Гости", "Клуб A — Клуб B"])
            self.assertAlmostEqual(table.value.iloc[0]["П1"], .70)
            table_key = table.proto.id.rsplit("-", 1)[-1]
            app.session_state[table_key] = {"selection": {"rows": [1], "columns": [], "cells": []}}
            app.run()
            self.assertFalse(app.exception)
            markup = "".join(el.proto.body for el in app.get("html"))
            self.assertIn("Оценка по рынку", markup)
            self.assertNotIn("Модельный прогноз", markup)
            self.assertEqual(app.session_state["mc_selected_fixture"], "market-only")

    def test_dashboard_today_excludes_started_matches_and_uses_the_local_date(self):
        now = datetime(2026, 12, 12, 21, tzinfo=ZoneInfo("Asia/Yekaterinburg"))
        app = AppTest.from_string("from ui.tabs.dashboard import render\nrender()")
        app.session_state["data"] = {"cards": [
            {"fixture_id": name, "match_ru": name, "p1": .60, "px": .25, "p2": .15,
             "kickoff_utc": (now + timedelta(hours=hours)).astimezone(timezone.utc).isoformat()}
            for name, hours in (("Уже начался", -1), ("Сегодня вечером", 1), ("Завтра ночью", 4))
        ]}
        with patch("ui.tabs.dashboard.datetime", wraps=datetime) as clock:
            clock.now.return_value = now
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value["Матч"].tolist(), ["Сегодня вечером"])
            app.button_group(key="mc_match_filter").set_value("Все").run()
            self.assertEqual(app.dataframe[0].value["Матч"].tolist(), ["Сегодня вечером", "Завтра ночью"])
            app.button_group(key="mc_match_filter").set_value("Сегодня").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value["Матч"].tolist(), ["Сегодня вечером"])
            app.button_group(key="mc_match_filter").set_value("Завтра").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value["Матч"].tolist(), ["Завтра ночью"])

    def test_scanner_slider_horizon_is_used_for_schedule_context_and_prediction(self):
        from ui.tabs import scanner

        now = datetime(2026, 12, 5, 12, tzinfo=ZoneInfo("Europe/Moscow"))
        rows = [
            {"HomeTeam": f"Home {day}", "AwayTeam": f"Away {day}", "League": "Test",
             "Div": "E0", "kickoff_utc": kickoff.isoformat()}
            for day, kickoff in enumerate([
                now.replace(hour=23, minute=59, second=59, microsecond=999999),
                now + timedelta(days=6),
                now + timedelta(days=7),
            ])
        ]
        for days, expected, refresh in (
            (1, ["Home 0"], False),
            (7, ["Home 0", "Home 1"], False),
            (7, ["Home 0", "Home 1"], True),
        ):
            with self.subTest(days=days, refresh=refresh):
                app = AppTest.from_string("from ui.tabs.scanner import render\nrender(.65, .25, 9)")
                app.session_state["data"] = {"cards": [{"fixture_id": "previous"}]}
                engine = Mock(trained_n=0)
                engine.predict.side_effect = ValueError("synthetic fixture has no model data")
                with (
                    patch.object(scanner, "datetime", wraps=datetime) as clock,
                    patch.object(scanner, "app_timezone", return_value=now.tzinfo),
                    patch.object(scanner, "ScanLedger") as ledger,
                    patch.object(scanner, "_runtime_secret", side_effect=lambda _, key, *a: "mock" if key == "SSTATS_API_KEY" else ""),
                    patch.object(scanner, "sstats_upcoming_matches", return_value=rows) as schedule,
                    patch.object(scanner, "enrich_match_context", return_value=({}, [])) as enrich,
                    patch.object(scanner, "tsdb_matches", return_value=[]) as tsdb,
                    patch.object(scanner, "espn_matches", return_value=[]),
                    patch.object(scanner, "sstats_historical_matches_for_fixtures", return_value=[]) as history,
                    patch.object(scanner, "_load_engine", return_value=engine) as load_engine,
                    patch.object(scanner, "ForecastLedger"),
                    patch.object(scanner, "ContextStore"),
                    patch("storage.remote_backup.backup_database_to_gist", return_value={"ok": True}),
                    patch.object(scanner.usage, "set_local_data", return_value=True),
                ):
                    clock.now.return_value = now
                    ledger.return_value.runs.return_value = []
                    ledger.return_value.record_run.return_value = {"fixtures": 0, "forecasts": 0, "decisions": 0}
                    ledger.return_value.get_run.return_value = None
                    ledger.return_value.cards_for_run.return_value = []
                    app.run()
                    slider = app.slider(key="scanner_horizon_days_v6")
                    self.assertEqual((slider.min, slider.max), (1, 7))
                    slider.set_value(days)
                    if refresh:
                        app.button(key="scanner_team_history_refresh").click().run()
                    next(b for b in app.button if b.label == "⚡ Запустить сканирование").click().run()
                    self.assertFalse(app.exception)
                    self.assertEqual(schedule.call_args.args[0], days)
                    self.assertEqual(tsdb.call_args.kwargs["scan_now"], now)
                    self.assertEqual(load_engine.call_args.kwargs["refresh_history"], refresh)
                    self.assertFalse(load_engine.call_args.kwargs["run_market_validation"])
                    if refresh:
                        history.assert_called_once()
                        self.assertTrue(history.call_args.kwargs["force_refresh"])
                    else:
                        history.assert_not_called()
                    self.assertEqual(ledger.return_value.start_run.call_args.kwargs["horizon_days"], days)
                    self.assertEqual([row["HomeTeam"] for row in enrich.call_args.args[0]], expected)
                    self.assertEqual([call.args[0] for call in engine.predict.call_args_list], expected)
                    self.assertEqual(app.session_state["data"]["scan_meta"]["status"], "completed")
                    scan_meta = app.session_state["data"]["scan_meta"]
                    start = datetime.fromisoformat(scan_meta["date_from"]).date()
                    end = datetime.fromisoformat(scan_meta["date_to_inclusive"]).date()
                    self.assertEqual((end - start).days + 1, days)

    def test_current_schedule_remains_visible_when_training_fails(self):
        from storage import sqlite_store
        from ui.tabs import scanner

        now = datetime(2026, 12, 5, 19, 45, tzinfo=ZoneInfo("Asia/Yekaterinburg"))
        app = AppTest.from_string("from ui.tabs.scanner import render\nrender(.65, .25, 9)")
        app.session_state["data"] = {
            "cards": [{"fixture_id": "old"}],
            "scan_meta": {"status": "completed", "scan_run_id": "old"},
        }
        app.session_state["_scanner_autostart_next"] = True
        fixture = {
            "HomeTeam": "Current Home", "AwayTeam": "Current Away", "Div": "E0",
            "League": "Example League", "kickoff_utc": (now + timedelta(hours=1)).isoformat(),
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "scan.sqlite")
            with closing(sqlite3.connect(db_path)) as conn, conn:
                conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
            with (
                patch.object(scanner, "DB_FILE", db_path),
                patch("ui.tabs.scan_controls.DB_FILE", db_path),
                patch("ui.tabs.scan_controls.datetime", wraps=datetime) as controls_clock,
                patch("ui.tabs.scan_helpers.datetime", controls_clock),
                patch.object(sqlite_store, "DB_FILE", db_path),
                patch.object(scanner, "datetime", wraps=datetime) as clock,
                patch.object(scanner, "app_timezone", return_value=now.tzinfo),
                patch.object(scanner, "_runtime_secret", return_value=""),
                patch.object(scanner, "tsdb_matches", return_value=[]),
                patch.object(scanner, "espn_matches", return_value=[fixture]),
                patch.object(scanner, "_load_engine", side_effect=RuntimeError("training failed")),
                patch.object(scanner.usage, "set_local_data", return_value=True),
            ):
                clock.now.return_value = now
                controls_clock.now.return_value = now
                app.run()
                self.assertFalse(app.exception)
                self.assertTrue(any("Расписание · сегодня 1" in item.label for item in app.expander))
                self.assertEqual(app.dataframe[0].value.iloc[0]["Матч"], "Current Home — Current Away")
                self.assertEqual(app.session_state["data"]["scan_meta"]["scan_run_id"], "old")
                self.assertTrue(any("Сканирование прервано" in item.value for item in app.error))

    def test_total_schedule_outage_retains_last_successful_cards(self):
        from ui.tabs import scanner

        previous = [{"fixture_id": "previous"}]
        app = AppTest.from_string("from ui.tabs.scanner import render\nrender(.65, .25, 9)")
        app.session_state["data"] = {
            "cards": previous, "scan_meta": {"status": "completed", "scan_run_id": "previous"},
        }
        app.session_state["_scanner_autostart_next"] = True
        with (
            patch.object(scanner, "ScanLedger") as ledger,
            patch.object(scanner, "_runtime_secret", return_value=""),
            patch.object(scanner, "tsdb_matches", side_effect=TimeoutError()),
            patch.object(scanner, "espn_matches", side_effect=TimeoutError()),
            patch.object(scanner, "_load_engine") as engine,
            patch.object(scanner.usage, "set_local_data", return_value=True),
        ):
            ledger.return_value.cards_for_run.return_value = []
            ledger.return_value.runs.return_value = []
            app.run()
        self.assertFalse(app.exception)
        self.assertEqual([card["fixture_id"] for card in app.session_state["data"]["cards"]], ["previous"])
        self.assertEqual(app.session_state["data"]["scan_meta"]["scan_run_id"], "previous")
        self.assertTrue(any("Источники расписания недоступны" in error.value for error in app.error))
        ledger.return_value.mark_run_failed.assert_called_once()
        ledger.return_value.record_run.assert_not_called()
        engine.assert_not_called()

    def test_failed_scan_is_visible_after_rerun_and_does_not_claim_recovery(self):
        previous = [{"fixture_id": "old", "kickoff_utc": "2020-01-01T15:00:00Z"}]
        app = AppTest.from_string(
            "from ui.tabs.scanner import render\nrender(.65, .25, 9)"
        )
        app.session_state["data"] = {"cards": previous, "scan_meta": {"status": "completed"}}
        app.session_state["_scanner_autostart_next"] = True
        with patch("ui.tabs.scan_controls.ScanLedger") as ledger, \
                patch("ui.tabs.scanner.ScanLedger", ledger), \
                patch("ui.tabs.scanner.usage.set_local_data", return_value=True):
            ledger.return_value.runs.return_value = []
            ledger.return_value.start_run.side_effect = RuntimeError("internal provider details")
            app.run()
            self.assertFalse(app.exception)
            ledger.return_value.start_run.assert_called_once()
        self.assertEqual([card["fixture_id"] for card in app.session_state["data"]["cards"]], ["old"])
        self.assertFalse(app.session_state["_scan_in_progress"])
        self.assertTrue(any("Сканирование прервано: RuntimeError" in error.value for error in app.error))
        self.assertTrue(any("Предыдущий скан сохранён в архиве" in info.value for info in app.info))
        self.assertEqual(app.metric[0].label, "Предстоящие с прогнозом")
        self.assertEqual(app.metric[0].value, "0")


if __name__ == "__main__":
    unittest.main()
