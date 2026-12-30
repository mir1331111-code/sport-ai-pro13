"""Regression cases for the recovered source-only patch."""
import ast
import copy
import csv
import gzip
import io
import pickle
from datetime import datetime
from pathlib import Path

import tempfile
from textwrap import dedent
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

from config import APP_VERSION
from model.engine import Engine
from model.historical_match_stats import HistoricalMatchStats
from model.incremental import record_training_manifest
from model.scan_ledger import ScanLedger
from model.training import prepare_completed_training_rows, train_engine_chronologically
from ui.scanner_engine import _read_engine_cache, _write_engine_cache
from ui.tabs.dashboard import _best_board_price_ok
from ui.tabs.scanner import _historical_rows_csv


class RecoveryRegressions(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)

    def test_cache_streaming_compatible_and_rejects_bad_trailer(self):
        tmp_path = self.tmp_path
        p = tmp_path / "cache.pkl.gz"
        envelope = {"fp": APP_VERSION, "cache_key": "test", "engine": {"value": list(range(100))}}
        p.write_bytes(gzip.compress(pickle.dumps(envelope)))
        assert _read_engine_cache(p) == envelope
        _write_engine_cache(str(p), "test", envelope["engine"])
        assert pickle.loads(gzip.decompress(p.read_bytes())) == envelope
        p.write_bytes(p.read_bytes()[:-3])
        with self.assertRaises((EOFError, gzip.BadGzipFile)):
            _read_engine_cache(str(p))
        assert not list(tmp_path.glob("*.tmp"))


    def test_training_releases_owned_rows_without_changing_model(self):
        history = {"E0": [[{"Date": "01/01/2024", "HomeTeam": "A", "AwayTeam": "B", "FTHG": 1, "FTAG": 0},
                          {"Date": "02/01/2024", "HomeTeam": "B", "AwayTeam": "A", "FTHG": 0, "FTAG": 2}]]}
        private = copy.deepcopy(history)
        rows, _ = prepare_completed_training_rows(history, ["E0"])
        owned, _ = prepare_completed_training_rows(private, ["E0"], copy_source_rows=False)
        assert rows[0]["row"] is not history["E0"][0][0]
        assert owned[0]["row"] is private["E0"][0][0]
        a, b = [Engine(matrix_n=8, temporal_weighting=False, league_rho_fitting=False) for _ in range(2)]
        record_training_manifest(a, rows)
        record_training_manifest(b, owned)
        assert a._incremental_manifest == b._incremental_manifest and a.comparison_rows == b.comparison_rows
        sa, sb = HistoricalMatchStats(), HistoricalMatchStats()
        progress = []
        first = train_engine_chronologically(a, sa, rows)
        second = train_engine_chronologically(b, sb, owned, release_processed=True,
                                              on_progress=lambda n, t: progress.append(owned[:n] == [None] * n))
        assert first == second and all(progress) and not owned and len(rows) == 2
        assert sa.trained_matches == sb.trained_matches
        pa = a.predict("A", "B", "E0", match_date=datetime(2024, 1, 3))
        pb = b.predict("A", "B", "E0", match_date=datetime(2024, 1, 3))
        assert all(pa[k] == pb[k] for k in ("p1", "x", "p2", "over", "btts"))


    def test_history_export_real_bom_and_cyrillic_roundtrip(self):
        rows = [{"HomeTeam": "Динамо", "comment": "x,\ny"}]
        result = _historical_rows_csv(rows)
        assert result.startswith(b"\xef\xbb\xbf")
        assert list(csv.DictReader(io.StringIO(result.decode("utf-8-sig")))) == rows


    def test_best_floor_for_exact_displayed_outcome(self):
        for price, fresh, provider, wanted in [
            (1.0, True, "sstats", False), (1.35, True, "sstats", False),
            (1.49, True, "sstats", False), (1.5, True, "sstats", True),
            (1.75, False, "sstats", False), (1.75, True, "unknown", False),
            (float("nan"), True, "sstats", False),
        ]:
            with self.subTest(price=price, fresh=fresh, provider=provider):
                fixture = {"forecast": {"П1": .7, "X": .15, "П2": .15},
                           "quotes": {"П1": {"odds": price, "source": provider}, "X": {"odds": 5, "source": "sstats"}},
                           "fresh_quote_picks": {"П1", "X"} if fresh else {"X"}}
                assert _best_board_price_ok(fixture) is wanted

    def test_attempts_include_empty_runs_in_actual_time_order(self):
        tmp_path = self.tmp_path
        ledger = ScanLedger(tmp_path / "scan.sqlite")
        for run_id, stamp in (("earlier", "2026-12-27T18:00:00+05:00"), ("later", "2026-12-27T14:00:00Z")):
            ledger.start_run(run_id, started_at=stamp, timezone_name="UTC", horizon_days=3,
                             date_from="2026-12-27", date_to_inclusive="2026-12-29")
        ledger.mark_run_failed("earlier", "test")
        attempts = ledger.recent_attempts()
        assert [r["scan_run_id"] for r in attempts] == ["later", "earlier"]
        assert attempts[0]["status"] == "running" and attempts[1]["status"] == "failed"
        assert all(r["saved_card_count"] == 0 for r in attempts)
        assert not ledger.recoverable_runs()


    def test_inline_maintenance_completion_preserves_button_click(self):
        source = Path("App.py").read_text()
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == "_maintenance_status")
        fragment = ast.unparse(function)
        prep = """
    import streamlit as st
    from functools import partial
    from types import SimpleNamespace
    class Job:
        def start(self, *args, **kwargs): pass
        def status(self): return {"state":"current" if st.session_state.get("clicked",False) else "running"}
    maintenance = SimpleNamespace(backup=Job(),forecasts=Job(),portfolio=Job())
    def _start_checks(force=False): return True
    def backup_database_to_gist(*args): pass
    DB_FILE = "unused"
    """
        post = """
    _maintenance_status()
    def clicked(): st.session_state["clicked"] = True
    if st.button("Scan", on_click=clicked): st.session_state["launches"] = st.session_state.get("launches",0)+1
    st.write(st.session_state.get("launches",0))
    """
        app = AppTest.from_string(dedent(prep) + "\n" + fragment + "\n" + dedent(post)).run()
        assert not app.exception
        app.button[0].click().run()
        assert not app.exception and app.session_state["launches"] == 1
        app.run()
        assert app.session_state["launches"] == 1


    def test_metadata_does_not_decode_and_hash_check_still_applies(self):
        tmp_path = self.tmp_path
        from storage import user_datasets as ds
        p = str(tmp_path / "import.sqlite")
        rows = [{"Date": "2024-01-01", "Div": "E0", "HomeTeam": "А", "AwayTeam": "Б", "FTHG": 1, "FTAG": 0}]
        name = "custom_historical_match_rows"
        receipt = ds.save_user_dataset(name, rows, db_path=p)
        with patch.object(ds, "decode_sqlite_json", side_effect=AssertionError("metadata read decoded rows")):
            assert ds.user_dataset_metadata(name, db_path=p)["sha256"] == receipt["sha256"]
        assert ds.load_user_dataset(name, db_path=p) == rows
        ds.merge_user_dataset(name, [{**rows[0], "FTHG": 3}], db_path=p)
        assert ds.load_user_dataset(name, db_path=p) == rows


    def test_scanner_does_not_load_large_archive_on_idle_or_occupied_lock(self):
        tmp_path = self.tmp_path
        from unittest.mock import patch
        from ui.tabs import scanner
        app = AppTest.from_string("from ui.tabs.scanner import render\nrender(.65,.25,9)")
        app.session_state["data"] = {"cards": [], "scan_meta": {"status": "completed"}}
        with (
            patch.object(scanner, "DB_FILE", str(tmp_path / "scan.sqlite")),
            patch.object(scanner.user_datasets, "user_dataset_metadata", return_value={"row_count": 188652}),
            patch.object(scanner.user_datasets, "load_user_dataset", side_effect=AssertionError("unexpected archive load")) as load,
            patch.object(scanner.maintenance, "scan_lock") as lock,
            patch("ui.tabs.scan_controls.load_scan_schedule_snapshot", return_value=None),
            patch.object(scanner, "_run_scan") as run,
        ):
            lock.acquire.return_value = False
            app.run()
            assert not app.exception
            app.session_state["_scanner_autostart_next"] = True
            app.run()
            assert not app.exception
            load.assert_not_called()
            run.assert_not_called()


    def test_best_view_excludes_low_and_stale_price_keeps_agreement_and_regular_view(self):
        from datetime import timedelta, timezone
        from unittest.mock import patch
        from ui.tabs import dashboard
        now = datetime.now(timezone.utc)
        def card(identifier, price, minutes=1):
            stamp = (now - timedelta(minutes=minutes)).isoformat()
            prices = {"П1": price, "X": 4.0, "П2": 5.0}
            return {
                "fixture_id": identifier, "home_team": identifier, "away_team": "Away",
                "match": identifier + " vs Away", "div": "TEST",
                "kickoff_utc": (now + timedelta(hours=2)).isoformat(),
                "p1": .7, "px": .2, "p2": .1, "games": 40,
                "model_support_status": "team_supported", "model_matrix_n": 12,
                "model_forecast_at": stamp, "joint_poisson_forecast": {"H": .66, "D": .22, "A": .12},
                "market_odds": prices, "market_odds_source_by_pick": dict.fromkeys(prices, "sstats"),
                "bookmaker_by_pick": dict.fromkeys(prices, "test"),
                "odds_received_at_by_pick": dict.fromkeys(prices, stamp),
            }
        cards = [card("Low", 1.35), card("Good", 1.75), card("Stale", 2.0, 60)]
        fixtures = dashboard._focus_fixtures(cards, now)
        with patch.object(dashboard, "_board_value_signals", return_value={}), \
             patch.object(dashboard, "_render_live_match"), patch.object(dashboard, "record_board"):
            app = AppTest.from_string(
                dedent("""
    import streamlit as st
    from ui.tabs.dashboard import _render_schedule
    _render_schedule(st.session_state.fixtures, [], st.session_state.now, None, best_only=st.session_state.best)
    """)
            )
            app.session_state["fixtures"] = fixtures
            app.session_state["now"] = now
            app.session_state["best"] = True
            app.run()
            assert not app.exception
            assert app.button_group(key="mc_best_filter").value == "Согласие 65%+"
            assert len(app.dataframe[0].value) == 1
            assert "Good" in str(app.dataframe[0].value["Матч"].iloc[0])
            assert all("70%" not in x and "75%" not in x for x in app.button_group(key="mc_best_filter").options)
            app.session_state["best"] = False
            app.run()
            assert not app.exception
            assert len(app.dataframe[0].value) == 3


    def test_best_empty_never_shows_unpriced_form_schedule(self):
        from unittest.mock import patch
        from ui.tabs import dashboard
        app = AppTest.from_string("from ui.tabs.dashboard import render\nrender(best_only=True)")
        app.session_state["data"] = {"cards": []}
        with patch.object(dashboard, "_focus_fixtures", return_value={}), \
             patch.object(dashboard, "_form_preview") as form, \
             patch.object(dashboard, "_schedule_preview") as schedule:
            app.run()
            assert not app.exception
            form.assert_not_called()
            schedule.assert_not_called()
            assert any("Пока нет текущих проверенных прогнозов" in info.value for info in app.info)


    def test_iter_dataset_full_validation_and_digest_race(self):
        tmp_path = self.tmp_path
        import hashlib
        import sqlite3
        from contextlib import closing
        from storage.user_datasets import iter_user_dataset, save_user_dataset
        from storage.sqlite_json import pack_sqlite_json

        p = str(tmp_path / "rows.db")
        key = "custom_historical_match_rows"
        rows = [{"HomeTeam": "Команда", "note": "],{}😀"} for _ in range(100)]
        first = save_user_dataset(key, rows, db_path=p)
        assert list(iter_user_dataset(key, db_path=p, expected_digest=first["sha256"])) == rows
        with closing(sqlite3.connect(p)) as conn, conn:
            payload = conn.execute("SELECT payload_json FROM user_datasets").fetchone()[0]
            conn.execute("UPDATE user_datasets SET payload_json=?",
                         (pack_sqlite_json(payload, max_bytes=1024**2),))
        assert list(iter_user_dataset(key, db_path=p, expected_digest=first["sha256"])) == rows
        save_user_dataset(key, [{"new": 1}], db_path=p)
        with self.assertRaisesRegex(ValueError, "changed since metadata"):
            next(iter_user_dataset(key, db_path=p, expected_digest=first["sha256"]))

        for payload, count in [
            ('[{},]', 1), ('[{} {}]', 2), ('[{}] false', 1), ('[0]', 1),
            ('[{}]', 2), ('[{},{}]', 1), ('{}', 0), ('[', 0),
        ]:
            with closing(sqlite3.connect(p)) as conn, conn:
                conn.execute("UPDATE user_datasets SET payload_json=?, row_count=?, sha256=?",
                             (payload, count, hashlib.sha256(payload.encode()).hexdigest()))
            with self.assertRaises(ValueError):
                list(iter_user_dataset(key, db_path=p))

        payload = ' \r\n [ \t { "team": "x" } \n , {} ] \t'
        with closing(sqlite3.connect(p)) as conn, conn:
            conn.execute("UPDATE user_datasets SET payload_json=?, row_count=?, sha256=?",
                         (payload, 2, hashlib.sha256(payload.encode()).hexdigest()))
        assert list(iter_user_dataset(key, db_path=p)) == [{"team": "x"}, {}]
        with closing(sqlite3.connect(p)) as conn, conn:
            conn.execute("UPDATE user_datasets SET payload_json='[]'")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            next(iter_user_dataset(key, db_path=p))


    def test_form_one_pass_archive_preserves_predictions_aliases_and_embargo(self):
        tmp_path = self.tmp_path
        from datetime import date, timedelta
        from model.team_form import build_form, predict_form
        from storage.user_datasets import iter_user_dataset, save_user_dataset
        from ui.tabs import dashboard

        day = date(2026, 12, 28)
        rows = [
            {"Date": (day - timedelta(days=i)).isoformat(), "Div": "D1",
             "League": "League", "HomeTeam": "Home", "AwayTeam": "Away",
             "FTHG": i % 3, "FTAG": 1}
            for i in range(2, 9)
        ]
        rows += rows[:2] + [dict(rows[0], Date=day.isoformat(), FTHG=99)]
        rows += [dict(rows[-1], FTHG=99)]  # conflicting historical result
        key = "custom_historical_match_rows"
        p = str(tmp_path / "form.db")
        saved = save_user_dataset(key, rows, db_path=p)
        history = build_form(rows, day)
        one_pass = build_form(iter_user_dataset(key, db_path=p), day)
        games = [(day, "D1", "League", "Home", "Away"),
                 (day, None, "League", "Home", "Away")]
        expected = predict_form(history, games, day)
        assert expected[0] is not None
        assert one_pass[1] == history[1]
        assert predict_form(one_pass, games, day) == expected
        dashboard._form_history.clear()
        assert predict_form(dashboard._form_history(p, saved["sha256"], day, ()),
                            games, day) == expected
        dashboard._form_history.clear()
        save_user_dataset(key, rows[:-4], db_path=p)
        with self.assertRaisesRegex(ValueError, "changed since metadata"):
            dashboard._form_history(p, saved["sha256"], day, ())
        dashboard._form_history.clear()
