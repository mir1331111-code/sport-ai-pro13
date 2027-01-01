import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from model.consensus_selection import BASE, Calibration, replay, scores
from model.forecast_ledger import ForecastLedger
from model.independent_forecasts import _fixture_identity, _market_snapshot_line
from model.selection_journal import decisions, record


class SelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ledger = ForecastLedger(Path(tmp.name) / "trial.sqlite")
        self.start = datetime.now(timezone.utc) + timedelta(seconds=20)
        self.kickoff = self.start + timedelta(hours=26)
        self.at = self.start + timedelta(hours=4)
        self.base = {"H": .76, "D": .14, "A": .10}
        self.fixture = {
            "match": "Home vs Away", "league": "Premier", "div": "E0",
            "model_support_status": "team_supported", "date_iso": self.kickoff.date().isoformat(),
            "kickoff_utc": self.kickoff.isoformat(), "odds_source": "sstats",
        }
        self.identity = _fixture_identity(self.fixture)[0]
        self.key = f"{self.identity}|{BASE}"
        self.ledger.record_prediction(
            forecast_key=self.key, fixture_id=self.identity, model_version=BASE, home_team="Home",
            away_team="Away", league="Premier", probabilities=self.base, timing_verified=True,
            forecast_at=self.start - timedelta(minutes=5), kickoff_at=self.kickoff,
        )

    def card(self, at, prices=(1.34, 5.5, 10.), other=None):
        quotes = dict(zip(("П1", "X", "П2"), prices))
        second = dict(zip(quotes, other or prices))
        return {**self.fixture, "market_odds": quotes, "bookmaker_by_pick": dict.fromkeys(quotes, "One"),
                "odds_received_at_by_pick": dict.fromkeys(quotes, at.isoformat()),
                "one_x_two_diagnostics": {"status": "confirmed", "complete_lines": [
                    {"bookmaker": "One", "quotes": quotes}, {"bookmaker": "Two", "quotes": second},
                ]}}

    def save(self, at, card):
        return record(self.ledger, [card], clock=lambda: at)

    def read(self, at):
        return decisions(self.ledger, self.ledger.rows(), now=at)

    def snapshot(self, at, card):
        line = _market_snapshot_line(card, self.start - timedelta(minutes=5), at, reuse_baseline=True)
        self.ledger.record_market_snapshots([dict(line, forecast_key=self.key, kickoff_at=self.kickoff,
                                                  model_at=self.start - timedelta(minutes=5),
                                                  recorded_at=at, probabilities=self.base)])

    def capture(self, stamp, *, prices=(1.25, 6., 12.), provider=None, book="One", saved=None, attempts=None):
        from model.trial_prices import collect
        card = dict(self.card(stamp, prices), sstats_event_id="12345678")
        card["one_x_two_diagnostics"]["complete_lines"][0]["bookmaker"] = book
        card.update(odds_received_at=stamp.isoformat(), odds_provider_updated_at=(provider or stamp).isoformat())
        ticks = iter([stamp, stamp, saved or stamp])
        return collect(self.ledger, "test", {} if attempts is None else attempts, cards=[card],
                       clock=lambda: next(ticks), fetch=lambda *a, **k: (card, "confirmed"))

    def test_failed_close_retries_with_backoff_and_stops_after_save(self):
        from model.trial_prices import collect
        self.save(self.at, self.card(self.at))
        stamp = self.kickoff - timedelta(minutes=5)
        attempts = {}
        def fail(seconds):
            return collect(self.ledger, "test", attempts, clock=lambda: stamp + timedelta(seconds=seconds),
                           cards=[dict(self.card(stamp), sstats_event_id="12345678")],
                           fetch=lambda *a, **k: (None, "unavailable"))
        self.assertEqual([fail(t) for t in (0, 20, 45, 90)], ["unavailable", "idle", "unavailable", "idle"])
        self.assertEqual(self.capture(stamp + timedelta(seconds=135), attempts=attempts), "saved")
        self.assertEqual(fail(270), "idle")
        self.assertEqual(fail(300), "idle")

    def test_trial_and_retry_diagnostics_survive_reload(self):
        from model.trial_prices import collect, enrich
        from model.paper_edge import VERSION
        self.save(self.at, self.card(self.at))
        original = self.read(self.at)[0]["edge_trial"]
        self.assertEqual(original["version"], VERSION)
        stamp = self.kickoff - timedelta(minutes=5)
        attempts, cutoffs = {}, []
        def fetch(*args, **kwargs):
            cutoffs.append(kwargs["received_since"])
            return None, "no_timestamp"
        for offset in (0, 45):
            collect(self.ledger, "test", attempts, clock=lambda: stamp + timedelta(seconds=offset),
                    cards=[dict(self.card(stamp), sstats_event_id="12345678")], fetch=fetch)
        self.assertEqual(cutoffs, [stamp, stamp + timedelta(seconds=45)])
        entries = self.read(self.kickoff)
        enrich(self.ledger, entries, self.kickoff)
        self.assertEqual(entries[0]["price_checks"][5], ("no_timestamp", 2))
        self.assertEqual(entries[0]["edge_trial"], original)
        self.assertNotIn("clv", entries[0])

    def test_four_price_windows_and_immutable_trial(self):
        from model.trial_prices import enrich
        self.save(self.at, self.card(self.at))
        original = self.read(self.at)
        for minutes in (60, 30, 15, 5):
            stamp = self.kickoff - timedelta(minutes=minutes)
            self.assertEqual(self.capture(stamp), "saved")
            self.assertEqual(self.capture(stamp), "idle")
        entries = self.read(self.kickoff)
        self.assertEqual(entries, original)
        enrich(self.ledger, entries, self.kickoff - timedelta(seconds=1))
        self.assertNotIn("clv", entries[0])
        enrich(self.ledger, entries, self.kickoff)
        self.assertEqual(entries[0]["checkpoints"], dict.fromkeys([60, 30, 15, 5], 1.25))
        self.assertAlmostEqual(entries[0]["clv"], 1.34 / 1.25 - 1)

    def test_missing_stale_and_late_closing_quotes_not_counted(self):
        from model.trial_prices import enrich
        self.save(self.at, self.card(self.at))
        stamp = self.kickoff - timedelta(minutes=4)
        self.assertEqual(self.capture(stamp, book="Other"), "no_comparable_price")
        self.assertEqual(self.capture(stamp, provider=stamp - timedelta(minutes=15)), "stale")
        self.assertEqual(self.capture(stamp, saved=self.kickoff), "stale")
        self.assertEqual(self.capture(self.kickoff), "idle")
        entries = self.read(self.kickoff)
        enrich(self.ledger, entries, self.kickoff)
        self.assertNotIn("clv", entries[0])

    def test_later_dated_scan_wins_and_undated_price_is_ignored(self):
        from model.trial_prices import enrich
        self.save(self.at, self.card(self.at))
        self.capture(self.kickoff - timedelta(minutes=5))
        stamp = self.kickoff - timedelta(minutes=3)
        card = self.card(stamp, (1.30, 5., 11.))
        card["odds_provider_updated_at"] = stamp.isoformat()
        self.snapshot(stamp, card)
        stamp += timedelta(minutes=1)
        self.snapshot(stamp, self.card(stamp))
        entries = self.read(self.kickoff)
        enrich(self.ledger, entries, self.kickoff)
        self.assertEqual(entries[0]["close"], 1.30)

    def test_no_price_requests_after_pass(self):
        self.save(self.at, self.card(self.at, (2.5, 3.2, 2.95)))
        self.assertEqual(self.capture(self.kickoff - timedelta(minutes=5)), "idle")

    def test_freeze_first_decision_even_on_pass_and_unchanged_ledger(self):
        baseline = self.ledger.rows()
        early = self.card(self.at, (2.5, 3.2, 2.95))
        saved = copy.deepcopy(early)
        self.assertEqual(self.save(self.at, early), 1)
        self.assertEqual(self.read(self.at)[0]["reason"], "probability")
        later = self.at + timedelta(minutes=50)
        self.assertEqual(self.save(later, self.card(later)), 0)
        self.assertEqual(self.read(later)[0]["odds"]["H"], 2.5)
        self.assertEqual(early, saved)
        self.assertEqual(self.ledger.rows(), baseline)

    def test_only_unique_named_books_exact_fixture_and_fresh_timing(self):
        card = self.card(self.at)
        dupe = copy.deepcopy(card)
        dupe["one_x_two_diagnostics"]["complete_lines"][1]["bookmaker"] = " ONE "
        for invalid in (
            dupe, self.card(self.at - timedelta(minutes=31)), self.card(self.at + timedelta(seconds=1)),
            dict(card, odds_provider_updated_at=(self.at - timedelta(hours=1)).isoformat()),
            dict(card, div="I1"), dict(card, match="Away vs Home"), dict(card, odds_source="model_only"),
            dict(card, model_history_stale=True), dict(card, model_support_status="league_only"),
            dict(card, kickoff_utc=(self.kickoff + timedelta(minutes=1)).isoformat()),
            dict(card, bookmaker_by_pick={"П1": "One", "X": "Two", "П2": "One"}),
            dict(card, market_odds={"П1": 1.4, "X": 5.5, "П2": 10}),
        ):
            self.assertEqual(self.save(self.at, invalid), 0)
        self.assertEqual(self.save(self.at, card), 1)
        entry = self.read(self.at)[0]
        self.assertEqual((entry["books"], entry["votes"], entry["reason"]), (2, 2, "selected"))

    def test_clock_rechecked_at_write_and_after_quote_expiration(self):
        for late in (self.kickoff, self.at + timedelta(minutes=31)):
            ticks = iter([self.at, late])
            self.assertEqual(record(self.ledger, [self.card(self.at)], clock=lambda: next(ticks)), 0)
        self.assertFalse(self.read(self.kickoff))

    def test_two_comparable_books_moving_against_pick_block_selection(self):
        self.assertEqual(self.save(self.start, self.card(self.start, (1.15, 8, 20))), 0)
        self.assertFalse(self.read(self.start))
        self.assertEqual(self.save(self.at, self.card(self.at)), 1)
        row = self.read(self.at)[0]
        self.assertEqual(row["reason"], "movement")
        self.assertEqual(row["movement"]["supporting"]["H"], 2)
        self.assertLess(row["movement"]["delta"]["H"], -.02)

    def test_changed_book_set_is_not_a_move(self):
        self.save(self.start, self.card(self.start, (1.15, 8, 20)))
        later = self.card(self.at)
        later["one_x_two_diagnostics"]["complete_lines"][1]["bookmaker"] = "Different"
        self.save(self.at, later)
        row = self.read(self.at)[0]
        self.assertIsNone(row["movement"])
        self.assertEqual(row["reason"], "selected")

    def test_spread_decision(self):
        self.save(self.at, self.card(self.at, (1.2, 6, 12), (1.7, 4, 5)))
        self.assertEqual(self.read(self.at)[0]["reason"], "spread")

    def test_settlement_uses_verified_ft_at_original_price_only(self):
        self.save(self.at, self.card(self.at))
        after = self.kickoff + timedelta(hours=3)
        self.ledger.settle(self.key, "H", home_score=1, away_score=0, settled_at=after,
                           closing_odds={"H": 2.2, "D": 3.3, "A": 3.5})
        self.assertIsNone(self.read(self.kickoff)[0]["result"])
        self.assertIsNone(scores(self.read(self.kickoff), "blend")["roi"])
        for method in ("base", "market", "blend"):
            result = scores(self.read(after), method)
            self.assertEqual(result["hits"], 1)
            self.assertAlmostEqual(result["roi"], .34)

    def test_replay_is_order_independent_and_cannot_create_live_rows(self):
        earlier = self.card(self.start, (1.15, 8, 20))
        self.snapshot(self.start, earlier)
        self.snapshot(self.at, self.card(self.at))
        later = self.at + timedelta(hours=3)
        self.snapshot(later, self.card(later, (1.15, 8, 20)))
        after = self.kickoff + timedelta(hours=3)
        self.ledger.settle(self.key, "D", home_score=2, away_score=2, settled_at=after)
        rows = self.ledger.rows()
        snaps = self.ledger.market_snapshot_rows()
        historical = replay(rows, snaps[::-1], now=after)
        self.assertEqual(len(historical), 1)
        self.assertEqual(historical[0]["reason"], "movement")
        self.assertEqual(historical[0]["recorded"], self.at)
        self.assertEqual(historical[0]["result"], "D")
        self.assertIsNone(replay(rows, snaps, now=later)[0]["result"])
        self.assertFalse(self.read(after))
        self.assertEqual(self.save(self.at, self.card(self.at)), 0)

    def test_invalid_or_late_snapshot_is_not_replayed(self):
        self.snapshot(self.at, self.card(self.at))
        snap = self.ledger.market_snapshot_rows()[0]
        for invalid in (dict(snap, market_context_json="bad"), dict(snap, recorded_at=self.kickoff.isoformat()),
                        dict(snap, kickoff_at=(self.kickoff + timedelta(days=1)).isoformat()),
                        dict(snap, bookmaker="Third")):
            self.assertFalse(replay(self.ledger.rows(), [invalid], now=self.kickoff))

    def test_calibration_only_knows_previous_days_and_separates_same_named_leagues(self):
        old = self.start - timedelta(days=10)
        def training(i, div, draw, settled):
            match = f"Team {i} vs Away"
            identity = _fixture_identity(dict(self.fixture, div=div, match=match, date_iso=old.date().isoformat()))
            return dict(fixture_id=identity[0], home_team=identity[1], away_team=identity[2],
                        model_version=BASE, league="Premier", result="D" if draw else "H",
                        probabilities=self.base, timing_verified=True, home_score=1, away_score=int(draw),
                        forecast_at=old, created_at=old, kickoff_at=old + timedelta(hours=1), settled_at=settled)
        past = [training(i, d, d == "E0", old + timedelta(hours=4)) for i in range(90) for d in ("E0", "E1")]
        extra = [training(i, "E1", True, self.at) for i in range(200, 300)]
        targets = {("Premier", "E0"), ("Premier", "E1")}
        cal = Calibration(past + extra, targets)
        first, local = cal.predict(self.base, "E0", self.at)
        second, _ = cal.predict(self.base, "E1", self.at)
        self.assertEqual((local, cal.trained), (90, 180))
        self.assertAlmostEqual(sum(first.values()), 1)
        self.assertGreater(first["D"], second["D"])
        self.assertEqual(first, Calibration(past, targets).predict(self.base, "E0", self.at)[0])
        cal.predict(self.base, "E1", self.at + timedelta(days=1))
        self.assertEqual(cal.trained, 280)
        with self.assertRaises(ValueError):
            cal.predict(self.base, "E0", self.at)

    def test_trial_ui_keeps_future_and_settled_statistics_separate(self):
        from streamlit.testing.v1 import AppTest
        self.save(self.at, self.card(self.at))
        app = AppTest.from_string("""
import streamlit as st
from ui.selection_report import render
render(st.session_state.entries, st.session_state.clock)
""")
        app.session_state["entries"] = self.read(self.at)
        app.session_state["clock"] = self.at
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "1 из 1")
        self.assertEqual(app.metric[2].value, "—")
        after = self.kickoff + timedelta(hours=3)
        self.ledger.settle(self.key, "A", home_score=0, away_score=1, settled_at=after)
        app.session_state["entries"] = self.read(after)
        app.session_state["clock"] = after
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[2].value, "-100.0%")
        self.assertEqual(app.dataframe[-1].value.iloc[0]["Верно"], "0/1")

    def test_two_sessions_cannot_replace_the_first_decision(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        gate = Barrier(2)

        def session(prices):
            ticks = iter([self.at, self.at])
            def clock():
                return next(ticks)
            card = self.card(self.at, prices)
            gate.wait(timeout=10)
            return record(self.ledger, [card], clock=clock, timezone_name="UTC")

        with ThreadPoolExecutor(max_workers=2) as pool:
            counts = list(pool.map(session, [(1.34, 5.5, 10.), (2.5, 3.2, 2.95)]))
        self.assertEqual(sum(counts), 1)
        entries = self.read(self.at)
        self.assertEqual(len(entries), 1)
        self.assertIn((entries[0]["odds"]["H"], entries[0]["reason"]),
                      {(1.34, "selected"), (2.5, "probability")})

    def test_entry_persists_across_full_backup_and_restore(self):
        from storage.remote_backup import create_sqlite_backup_bytes, restore_sqlite_backup_bytes
        self.save(self.at, self.card(self.at))
        payload = create_sqlite_backup_bytes(self.ledger.db_path)
        restored = Path(self.ledger.db_path).with_name("restored.db")
        restore_sqlite_backup_bytes(payload, restored)
        recovered = ForecastLedger(restored)
        self.assertEqual(decisions(recovered, recovered.rows(), now=self.at), self.read(self.at))

    def test_live_scan_records_pre_match_without_mutating_the_prices(self):
        from model.independent_forecasts import record_scan_forecasts
        now = datetime.now(timezone.utc)
        prices = self.card(now)
        card = {**prices, "match": "New vs Club", "model_forecast_at": now.isoformat(),
                "raw_model_probabilities": self.base, "kickoff_utc": (now + timedelta(hours=5)).isoformat()}
        stats = record_scan_forecasts([card], db_path=self.ledger.db_path, timezone_name="UTC")
        self.assertEqual(stats["consensus_decisions"], 1)
        self.assertEqual(stats["market_recorded"], 0)
        self.assertEqual(self.read(datetime.now(timezone.utc))[0]["match"], "New — Club")
        self.assertEqual(card["market_odds"], prices["market_odds"])


class TimedCacheTests(unittest.TestCase):
    def test_previous_window_cannot_consume_closing_request(self):
        from unittest.mock import patch
        from data import sstats
        start = datetime.now(timezone.utc)
        cached = {"payload": {}, "received_at": (start - timedelta(seconds=1)).isoformat()}
        with (patch.object(sstats, "cache_get", return_value=cached),
              patch.object(sstats, "_pace_odds_request"),
              patch.object(sstats, "_sstats_request") as request):
            request.return_value.status_code = 429
            self.assertEqual(sstats.sstats_timed_1x2("12345678", "test", received_since=start),
                             (None, "HTTP 429"))
            request.assert_called_once()
