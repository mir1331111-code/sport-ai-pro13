import copy
from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import Mock, patch

from data import board_odds, sstats
from ui.tabs import dashboard


def market(name, prices, book="Book"):
    return {"marketName": name, "bookmakerName": book,
            "odds": [{"name": k, "value": v} for k, v in prices.items()]}


class MarketScopeTests(TestCase):
    def test_exact_half_lines_use_opposite_signs_and_same_book(self):
        result = sstats._sstats_parse_markets([
            market("Asian Handicap", {"Home -1.5": 3.2, "Away +1.5": 1.35}),
            market("Asian Handicap", {"1 (−1,5)": 3.4, "2 (+1,5)": 1.25}, "Other"),
            market("Asian Handicap", {"Home": 2, "Away": 1.9, "1": 2.4, "2": 1.7}),
        ])
        self.assertEqual(result["asian_handicap_market_odds"], {"Ф1 -1.5": 3.2, "Ф2 +1.5": 1.35})
        self.assertEqual(set(result["bookmaker_by_pick"].values()), {"Book"})

    def test_structured_outcomes_and_zero_handicap(self):
        result = sstats._sstats_parse_markets([{
            "marketName": "Asian Handicap", "bookmakerName": "Book", "odds": [
                {"value": "Home", "point": 0, "odd": 1.9},
                {"value": "Away", "point": 0, "odd": 1.8},
                {"value": "Away", "point": -1.25, "odd": 4.1},
                {"value": "Home", "point": 1.1, "odd": 3.1},
            ],
        }])
        self.assertEqual(result["asian_handicap_market_odds"], {"Ф1 0": 1.9, "Ф2 0": 1.8, "Ф2 -1.25": 4.1})

    def test_no_team_period_combination_or_other_statistic(self):
        result = sstats._sstats_parse_markets([
            market(name, {"Yes": 1.8, "No": 2, "Over 2.5": 1.8, "Under 2.5": 2,
                          "Home -1.5": 3.2, "Away +1.5": 1.35, "Home": 2, "Draw": 3, "Away": 4})
            for name in (
                "Asian Handicap First Half", "Cards Asian Handicap", "Handicap Result",
                "Corners Asian Handicap", "European Handicap", "Total Corners (3 way)",
                "Both Teams Score - First Half", "Both Teams To Score in Both Halves",
                "Both Teams To Score - Second Half", "Results/Both Teams Score",
                "Full Time Result/Both Teams Score", "Total Goals/Both Teams To Score",
                "Cards over/under between 0 and 10 m", "Corners. total between 0 and 10m",
                "Away Corners Over/Under", "Home Team Total Cards", "Home Team Total Goals",
                "Away Team Total Goals(1st Half)", "Result/Total Goals",
            )
        ])
        self.assertFalse(result["bookmaker_by_pick"])
        for field in board_odds.SECONDARY:
            self.assertFalse(result[field], field)


class LiveBoardTests(TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 29, 9, tzinfo=timezone.utc)
        self.kickoff = self.now + timedelta(hours=2)
        self.card = {
            "home_team": "Home", "away_team": "Away", "sstats_game_id": 321,
            "fixture_id": "ind:fixture", "forecast_fixture_id": "ind:fixture",
            "model_support_status": "team_supported", "model_forecast_at": self.now.isoformat(),
            "kickoff_utc": self.kickoff.isoformat(), "p1": .7, "px": .15, "p2": .15,
            "games": 50, "lam_h": 2.5, "lam_a": 1.5, "over": .75, "btts": .7,
            "independent_features": {"home_home_sample": 20, "away_away_sample": 20},
            "handicap_reference_forecasts": [
                {"pick": "Ф1 -1.5", "probabilities": {"win": .3, "loss": .7}},
                {"pick": "Ф2 +1.5", "probabilities": {"win": .7, "loss": .3}},
            ],
            "historical_stats": {k: {"history_matches": 100, "home_team_games": 10, "away_team_games": 10,
                                     "total": n, "total_variance": n}
                                 for k, n in (("corners", 13), ("cards", 7))},
        }
        self.key = board_odds.identity(self.card, self.kickoff)
        self.snapshot = sstats._sstats_parse_markets([
            market("Match Winner", {"Home": 1.84, "Draw": 3.6, "Away": 4.2}),
            market("Goals Over/Under", {"Over 2.5": 1.8, "Under 2.5": 2.0}),
            market("Both Teams Score", {"Yes": 1.65, "No": 2.2}),
            market("Asian Handicap", {"Home -1.5": 3.2, "Away +1.5": 1.35}),
            market("Corners Over Under", {"Over 8.5": 1.7, "Under 8.5": 2.2}),
            market("Cards Over/Under", {"Over 3.5": 1.5, "Under 3.5": 2.5}),
        ])
        self.snapshot["odds_received_at"] = self.now.isoformat()

    def test_all_markets_and_price_only_fixtures_without_rewriting_model_or_value(self):
        before = copy.deepcopy(self.card)
        view = board_odds.display_card(self.card, self.snapshot, self.now, self.kickoff)
        lines, counts = dashboard._live_lines([view], self.now)
        self.assertEqual(counts, dict.fromkeys(dashboard.MARKET_TABS, 1))
        self.assertEqual(len(lines["ind:fixture"][3]), 13)
        groups = dashboard._secondary_market_groups([view], self.now)
        for family, price in (("goals", 1.8), ("handicap", 1.35), ("btts", 1.65),
                              ("corners", 1.7), ("cards", 1.5)):
            self.assertEqual(groups[family][0]["odds"], price, family)
            self.assertEqual(groups[family][0]["bookmaker"], "Book")
        fixtures = dashboard._focus_fixtures([self.card], self.now)
        updated = dashboard._apply_board_prices(fixtures, [view], {self.key: self.snapshot}, self.now)
        self.assertEqual(updated["ind:fixture"]["forecast"]["П1"], .7)
        self.assertFalse(dashboard._board_value_signals(updated, self.now))
        self.assertEqual(self.card, before)
        new = dashboard._apply_board_prices({}, [dict(view, model_support_status="league_only")],
                                            {self.key: self.snapshot}, self.now)
        self.assertTrue(new["ind:fixture"]["market_only"])

    def test_alternative_line_is_never_the_prediction_price(self):
        other = dict(self.snapshot, stat_market_odds={"Карты ТБ 4.5": 1.91},
                     bookmaker_by_pick={"Карты ТБ 4.5": "Book"})
        view = board_odds.display_card(self.card, other, self.now, self.kickoff)
        self.assertIsNone(dashboard._secondary_market_groups([view], self.now)["cards"][0]["odds"])
        self.assertEqual(dashboard._live_lines([view], self.now)[1]["cards"], 1)
        self.assertFalse(dashboard._live_lines([view], self.now + timedelta(minutes=31))[0])

    def test_skip_missing_conflicting_and_started_ids(self):
        cards = [self.card, dict(self.card, away_team="Other"), dict(self.card, sstats_game_id=None),
                 dict(self.card, sstats_game_id=876, kickoff_utc=self.now.isoformat())]
        self.assertEqual(board_odds.schedule(cards, self.now), ([], 3))
        self.assertEqual(board_odds.schedule([self.card, self.card], self.now)[0], [self.key])

    def test_no_stale_future_or_anonymous_prices(self):
        for minutes in (-35, 1):
            stamp = (self.now + timedelta(minutes=minutes)).isoformat()
            view = board_odds.display_card(self.card, dict(self.snapshot, odds_received_at=stamp),
                                          self.now, self.kickoff)
            self.assertIs(view, self.card)
        for snapshot in (dict(self.snapshot, bookmaker_by_pick={}), self.snapshot):
            view = board_odds.display_card(self.card, snapshot, self.now,
                                          self.kickoff if snapshot is not self.snapshot else self.now)
            self.assertFalse(dashboard._live_lines([view], self.now)[0])

    def test_no_duplicate_fetch_and_refresh_before_expiry(self):
        board = board_odds.PriceBoard()
        with patch.object(sstats, "sstats_odds_fixture", return_value=self.snapshot) as fetch:
            for minute in [0, 1, 21, 22]:
                now = self.now + timedelta(minutes=minute)
                board.start([self.key], "test", now, 300, clock=lambda: now)
            self.assertEqual(fetch.call_count, 2)
            self.assertIn(self.key, board.read([self.key], self.now)[0])

    def test_block_stops_worker_and_late_quote_never_published(self):
        board = board_odds.PriceBoard()
        def blocked(game, key, logs, **kwargs):
            logs.append("SStats HTTP 429")
        with patch.object(sstats, "sstats_odds_fixture", side_effect=blocked) as fetch:
            board._fetch([self.key, ("777", self.kickoff)], "test", lambda: self.now)
            board.start([self.key], "test", self.now, 300, clock=lambda: self.now)
            fetch.assert_called_once()
            self.assertEqual(board.read([self.key], self.now)[3], "HTTP 429")
        with patch.object(sstats, "sstats_odds_fixture", return_value=self.snapshot):
            ticks = iter([self.now, self.kickoff])
            board._fetch([self.key], "test", lambda: next(ticks))
            self.assertFalse(board.snapshots)

    def test_missing_resource_and_explicit_empty_do_not_stop_later_games(self):
        board = board_odds.PriceBoard()
        keys = [(str(i), self.kickoff) for i in range(10)]
        responses = [Mock(status_code=404) for _ in range(6)]
        responses.extend([Mock(status_code=204), Mock(status_code=200), Mock(status_code=500), Mock(status_code=200)])
        responses[7].json.return_value = {"status": "success", "data": None, "count": 0}
        responses[-1].json.return_value = {"data": [market("Both Teams Score", {"Yes": 1.8, "No": 2})]}
        with (patch.object(sstats, "cache_get", return_value=None),
              patch.object(sstats, "cache_put"),
              patch.object(sstats, "_detail_request", side_effect=responses),
              patch.object(sstats, "datetime", wraps=datetime) as clock):
            clock.now.return_value = self.now
            board._fetch(keys, "test", lambda: self.now)
        fresh, _, _, block, errors = board.read(keys, self.now)
        self.assertIsNone(block)
        self.assertEqual(len(fresh), 9)
        self.assertEqual(errors, {"HTTP 500": 1})
        self.assertEqual(fresh[keys[-1]]["btts_market_odds"]["BTTS Да"], 1.8)
        self.assertFalse(fresh[keys[0]]["bookmaker_by_pick"])

    def test_consecutive_timeouts_pause_requests(self):
        board = board_odds.PriceBoard()
        def timeout(game, key, logs, **kwargs):
            logs.append("SStats Odds: ReadTimeout")
        with patch.object(sstats, "sstats_odds_fixture", side_effect=timeout) as fetch:
            board._fetch([(str(i), self.kickoff) for i in range(10)], "test", lambda: self.now)
            self.assertEqual(fetch.call_count, 5)
            self.assertEqual(board.blocked_until, self.now + timedelta(minutes=5))

    def test_exact_fallback_event_with_fresh_provider_time_only(self):
        key = board_odds.identity(dict(self.card, sstats_event_id="ab12CD34"), self.kickoff)
        for minutes in (3, 34):
            price = dict(self.snapshot, odds_provider_updated_at=(self.now - timedelta(minutes=minutes)).isoformat())
            board = board_odds.PriceBoard()
            with (patch.object(sstats, "sstats_odds_fixture", return_value={"odds_received_at": self.now.isoformat()}),
                  patch.object(sstats, "sstats_timed_1x2", return_value=(price, "confirmed")) as fallback):
                board.start([key], "test", self.now, 300, clock=lambda: self.now)
                fallback.assert_called_once_with("ab12CD34", "test")
                result = board.read([key], self.now)[0][key]
                self.assertEqual(bool(result.get("_dated_fallback")), minutes == 3)
                self.assertEqual("П1" in result, minutes == 3)
                if minutes == 3:
                    self.assertFalse(board.read([key], self.now + timedelta(minutes=28))[0])

    def test_no_fallback_for_rate_limit_or_existing_prices(self):
        key = board_odds.identity(dict(self.card, sstats_event_id="ab12CD34"), self.kickoff)
        for success in [True, False]:
            def fetch(game, api_key, logs, **kwargs):
                if success:
                    return self.snapshot
                logs.append("SStats Odds: HTTP 429")
            board = board_odds.PriceBoard()
            with (patch.object(sstats, "sstats_odds_fixture", side_effect=fetch),
                  patch.object(sstats, "sstats_timed_1x2") as fallback):
                board.start([key], "test", self.now, 300, clock=lambda: self.now)
                fallback.assert_not_called()

    def test_other_lines_in_each_market_tab(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_string("""
import streamlit as st
from ui.tabs.dashboard import _render_market_navigation
_render_market_navigation(st.session_state.cards, st.session_state.clock, best_only=False)
""", default_timeout=15)
        app.session_state["cards"] = [board_odds.display_card(self.card, self.snapshot, self.now, self.kickoff)]
        app.session_state["clock"] = self.now
        app.run()
        for family in ("btts", "goals", "handicap", "corners", "cards"):
            app.button_group(key="mc_match_market").set_value(family).run()
            app.toggle(key=f"mc_all_prices_{family}").set_value(True).run()
            self.assertFalse(app.exception, family)
            self.assertEqual(len(app.dataframe[0].value), 2)
            self.assertEqual(set(app.dataframe[0].value["Букмекер"]), {"Book"})
