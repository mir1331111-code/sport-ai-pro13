"""Research-only cross-market observations: freeze and settle without wagering."""
import sqlite3
from contextlib import closing
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

from model.market_observation import observations, record, report, settle_stat_observations
from model.independent_forecasts import record_scan_forecasts

class MarketObservationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "research.sqlite"
        self.now = datetime(2026, 12, 28, 10, tzinfo=timezone.utc)
        self.kickoff = self.now + timedelta(hours=2)
        self.fixture = "ind:2026-12-28:example"
        picks = ("ТБ 2.5","BTTS Да","Ф1 -1.5","Ф2 +1.5","Угл ТБ 8.5","Карты ТБ 3.5")
        self.card = {
            "forecast_fixture_id":self.fixture,"fixture_id":self.fixture,
            "date_iso":"2026-12-28","kickoff_utc":self.kickoff.isoformat(),
            "model_forecast_at":(self.now-timedelta(minutes=2)).isoformat(),
            "market_forecast_at":self.now.isoformat(),"model_support_status":"team_supported",
            "model_history_stale":False,"games":50,
            "p1":.7,"px":.15,"p2":.15,"lam_h":2.5,"lam_a":1.5,"over":.75,"btts":.7,
            "independent_features":{"home_home_sample":10,"away_away_sample":10},
            "total_market_odds":{"ТБ 2.5":1.8},"btts_market_odds":{"BTTS Да":1.6},
            "asian_handicap_market_odds":{"Ф1 -1.5":3.2,"Ф2 +1.5":1.6},
            "asian_handicap_forecasts":[
                {"pick":"Ф1 -1.5","probabilities":{"win":.3,"loss":.7}},
                {"pick":"Ф2 +1.5","probabilities":{"win":.7,"loss":.3}},
            ],
            "stat_market_odds":{"Угл ТБ 8.5":1.7,"Карты ТБ 3.5":1.6},
            "market_odds_source_by_pick":dict.fromkeys(picks,"sstats"),
            "bookmaker_by_pick":dict.fromkeys(picks,"Book"),
            "odds_received_at_by_pick":dict.fromkeys(picks,(self.now-timedelta(minutes=3)).isoformat()),
            "sstats_game_id":"123",
            "historical_stats":{
                "corners":{"history_matches":100,"home_team_games":10,"away_team_games":10,"total":13,"total_variance":13},
                "cards":{"history_matches":100,"home_team_games":10,"away_team_games":10,"total":7,"total_variance":7},
            },
            "match":"Home vs Away","home_team":"Home","away_team":"Away","div":"E0","league":"League",
        }

    def rows(self):
        with closing(sqlite3.connect(self.db)) as c, c:
            return c.execute("SELECT family,pick,odds,actual FROM market_observations ORDER BY family").fetchall()

    def test_exact_prices_and_first_immutable_observation(self):
        self.assertEqual(record([self.card], self.db,now=self.now),5)
        rows=self.rows()
        self.assertEqual({r[0] for r in rows},{"goals","btts","handicap","corners","cards"})
        self.assertTrue(all(r[2] is not None for r in rows))
        modified={**self.card,"over":.2,"total_market_odds":{"ТМ 2.5":2.2}}
        self.assertEqual(record([modified], self.db,now=self.now+timedelta(minutes=1)),0)
        self.assertEqual(self.rows(),rows)
        with closing(sqlite3.connect(self.db)) as c, c:
            self.assertIsNone(c.execute("SELECT 1 FROM sqlite_master WHERE name='bets'").fetchone())

    def test_reschedule_does_not_duplicate_and_market_requires_exact_pair(self):
        card={**self.card,
            "total_market_odds":{"ТБ 2.5":1.8,"ТМ 2.5":2.1},
            "market_odds_source_by_pick":dict(self.card["market_odds_source_by_pick"], **{"ТМ 2.5":"sstats"}),
            "bookmaker_by_pick":dict(self.card["bookmaker_by_pick"], **{"ТМ 2.5":"Book"}),
            "odds_received_at_by_pick":dict(self.card["odds_received_at_by_pick"], **{"ТМ 2.5":(self.now-timedelta(minutes=3)).isoformat()})}
        data=observations(card,recorded_at=self.now)
        o=next(r for r in data if r[3]=="goals")
        self.assertAlmostEqual(o[11],(1/1.8)/(1/1.8+1/2.1))
        card["bookmaker_by_pick"]["ТМ 2.5"]="Other"
        self.assertIsNone(next(r for r in observations(card,recorded_at=self.now) if r[3]=="goals")[11])
        self.assertEqual(record([card],self.db,now=self.now),5)
        card["kickoff_utc"]=(self.kickoff+timedelta(hours=1)).isoformat()
        self.assertEqual(record([card],self.db,now=self.now+timedelta(minutes=1)),0)

    def test_no_late_or_prior_only_and_no_unmatched_quote(self):
        self.assertFalse(observations(self.card,recorded_at=self.kickoff))
        self.assertFalse(observations(dict(self.card,model_support_status="league_only"),recorded_at=self.now))
        card={**self.card,"total_market_odds":{"ТМ 2.5":9.0},
              "odds_received_at_by_pick":dict(self.card["odds_received_at_by_pick"], **{"BTTS Да":(self.now-timedelta(hours=2)).isoformat()})}
        self.assertEqual(record([card],self.db,now=self.now),5)
        by={r[0]:r for r in self.rows()}
        self.assertIsNone(by["goals"][2])
        self.assertIsNone(by["btts"][2])

    def test_handicap_disallows_unpaired_or_push_probabilities(self):
        bad={**self.card,"asian_handicap_forecasts":self.card["asian_handicap_forecasts"][:1]}
        self.assertNotIn("handicap",[r[3] for r in observations(bad,recorded_at=self.now)])
        bad={**self.card,"asian_handicap_forecasts":[
            {"pick":"Ф1 -1.5","probabilities":{"win":.3,"loss":.6,"push":.1}},
            self.card["asian_handicap_forecasts"][1]]}
        self.assertNotIn("handicap",[r[3] for r in observations(bad,recorded_at=self.now)])

    def test_reference_handicap_is_observed_even_without_quote(self):
        card={**self.card,"handicap_reference_forecasts":self.card["asian_handicap_forecasts"],
              "asian_handicap_forecasts":[],"asian_handicap_market_odds":{}}
        data=observations(card,recorded_at=self.now)
        ah=next(r for r in data if r[3]=="handicap")
        self.assertIsNone(ah[8])
        card["asian_handicap_market_odds"]={"Ф2 +1.5":1.6,"Ф2 +1.50":1.7}
        data=observations(card,recorded_at=self.now)
        self.assertIsNone(next(r for r in data if r[3]=="handicap")[8])

    def test_report_score_and_stat_outcomes_need_verified_result(self):
        self.assertEqual(record([self.card],self.db,now=self.now),5)
        aft=self.kickoff+timedelta(hours=3)
        score={"fixture_id":self.fixture,"kickoff_at":self.kickoff.isoformat(),
               "forecast_at":self.now.isoformat(),"created_at":self.now.isoformat(),
               "settled_at":aft.isoformat(),"timing_verified":True,
               "probabilities":{"H":.7,"D":.15,"A":.15},"result":"H","home_score":2,"away_score":1}
        fake=Mock(return_value={"game_id":"999","finished":True,"status":8,"source":"sstats","corners":12,"cards":5})
        self.assertEqual(settle_stat_observations(self.db,"test",now=aft,fetch=fake),0)
        self.assertEqual(settle_stat_observations(self.db,"test",now=aft+timedelta(minutes=5),fetch=fake),0)
        self.assertEqual(fake.call_count,1)
        verified=Mock(return_value={"game_id":"123","finished":True,"status":8,"source":"sstats","corners":12,"cards":None})
        later=aft+timedelta(hours=6)
        self.assertEqual(settle_stat_observations(self.db,"test",now=later,fetch=verified),1)
        result={r["family"]:r for r in report(self.db,[score],now=later)}
        for family in ("goals","btts","handicap","corners"):
            self.assertEqual(result[family]["settled"],1)
            self.assertEqual(result[family]["hits"],1)
            self.assertEqual(result[family]["strict_hits"],1)
        self.assertEqual(result["cards"]["settled"],0)
        self.assertEqual(result["goals"]["strict_days"],1)
        self.assertIsNone(result["goals"]["strict_interval"])
        res={r["family"]:r for r in report(self.db,[{**score,"timing_verified":False}],now=later)}
        self.assertEqual(res["goals"]["settled"],0)
        conflicting={**score,"home_score":3}
        res={r["family"]:r for r in report(self.db,[score,conflicting],now=later)}
        self.assertEqual(res["goals"]["settled"],0)

    def test_ambiguous_provider_game_id_blocks_even_when_only_one_fixture_is_due(self):
        other = dict(self.card, forecast_fixture_id="ind:2026-12-29:other",
                     kickoff_utc=(self.kickoff + timedelta(days=1)).isoformat())
        record([self.card, other], self.db, now=self.now)
        fetch = Mock()
        self.assertEqual(settle_stat_observations(
            self.db, "test", now=self.kickoff + timedelta(hours=4), fetch=fetch), 0)
        fetch.assert_not_called()

    def test_unchecked_games_precede_retries_and_early_settlement_is_excluded(self):
        other = dict(self.card, forecast_fixture_id="ind:2026-12-28:other", sstats_game_id="456")
        record([self.card], self.db, now=self.now)
        aft = self.kickoff + timedelta(hours=3)
        fetch = Mock(return_value=None)
        settle_stat_observations(self.db, "test", now=aft, fetch=fetch, limit=1)
        record([other], self.db, now=self.now)
        settle_stat_observations(self.db, "test", now=aft+timedelta(hours=7), fetch=fetch, limit=1)
        self.assertEqual([call.args[0] for call in fetch.call_args_list], ["123", "456"])
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("UPDATE market_observations SET actual=10, settled_at=kickoff_at WHERE family='corners'")
        corners = next(r for r in report(self.db, [], now=aft) if r["family"]=="corners")
        self.assertEqual(corners["settled"], 0)

    def test_scan_records_nonbetting_observations(self):
        result=record_scan_forecasts([self.card],db_path=self.db,now=self.now,scan_run_id="regular")
        self.assertEqual(result["research_market_recorded"],5)
        self.assertEqual(result["market_recorded"],0)
        self.assertEqual(len(self.rows()),5)

    def test_dashboard_market_tabs_show_each_research_family_not_as_approved(self):
        from ui.tabs.dashboard import _secondary_market_groups
        from streamlit.testing.v1 import AppTest
        groups = _secondary_market_groups([self.card, self.card], self.now)
        self.assertTrue(all(len(rows) == 1 for rows in groups.values()))
        self.assertTrue(all(not rows for rows in
                           _secondary_market_groups([self.card], self.now, best_only=True).values()))
        app = AppTest.from_string("""
import streamlit as st
from ui.tabs.dashboard import _render_market_navigation
_render_market_navigation(st.session_state.cards, st.session_state.clock, best_only=st.session_state.best)
""")
        app.session_state["cards"] = [self.card]
        app.session_state["clock"] = self.now
        app.session_state["best"] = False
        app.run()
        for family in ("goals","btts","handicap","corners","cards"):
            app.button_group(key="mc_match_market").set_value(family).run()
            self.assertFalse(app.exception, family)
            self.assertEqual(len(app.dataframe[0].value), 1)
            self.assertIn("Home", app.dataframe[0].value["Матч"].iloc[0])
        app.session_state["best"] = True
        app.run()
        for family in ("goals","btts","handicap","corners","cards"):
            app.button_group(key="mc_best_market").set_value(family).run()
            self.assertFalse(app.exception, family)
            self.assertFalse(app.dataframe)

    def test_dashboard_market_tabs_do_not_include_late_stale_or_repriced_events(self):
        from ui.tabs.dashboard import _secondary_market_groups
        self.assertTrue(all(not rows for rows in
                           _secondary_market_groups([self.card], self.kickoff).values()))
        stale = {**self.card, "model_history_stale": True}
        self.assertTrue(all(not rows for rows in _secondary_market_groups([stale], self.now).values()))
        missing = {**self.card, "total_market_odds": {"ТМ 2.5": 3.0}}
        self.assertIsNone(_secondary_market_groups([missing], self.now)["goals"][0]["odds"])

    def test_best_tab_keeps_approved_exact_fresh_price_only(self):
        from unittest.mock import patch
        from ui.tabs.dashboard import _secondary_market_groups
        event = {"family": "goals", "pick": "ТБ 2.5", "value_verified": True,
                 "fixture_id": self.fixture, "probability": .75, "odds": 1.8,
                 "date": "28.12", "match": "Home vs Away"}
        valid = dict(self.card, best_by_market={"goals": {"sentinel": True}})
        with patch("ui.tabs.dashboard.dashboard_all_market_candidates", return_value=[event]):
            self.assertEqual(len(_secondary_market_groups([valid], self.now, best_only=True)["goals"]), 1)
            for price in (1.35, 1.9):
                replaced = dict(valid, total_market_odds={"ТБ 2.5": price})
                self.assertFalse(_secondary_market_groups([replaced], self.now, best_only=True)["goals"])
            self.assertFalse(_secondary_market_groups([valid], self.now+timedelta(hours=1), best_only=True)["goals"])
