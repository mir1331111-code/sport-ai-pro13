import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from data.context_data import fixture_row_key
from model.forecast_ledger import ForecastLedger
from model.forecast_quality import league_favorite_reliability
from model.player_context_audit import evaluate_player_context
from model.prematch_benchmark import evaluate_shared_market_variants, prematch_cohorts
from model.prematch_challenger import VERSION
from model.prematch_refresh import MODEL_VERSION, recent_refreshes, refresh_market_lines
from model.prematch_selection import evaluate_live_selection
from ui.tabs.dashboard import _as_market_forecast, _focus_fixtures


MODEL = {"H": .60, "D": .22, "A": .18}


class RollingOddsTests(unittest.TestCase):
    def setUp(self):
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.ledger = ForecastLedger(Path(storage.name) / "sports.sqlite")
        self.now = datetime.now(timezone.utc) + timedelta(minutes=1)
        self.kickoff = self.now + timedelta(hours=1)
        self.model_at = self.now - timedelta(hours=2)
        matchday = self.kickoff.date().isoformat()
        self.fixture_id = f"ind:{matchday}:rolling"
        self.forecast_key = f"{self.fixture_id}|{MODEL_VERSION}"
        self.card = {
            "fixture_id": self.fixture_id, "main_forecast_key": self.forecast_key,
            "div": "E0", "league": "Premier League",
            "date_iso": matchday, "kickoff_utc": self.kickoff.isoformat(),
            "home_team": "Arsenal", "away_team": "Liverpool", "sstats_event_id": "ABCd1234",
            "model_forecast_at": self.model_at.isoformat(), "model_support_status": "team_supported",
            "p1": .60, "px": .22, "p2": .18,
            "market_odds_source_by_pick": {"П1": "no_market"},
        }
        self.ledger.record_prediction(
            forecast_key=self.forecast_key, fixture_id=self.fixture_id, home_team="Arsenal", away_team="Liverpool",
            model_version=MODEL_VERSION, league="Premier League", probabilities=MODEL, forecast_at=self.model_at,
            kickoff_at=self.kickoff, timing_verified=True, challenger={"version": VERSION, "probabilities": MODEL},
        )
        prices = {"П1": 2.00, "X": 3.80, "П2": 4.50}
        self.ts = self.now.isoformat()
        self.quote = {
            **prices, "bookmaker_by_pick": dict.fromkeys(prices, "Other Book"),
            "odds_received_at": self.ts, "odds_provider_updated_at": self.ts,
            "one_x_two_diagnostics": {"status": "confirmed", "complete_lines": [
                {"bookmaker": "Other Book", "quotes": prices},
                {"bookmaker": "Pinnacle", "quotes": {"П1": 1.24, "X": 7.0, "П2": 14.0}},
                {"bookmaker": "Bet365", "quotes": {"П1": 1.15, "X": 7.5, "П2": 14.0}},
            ]},
        }

    def test_refresh_reuses_original_model_and_prioritizes_validated_book(self):
        fetch = Mock(return_value=(self.quote, "confirmed"))
        attempts = {}
        report = refresh_market_lines(
            self.ledger, [self.card], "fake-key", attempts, now=self.now, clock=lambda: self.now, fetch=fetch,
        )
        self.assertEqual((report["checked"], report["stored"], report["status"]), (1, 1, {"verified": 1}))
        self.assertEqual(report["matches"][0]["reason"], "verified")
        retry = refresh_market_lines(
            self.ledger, [self.card], "fake-key", attempts, now=self.now, clock=lambda: self.now, fetch=fetch,
        )
        self.assertEqual(retry["checked"], 0)
        self.assertEqual(fetch.call_count, 1)
        self.assertNotIn("market_odds", self.card)
        refreshed = recent_refreshes(self.ledger, self.now)
        fixture, = _focus_fixtures([self.card], self.now, refreshed).values()
        self.assertEqual(fixture["quotes"]["П1"]["bookmaker"], "Other Book")
        self.assertEqual(_as_market_forecast(fixture)["quotes"]["П1"]["bookmaker"], "Bet365")
        self.assertGreater(fixture["verified_forecast"]["П1"], .75)
        self.assertEqual(recent_refreshes(self.ledger, self.now + timedelta(minutes=31)), {})

        self.ledger.settle(self.forecast_key, "H", home_score=1, away_score=0,
                           settled_at=self.kickoff + timedelta(hours=2))
        snaps = self.ledger.market_snapshot_rows()
        self.assertEqual(evaluate_live_selection(snaps), {"eligible": 1, "selected": 1, "settled": 1, "hits": 1})
        cohort = prematch_cohorts(snaps, provider_time_only=True)["До 2 часов"]
        self.assertEqual(cohort[0]["model"], MODEL)
        report = evaluate_shared_market_variants(cohort)
        self.assertEqual(report["matches"], 1)
        self.assertEqual(set(report["scores"]), {"model", "catboost", "market", "consensus", "blend"})

    def test_stale_data_and_started_matches_do_not_append_snapshots(self):
        stale = {**self.quote, "odds_provider_updated_at": (self.now - timedelta(minutes=31)).isoformat()}
        fetch = Mock(return_value=(stale, "confirmed"))
        report = refresh_market_lines(
            self.ledger, [self.card], "fake-key", {}, now=self.now, clock=lambda: self.now, fetch=fetch,
        )
        self.assertEqual((report["checked"], report["stored"], report["status"]), (1, 0, {"stale": 1}))
        self.assertEqual(refresh_market_lines(
            self.ledger, [self.card], "fake-key", {}, now=self.now, clock=lambda: self.kickoff, fetch=fetch,
        )["checked"], 0)
        self.assertEqual(self.ledger.market_snapshot_rows(), [])


class PlayerAuditTests(unittest.TestCase):
    def test_out_of_time_context_and_favorite_reliability(self):
        start = datetime(2026, 1, 1, 15, tzinfo=timezone.utc)
        forecasts, contexts = [], []
        home, away = "Alpha Club", "Beta City"
        home_xi = [f"Alpha {player}" for player in range(11)]
        away_xi = [f"Beta {player}" for player in range(11)]
        for day in range(36):
            kickoff = start + timedelta(days=day)
            matchday = kickoff.date().isoformat()
            forecasts.append({
                "fixture_id": f"ind:{matchday}:test", "kickoff_at": kickoff.isoformat(),
                "forecast_at": (kickoff - timedelta(hours=2)).isoformat(),
                "created_at": (kickoff - timedelta(hours=2)).isoformat(), "timing_verified": True,
                "home_team": home, "away_team": away, "league": "Test league",
                "probabilities": MODEL, "result": "HDA"[day % 3],
                "home_score": int(day % 3 == 0), "away_score": int(day % 3 == 2),
                "settled_at": (kickoff + timedelta(hours=2)).isoformat(),
            })
            contexts.append({
                "fixture_id": "|".join(fixture_row_key(home, away, matchday)), "kickoff_at": kickoff.isoformat(),
                "observed_at": (kickoff - timedelta(hours=1)).isoformat(),
                "payload_json": json.dumps({"lineup": {
                    "is_confirmed": True,
                    "home": {"starting_xi": home_xi if day % 3 != 2 else [*home_xi[:-1], "Alpha substitute"]},
                    "away": {"starting_xi": away_xi},
                }, "injuries_is_confirmed": True, "injuries": (
                    [{"player_name": home_xi[-1], "team_name": home}] if day % 3 == 2 else []
                )}),
            })
        contexts.append({**contexts[-1], "observed_at": contexts[-1]["kickoff_at"]})
        with patch("model.player_context_audit.MIN_FIT_MATCHES", 12), patch("model.player_context_audit.MIN_OUTCOME_MATCHES", 2):
            # ContextStore.snapshots returns decoded payloads.
            saved_contexts = [
                {**{key: value for key, value in row.items() if key != "payload_json"},
                 "payload": json.loads(row["payload_json"])} for row in contexts
            ]
            report = evaluate_player_context(forecasts, saved_contexts)
        self.assertEqual(report["lineups"], 36)
        self.assertEqual(report["pairs"], 33)
        self.assertGreater(report["test"], 0)
        self.assertEqual(set(report["scores"]), {"base", "lineup", "injuries", "combined"})
        self.assertTrue(all(score["n"] == report["test"] for score in report["scores"].values()))
        self.assertNotEqual(report["scores"]["lineup"]["log_loss"], report["scores"]["base"]["log_loss"])
        row, = league_favorite_reliability([*forecasts, forecasts[0], {**forecasts[0], "timing_verified": False}])
        self.assertEqual((row["hits"], row["settled"], row["coverage"]), (12, 36, 1.0))
