from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from model.forecast_ledger import ForecastLedger, _timestamp
from model.prematch_challenger import (
    BASE_MODEL_VERSION, VERSION, challenger_forecast, evaluate_live_challenger,
)
from ui.tabs.dashboard import _focus_fixtures, _overview_match


class PrematchChallengerTests(unittest.TestCase):
    def setUp(self):
        self.observed = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
        self.kickoff = self.observed + timedelta(hours=5)
        self.candidate = {"version": VERSION, "probabilities": {"H": 0.62, "D": 0.22, "A": 0.16}}

    def test_frozen_engine_scores_supported_team_history(self):
        prediction = {
            "p1": 0.55, "x": 0.26, "p2": 0.19, "lams": (1.7, 0.9),
            "p1_raw": 0.58, "x_raw": 0.24, "p2_raw": 0.18, "e": 0.61, "rho": -0.07,
            "h2h_n": 5, "home_team_history_matches": 80, "away_team_history_matches": 88,
            "home_rest_days": 5, "away_rest_days": 4, "model_support_status": "team_supported",
        }
        candidate = challenger_forecast(prediction, "E0", matrix_n=12)
        self.assertEqual(candidate["version"], VERSION)
        self.assertAlmostEqual(sum(candidate["probabilities"].values()), 1)
        self.assertGreater(candidate["probabilities"]["H"], candidate["probabilities"]["A"])
        self.assertIsNone(challenger_forecast(prediction, "E1", matrix_n=12))
        self.assertIsNone(challenger_forecast(prediction, "E0", matrix_n=10))
        prediction["model_support_status"] = "league_only"
        self.assertIsNone(challenger_forecast(prediction, "E0", matrix_n=12))

    def test_journal_excludes_results_without_a_saved_prematch_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = ForecastLedger(Path(directory) / "forecast.sqlite")
            for key, saved in (("ontime", self.observed + timedelta(minutes=5)), ("late", self.kickoff)):
                def fixed_timestamp(value, created=saved):
                    return _timestamp(created if value is None else value)

                with patch("model.forecast_ledger._timestamp", side_effect=fixed_timestamp):
                    ledger.record_prediction(
                        forecast_key=key, fixture_id=key, home_team="Home", away_team="Away",
                        model_version=BASE_MODEL_VERSION, probabilities={"H": 0.5, "D": 0.3, "A": 0.2},
                        forecast_at=self.observed, kickoff_at=self.kickoff, timing_verified=True,
                        challenger=self.candidate,
                    )
                ledger.settle(key, "H", home_score=2, away_score=1, settled_at=self.kickoff + timedelta(hours=2))
            rows = ledger.rows(challenger_only=True)
            self.assertEqual([row["fixture_id"] for row in rows], ["ontime"])
            report = evaluate_live_challenger(rows, model_version=BASE_MODEL_VERSION)
            self.assertEqual(report["matches"], 1)
            self.assertLess(report["scores"]["full"]["brier"], report["scores"]["engine"]["brier"])
            self.assertFalse(report["intervals"])
            self.assertFalse(report["promoted"])
            self.assertEqual(report["outcomes"]["full"]["H"]["correct"], 1)
            self.assertEqual(report["outcomes"]["full"]["D"]["predicted"], 0)
            pending = evaluate_live_challenger(rows, model_version=BASE_MODEL_VERSION, as_of=self.kickoff)
            self.assertEqual((pending["recorded"], pending["matches"]), (1, 0))

    def test_promotion_requires_paired_improvement_across_matchdays(self):
        rows = []
        for index in range(120):
            observed = self.observed + timedelta(days=index // 6)
            result = ("H", "D", "A")[index % 3]
            rows.append({
                "fixture_id": f"fixture-{index}", "model_version": BASE_MODEL_VERSION,
                "forecast_at": observed.isoformat(), "created_at": observed.isoformat(),
                "kickoff_at": (observed + timedelta(hours=5)).isoformat(),
                "settled_at": (observed + timedelta(hours=7)).isoformat(), "timing_verified": True,
                "result": result, "home_score": int(result == "H"), "away_score": int(result == "A"),
                "probabilities": {"H": .4, "D": .32, "A": .28},
                "challenger": {"version": VERSION, "probabilities": {
                    outcome: .7 if outcome == result else .15 for outcome in ("H", "D", "A")
                }},
            })
        report = evaluate_live_challenger(rows, model_version=BASE_MODEL_VERSION)
        self.assertTrue(report["promoted"])
        self.assertEqual(report["outcomes"]["full"]["D"]["correct"], 40)
        tied = [{**row, "challenger": {"version": VERSION, "probabilities": row["probabilities"]}} for row in rows]
        self.assertFalse(evaluate_live_challenger(tied, model_version=BASE_MODEL_VERSION)["promoted"])

    def test_dashboard_blends_only_a_verified_complete_line_in_a_tested_league(self):
        card = {
            "date_iso": "2026-12-09", "kickoff_utc": self.kickoff.isoformat(), "time": "17:00",
            "model_forecast_at": self.observed.isoformat(), "model_matrix_n": 12,
            "match": "Home — Away", "league": "English Premier League", "div": "E0",
            "p1": 0.5, "px": 0.3, "p2": 0.2, "model_support_status": "team_supported",
            "odds_source": "SStats",
            "market_odds": {"П1": 1.7, "X": 4.0, "П2": 5.0},
            "one_x_two_diagnostics": {"status": "confirmed", "complete_lines": [
                {"bookmaker": "Book", "quotes": {"П1": 1.7, "X": 4.0, "П2": 5.0}},
                {"bookmaker": "Second Book", "quotes": {"П1": 1.9, "X": 3.8, "П2": 4.5}},
            ]},
            "bookmaker_by_pick": dict.fromkeys(("П1", "X", "П2"), "Book"),
            "odds_received_at_by_pick": dict.fromkeys(("П1", "X", "П2"), self.observed.isoformat()),
        }
        now = self.observed + timedelta(minutes=1)
        fixture = next(iter(_focus_fixtures([card], now).values()))
        self.assertEqual(fixture["forecast_model_weight"], 0.25)
        self.assertAlmostEqual(fixture["forecast"]["П1"], 0.25 * 0.5 + 0.75 * fixture["market"]["П1"])
        html = _overview_match(fixture, [])
        self.assertIn("Прогноз модели без рынка", html)
        self.assertIn("Консенсус · букмекеров 2", html)
        stale, = _focus_fixtures([card], now + timedelta(minutes=31)).values()
        self.assertEqual(stale["forecast"], stale["model"])
        self.assertIn("снимок устарел", _overview_match(stale, []))
        for changed in (
            {**card, "div": "E1"},
            {**card, "market_odds": {"П1": 1.7, "X": 4.0}},
            {**card, "bookmaker_by_pick": {"П1": "Book", "X": "Book", "П2": "Other book"}},
            {**card, "odds_received_at_by_pick": {}},
        ):
            fixture = next(iter(_focus_fixtures([changed], now).values()))
            self.assertIsNone(fixture["forecast_model_weight"])
            self.assertEqual(fixture["forecast"], fixture["model"])
