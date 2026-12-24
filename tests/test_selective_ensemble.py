"""The offline fit stays a versioned, pre-match-only shadow candidate."""
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

from config import APP_VERSION
from model.forecast_ledger import ForecastLedger
from model.independent_forecasts import record_scan_forecasts
from model.joint_poisson_validation import evaluate_candidate
from model.selective_ensemble import VERSION, MIN_PROBABILITY, selective_ensemble
from model.team_ratings import VERSION as RATING_VERSION

BASE = {"H": .55, "D": .25, "A": .20}
RATING = {"H": .75, "D": .15, "A": .10}


class SelectiveEnsembleTests(unittest.TestCase):
    def card(self, home="Northern Town"):
        now = datetime.now(timezone.utc) - timedelta(seconds=1)
        kickoff = now + timedelta(hours=2)
        return dict(match=f"{home} vs Southern Club", div="E0", league="England",
                    date_iso=kickoff.date().isoformat(), kickoff_utc=kickoff.isoformat(),
                    model_forecast_at=now.isoformat(), model_support_status="team_supported",
                    model_matrix_n=12, home_venue_history_matches=10, away_venue_history_matches=12,
                    raw_model_probabilities=BASE, p1=.55, px=.25, p2=.20,
                    rating_forecast=RATING, rating_version=RATING_VERSION,
                    joint_poisson_forecast={"H": .63, "D": .22, "A": .15})

    def test_frozen_weights_ignore_current_prices_and_require_history(self):
        card = self.card()
        p = selective_ensemble(card, BASE)
        self.assertAlmostEqual(p["H"], .70)
        self.assertAlmostEqual(p["D"], .175)
        self.assertAlmostEqual(p["A"], .125)
        self.assertEqual(selective_ensemble({**card, "market_odds": {"П1": 99}}, BASE), p)
        for change in ({"model_matrix_n": 9}, {"model_history_stale": True}, {"div": "E1"},
                       {"home_venue_history_matches": 9}, {"away_venue_history_matches": None},
                       {"rating_version": "old"}, {"joint_poisson_forecast": None},
                       {"model_support_status": "prior_only"}):
            with self.subTest(change=change):
                self.assertIsNone(selective_ensemble({**card, **change}, BASE))

    def test_immutable_shadow_pairs_count_pending_and_confirmed_results(self):
        cards = [self.card("Arsenal"), self.card("Everton"), self.card("Chelsea")]
        cards[2]["rating_forecast"] = {"H": .40, "D": .35, "A": .25}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.sqlite"
            result = record_scan_forecasts(cards, db_path=path)
            self.assertEqual(result["selective_ensemble_recorded"], 3)
            self.assertEqual(record_scan_forecasts(cards, db_path=path)["selective_ensemble_recorded"], 0)
            ledger = ForecastLedger(path)
            main_version = f"main-model-v{APP_VERSION}"
            initial = evaluate_candidate(ledger, main_version, VERSION,
                                         as_of=datetime.now(timezone.utc), minimum=MIN_PROBABILITY)
            self.assertEqual((initial["recorded"], initial["selected_recorded"], initial["selected"]["matches"]), (3, 2, 0))
            self.assertAlmostEqual(initial["selection_coverage"], 2/3)
            for row in ledger.rows():
                if row["home_team"] != "Arsenal":
                    continue
                settled_at = datetime.fromisoformat(row["kickoff_at"]) + timedelta(hours=2)
                ledger.settle(row["forecast_key"], "H", home_score=2, away_score=1, settled_at=settled_at)
            later = datetime.now(timezone.utc) + timedelta(hours=6)
            report = evaluate_candidate(ledger, main_version, VERSION, as_of=later,
                                        minimum=MIN_PROBABILITY)
            self.assertEqual(report["selected_recorded"], 2)
            self.assertEqual(report["selected"]["matches"], 1)
            self.assertEqual(report["selected"]["scores"]["candidate"]["accuracy"], 1.0)
            self.assertEqual(report["selected"]["scores"]["baseline"]["accuracy"], 1.0)
            self.assertIsNone(report["selected"]["scores"]["candidate"]["confidence_intervals_95"]["accuracy"]["low"])
            self.assertTrue(all(r["probabilities"] == BASE for r in ledger.rows(model_version=main_version)))
            self.assertTrue(all(c["raw_model_probabilities"] == BASE for c in cards))
            with patch("ui.tabs.analytics.evaluate_candidate", return_value=report):
                app = AppTest.from_string("from ui.tabs.analytics import _render_selective_ensemble; _render_selective_ensemble(None, 'test')").run()
                self.assertFalse(app.exception)
                self.assertIn("1/1", app.metric[0].value)
                self.assertIn("Цель не подтверждена", app.info[0].value)

    def test_report_rejects_future_as_of_or_mismatched_kickoff(self):
        base = self.card()
        with tempfile.TemporaryDirectory() as tmp:
            ledger = ForecastLedger(Path(tmp) / "audit.sqlite")
            record_scan_forecasts([base], db_path=ledger.db_path)
            version = f"main-model-v{APP_VERSION}"
            self.assertEqual(evaluate_candidate(ledger, version, VERSION,
                as_of=datetime.now(timezone.utc)-timedelta(days=1), minimum=MIN_PROBABILITY)["recorded"], 0)
            rows = ledger.rows(model_version=VERSION)
            rows[0]["kickoff_at"] = (datetime.fromisoformat(rows[0]["kickoff_at"]) + timedelta(minutes=30)).isoformat()
            original_rows = ledger.rows
            with patch.object(ledger, "rows", side_effect=lambda **kwargs: rows if kwargs["model_version"] == VERSION else original_rows(**kwargs)):
                self.assertEqual(evaluate_candidate(ledger, version, VERSION, minimum=MIN_PROBABILITY)["recorded"], 0)
