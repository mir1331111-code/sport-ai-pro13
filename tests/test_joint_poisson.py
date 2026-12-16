import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from config import APP_VERSION
from model.forecast_ledger import ForecastLedger
from model.independent_forecasts import record_scan_forecasts
from model.joint_poisson import JOINT_POISSON_VERSION, JointPoisson
from model.joint_poisson_validation import evaluate_joint_poisson


class JointPoissonTests(unittest.TestCase):
    def test_fit_uses_only_completed_games_before_the_forecast_date(self):
        cutoff = date(2026, 12, 15)
        history = [{
            "Div": "L", "Date": (cutoff - timedelta(days=offset)).isoformat(),
            "HomeTeam": "Northern Town", "AwayTeam": "Southern Club", "FTHG": 2, "FTAG": 1,
        } for offset in range(1, 81)]
        baseline = JointPoisson(history, as_of=cutoff, divisions={"L"})
        extras = [
            {**history[0], "Date": (cutoff + timedelta(days=offset)).isoformat(), "FTHG": 0, "FTAG": 20}
            for offset in range(3)
        ] + [{**history[1], "Div": "Other", "FTHG": 0, "FTAG": 20}]
        replay = JointPoisson(history + extras + [history[0]], as_of=cutoff, divisions={"L"})
        forecast = replay.predict("L", "Northern Town", "Southern Club")
        self.assertEqual(forecast, baseline.predict("L", "Northern Town", "Southern Club"))
        self.assertAlmostEqual(sum(forecast.values()), 1.0)
        self.assertGreater(forecast["H"], forecast["A"])
        self.assertIsNone(replay.predict("L", "Unknown City", "Southern Club"))

    def test_scan_records_an_immutable_pair_and_reports_the_same_final_score(self):
        now = datetime.now(timezone.utc)
        kickoff = now + timedelta(hours=4)
        card = {
            "match": "Northern Town vs Southern Club", "div": "L", "league": "League",
            "date_iso": kickoff.date().isoformat(), "kickoff_utc": kickoff.isoformat(),
            "model_forecast_at": now.isoformat(), "model_support_status": "team_supported",
            "p1": .45, "px": .3, "p2": .25,
            "joint_poisson_forecast": {"H": .24, "D": .27, "A": .49},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forecasts.sqlite"
            first = record_scan_forecasts([card], db_path=path)
            self.assertEqual((first["main_recorded"], first["joint_poisson_recorded"]), (1, 1))
            second = record_scan_forecasts([card], db_path=path)
            self.assertEqual((second["main_recorded"], second["joint_poisson_recorded"]), (0, 0))
            ledger = ForecastLedger(path)
            version = f"main-model-v{APP_VERSION}"
            self.assertEqual(evaluate_joint_poisson(ledger, version)["recorded"], 1)
            self.assertEqual(evaluate_joint_poisson(ledger, version)["all"]["matches"], 0)
            for row in ledger.rows():
                ledger.settle(row["forecast_key"], "A", home_score=1, away_score=2,
                              settled_at=kickoff + timedelta(hours=2))
            self.assertEqual(len(ledger.rows(model_version=JOINT_POISSON_VERSION)), 1)
            report = evaluate_joint_poisson(ledger, version)
            self.assertEqual(report["balanced"]["matches"], 1)
            self.assertEqual(report["all"]["scores"]["baseline"]["accuracy"], 0.0)
            self.assertEqual(report["all"]["scores"]["candidate"]["accuracy"], 1.0)
