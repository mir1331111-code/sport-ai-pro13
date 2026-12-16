import sqlite3
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from config import APP_VERSION
from model.forecast_ledger import ForecastLedger
from model.independent_forecasts import record_scan_forecasts
from model.joint_poisson import JOINT_POISSON_VERSION, JointPoisson
from model.joint_poisson_validation import _selection_outcomes, evaluate_joint_poisson


class JointPoissonTests(unittest.TestCase):
    def test_selection_thresholds_compare_the_same_outcome(self):
        baseline = {"H": .70, "D": .20, "A": .10}
        candidate = {"H": .75, "D": .10, "A": .15}
        self.assertEqual(_selection_outcomes(baseline, candidate), {
            "baseline": None, "poisson": "H", "agreement": "H",
        })
        self.assertIsNone(_selection_outcomes(baseline, {"H": .15, "D": .10, "A": .75})["agreement"])
        self.assertIsNone(_selection_outcomes(baseline, {"H": .7499, "D": .10, "A": .1501})["poisson"])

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
            "p1": .14, "px": .16, "p2": .70,
            "joint_poisson_forecast": {"H": .11, "D": .14, "A": .75},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forecasts.sqlite"
            first = record_scan_forecasts([card], db_path=path)
            self.assertEqual((first["main_recorded"], first["joint_poisson_recorded"]), (1, 1))
            second = record_scan_forecasts([card], db_path=path)
            self.assertEqual((second["main_recorded"], second["joint_poisson_recorded"]), (0, 0))
            ledger = ForecastLedger(path)
            version = f"main-model-v{APP_VERSION}"
            pending = evaluate_joint_poisson(ledger, version)
            self.assertEqual(pending["recorded"], 1)
            self.assertEqual(pending["all"]["matches"], 0)
            self.assertEqual(pending["selections"]["poisson"], {"selected": 1, "settled": 0, "hits": 0})
            self.assertEqual(pending["upcoming"][0]["rules"], ["poisson", "agreement"])
            for row in ledger.rows():
                ledger.settle(row["forecast_key"], "A", home_score=1, away_score=2,
                              settled_at=kickoff + timedelta(hours=2))
            self.assertEqual(len(ledger.rows(model_version=JOINT_POISSON_VERSION)), 1)
            report = evaluate_joint_poisson(ledger, version)
            self.assertEqual(report["all"]["matches"], 1)
            self.assertEqual(report["all"]["scores"]["baseline"]["accuracy"], 1.0)
            self.assertEqual(report["all"]["scores"]["candidate"]["accuracy"], 1.0)
            self.assertEqual(report["selections"]["agreement"], {"selected": 1, "settled": 1, "hits": 1})
            self.assertEqual(report["upcoming"], [])

            with sqlite3.connect(path) as conn:
                conn.execute("CREATE TABLE scan_run_fixtures (fixture_id, provider_fixture_id, kickoff_at)")
                conn.executemany("INSERT INTO scan_run_fixtures VALUES (?, ?, ?)", [
                    (card["fixture_id"], "sstats:12345", kickoff.isoformat()),
                    (card["fixture_id"], "sstats:12345", kickoff.isoformat()),
                ])
            self.assertEqual(evaluate_joint_poisson(ledger, version)["recorded"], 1)
            with sqlite3.connect(path) as conn:
                conn.execute("INSERT INTO scan_run_fixtures VALUES (?, ?, ?)",
                             ("rescheduled", "sstats:12345", (kickoff + timedelta(days=1)).isoformat()))
            report = evaluate_joint_poisson(ledger, version)
            self.assertEqual(report["excluded"], 1)
            self.assertEqual(report["selections"]["poisson"]["settled"], 0)
