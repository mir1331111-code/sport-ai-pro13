import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from data.team_names import normalize_team
from model.display_audit import BASE_VERSION, _snapshot
from model.engine import Engine
from model.error_learner import POOLED_CALIBRATION_METHOD
from model.forecast_ledger import ForecastLedger
from model.historical_match_stats import HistoricalMatchStats
from model.incremental import append_recent_training_rows, record_training_manifest
from model.independent_forecasts import record_scan_forecasts
from model.joint_poisson_validation import evaluate_candidate
from model.scan_prediction import comparison_models, rating_prediction
from model.team_ratings import TeamRatings, VERSION, saved_rating
from model.training import prepare_completed_training_rows
from ui.tabs.dashboard import _preferred_board_forecast


DAY = date(2026, 12, 20)
STRONG, WEAK = "Northern Town", "Southern Club"


def history():
    games = []
    for i in range(120):
        first, second = [(STRONG, WEAK), ("East", "West"), (STRONG, "East"), ("West", WEAK)][i % 4]
        home, away = (first, second) if i % 8 < 4 else (second, first)
        games.append(dict(Div="E0", Date=(DAY - timedelta(days=i + 2)).isoformat(),
                          HomeTeam=home, AwayTeam=away, FTHG=2, FTAG=1,
                          AvgH=1.7 if home == first else 4.6, AvgD=3.7,
                          AvgA=4.6 if home == first else 1.7))
    return games


def fit(rows, day=DAY):
    model = TeamRatings()
    for row in rows:
        model.add(row)
    return model.predict("E0", STRONG, WEAK, as_of=day)


class TeamRatingsTests(unittest.TestCase):
    def test_complete_past_games_only_and_no_target_line(self):
        rows = history()
        expected = fit(rows)
        self.assertAlmostEqual(sum(expected.values()), 1)
        self.assertGreater(expected["H"], expected["A"])
        extras = [dict(rows[0], Date=DAY + timedelta(days=offset), AvgH=4.6, AvgA=1.7)
                  for offset in (-401, -1, 0, 1)]
        other = dict(rows[1], HomeTeam=WEAK, AwayTeam=STRONG)
        extras.extend([dict(other, FTHG=None), dict(other, AvgH="NaN"), dict(other, Div="D1"),
                       dict(other, AvgA=None, AvgCA=4.6), dict(other, AvgD=1.1)])
        self.assertEqual(expected, fit(reversed(rows + extras)))
        self.assertEqual(expected, fit([dict(row, FTHG=0, FTAG=3) for row in rows]))

    def test_sparse_stale_and_contradictory_archives(self):
        rows = history()[:100]
        self.assertIsNotNone(fit(rows))
        self.assertIsNone(fit(rows[:-1] * 2))
        self.assertIsNone(fit(rows, DAY + timedelta(days=121)))
        conflict = dict(rows[0], FTAG=4)
        self.assertIsNone(fit([conflict, *rows, rows[0]]))
        self.assertIsNone(fit([*rows, conflict]))
        self.assertIsNone(fit([dict(r, HomeTeam="Random") if r["HomeTeam"] == STRONG else
                               dict(r, AwayTeam="Random") if r["AwayTeam"] == STRONG else r
                               for r in rows[:-4]] + rows[-4:]))

    def test_cached_and_incremental_archive_without_file_upload(self):
        prepared, _ = prepare_completed_training_rows({"E0": [history()]}, ["E0"])
        engine = Engine(matrix_n=8)
        engine.match_stats = HistoricalMatchStats()
        record_training_manifest(engine, prepared[:-1])
        append_recent_training_rows(engine, prepared[-1:])
        self.assertEqual(len(engine.comparison_rows), 120)
        joint, ratings = comparison_models(engine, [], as_of=DAY, divisions={"E0"})
        self.assertIsNotNone(joint.predict("E0", STRONG, WEAK))
        predict = lambda support: rating_prediction(
            ratings, {"model_support_status": support}, "E0", STRONG, WEAK, as_of=DAY)
        self.assertEqual(predict("team_supported"), fit(history()))
        self.assertIsNone(predict("league_only"))
        self.assertIsNone(ratings.predict("D1", STRONG, WEAK, as_of=DAY))

    def test_expanded_archive_survives_incremental_training(self):
        games = [dict(game, Div="E1") for game in history()]
        prepared, _ = prepare_completed_training_rows({"E1": [games]}, ["E1"])
        engine = Engine(matrix_n=12)
        engine.match_stats = HistoricalMatchStats()
        record_training_manifest(engine, prepared[:-1])
        append_recent_training_rows(engine, prepared[-1:])
        joint, ratings = comparison_models(engine, [], as_of=DAY, divisions={"E1"})
        self.assertEqual(ratings.predict("E1", STRONG, WEAK, as_of=DAY), fit(history()))
        self.assertIsNone(joint.predict("E1", STRONG, WEAK))

    def test_exact_provider_aliases_keep_reserves_separate(self):
        for club, alias in [("Nott'm Forest", "Nottingham Forest"), ("Betis", "Real Betis"),
                            ("Ath Bilbao", "Athletic Club"), ("Ipswich", "Ipswich Town"),
                            ("FC Cologne", "FC Koln"), ("SC Paderborn 07", "Paderborn"),
                            ("Racing Santander", "Santander"), ("Hamburg SV", "Hamburg"),
                            ("SV Elversberg", "Elversberg"), ("Deportivo La Coruña", "La Coruna")]:
            self.assertEqual(normalize_team(club), normalize_team(alias))
            self.assertNotEqual(normalize_team(club), normalize_team(alias + " U21"))


class RatingBoardTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.kickoff = self.now + timedelta(hours=4)
        self.card = dict(match=f"{STRONG} vs {WEAK}", div="E0", league="England",
                         date_iso=self.kickoff.date().isoformat(), kickoff_utc=self.kickoff.isoformat(),
                         model_forecast_at=self.now.isoformat(), model_support_status="team_supported",
                         p1=.45, px=.3, p2=.25, rating_version=VERSION,
                         rating_forecast={"H": .24, "D": .27, "A": .49})
        self.fixture = dict(card=self.card, verified_forecast=None, market_only=False,
                            context_adjusted=False, kickoff=self.kickoff, forecast_model_weight=None,
                            model_for_audit={"H": .45, "D": .3, "A": .25})

    def test_only_current_complete_version_can_be_displayed(self):
        for override in [dict(rating_version="old"), dict(div="E1"), dict(rating_forecast={"H": .2}),
                         dict(model_support_status="league_only")]:
            self.assertIsNone(saved_rating({**self.card, **override}))
        shown = _preferred_board_forecast(self.fixture, self.now)
        audit = json.loads(_snapshot(shown, self.now))
        self.assertEqual(audit["source"], "rating")
        self.assertEqual(audit["variants"]["display"], self.card["rating_forecast"])
        self.assertEqual(audit["variants"]["base"], self.fixture["model_for_audit"])
        self.assertEqual(self.card["p1"], .45)
        self.assertIs(_preferred_board_forecast(self.fixture, self.kickoff), self.fixture)

    def test_existing_sources_keep_priority(self):
        for override in [dict(context_adjusted=True), dict(forecast_model_weight=.4), dict(market_only=True)]:
            fixture = {**self.fixture, **override}
            self.assertIs(_preferred_board_forecast(fixture, self.now), fixture)
        self.card["learning_decision"] = dict(correction_enabled=True,
                                              learning_report={"method": POOLED_CALIBRATION_METHOD},
                                              probabilities=self.fixture["model_for_audit"])
        self.assertEqual(_preferred_board_forecast(self.fixture, self.now)["display_source"], "calibrated")
        self.fixture.update(verified_forecast={"П1": .5, "X": .25, "П2": .25}, verified_quotes={},
                            quote_at=self.now, selection_summary=None)
        self.assertEqual(_preferred_board_forecast(self.fixture, self.now)["display_source"], "market")

    def test_first_scan_pair_is_immutable_and_only_verified_ft_is_scored(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.sqlite"
            first = record_scan_forecasts([self.card], db_path=path)
            self.assertEqual(first["rating_recorded"], 1)
            self.card["rating_forecast"] = self.fixture["model_for_audit"]
            self.assertEqual(record_scan_forecasts([self.card], db_path=path)["rating_recorded"], 0)
            ledger = ForecastLedger(path)
            for row in ledger.rows():
                ledger.settle(row["forecast_key"], "A", home_score=1, away_score=2,
                              settled_at=self.kickoff + timedelta(hours=2))
            pending = evaluate_candidate(ledger, BASE_VERSION, VERSION, as_of=self.now)
            self.assertEqual((pending["recorded"], pending["all"]["matches"]), (1, 0))
            scores = evaluate_candidate(ledger, BASE_VERSION, VERSION,
                                        as_of=self.kickoff + timedelta(hours=3))["all"]["scores"]
            self.assertEqual(scores["candidate"]["accuracy"], 1)
            self.assertEqual(scores["baseline"]["accuracy"], 0)
