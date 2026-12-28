"""Regression cases for pre-match form estimates and cold starts."""

import tempfile
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from model.team_form import _asset, build_form, predict_form, score_trees
from ui.scanner_engine import _read_engine_cache, _write_engine_cache
from ui.tabs import dashboard


class TeamFormTest(unittest.TestCase):
    day = date(2026, 12, 28)

    def setUp(self):
        self.rows = [
            {
                "Date": self.day - timedelta(days=i),
                "HomeTeam": "Home",
                "AwayTeam": "Away",
                "FTHG": i % 3,
                "FTAG": 1,
                "Div": "D1",
                "League": "League",
            }
            for i in range(2, 7)
        ]
        self.game = (self.day, "D1", "League", "Home", "Away")

    def predict(self, rows, *games):
        return predict_form(build_form(rows, self.day), games or [self.game], self.day)

    def test_recent_results_need_verified_scores_and_matching_identity(self):
        from model.independent_forecasts import _fixture_identity
        from model.team_form import recent_results

        now = datetime(2026, 12, 28, 12, tzinfo=UTC)
        fixture = {"match": "Home vs Away", "div": "D1", "date_iso": "2026-12-26"}
        identity = _fixture_identity(fixture)[0]
        row = {
            "fixture_id": identity,
            "home_team": "Home",
            "away_team": "Away",
            "league": "League",
            "home_score": 3,
            "away_score": 1,
            "result": "H",
            "timing_verified": True,
            "forecast_at": "2026-12-25T10:00:00Z",
            "created_at": "2026-12-25T11:00:00Z",
            "kickoff_at": "2026-12-26T14:00:00Z",
            "settled_at": "2026-12-27T02:00:00Z",
            "probabilities": {"H": 0.5, "D": 0.3, "A": 0.2},
        }
        # A newer game in a different division must not hide this verified result.
        archive = self.rows[1:] + [dict(self.rows[0], Div="D2", League="Other")]

        def score(item):
            results = tuple(recent_results([item], now))
            return predict_form(
                build_form(archive, self.day, results), [self.game], self.day
            )[0]

        self.assertIsNotNone(score(row))
        self.assertIsNone(score(dict(row, settled_at="2026-12-28T01:00:00Z")))
        self.assertIsNone(score(dict(row, away_score=4)))
        self.assertIsNone(score(dict(row, home_team="Other")))
        self.assertIsNone(score(dict(row, timing_verified=False)))
        baseline = self.predict(self.rows)
        history = build_form(self.rows, self.day, tuple(recent_results([row], now)))
        self.assertEqual(predict_form(history, [self.game], self.day), baseline)

    def test_native_catboost_parity(self):
        expected = [[0.4072559800223238, 0.3175418134679488, 0.2752022065097274]]
        np.testing.assert_allclose(
            score_trees(np.zeros((1, 22)), _asset()), expected, atol=1e-12, rtol=0
        )

    def test_date_embargo_and_duplicates(self):
        baseline = self.predict(self.rows)
        self.assertAlmostEqual(sum(baseline[0].values()), 1.0)
        injected = [
            dict(self.rows[0], Date=self.day + timedelta(days=i), FTHG=9)
            for i in [-1, 0, 1]
        ]
        self.assertEqual(
            self.predict(self.rows[::-1] + self.rows + injected + [{}, None]), baseline
        )
        self.assertEqual(self.predict(self.rows + [dict(self.rows[0], FTHG=9)]), [None])

    def test_missing_and_stale(self):
        self.assertEqual(self.predict(self.rows[:-1]), [None])
        self.assertEqual(
            self.predict(
                self.rows,
                (self.day + timedelta(days=161), *self.game[1:]),
                (self.day, "D2", "League", "Home", "Away"),
                (self.day, "D1", "League", "Unknown", "Away"),
            ),
            [None] * 3,
        )

    def test_legacy_requires_unambiguous_league(self):
        game = (self.day, None, *self.game[2:])
        self.assertEqual(self.predict(self.rows, game), self.predict(self.rows))
        self.assertEqual(
            self.predict(self.rows + [dict(r, Div="D2") for r in self.rows], game),
            [None],
        )

    def test_recheck_kickoff_after_predicting(self):
        now = datetime(2026, 12, 28, tzinfo=UTC)
        rows = [
            (
                now + timedelta(minutes=i),
                {"home": "Home", "away": "Away", "league": "League"},
            )
            for i in (1, 2)
        ]
        with (
            patch.object(dashboard, "load_scan_schedule_snapshot", return_value={}),
            patch.object(dashboard, "schedule_preview_rows", return_value=rows),
            patch.object(
                dashboard, "_form_predictions", return_value=self.predict(self.rows) * 2
            ),
            patch.object(dashboard, "datetime") as clock,
            patch.object(dashboard, "st") as st,
        ):
            clock.now.return_value = rows[0][0]
            dashboard._form_preview(now)
            self.assertEqual(
                [r["Начало"] for r in st.dataframe.call_args.args[0]], ["28.12 00:02"]
            )

    def test_streaming_cache_survives_failed_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.gz"
            _write_engine_cache(path, "key", self.rows)
            with (
                self.assertRaises(RuntimeError),
                patch("pickle.dump", side_effect=RuntimeError),
            ):
                _write_engine_cache(path, "other", None)
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(_read_engine_cache(path)["engine"], self.rows)
            path.write_bytes(path.read_bytes()[:-2])
            with self.assertRaises(EOFError):
                _read_engine_cache(path)
