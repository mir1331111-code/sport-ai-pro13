import unittest
from datetime import datetime, timedelta, timezone

from model.forecast_quality import match_league_reliability
from model.independent_forecasts import _fixture_identity
from model.opponent_form import OpponentForm, adjusted_form_probabilities, form_archive_report
from ui.tabs.dashboard import _focus_fixtures, _overview_match


NOW = datetime(2026, 12, 12, 14, tzinfo=timezone.utc)
LEAGUE = "Premier League"


def forecast_row(kickoff, home, away, division, probabilities, *, result=None):
    day = kickoff.date().isoformat()
    fixture_id, *_ = _fixture_identity({
        "date_iso": day, "div": division, "match": f"{home} vs {away}",
    })
    return {
        "fixture_id": fixture_id, "kickoff_at": kickoff.isoformat(), "league": LEAGUE,
        "home_team": home, "away_team": away, "probabilities": probabilities,
        "forecast_at": (kickoff - timedelta(hours=5)).isoformat(),
        "created_at": (kickoff - timedelta(hours=4)).isoformat(), "timing_verified": True,
        "result": result, "home_score": 2 if result == "H" else 0 if result == "A" else None,
        "away_score": 0 if result == "H" else 1 if result == "A" else None,
        "settled_at": (kickoff + timedelta(hours=3)).isoformat() if result else None,
    }


class ForecastEvidenceTests(unittest.TestCase):
    def test_similar_match_frequency_uses_exact_competition_and_verified_ft(self):
        prediction = {"H": .78, "D": .12, "A": .10}
        rows = [
            forecast_row(NOW - timedelta(days=4), "Alpha", "Beta", "E0", prediction, result="H"),
            forecast_row(NOW - timedelta(days=3), "Alpha", "Beta", "E0", prediction, result="A"),
            forecast_row(NOW - timedelta(days=2), "Alpha", "Beta", "EGY", prediction, result="H"),
            forecast_row(NOW - timedelta(days=1), "Alpha", "Beta", "E0", prediction),
        ]
        cohort = match_league_reliability(rows, division="E0", league=LEAGUE, probability=.78)
        self.assertEqual((cohort["hits"], cohort["settled"]), (1, 2))
        self.assertIsNone(match_league_reliability(rows, division="G", league=LEAGUE, probability=.78))

    def test_card_compares_original_with_context_only_when_verified_before_start(self):
        kickoff = NOW + timedelta(hours=1)
        baseline = {"H": .71, "D": .16, "A": .13}
        original = forecast_row(kickoff, "Arsenal", "Liverpool", "E0", baseline)
        stamp = (NOW - timedelta(minutes=15)).isoformat()
        card = {
            "fixture_id": original["fixture_id"], "kickoff_utc": kickoff.isoformat(), "div": "E0", "league": LEAGUE,
            "home_team": "Arsenal", "away_team": "Liverpool", "model_support_status": "team_supported",
            "p1": .71, "px": .16, "p2": .13, "model_forecast_at": original["forecast_at"],
            "api_context": {"timestamp": stamp, "lineup": {"is_confirmed": True, "timestamp": stamp,
                            "home": {"confirmed": True}, "away": {"confirmed": True}},
                            "injuries_is_confirmed": True, "injuries_timestamp": stamp},
            "context_forecasts": {"adjustment_applied": True, "Context": {"H": .78, "D": .12, "A": .10}},
        }
        fixture, = _focus_fixtures([card], NOW).values()
        self.assertAlmostEqual(fixture["forecast"]["П1"], .78)
        html = _overview_match(fixture, [original])
        for expected in ("Первый прогноз модели", "Текущая оценка", "71.0%", "78.0%", "+7.0 п.п.",
                         "Составы подтверждены", "Получены сведения о травмах", "Попадания модели в лиге"):
            self.assertIn(expected, html)

        future_context = {**card, "api_context": {"timestamp": (NOW + timedelta(minutes=2)).isoformat()}}
        fixture, = _focus_fixtures([future_context], NOW).values()
        self.assertAlmostEqual(fixture["forecast"]["П1"], .71)

    def test_form_excludes_current_day_and_keeps_probabilities_normalized(self):
        state = OpponentForm()
        for index in range(3, 0, -1):
            state.observe_day(NOW.date() - timedelta(days=index), [
                ("E0", "Arsenal", "Brighton", "H"),
                ("E0", "Fulham", "Liverpool", "A"),
            ])
        before = state.matchup("Arsenal", "Liverpool", "E0", NOW.date())
        state.observe_day(NOW.date(), [("E0", "Arsenal", "Liverpool", "A")])
        self.assertEqual(state.matchup("Arsenal", "Liverpool", "E0", NOW.date()), before)
        restored = OpponentForm.from_snapshot(state.snapshot())
        self.assertAlmostEqual(restored.matchup("Arsenal", "Liverpool", "E0", NOW.date())["gap"], before["gap"])
        baseline = {"H": .60, "D": .24, "A": .16}
        self.assertAlmostEqual(sum(adjusted_form_probabilities(baseline, before["gap"], .125).values()), 1)
        self.assertGreater(form_archive_report()["holdout"]["total"]["matches"], 2000)
