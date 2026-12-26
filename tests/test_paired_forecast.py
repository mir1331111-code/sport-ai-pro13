from datetime import datetime, timedelta, timezone
import json
import unittest

from model.display_audit import _snapshot
from model.paired_forecast import agreed_favorite, agreement_summary, paired_forecast
from model.selective_ensemble import selective_ensemble
from model.team_ratings import saved_rating, VERSION
from ui.tabs.dashboard import _preferred_board_forecast


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.base = dict(H=.70, D=.20, A=.10)
        self.joint = dict(H=.60, D=.25, A=.15)
        self.card = dict(model_support_status="team_supported", model_matrix_n=12,
                         model_forecast_at=self.now.isoformat(), joint_poisson_forecast=self.joint)
        self.fixture = dict(card=self.card, verified_forecast=None, market_only=False,
                            context_adjusted=False, kickoff=self.now + timedelta(hours=1),
                            forecast_model_weight=None, model_for_audit=self.base)

    def test_blend_display_audit_and_priority(self):
        shown = _preferred_board_forecast(self.fixture, self.now)
        self.assertEqual(shown["display_source"], "paired")
        audit = json.loads(_snapshot(shown, self.now))["variants"]
        self.assertEqual(audit["display"], audit["paired"])
        self.assertEqual(audit["base"], self.base)
        self.assertAlmostEqual(audit["paired"]["H"], .65)
        for override in [dict(context_adjusted=True), dict(market_only=True),
                         dict(forecast_model_weight=.25), dict(kickoff=self.now)]:
            fixture = {**self.fixture, **override}
            self.assertIs(_preferred_board_forecast(fixture, self.now), fixture)

    def test_incomplete_stale_or_invalid(self):
        for change in (dict(model_support_status="league_only"), dict(model_history_stale=True),
                       dict(model_matrix_n=9), dict(joint_poisson_forecast=None),
                       dict(joint_poisson_forecast=dict(H=float("nan"), D=.2, A=.3))):
            self.assertIsNone(paired_forecast({**self.card, **change}, self.base))

    def test_agreement_and_verified_pairs_only(self):
        self.assertEqual(agreed_favorite(self.base, self.joint), "H")
        self.assertIsNone(agreed_favorite(self.base, dict(H=.1, D=.2, A=.7)))
        row = dict(fixture_id="a", timing_verified=True, probabilities=self.base, result="H",
                   home_score=1, away_score=0, forecast_at=self.now-timedelta(hours=5),
                   created_at=self.now-timedelta(hours=4), kickoff_at=self.now-timedelta(hours=3),
                   settled_at=self.now)
        other = dict(row, probabilities=self.joint)
        self.assertEqual(agreement_summary([row, row], [other], self.now), (1, 1, 1))
        for fields in (dict(timing_verified=False), dict(home_score=2), dict(created_at=self.now),
                       dict(settled_at=self.now+timedelta(days=1))):
            self.assertEqual(agreement_summary([row], [dict(other, **fields)], self.now), (0, 0, 0))

    def test_extended_league_rating_does_not_change_frozen_shadow(self):
        self.card.update(div="E1", rating_version=VERSION, rating_forecast=self.base,
                         home_venue_history_matches=20, away_venue_history_matches=20)
        self.assertEqual(saved_rating(self.card), self.base)
        self.assertEqual(_preferred_board_forecast(self.fixture, self.now)["display_source"], "rating")
        self.assertIsNone(selective_ensemble(self.card, self.base))
        self.assertIsNone(saved_rating(dict(self.card, div="G1")))
