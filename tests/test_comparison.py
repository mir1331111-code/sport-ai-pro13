from datetime import datetime, timedelta, timezone
import unittest

from ui.comparison import summary
from ui.tabs.dashboard import _board_rows, _focus_fixtures


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.prices = {"П1": 4.1, "X": 3.4, "П2": 1.9}
        self.card = {
            "match_ru": "Команда А — Команда Б",
            "fixture_id": "demo", "kickoff_utc": (self.now + timedelta(hours=1)).isoformat(),
            "home_badge": "javascript:alert(1)", "away_badge": "//example.org/b.png",
            "market_odds": self.prices, "odds_source": "sstats",
            "bookmaker_by_pick": dict.fromkeys(self.prices, "Pinnacle"),
            "odds_received_at_by_pick": dict.fromkeys(self.prices, self.now.isoformat()),
            "p1": .16, "px": .21, "p2": .63, "model_support_status": "team_supported",
        }

    def build(self):
        fixtures = _focus_fixtures([self.card], self.now)
        (key, f), = fixtures.items()
        return summary(key, f, _board_rows(fixtures, {}, self.now)[0])

    def test_matching_pick_and_quote(self):
        item = self.build()
        self.assertEqual(item["names"], ["Команда А", "Команда Б"])
        self.assertEqual(item["badges"], ["", "https://example.org/b.png"])
        self.assertEqual(item["k"], 2)
        self.assertAlmostEqual(item["ev"], .63 * 1.9 - 1)
        self.assertAlmostEqual(item["fair"], 1 / .63)

    def test_ev_requires_provider_time_history_and_plausible_price(self):
        self.assertIn("Нет времени", self.build()["warning"])
        self.card["odds_provider_updated_at"] = self.now.isoformat()
        self.assertFalse(self.build()["warning"])
        self.card["model_history_stale"] = True
        self.assertIn("данных", self.build()["warning"])
        self.card["model_history_stale"] = False
        self.prices["П2"] = 2.1
        self.assertIn("цену", self.build()["warning"])

    def test_no_expected_return_for_market_only(self):
        self.card["model_support_status"] = "prior_only"
        row = self.build()
        self.assertEqual(row["price"], 1.9)
        self.assertIsNone(row["ev"])

    def test_no_stale_prices_or_ev_and_stable_bookmark(self):
        key = self.build()["id"]
        self.now += timedelta(minutes=31)
        item = self.build()
        self.assertIsNone(item["price"])
        self.assertIsNone(item["ev"])
        self.assertEqual(item["id"], key)
