from unittest import TestCase

from model.selection_economics import economics, ticket


def entry(actual, price, day="2026-01-01"):
    row = dict(day=day, league="E0", cohort="test_2526", home="A", away="B", actual=actual,
               prices={"H": 4, "D": 3, "A": price} if price else {})
    return ticket(row, {"H": .1, "D": .2, "A": .7})


class EconomicsTests(TestCase):
    def test_only_price_of_selected_outcome_and_no_synthetic_losses(self):
        values = [entry("A", 1.5), entry("D", 1.2), entry("H", None), entry("A", 1.7)]
        result = economics(values, bootstrap=True)
        self.assertEqual((result["priced"], result["wins"], result["missing"]), (3, 2, 1))
        self.assertAlmostEqual(result["roi"], .2 / 3)
        self.assertAlmostEqual(result["break_even_winning_odds"], 1.5)
        self.assertAlmostEqual(result["mean_winning_odds"], 1.6)
        self.assertIsNone(result["roi_interval_95"])
        self.assertIsNone(values[2]["profit_units"])

    def test_empty_and_losses(self):
        for rows in ([], [entry("A", None)]):
            result = economics(rows)
            self.assertIsNone(result["roi"])
            self.assertIsNone(result["profit_units"])
        losses = economics([entry("D", 1.5), entry("H", 1.5, "2026-01-02")], bootstrap=True)
        self.assertEqual(losses["roi_interval_95"], [-1, -1])
        self.assertIsNone(losses["break_even_winning_odds"])

    def test_high_accuracy_can_lose(self):
        result = economics([entry("A", 1.1)] * 8 + [entry("H", 1.1)] * 2)
        self.assertEqual(result["profit_units"], -1.2)
        self.assertEqual(result["roi"], -.12)
