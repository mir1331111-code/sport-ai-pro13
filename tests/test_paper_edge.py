import unittest
from model.paper_edge import accepted, freeze, groups, performance


class PaperEdgeTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(pick="H", reason="selected", blend={"H": .7, "D": .2, "A": .1},
                        odds={"H": 1.5, "D": 4, "A": 1.4}, result="H", league="L", bookmaker="One")

    def test_only_new_positive_frozen_selections(self):
        row = self.row
        self.assertFalse(accepted(row))
        row["edge_trial"] = freeze(row)
        self.assertTrue(accepted(row))
        self.assertFalse(accepted(dict(row, reason="movement")))
        self.assertFalse(accepted(dict(row, odds={"H": 1.4})))
        self.assertFalse(freeze(dict(row, odds={"H": 1/.7}))["accepted"])

    def test_paired_results_use_original_prices_and_exclude_pending(self):
        rows = [self.row, dict(self.row, result="A"), dict(self.row, result=None)]
        for dimension in ("league", "bookmaker", "odds"):
            [(name, pick, favorite)] = groups(rows, dimension)
            self.assertEqual(pick["n"], 2)
            self.assertEqual(pick["roi"], -.25)
            self.assertEqual(favorite["roi"], -.3)
        self.assertIsNone(performance(rows[-1:])["roi"])
