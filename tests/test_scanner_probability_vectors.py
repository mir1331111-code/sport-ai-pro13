import unittest

from ui.tabs.scanner import _repeated_probability_vector_diagnostic


class RepeatedProbabilityVectorTests(unittest.TestCase):
    def test_detects_dominant_repeated_prior_vector_without_changing_cards(self):
        cards = [
            {"raw_model_probabilities": {"H": 0.42, "D": 0.29, "A": 0.29}},
            {"raw_model_probabilities": {"H": 0.4204, "D": 0.29, "A": 0.29}},
            {"raw_model_probabilities": {"H": 0.42, "D": 0.29, "A": 0.29}},
            {"raw_model_probabilities": {"H": 0.31, "D": 0.30, "A": 0.39}},
        ]
        before = [dict(card) for card in cards]

        result = _repeated_probability_vector_diagnostic(cards)

        self.assertIsNotNone(result)
        self.assertTrue(result["warning"])
        self.assertEqual(result["dominant_count"], 3)
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["unique_vectors"], 2)
        self.assertEqual(cards, before)

    def test_reports_healthy_vector_diversity_without_warning(self):
        cards = [
            {"p1": 0.51, "px": 0.27, "p2": 0.22},
            {"p1": 0.42, "px": 0.29, "p2": 0.29},
            {"p1": 0.32, "px": 0.31, "p2": 0.37},
            {"p1": 0.60, "px": 0.24, "p2": 0.16},
        ]

        result = _repeated_probability_vector_diagnostic(cards)

        self.assertIsNotNone(result)
        self.assertFalse(result["warning"])
        self.assertEqual(result["unique_vectors"], 4)

    def test_ignores_invalid_probability_rows(self):
        result = _repeated_probability_vector_diagnostic([
            {"p1": float("nan"), "px": 0.2, "p2": 0.8},
            {"p1": 0.5, "px": 0.3},
            {"p1": 0.42, "px": 0.29, "p2": 0.29},
        ])
        self.assertIsNotNone(result)
        self.assertEqual(result["total"], 1)
        self.assertFalse(result["warning"])


if __name__ == "__main__":
    unittest.main()
