import unittest
from datetime import datetime, timedelta, timezone

from model.adaptive_market import evaluate_adaptive_market
from model.prematch_benchmark import pooled_prematch_cohort


class AdaptiveMarketTests(unittest.TestCase):
    def make_rows(self, n=240):
        start = datetime(2026, 8, 1, 13, tzinfo=timezone.utc)
        rows = []
        for i in range(n):
            date = start + timedelta(days=i // 4, minutes=i % 4)
            division = "E0" if i % 2 == 0 else "F1"
            lead = "До 2 часов" if i % 4 < 2 else "От 6 до 24 часов"
            kickoff = date + timedelta(hours=1 if i % 4 < 2 else 8)
            market = {"H": 0.60, "D": 0.24, "A": 0.16}
            rows.append({
                "fixture_id": f"fixture-{i}", "lead": lead, "division": division,
                "rank": (date, date, date), "matchday": date.date().isoformat(),
                "recorded_at": date.isoformat(), "kickoff_at": kickoff.isoformat(),
                "settled_at": (kickoff + timedelta(hours=2)).isoformat(),
                "result": "H" if division == "E0" else "A",
                "home_score": 2 if division == "E0" else 0, "away_score": 1,
                "model": {"H": 0.79, "D": 0.13, "A": 0.08},
                "market": market, "consensus": {"probabilities": market, "books": 2},
            })
        return rows

    def evaluate(self, rows):
        cohorts = {lead: [row for row in rows if row["lead"] == lead] for lead in {row["lead"] for row in rows}}
        return evaluate_adaptive_market(cohorts, pooled_prematch_cohort(cohorts))

    def test_weights_use_only_confirmed_past_results_and_small_groups_fall_back(self):
        rows = self.make_rows()
        baseline = self.evaluate(rows)
        self.assertEqual(baseline["training"], 168)
        self.assertEqual(baseline["test"], 72)
        self.assertGreater(baseline["weights"][("E0", "До 2 часов")], baseline["weights"][("F1", "До 2 часов")])
        self.assertLess(baseline["scores"]["adaptive"]["brier"], baseline["scores"]["fixed"]["brier"])

        row = rows[0]
        row["settled_at"] = rows[-1]["settled_at"]   # Result reaches the journal after the test starts.
        with_late = self.evaluate(rows)
        self.assertEqual(with_late["training"], 167)
        weight = with_late["weights"][("E0", "До 2 часов")]
        row.update(result="A", home_score=0, away_score=2)
        self.assertEqual(weight, self.evaluate(rows)["weights"][("E0", "До 2 часов")])
        for row in rows:
            if row["division"] == "E0":
                row["division"] = row["fixture_id"]
        fallback = self.evaluate(rows)
        self.assertEqual(len({weight for (division, lead), weight in fallback["weights"].items()
                              if division.startswith("fixture-") and lead == "До 2 часов"}), 1)

    def test_small_sample_reports_consensus_before_learning_adaptive_weight(self):
        report = self.evaluate(self.make_rows(20))
        self.assertEqual(report["settled"], 20)
        self.assertIn("consensus", report["scores"])
        self.assertNotIn("adaptive", report["scores"])
