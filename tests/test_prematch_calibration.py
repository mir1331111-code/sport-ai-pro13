import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from model.prematch_calibration import (
    calibrated_probabilities, evaluate_calibration_experiment, fit_multinomial_calibration,
)


class PrematchCalibrationTests(unittest.TestCase):
    @staticmethod
    def observations():
        rows = []
        start = datetime(2026, 8, 1, 9, tzinfo=timezone.utc)
        for day in range(90):
            at = start + timedelta(days=day)
            for i, (result, home, away) in enumerate((('H', 2, 0), ('H', 1, 0), ('D', 1, 1), ('A', 0, 1), ('A', 0, 2))):
                rows.append({
                    'fixture_id': f'{day}-{i}', 'league': 'Small league' if i == 2 else 'Large league',
                    'matchday': at.date().isoformat(), 'recorded_at': at.isoformat(),
                    'kickoff_at': (at + timedelta(hours=2)).isoformat(),
                    'settled_at': (at + timedelta(hours=5)).isoformat(),
                    'model': {'H': .36, 'D': .37, 'A': .27},
                    'market': {'H': .40, 'D': .21, 'A': .39},
                    'result': result, 'home_score': home, 'away_score': away,
                })
        return rows

    def test_fit_corrects_an_overestimated_draw_and_preserves_a_probability_vector(self):
        # All input rows deliberately share the same probability vector. Only the
        # fitted class corrections can learn that one outcome is overestimated.
        source = np.tile([.36, .37, .27], (150, 1))
        fit = fit_multinomial_calibration(source, np.repeat([0, 1, 2], [60, 30, 60]))
        adjusted = calibrated_probabilities(source[:1], fit)[0]
        self.assertLess(adjusted[1], .30)
        self.assertGreater(adjusted[2], .32)
        self.assertAlmostEqual(float(np.sum(adjusted)), 1.0)
        extreme = calibrated_probabilities(np.asarray([[0.0, 1.0, 0.0]]), fit)[0]
        self.assertTrue(np.all(np.isfinite(extreme)))
        self.assertAlmostEqual(float(np.sum(extreme)), 1.0)

    def test_replays_only_then_known_results_and_uses_same_later_matches_for_all_variants(self):
        rows = self.observations()
        full = evaluate_calibration_experiment(rows)
        self.assertEqual((full['training'], full['evaluation']), (315, 135))
        self.assertEqual(full['matchdays'], 27)
        self.assertTrue(full['sufficient'])
        self.assertLess(full['calibration_delta']['brier'], 0)
        self.assertLess(full['calibration_delta']['log_loss'], 0)
        self.assertEqual(full['draw_bin']['n'], full['evaluation'])
        self.assertEqual(len(full['scores']), 6)
        self.assertLess(full['draw_bin']['averages'][1], full['draw_bin']['averages'][0])

        rows[0]['settled_at'] = '2026-11-03T19:00:00+00:00'
        replayed = evaluate_calibration_experiment(rows)
        self.assertEqual(replayed['training'], full['training'] - 1)
        self.assertEqual(replayed['evaluation'], full['evaluation'])

        small = evaluate_calibration_experiment(rows, league='Small league')
        self.assertEqual(small['models_by_league'], 0)
        self.assertEqual(small['training'], replayed['training'])
        self.assertEqual(small['evaluation'], 27)
        self.assertEqual(len(small['scores']), 6)
        self.assertFalse(small['sufficient'])

    def test_missing_result_timestamps_are_excluded(self):
        rows = self.observations()[:5]
        rows[0]['settled_at'] = None
        rows[1]['settled_at'] = rows[1]['kickoff_at']
        self.assertEqual(evaluate_calibration_experiment(rows)['eligible'], 3)

    def test_archived_fit_uses_only_later_verified_forecasts_from_the_matching_model(self):
        rows = self.observations()[:25]
        for row in rows:
            row['model_version'] = 'main-model-v14.4.19'
        rows[0]['model_version'] = 'main-model-later-revision'
        rows[1].update(
            recorded_at='2024-05-22T13:00:00+00:00',
            kickoff_at='2024-05-22T17:00:00+00:00',
            settled_at='2024-05-22T19:00:00+00:00',
            matchday='2024-05-22',
        )
        report = evaluate_calibration_experiment(rows)
        self.assertEqual(report['eligible'], 25)
        self.assertEqual(report['training_source'], 'archive')
        self.assertEqual(report['evaluation'], 23)
        self.assertGreater(report['archive_training'], 3000)
        self.assertEqual(len(report['scores']), 6)
        self.assertFalse(report['sufficient'])
