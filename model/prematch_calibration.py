"""Experimental chronological calibration of timestamped pre-match 1X2 forecasts."""
from __future__ import annotations

from datetime import datetime, time, timezone
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from betting.market_math import PRODUCTION_MODEL_WEIGHT, blend_probability
from model.forecast_ledger import OUTCOMES, _probabilities
from model.holdout import _canonical_league, _holdout_code_hash
from model.walk_forward import _metrics, _paired_differences


MIN_FIT_MATCHES = 120
MIN_OUTCOME_MATCHES = 12
MIN_EVALUATION_MATCHES = 100
MIN_EVALUATION_DAYS = 20
FIT_FRACTION = 0.70


def _softmax(logits: np.ndarray) -> np.ndarray:
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def _features(probabilities: np.ndarray) -> np.ndarray:
    log_probabilities = np.log(np.clip(probabilities, 1e-9, 1.0))
    return np.stack((log_probabilities, np.ones_like(log_probabilities)), axis=-1)


def fit_multinomial_calibration(
    probabilities: np.ndarray, results: np.ndarray, *, prior: np.ndarray | None = None,
    penalty: float = 0.04,
) -> np.ndarray:
    """Fit one log-probability slope and intercept per 1X2 outcome, towards a prior."""
    features = _features(probabilities)
    targets = np.eye(len(OUTCOMES))[results]
    prior = np.tile([1.0, 0.0], (len(OUTCOMES), 1)) if prior is None else prior
    coefficients = prior.copy()
    count = len(results)
    ridge = penalty * np.eye(coefficients.size)

    def objective(values):
        logits = np.einsum('nia,ia->ni', features, values)
        peak = logits.max(axis=1)
        normalizer = peak + np.log(np.exp(logits - peak[:, None]).sum(axis=1))
        nll = (normalizer - (logits * targets).sum(axis=1)).mean()
        return nll + 0.5 * penalty * ((values - prior) ** 2).sum()

    for _ in range(25):
        fitted = _softmax(np.einsum('nia,ia->ni', features, coefficients))
        gradient = np.einsum('ni,nia->ia', fitted - targets, features) / count
        gradient += penalty * (coefficients - prior)
        if np.max(np.abs(gradient)) < 1e-8:
            break
        covariance = fitted[:, :, None] * (np.eye(len(OUTCOMES)) - fitted[:, None, :])
        hessian = np.einsum('nij,nia,njb->iajb', covariance, features, features) / count
        direction = np.linalg.solve(hessian.reshape(ridge.shape) + ridge, gradient.ravel())
        baseline = objective(coefficients)
        for step in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = coefficients - step * direction.reshape(coefficients.shape)
            if objective(trial) < baseline:
                coefficients = trial
                break
        else:
            break
    return coefficients


def calibrated_probabilities(probabilities: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    return _softmax(np.einsum('nia,ia->ni', _features(probabilities), coefficients))


def _eligible_observations(cohort: list[dict]) -> list[dict]:
    valid = []
    for row in cohort:
        try:
            if row['result'] not in OUTCOMES or row['home_score'] is None or row['away_score'] is None:
                continue
            forecast_at, kickoff, settled_at = (
                datetime.fromisoformat(row[key]) for key in ('recorded_at', 'kickoff_at', 'settled_at')
            )
            if any(stamp.utcoffset() is None for stamp in (forecast_at, kickoff, settled_at)):
                continue
            if not forecast_at < kickoff < settled_at:
                continue
            model = _probabilities(row['model'])
            market = _probabilities(row['market'])
        except (KeyError, TypeError, ValueError):
            continue
        valid.append({**row, 'model': model, 'market': market, 'forecast_at': forecast_at.astimezone(timezone.utc),
                      'result_known_at': settled_at})
    return sorted(valid, key=lambda row: row['forecast_at'])


def _fit(rows: list[dict], prior: np.ndarray | None = None) -> np.ndarray | None:
    labels = np.asarray([OUTCOMES.index(row['result']) for row in rows], dtype=int)
    if len(labels) < MIN_FIT_MATCHES or np.bincount(labels, minlength=len(OUTCOMES)).min() < MIN_OUTCOME_MATCHES:
        return None
    inputs = np.asarray([[row['model'][key] for key in OUTCOMES] for row in rows])
    return fit_multinomial_calibration(inputs, labels, prior=prior, penalty=0.04 if prior is None else 0.12)


def _blend(model: dict, market: dict, weight: float = PRODUCTION_MODEL_WEIGHT) -> dict:
    return {key: blend_probability(model[key], market[key], weight) for key in OUTCOMES}


@lru_cache(maxsize=1)
def _archived_calibration() -> dict:
    """Load the historical fit only for the engine on which its inputs were generated."""
    path = Path(__file__).with_name('calibration_archive_1x2.json')
    try:
        archive = json.loads(path.read_text(encoding='utf-8'))
        if archive['engine_sha256'] != _holdout_code_hash():
            return {}
        return {
            **archive,
            'cutoff': datetime.fromisoformat(archive['training_end_exclusive']).replace(tzinfo=timezone.utc),
            'pooled': np.asarray(archive['pooled'], dtype=float),
            'by_league': {league: np.asarray(values, dtype=float) for league, values in archive['by_league'].items()},
        }
    except (OSError, KeyError, TypeError, ValueError):
        return {}


def evaluate_calibration_experiment(cohort: list[dict], *, league: str | None = None) -> dict:
    """Fit on already known results, then compare alternatives on the later observations."""
    rows = _eligible_observations(cohort)
    report = {'eligible': len(rows), 'training': 0, 'evaluation': 0, 'scores': {}, 'models_by_league': 0}
    if not rows:
        return report

    boundary_date = rows[int(len(rows) * FIT_FRACTION)]['forecast_at'].date()
    cutoff = datetime.combine(boundary_date, time.min, tzinfo=timezone.utc)
    training = [row for row in rows if row['result_known_at'] < cutoff]
    holdout = [row for row in rows if row['forecast_at'] >= cutoff and (league is None or row['league'] == league)]
    report.update(training=len(training), evaluation=len(holdout), cutoff=boundary_date.isoformat())
    pooled = _fit(training)
    if pooled is not None and holdout:
        by_league = {key: [] for key in {row['league'] for row in holdout if row['league']}}
        for row in training:
            if row['league'] in by_league:
                by_league[row['league']].append(row)
        league_coefficients = {key: _fit(items, prior=pooled) for key, items in by_league.items()}
        report['training_source'] = 'live'
    else:
        archive = _archived_calibration()
        if not archive:
            return report
        holdout = [
            row for row in rows
            if row.get('model_version') == archive['model_version'] and row['forecast_at'] >= archive['cutoff']
            and (league is None or row['league'] == league)
        ]
        if not holdout:
            return report
        pooled = archive['pooled']
        league_coefficients = {
            name: archive['by_league'].get(_canonical_league(name))
            for name in {row['league'] for row in holdout}
        }
        report.update(
            training_source='archive', archive_training=archive['training_matches'],
            archive_cutoff=archive['training_end_exclusive'], evaluation=len(holdout),
        )
    report['models_by_league'] = sum(values is not None for values in league_coefficients.values())
    records = {key: [] for key in (
        'market', 'model', 'production_blend', 'calibrated', 'calibrated_blend_25', 'calibrated_blend_default',
    )}
    draws = []
    for row in holdout:
        model, market = row['model'], row['market']
        coefficients = league_coefficients.get(row['league'])
        calibrated = calibrated_probabilities(
            np.asarray([[model[key] for key in OUTCOMES]]), pooled if coefficients is None else coefficients,
        )[0]
        corrected = dict(zip(OUTCOMES, map(float, calibrated)))
        variants = {
            'market': market, 'model': model, 'calibrated': corrected,
            'production_blend': _blend(model, market),
            'calibrated_blend_25': _blend(corrected, market, 0.25),
            'calibrated_blend_default': _blend(corrected, market),
        }
        for key, probabilities in variants.items():
            records[key].append((probabilities, row['result'], row['matchday']))
        if 0.30 <= model['D'] < 0.40:
            draws.append((model['D'], corrected['D'], row['result'] == 'D'))

    matchdays = len({row['matchday'] for row in holdout})
    sufficient = len(holdout) >= MIN_EVALUATION_MATCHES and matchdays >= MIN_EVALUATION_DAYS
    bootstrap_samples = 400 if sufficient else 0
    for key, data in records.items():
        metrics = _metrics(data, bootstrap_samples=0)
        difference = _paired_differences(data, records['market'], bootstrap_samples=bootstrap_samples) if key != 'market' else {}
        report['scores'][key] = {
            'brier': metrics['brier'], 'log_loss': metrics['log_loss'],
            'market_delta': difference.get('differences', {}),
            'market_intervals': difference.get('confidence_intervals_95', {}),
        }
    calibration = _paired_differences(records['calibrated'], records['model'], bootstrap_samples=bootstrap_samples)
    report.update(matchdays=matchdays, sufficient=sufficient, calibration_delta=calibration['differences'],
                  calibration_intervals=calibration['confidence_intervals_95'],
                  draw_bin={'n': len(draws), 'averages': np.mean(draws, axis=0).tolist() if draws else []})
    return report
