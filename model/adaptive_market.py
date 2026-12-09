"""Chronological 1X2 evaluation of consensus prices and a partially pooled model weight."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, time, timezone

from betting.market_consensus import PICKS
from model.prematch_benchmark import pooled_prematch_cohort
from model.prematch_calibration import FIT_FRACTION, MIN_EVALUATION_DAYS, MIN_EVALUATION_MATCHES
from model.prematch_challenger import DISPLAY_MODEL_WEIGHT
from model.walk_forward import _metrics, _paired_differences


LOCAL_MIN_MATCHES = 40
LOCAL_MIN_DAYS = 10
SHRINKAGE_MATCHES = 60
MAX_MODEL_WEIGHT = 0.50


def _settled(rows):
    for row in rows:
        try:
            if not row["consensus"] or row["result"] not in PICKS or None in (row["home_score"], row["away_score"]):
                continue
            observed = datetime.fromisoformat(row["recorded_at"])
            kickoff = datetime.fromisoformat(row["kickoff_at"])
            settled = datetime.fromisoformat(row["settled_at"])
            if observed.tzinfo is None or kickoff.tzinfo is None or settled.tzinfo is None:
                continue
            if observed < kickoff < settled:
                yield {**row, "observed": observed.astimezone(timezone.utc), "settled": settled}
        except (KeyError, TypeError, ValueError):
            continue


def _qualified(rows, match_min, day_min):
    return len(rows) >= match_min and len({row["matchday"] for row in rows}) >= day_min


def _fit_weight(rows, prior):
    """Minimize Brier along the segment from consensus to the team model."""
    numerator = denominator = 0.0
    for row in rows:
        for key in PICKS:
            market = row["consensus"]["probabilities"][key]
            difference = row["model"][key] - market
            numerator += difference * ((key == row["result"]) - market)
            denominator += difference * difference
    if denominator <= 0:
        return prior
    penalty = SHRINKAGE_MATCHES * denominator / len(rows)
    return min(MAX_MODEL_WEIGHT, max(0.0, (numerator + penalty * prior) / (denominator + penalty)))


def _blend(model, market, weight):
    return {key: weight * model[key] + (1 - weight) * market[key] for key in PICKS}


def _comparison(rows, weights=None):
    records = defaultdict(list)
    for row in rows:
        market = row["market"]
        model = row["model"]
        consensus = row["consensus"]["probabilities"]
        variants = {
            "single": market,
            "fixed": _blend(model, market, DISPLAY_MODEL_WEIGHT),
            "consensus": consensus,
            "consensus_fixed": _blend(model, consensus, DISPLAY_MODEL_WEIGHT),
        }
        if weights is not None:
            variants["adaptive"] = _blend(model, consensus, weights[(row["division"], row["lead"])])
        for key, probabilities in variants.items():
            records[key].append((probabilities, row["result"], row["matchday"]))
    baseline = records.get("fixed", [])
    samples = 400 if _qualified(rows, MIN_EVALUATION_MATCHES, MIN_EVALUATION_DAYS) else 0
    scores = {}
    for key, values in records.items():
        score = _metrics(values, bootstrap_samples=0)
        if key != "fixed" and samples:
            paired = _paired_differences(values, baseline, bootstrap_samples=samples)
            score["intervals"] = paired["confidence_intervals_95"]
        scores[key] = score
    return scores


def evaluate_adaptive_market(cohorts, selected_rows):
    """Fit on known results before a day cutoff and compare on later fixture pairs."""
    pooled = sorted(_settled(pooled_prematch_cohort(cohorts)), key=lambda row: row["observed"])
    selected = list(_settled(selected_rows))
    report = {
        "observed": sum(bool(row["consensus"]) for row in selected_rows),
        "settled": len(selected), "training": 0, "test": 0, "scores": _comparison(selected),
        "weights": {}, "cutoff": None,
    }
    if not pooled:
        return report
    day = pooled[int(len(pooled) * FIT_FRACTION)]["observed"].date()
    cutoff = datetime.combine(day, time.min, tzinfo=timezone.utc)
    holdout = [row for row in selected if row["observed"] >= cutoff]
    holdout_ids = {row["fixture_id"] for row in holdout}
    # Exclude an evaluation fixture even if another lead-window snapshot exists.
    training = [row for row in pooled if row["settled"] < cutoff and row["fixture_id"] not in holdout_ids]
    report.update(training=len(training), cutoff=day.isoformat())
    if not holdout or not _qualified(training, MIN_EVALUATION_MATCHES, MIN_EVALUATION_DAYS):
        return report

    global_weight = _fit_weight(training, DISPLAY_MODEL_WEIGHT)
    leads = defaultdict(list)
    groups = defaultdict(list)
    for cohort in cohorts.values():
        for row in _settled(cohort):
            if row["settled"] < cutoff and row["fixture_id"] not in holdout_ids:
                leads[row["lead"]].append(row)
                groups[(row["division"], row["lead"])].append(row)

    lead_weights = {
        lead: _fit_weight(rows, global_weight)
        for lead, rows in leads.items() if _qualified(rows, LOCAL_MIN_MATCHES, LOCAL_MIN_DAYS)
    }
    weights = {}
    for group in {(row["division"], row["lead"]) for row in holdout}:
        division, lead = group
        prior = lead_weights.get(lead, global_weight)
        rows = groups[group]
        weights[group] = _fit_weight(rows, prior) if division and _qualified(rows, LOCAL_MIN_MATCHES, LOCAL_MIN_DAYS) else prior
    return {
        **report, "test": len(holdout), "scores": _comparison(holdout, weights),
        "global_weight": global_weight, "weights": weights,
    }
