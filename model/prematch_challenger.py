"""Frozen experimental CatBoost 1X2 scorer and paired pre-match evaluation."""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from config import APP_VERSION

from model.forecast_ledger import OUTCOMES, _probabilities
from model.holdout import TOP_FIVE_LEAGUES, _holdout_code_hash
from model.prematch_calibration import MIN_EVALUATION_DAYS, MIN_EVALUATION_MATCHES
from model.walk_forward import _metrics, _paired_differences


VERSION = "catboost-1x2-2026-12-09"
BASE_MODEL_VERSION = f"main-model-v{APP_VERSION}"
DISPLAY_MODEL_WEIGHT = 0.25
BASE_FEATURES = ("p1", "x", "p2")
STATE_FEATURES = (
    "p1_raw", "x_raw", "p2_raw", "e", "rho", "h2h_n", "home_team_history_matches",
    "away_team_history_matches", "home_rest_days", "away_rest_days",
)
FEATURES = (*BASE_FEATURES, "lambda_home", "lambda_away", *STATE_FEATURES)


@lru_cache(maxsize=1)
def _load_asset() -> dict:
    try:
        path = Path(__file__).with_name("prematch_challenger_1x2.json")
        asset = json.loads(path.read_text(encoding="utf-8"))
        if (
            asset["version"] != VERSION or asset["engine_sha256"] != _holdout_code_hash()
            or asset["base_model_version"] != BASE_MODEL_VERSION
            or tuple(asset["features"]) != FEATURES or tuple(asset["outcomes"]) != OUTCOMES
        ):
            return {}
        asset["trees"] = tuple(
            (np.asarray(indices, dtype=np.intp), np.asarray(borders, dtype=np.float32),
             np.asarray(leaves, dtype=float).reshape(-1, len(OUTCOMES)),
             1 << np.arange(len(indices)))
            for indices, borders, leaves in asset["trees"]
        )
        return asset
    except (OSError, KeyError, TypeError, ValueError):
        return {}


def _score(features: np.ndarray, asset: dict) -> np.ndarray:
    """CatBoost exports numeric symmetric trees with the first split as bit zero."""
    values = np.asarray(features, dtype=np.float32)
    logits = np.zeros((len(values), len(OUTCOMES)))
    for indices, borders, leaves, bits in asset["trees"]:
        leaf_ids = (values[:, indices] > borders) @ bits
        logits += leaves[leaf_ids]
    logits = logits * asset["scale"] + asset["bias"]
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def display_model_weight(division: str | None, matrix_n: int | None) -> float | None:
    if division not in TOP_FIVE_LEAGUES:
        return None
    asset = _load_asset()
    return DISPLAY_MODEL_WEIGHT if asset and matrix_n == asset["matrix_n"] else None


def challenger_forecast(prediction: dict, division: str, *, matrix_n: int) -> dict | None:
    """Predict from the engine's pre-match state, without team sheets or odds."""
    if division not in TOP_FIVE_LEAGUES or prediction.get("model_support_status") != "team_supported":
        return None
    asset = _load_asset()
    if not asset or matrix_n != asset["matrix_n"]:
        return None
    try:
        home, away = prediction["lams"]
        values = [*(prediction[key] for key in BASE_FEATURES), home, away,
                  *(prediction[key] for key in STATE_FEATURES)]
        # CatBoost's trained numeric splits send missing values to the lower branch.
        inputs = np.asarray([values], dtype=np.float32)
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(inputs[0, :5]).all() or np.isinf(inputs).any():
        return None
    probabilities = dict(zip(OUTCOMES, map(float, _score(inputs, asset)[0])))
    return {"version": VERSION, "probabilities": probabilities}


def archive_report() -> dict:
    return _load_asset().get("report", {})


def archived_challenger_probabilities(candidate) -> dict | None:
    """Read the fixed CatBoost output stored with an original forecast."""
    if not isinstance(candidate, dict) or candidate.get("version") != VERSION or not _load_asset():
        return None
    try:
        return _probabilities(candidate["probabilities"])
    except (KeyError, TypeError, ValueError):
        return None


def _outcome_details(records):
    actual = [result for _, result, _ in records]
    predicted = [max(OUTCOMES, key=probabilities.__getitem__) for probabilities, _, _ in records]
    count = len(records)
    return {
        outcome: {
            "actual": actual.count(outcome),
            "predicted": predicted.count(outcome),
            "correct": sum(guess == result == outcome for guess, result in zip(predicted, actual)),
            "mean_probability": sum(probabilities[outcome] for probabilities, _, _ in records) / count,
        }
        for outcome in OUTCOMES
    }


def evaluate_live_challenger(rows: list[dict], *, model_version: str, as_of: datetime | None = None) -> dict:
    """Score only original pre-kickoff forecast pairs with a later final score."""
    asset = _load_asset()
    report = {"recorded": 0, "matches": 0, "days": 0, "scores": {}, "intervals": {},
              "outcomes": {}, "promoted": False}
    if not asset or asset["base_model_version"] != model_version:
        return report
    baseline, candidate = [], []
    seen = set()
    for row in rows:
        try:
            challenger = row["challenger"]
            if row["model_version"] != model_version or challenger["version"] != VERSION or not row["timing_verified"]:
                continue
            observed, saved, kickoff = (
                datetime.fromisoformat(row[key]) for key in ("forecast_at", "created_at", "kickoff_at")
            )
            if any(stamp.utcoffset() is None for stamp in (observed, saved, kickoff)):
                continue
            if not datetime.fromisoformat(asset["selection_end"]) <= observed <= saved < kickoff:
                continue
            if as_of is not None and saved > as_of:
                continue
            base_probs = _probabilities(row["probabilities"])
            candidate_probs = _probabilities(challenger["probabilities"])
            fixture_id = row["fixture_id"]
            if not isinstance(fixture_id, str) or not fixture_id or fixture_id in seen:
                continue
            seen.add(fixture_id)
            report["recorded"] += 1
            if row["result"] not in OUTCOMES or row["home_score"] is None or row["away_score"] is None:
                continue
            settled = datetime.fromisoformat(row["settled_at"])
            if settled.utcoffset() is None or settled <= kickoff or (as_of is not None and settled > as_of):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        matchday = fixture_id.split(":", 2)[1] if fixture_id.startswith("ind:") else kickoff.date().isoformat()
        baseline.append((base_probs, row["result"], matchday))
        candidate.append((candidate_probs, row["result"], matchday))
    if not baseline:
        return report

    days = len({record[2] for record in baseline})
    sufficient = len(baseline) >= MIN_EVALUATION_MATCHES and days >= MIN_EVALUATION_DAYS
    paired = _paired_differences(candidate, baseline, bootstrap_samples=400 if sufficient else 0)
    intervals = paired["confidence_intervals_95"] if sufficient else {}
    scores = {"engine": _metrics(baseline, bootstrap_samples=0),
              "full": _metrics(candidate, bootstrap_samples=0)}
    promoted = sufficient and all(intervals[key]["high"] < 0 for key in ("brier", "log_loss")) and (
        scores["full"]["accuracy"] >= scores["engine"]["accuracy"]
    )
    return {
        **report, "matches": len(baseline), "days": days,
        "scores": scores, "intervals": intervals, "promoted": promoted,
        "outcomes": {"engine": _outcome_details(baseline), "full": _outcome_details(candidate)},
    }
