"""Paired pre-match comparison for the joint Poisson experiment."""
from model.forecast_quality import verified_forecast
from model.independent_forecasts import _observed_time
from model.joint_poisson import JOINT_POISSON_VERSION
from model.prematch_calibration import MIN_EVALUATION_DAYS, MIN_EVALUATION_MATCHES
from model.walk_forward import _metrics, _paired_differences


def evaluate_joint_poisson(ledger, main_version):
    candidates = ledger.rows(model_version=JOINT_POISSON_VERSION)
    originals = {row["fixture_id"]: row for row in ledger.rows(model_version=main_version)} if candidates else {}
    groups = {"all": ([], []), "balanced": ([], [])}
    recorded = 0
    for candidate in candidates:
        baseline = originals.get(candidate["fixture_id"])
        if baseline is None or not candidate.get("timing_verified") or not baseline.get("timing_verified"):
            continue
        kickoff, predicted = (_observed_time(baseline.get(key)) for key in ("kickoff_at", "forecast_at"))
        base_saved = _observed_time(baseline.get("created_at"))
        candidate_saved = _observed_time(candidate.get("created_at"))
        if not (
            all((kickoff, predicted, base_saved, candidate_saved))
            and kickoff == _observed_time(candidate.get("kickoff_at"))
            and predicted == _observed_time(candidate.get("forecast_at"))
            and predicted <= base_saved < kickoff and predicted <= candidate_saved < kickoff
        ):
            continue
        recorded += 1
        if not verified_forecast(baseline) or not verified_forecast(candidate):
            continue
        if (baseline["result"], baseline["home_score"], baseline["away_score"]) != (
            candidate["result"], candidate["home_score"], candidate["away_score"],
        ):
            continue
        fixture_id = baseline["fixture_id"]
        day = fixture_id.split(":", 2)[1] if fixture_id.startswith("ind:") else kickoff.date().isoformat()
        base_record = (baseline["probabilities"], baseline["result"], day)
        candidate_record = (candidate["probabilities"], candidate["result"], day)
        groups["all"][0].append(base_record)
        groups["all"][1].append(candidate_record)
        if .40 <= max(baseline["probabilities"].values()) < .50:
            groups["balanced"][0].append(base_record)
            groups["balanced"][1].append(candidate_record)

    report = {"recorded": recorded}
    for key, (baseline, candidate) in groups.items():
        days = len({record[2] for record in baseline})
        sufficient = len(baseline) >= MIN_EVALUATION_MATCHES and days >= MIN_EVALUATION_DAYS
        report[key] = {
            "matches": len(baseline), "days": days,
            "scores": {"baseline": _metrics(baseline, bootstrap_samples=0),
                       "candidate": _metrics(candidate, bootstrap_samples=0)},
            "intervals": _paired_differences(candidate, baseline)["confidence_intervals_95"] if sufficient else {},
        }
    return report
