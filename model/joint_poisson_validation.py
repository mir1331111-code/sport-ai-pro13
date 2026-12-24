"""Paired pre-match comparisons for parallel 1X2 estimators."""
from model.forecast_quality import verified_forecast
from model.forecast_ledger import _probabilities
from model.independent_forecasts import _observed_time
from model.joint_poisson import JOINT_POISSON_VERSION
from model.prematch_calibration import MIN_EVALUATION_DAYS, MIN_EVALUATION_MATCHES
from model.walk_forward import _metrics, _paired_differences


def evaluate_joint_poisson(ledger, main_version, *, as_of=None):
    return evaluate_candidate(ledger, main_version, JOINT_POISSON_VERSION, as_of=as_of)


def evaluate_candidate(ledger, main_version, candidate_version, *, as_of=None, minimum=None):
    candidates = ledger.rows(model_version=candidate_version)
    originals = {row["fixture_id"]: row for row in ledger.rows(model_version=main_version)} if candidates else {}
    groups = {"all": ([], []), "balanced": ([], [])}
    recorded = selected_recorded = 0
    if minimum is not None:
        groups["selected"] = ([], [])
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
        if minimum is not None and as_of is not None and max(base_saved, candidate_saved) > as_of:
            continue
        try:
            candidate_probabilities = _probabilities(candidate["probabilities"])
            _probabilities(baseline["probabilities"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        recorded += 1
        selected = minimum is not None and max(candidate_probabilities.values()) >= minimum
        selected_recorded += int(selected)
        base_ft, candidate_ft = verified_forecast(baseline), verified_forecast(candidate)
        if not base_ft or not candidate_ft:
            continue
        if as_of is not None and max(base_ft[3], candidate_ft[3]) > as_of:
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
        if selected:
            groups["selected"][0].append(base_record)
            groups["selected"][1].append(candidate_record)
        if .40 <= max(baseline["probabilities"].values()) < .50:
            groups["balanced"][0].append(base_record)
            groups["balanced"][1].append(candidate_record)

    report = {"recorded": recorded}
    if minimum is not None:
        report.update(selected_recorded=selected_recorded,
                      selection_coverage=selected_recorded / recorded if recorded else None)
    for key, (baseline, candidate) in groups.items():
        days = len({record[2] for record in baseline})
        sufficient = len(baseline) >= MIN_EVALUATION_MATCHES and days >= MIN_EVALUATION_DAYS
        report[key] = {
            "matches": len(baseline), "days": days,
            "scores": {"baseline": _metrics(baseline, bootstrap_samples=0),
                       "candidate": _metrics(candidate, bootstrap_samples=1000 if key == "selected" and sufficient else 0)},
            "intervals": _paired_differences(candidate, baseline)["confidence_intervals_95"] if sufficient else {},
        }
    return report
