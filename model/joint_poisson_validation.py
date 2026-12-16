"""Paired pre-match comparison for the joint Poisson experiment."""
from datetime import datetime, timezone
import sqlite3

from model.forecast_quality import verified_forecast
from model.independent_forecasts import _observed_time
from model.joint_poisson import JOINT_POISSON_VERSION
from model.prematch_calibration import MIN_EVALUATION_DAYS, MIN_EVALUATION_MATCHES
from model.prematch_selection import qualifying_favorite
from model.walk_forward import _metrics, _paired_differences


MODEL_FAVORITE_MIN = .75
MODEL_AGREEMENT_MIN = .70
MODEL_SELECTION_LABELS = {
    "baseline": f"Основная модель ≥{MODEL_FAVORITE_MIN:.0%}",
    "poisson": f"Пуассон ≥{MODEL_FAVORITE_MIN:.0%}",
    "agreement": f"Согласие двух моделей · обе ≥{MODEL_AGREEMENT_MIN:.0%}",
}


def _selection_outcomes(baseline, candidate):
    base_favorite = qualifying_favorite(baseline, minimum=MODEL_AGREEMENT_MIN)
    candidate_favorite = qualifying_favorite(candidate, minimum=MODEL_AGREEMENT_MIN)
    return {
        "baseline": qualifying_favorite(baseline, minimum=MODEL_FAVORITE_MIN),
        "poisson": qualifying_favorite(candidate, minimum=MODEL_FAVORITE_MIN),
        "agreement": base_favorite if base_favorite == candidate_favorite else None,
    }


def _ambiguous_provider_fixtures(ledger):
    with sqlite3.connect(ledger.db_path) as conn:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='scan_run_fixtures'"
        ).fetchone():
            return set()
        rows = conn.execute("""
            WITH ambiguous AS (
                SELECT provider_fixture_id FROM scan_run_fixtures
                WHERE provider_fixture_id LIKE 'sstats:%'
                GROUP BY provider_fixture_id
                HAVING COUNT(DISTINCT fixture_id) > 1 OR COUNT(DISTINCT julianday(kickoff_at)) > 1
            )
            SELECT DISTINCT fixture_id FROM scan_run_fixtures JOIN ambiguous USING(provider_fixture_id)
        """).fetchall()
    return {row[0] for row in rows}


def evaluate_joint_poisson(ledger, main_version):
    candidates = ledger.rows(model_version=JOINT_POISSON_VERSION)
    originals = {row["fixture_id"]: row for row in ledger.rows(model_version=main_version)} if candidates else {}
    ambiguous = _ambiguous_provider_fixtures(ledger) if candidates else set()
    groups = {"all": ([], []), "balanced": ([], [])}
    selections = {key: {"selected": 0, "settled": 0, "hits": 0} for key in MODEL_SELECTION_LABELS}
    upcoming = []
    now = datetime.now(timezone.utc)
    recorded = excluded = 0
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
        if candidate["fixture_id"] in ambiguous:
            excluded += 1
            continue
        recorded += 1
        both_settled = bool(verified_forecast(baseline) and verified_forecast(candidate))
        same_score = (baseline["result"], baseline["home_score"], baseline["away_score"]) == (
            candidate["result"], candidate["home_score"], candidate["away_score"],
        )
        settled = both_settled and same_score
        picks = _selection_outcomes(baseline["probabilities"], candidate["probabilities"])
        for key, pick in picks.items():
            if pick is None:
                continue
            counts = selections[key]
            counts["selected"] += 1
            if settled:
                counts["settled"] += 1
                counts["hits"] += int(candidate["result"] == pick)
        pick = picks["poisson"] or picks["agreement"]
        if pick and kickoff > now and not candidate.get("result") and not baseline.get("result"):
            upcoming.append({
                "kickoff": kickoff, "home": candidate["home_team"], "away": candidate["away_team"],
                "league": candidate["league"], "pick": pick,
                "baseline": baseline["probabilities"][pick], "poisson": candidate["probabilities"][pick],
                "rules": [key for key in ("poisson", "agreement") if picks[key]],
            })
        if not settled:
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

    report = {
        "recorded": recorded, "excluded": excluded, "selections": selections,
        "upcoming": sorted(upcoming, key=lambda row: row["kickoff"]),
    }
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
