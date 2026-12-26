"""One fixed combination of the two independently logged pre-match estimates."""
from model.forecast_ledger import OUTCOMES, _probabilities


def paired_forecast(card, base):
    if (card.get("model_support_status") != "team_supported"
            or card.get("model_history_stale") or card.get("model_matrix_n") != 12):
        return None
    try:
        baseline = _probabilities(base)
        joint = _probabilities(card.get("joint_poisson_forecast"))
    except (TypeError, ValueError, OverflowError):
        return None
    return {key: (baseline[key] + joint[key]) / 2 for key in OUTCOMES}


def agreed_favorite(base, joint):
    """Fixed selection rule, independent of prices and completed scores."""
    try:
        p, q = _probabilities(base), _probabilities(joint)
    except (TypeError, ValueError, OverflowError):
        return None
    outcome = max(OUTCOMES, key=p.get)
    if min(p[outcome], q[outcome]) < .60 or round((p[outcome] + q[outcome]) / 2, 12) < .65:
        return None
    return outcome


def agreement_summary(baselines, candidates, now):
    """Retrospective coverage on simultaneous pairs with matching FT results."""
    from model.forecast_quality import verified_forecast
    by_id = {r["fixture_id"]: r for r in candidates}
    counted = set()
    hits = selected = 0
    for row in baselines:
        identity = row.get("fixture_id")
        other = by_id.get(identity)
        if not identity or not other or identity in counted:
            continue
        if any(row.get(k) != other.get(k) for k in (
            "forecast_at", "kickoff_at", "home_score", "away_score", "result"
        )):
            continue
        first, second = verified_forecast(row), verified_forecast(other)
        if not first or not second or max(first[3], second[3]) > now:
            continue
        counted.add(identity)
        pick = agreed_favorite(first[0], second[0])
        if pick:
            selected += 1
            hits += int(pick == row["result"])
    return hits, selected, len(counted)
