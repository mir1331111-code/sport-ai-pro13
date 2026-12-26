"""Frozen historical 1X2 candidate; prospective shadow only, not a betting signal."""
from config import APP_VERSION
from model.forecast_ledger import OUTCOMES, _probabilities
from model.team_ratings import saved_rating
from model.holdout import TOP_FIVE_LEAGUES

VERSION = f"selective-ensemble-1x2-v1-main-model-v{APP_VERSION}"
BASE_WEIGHT = .25
RATING_WEIGHT = .75
MIN_PROBABILITY = .65
MIN_VENUE_MATCHES = 10
MIN_SETTLED = 200
MIN_MATCHDAYS = 20
TARGET_ACCURACY = .70


def selective_ensemble(card, base):
    """Replicate the replay's common-support cohort and frozen 25/75 mix.

    The opponent-adjusted Poisson is required for matching historical coverage,
    but the dev fit selected zero weight for it. Current fixture odds are never
    read. Missing, stale or incompatible model inputs produce no candidate.
    """
    if (card.get("div") not in TOP_FIVE_LEAGUES
            or card.get("model_support_status") != "team_supported"
            or card.get("model_history_stale") or card.get("model_matrix_n") != 12):
        return None
    try:
        if any(not isinstance(card.get(k), int) or isinstance(card.get(k), bool)
               or card[k] < MIN_VENUE_MATCHES
               for k in ("home_venue_history_matches", "away_venue_history_matches")):
            return None
        base = _probabilities(base)
        rating = saved_rating(card)
        if rating is None:
            return None
        _probabilities(card.get("joint_poisson_forecast"))
        return _probabilities({k: BASE_WEIGHT * base[k] + RATING_WEIGHT * rating[k] for k in OUTCOMES})
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
