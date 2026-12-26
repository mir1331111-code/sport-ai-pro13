"""Calculate scanner predictions without requiring a Streamlit context."""
import logging
from itertools import chain

from model.joint_poisson import JointPoisson
from model.team_ratings import MAX_IDLE_DAYS, RATING_DIVISIONS, TeamRatings
from model.holdout import TOP_FIVE_LEAGUES
from model.training import _parse_match_date


def latest_league_dates(engine, divisions):
    dates = getattr(engine, "lg_hg_dates", None)
    if not isinstance(dates, dict):
        return {}
    return {
        div: max((parsed for value in dates.get(div, ()) if (parsed := _parse_match_date(value))), default=None)
        for div in divisions
    }


def stale_history(last_game, as_of):
    return last_game is not None and (as_of - last_game).days > MAX_IDLE_DAYS


def comparison_models(engine, custom_rows, *, as_of, divisions):
    """Use the same trained archive on cold, cached and incremental starts."""
    archive = getattr(engine, "comparison_rows", None)
    if not isinstance(archive, (list, tuple)):
        archive = ()
    joint_archive = (row for row in archive if row["Div"] in TOP_FIVE_LEAGUES)
    joint = JointPoisson(chain(joint_archive, custom_rows or ()), as_of=as_of, divisions=divisions)
    ratings = TeamRatings()
    for row in archive:
        if row["Div"] in divisions:
            ratings.add(row)
    return joint, ratings


def rating_prediction(ratings, prediction, division, home, away, *, as_of):
    if division not in RATING_DIVISIONS or prediction.get("model_support_status") != "team_supported":
        return None
    try:
        return ratings.predict(division, home, away, as_of=as_of)
    except (ValueError, ArithmeticError, TypeError):
        logging.getLogger(__name__).warning("Team ratings unavailable for %s", division)
        return None


def predict_fixture(engine, joint, home, away, division, match_date):
    prediction = engine.predict(home, away, division, match_date=match_date,
                                cup=division in ("C1", "EL", "EC"))
    alternative = None
    if prediction.get("model_support_status") == "team_supported":
        try:
            alternative = joint.predict(division, home, away)
        except (ValueError, KeyError, ArithmeticError, TypeError):
            logging.getLogger(__name__).warning("Joint Poisson unavailable for %s", division)
    return prediction, alternative
