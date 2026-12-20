"""Calculate scanner predictions without requiring a Streamlit context."""
import logging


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
