"""Fail-closed validation for full-time football scores used by settlement."""
from __future__ import annotations

import math
from typing import Any

FINISHED_SCORE_STATUSES = frozenset({
    "finished", "ft", "final", "closed", "ended",
    "full-time", "full_time", "completed", "match finished",
})
EXTRA_TIME_SCORE_STATUSES = frozenset({
    "aet", "after extra time", "after penalties", "pen", "penalties",
})


def _non_negative_integer(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= 0
    if isinstance(value, float):
        return math.isfinite(value) and value >= 0 and value.is_integer()
    return isinstance(value, str) and value.strip().isascii() and value.strip().isdigit()


def is_verified_final_score(result: Any) -> bool:
    """Accept only explicit final status and non-negative integer scores.

    Extra-time/shootout results are acceptable only if the provider separately
    marks that the supplied score is the verified regulation-time score.
    Missing/unknown statuses never imply FT, even when scores are present.
    """
    if not isinstance(result, dict):
        return False
    if result.get("regulation_time") is False:
        return False
    status = str(result.get("status") or "").strip().casefold()
    if status in EXTRA_TIME_SCORE_STATUSES:
        if result.get("regulation_time") is not True:
            return False
    elif status not in FINISHED_SCORE_STATUSES:
        return False
    return (
        _non_negative_integer(result.get("home"))
        and _non_negative_integer(result.get("away"))
    )


def _source_espn_non_regulation_status(status_type: dict) -> bool:
    """Recognize ESPN extra-time and shootout states in score lookups."""
    if not isinstance(status_type, dict):
        return False
    try:
        status_id = int(str(status_type.get("id") or "").strip())
    except (TypeError, ValueError, OverflowError):
        status_id = None
    if status_id in {44, 45, 46, 47, 48, 49}:
        return True
    details = " ".join(
        str(status_type.get(field) or "")
        for field in (
            "name", "description", "detail", "shortDetail", "abbreviation", "text",
        )
    ).casefold()
    return any(token in details for token in (
        "aet", "after extra", "extra time", "after golden",
        "after penalty", "after penalties", "penalty shootout",
        "penalties", "shootout", "ft-pens", "ft pens", "final_pen", "final_aet",
    ))


def espn_result_status(status_type: dict) -> str | None:
    """Share the same regulation-time gate for event and daily lookups."""
    if not isinstance(status_type, dict) or status_type.get("completed") is not True:
        return None
    if _source_espn_non_regulation_status(status_type):
        return "AET"
    if str(status_type.get("name") or "").upper() in {"STATUS_FULL_TIME", "STATUS_FINAL"}:
        return "FT"
    return None
