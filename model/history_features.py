from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

from model.temporal import weighted_mean


def _mean(values: list[Any]) -> float | None:
    clean = []
    for value in values:
        try:
            number = float(value)
            if math.isfinite(number):
                clean.append(number)
        except (TypeError, ValueError):
            continue
    return sum(clean) / len(clean) if clean else None


def _matching_team_state(engine: Any, team: str, division: str) -> dict[str, Any]:
    """Resolve normalized names through a per-engine, per-division lookup index.

    The model state is stable after chronological training. Previously every
    independent dossier scanned every team again for each fixture; building the
    index once reduces repeated lookup work from O(fixtures × teams) to
    O(teams + fixtures).
    """
    from data.team_names import normalize_team
    from model.engine import _norm, _team_state_key

    teams = getattr(engine, "st", {})
    if not hasattr(teams, "items"):
        return {}
    wanted = normalize_team(team) or _norm(team)
    if not wanted:
        return {}
    direct_key = _team_state_key(division, team)

    signature = (
        id(teams),
        len(teams) if hasattr(teams, "__len__") else None,
        int(getattr(engine, "trained_n", 0) or 0),
    )
    cached = getattr(engine, "_independent_team_state_index", None)
    if not isinstance(cached, dict):
        cached = {}
        try:
            setattr(engine, "_independent_team_state_index", cached)
        except Exception:
            cached = {}

    entry = cached.get(division)
    if isinstance(entry, tuple) and len(entry) == 2 and entry[0] == signature:
        return entry[1].get(wanted, {})

    index: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
    history_fields = (
        "hs", "hc", "as", "ac", "hs_xg", "as_xg", "hs_pxg", "as_pxg",
    )
    for key, state in teams.items():
        if not isinstance(state, dict):
            continue
        if isinstance(key, tuple) and len(key) == 2:
            state_division, state_team = key
        else:
            state_division, state_team = "G", key
        if str(state_division or "G").strip().upper() != division:
            continue
        normalized = normalize_team(state_team) or _norm(state_team)
        if not normalized:
            continue
        history_count = sum(len(state.get(field) or []) for field in history_fields)
        # Preserve the old direct-key tie-break: if two spellings normalize to
        # the same club and have equal history, prefer the requested exact key.
        rank = (history_count, int(key == direct_key))
        previous = index.get(normalized)
        if previous is None or rank > previous[0]:
            index[normalized] = (rank, state)

    resolved = {name: value[1] for name, value in index.items()}
    if cached is not None:
        cached[division] = (signature, resolved)
    return resolved.get(wanted, {})


def _history_day(value: Any) -> date | None:
    """Parse an observation day without guessing when the source date is absent."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(raw[:10])
        except ValueError:
            return None


def _history_series(
    state: dict,
    value_key: str,
    date_key: str,
    *,
    limit: int | None = None,
    match_date: datetime | date | str | None = None,
) -> tuple[list[float], list[str | None]]:
    """Return aligned observations, excluding the target day and future dates."""
    values = list(state.get(value_key) or [])
    dates = list(state.get(date_key) or [])
    cutoff = _history_day(match_date)
    pairs = []
    for index, raw_value in enumerate(values):
        try:
            number = float(raw_value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(number):
            continue
        stamp = dates[index] if index < len(dates) else None
        observed_day = _history_day(stamp)
        if cutoff is not None and (
            observed_day is None or observed_day >= cutoff
        ):
            continue
        pairs.append((
            number,
            observed_day.isoformat() if observed_day is not None else None,
        ))
    if limit is not None:
        pairs = pairs[-max(1, int(limit)):]
    return [item[0] for item in pairs], [item[1] for item in pairs]


def _history_mean(
    state: dict,
    value_key: str,
    date_key: str,
    *,
    limit: int | None = None,
    match_date: datetime | date | str | None = None,
    half_life_days: float = 180.0,
) -> tuple[float | None, int]:
    values, dates = _history_series(
        state, value_key, date_key, limit=limit, match_date=match_date,
    )
    if not values:
        return None, 0
    # Keep historical callers without an as-of date backward-compatible. The
    # production scanner always supplies match_date and therefore gets the
    # same dated exponential weighting as the core forecast engine.
    if match_date is None or any(stamp is None for stamp in dates):
        return _mean(values), len(values)
    result = weighted_mean(
        values, dates, match_date,
        default=0.0, half_life_days=half_life_days,
    )
    return (result if math.isfinite(result) else None), len(values)


def historical_features(
    engine: Any,
    home: str,
    away: str,
    limit: int = 8,
    league: str = "G",
    match_date: datetime | date | str | None = None,
) -> dict[str, Any]:
    """Build independent observed-goal features using only pre-match dated history.

    With an as-of date, this mirrors the core engine's temporal half-life and
    excludes every observation from the target calendar day or later. Legacy
    offline callers that omit the date retain their unweighted behavior.
    """
    teams = getattr(engine, "st", {})
    division = str(league or "G").strip().upper() or "G"
    home_stats = _matching_team_state(engine, home, division)
    away_stats = _matching_team_state(engine, away, division)
    half_life = float(getattr(engine, "half_life_days", 180.0) or 180.0)

    home_scored, home_n = _history_mean(
        home_stats, "hs", "hs_dates", limit=limit,
        match_date=match_date, half_life_days=half_life,
    )
    home_conceded, home_conceded_n = _history_mean(
        home_stats, "hc", "hc_dates", limit=limit,
        match_date=match_date, half_life_days=half_life,
    )
    away_scored, away_n = _history_mean(
        away_stats, "as", "as_dates", limit=limit,
        match_date=match_date, half_life_days=half_life,
    )
    away_conceded, away_conceded_n = _history_mean(
        away_stats, "ac", "ac_dates", limit=limit,
        match_date=match_date, half_life_days=half_life,
    )

    # Recent form averages intentionally use only the latest limit observations.
    # History eligibility is a separate signal: report every available pre-match
    # venue observation (Engine retains up to 12). Otherwise, an average window
    # of 8 makes a 10-game approval threshold impossible to satisfy.
    home_scored_all, _ = _history_series(
        home_stats, "hs", "hs_dates", match_date=match_date,
    )
    home_conceded_all, _ = _history_series(
        home_stats, "hc", "hc_dates", match_date=match_date,
    )
    away_scored_all, _ = _history_series(
        away_stats, "as", "as_dates", match_date=match_date,
    )
    away_conceded_all, _ = _history_series(
        away_stats, "ac", "ac_dates", match_date=match_date,
    )
    lambda_home = (
        (home_scored + away_conceded) / 2
        if home_scored is not None and away_conceded is not None else None
    )
    lambda_away = (
        (away_scored + home_conceded) / 2
        if away_scored is not None and home_conceded is not None else None
    )
    lambda_total = (
        lambda_home + lambda_away
        if lambda_home is not None and lambda_away is not None else None
    )
    over_25 = None
    if lambda_total is not None and math.isfinite(lambda_total) and lambda_total >= 0:
        over_25 = 1 - math.exp(-lambda_total) * (
            1 + lambda_total + lambda_total**2 / 2
        )
    return {
        "home_scored_at_home_avg": home_scored,
        "home_conceded_at_home_avg": home_conceded,
        "away_scored_away_avg": away_scored,
        "away_conceded_away_avg": away_conceded,
        "home_home_sample": min(len(home_scored_all), len(home_conceded_all)),
        "away_away_sample": min(len(away_scored_all), len(away_conceded_all)),
        "sample_limit": limit,
        "as_of_date": (
            _history_day(match_date).isoformat()
            if match_date is not None and _history_day(match_date) is not None
            else None
        ),
        "simple_baseline_lambda_home": lambda_home,
        "simple_baseline_lambda_away": lambda_away,
        "simple_baseline_lambda_total": lambda_total,
        "simple_baseline_over_25": over_25,
    }


def historical_xg_features(
    engine: Any,
    home: str,
    away: str,
    league: str = "G",
    match_date: datetime | date | str | None = None,
) -> dict[str, Any]:
    """Return pre-match, time-weighted provider/proxy xG and xGA separately.

    Every target-day or future observation is excluded. Provider xG remains
    separate from the aggregate-shot proxy and is never merged into that stream.
    """
    teams = getattr(engine, "st", {})
    division = str(league or "G").strip().upper() or "G"
    home_state = _matching_team_state(engine, home, division)
    away_state = _matching_team_state(engine, away, division)
    half_life = float(getattr(engine, "half_life_days", 180.0) or 180.0)

    result: dict[str, Any] = {}
    streams = (
        ("provider", home_state, "hs_xg", "hs_xga", "hs_xg_dates", "hs_xga_dates",
         away_state, "as_xg", "as_xga", "as_xg_dates", "as_xga_dates"),
        ("proxy", home_state, "hs_pxg", "hs_pxga", "hs_pxg_dates", "hs_pxga_dates",
         away_state, "as_pxg", "as_pxga", "as_pxg_dates", "as_pxga_dates"),
    )
    for (
        label, h_state, h_for_key, h_against_key, h_for_dates, h_against_dates,
        a_state, a_for_key, a_against_key, a_for_dates, a_against_dates,
    ) in streams:
        home_for, home_n = _history_mean(
            h_state, h_for_key, h_for_dates, match_date=match_date,
            half_life_days=half_life,
        )
        home_against, home_against_n = _history_mean(
            h_state, h_against_key, h_against_dates, match_date=match_date,
            half_life_days=half_life,
        )
        away_for, away_n = _history_mean(
            a_state, a_for_key, a_for_dates, match_date=match_date,
            half_life_days=half_life,
        )
        away_against, away_against_n = _history_mean(
            a_state, a_against_key, a_against_dates, match_date=match_date,
            half_life_days=half_life,
        )
        result[label] = {
            "home_xg_for_avg": home_for,
            "home_xga_avg": home_against,
            "away_xg_for_avg": away_for,
            "away_xga_avg": away_against,
            "home_xg_samples": home_n,
            "home_xga_samples": home_against_n,
            "away_xg_samples": away_n,
            "away_xga_samples": away_against_n,
        }
    result["source_priority"] = "provider_then_proxy"
    result["as_of_date"] = (
        _history_day(match_date).isoformat()
        if match_date is not None and _history_day(match_date) is not None
        else None
    )
    return result
