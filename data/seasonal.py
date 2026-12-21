"""Competition identities for Football-Data's two incompatible archive formats."""
from __future__ import annotations

from datetime import date

# Keys are app codes. In particular, provider EC is the English fifth tier,
# C1 is not a valid league, and provider SC1 is the Scottish second tier.
SEASON_FILES = {code: code for code in (
    "E0", "E1", "E2", "E3", "SP1", "SP2", "I1", "I2", "D1", "D2",
    "F1", "F2", "N1", "B1", "P1", "T1", "G1",
)}
SEASON_FILES["SC1"] = "SC0"

# Country archives contain multiple years and sometimes multiple competitions.
COUNTRY_FILES = {
    "AR1": ("ARG", "Argentina", "Liga Profesional"),
    "AT1": ("AUT", "Austria", "Bundesliga"),
    "BR1": ("BRA", "Brazil", "Serie A"),
    "CH1": ("SWZ", "Switzerland", "Super League"),
    "DK1": ("DNK", "Denmark", "Superliga"),
    "JP1": ("JPN", "Japan", "J1 League"),
    "MLS1": ("USA", "USA", "MLS"),
    "MX1": ("MEX", "Mexico", "Liga MX"),
    "NO1": ("NOR", "Norway", "Eliteserien"),
    "PL1": ("POL", "Poland", "Ekstraklasa"),
    "R1": ("RUS", "Russia", "Premier League"),
    "SE1": ("SWE", "Sweden", "Allsvenskan"),
}
SUPPORTED_ARCHIVES = frozenset(SEASON_FILES) | frozenset(COUNTRY_FILES)


def season_start(division: str, today: date) -> int:
    # Japan switched to autumn/spring in 2026/27.
    if division in {"AR1", "BR1", "MLS1", "NO1", "SE1"} or (
        division == "JP1" and today.year < 2026
    ):
        return today.year
    return today.year - int(today.month < 7)


def country_seasons(division, rows):
    """Normalize final scores only. Closing odds are never opening-line predictors."""
    _, country, league = COUNTRY_FILES[division]
    by_season = {}
    for row in rows:
        if row.get("Country") != country or row.get("League") != league:
            continue
        season = row.get("Season", "")
        if not season or not season[:4].isdigit() or len(season) < 4:
            continue
        year = int(season[:4])
        if season not in (str(year), f"{year}/{year+1}"):
            continue
        if not row.get("Home") or not row.get("Away") or not row.get("Date"):
            continue
        if not all(str(row.get(key, "")).isdigit() for key in ("HG", "AG")):
            continue
        by_season.setdefault(str(year), []).append({
            "Div": division, "Date": row["Date"], "Time": row.get("Time", ""),
            "HomeTeam": row["Home"], "AwayTeam": row["Away"],
            "FTHG": row["HG"], "FTAG": row["AG"],
        })
    return by_season
