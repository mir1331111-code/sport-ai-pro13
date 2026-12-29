from __future__ import annotations

import hashlib
import re
import unicodedata

from data.sstats_common import _norm_name


def _sstats_mapping_value(source, names):
    if not isinstance(source, dict):
        return None
    normalized = {
        re.sub(r"[^a-z0-9]", "", str(key).casefold()): value
        for key, value in source.items()
    }
    for name in names:
        value = normalized.get(re.sub(r"[^a-z0-9]", "", str(name).casefold()))
        if value not in (None, ""):
            return value
    return None


def _sstats_country_name(value):
    if isinstance(value, dict):
        value = _sstats_mapping_value(
            value, ("name", "title", "countryName", "country"),
        )
    return str(value or "").strip()


def _sstats_team_country(game, side):
    """Read country metadata from a home/away team object when supplied."""
    game = game if isinstance(game, dict) else {}
    team = _sstats_mapping_value(
        game, (side, "home_team" if side.casefold().startswith("home") else "away_team"),
    ) or {}
    if isinstance(team, dict):
        value = _sstats_mapping_value(
            team, ("country", "countryName", "country_name", "nation"),
        )
        country = _sstats_country_name(value)
        if country:
            return country
    side_prefix = "home" if side.casefold().startswith("home") else "away"
    value = _sstats_mapping_value(
        game, (f"{side_prefix}Country", f"{side_prefix}CountryName"),
    )
    return _sstats_country_name(value)


def _sstats_league_info(game):
    """Extract league ID/name/country across SStats Games/list response variants."""
    game = game if isinstance(game, dict) else {}
    season = game.get("season") if isinstance(game.get("season"), dict) else {}
    candidates = []
    for parent, keys in (
        (game, ("league", "competition", "tournament")),
        (season, ("league", "competition", "tournament")),
    ):
        for key in keys:
            value = parent.get(key) if isinstance(parent, dict) else None
            if isinstance(value, dict):
                candidates.append(value)

    league_id = None
    for candidate in candidates:
        league_id = _sstats_mapping_value(
            candidate, (
                "id", "leagueId", "league_id", "leagueID", "LeagueId", "ID",
                "competitionId", "tournamentId",
            ),
        )
        if league_id not in (None, ""):
            break
    if league_id in (None, ""):
        league_id = _sstats_mapping_value(
            game, (
                "leagueId", "league_id", "leagueID", "LeagueId", "LeagueID",
                "competitionId", "tournamentId",
            ),
        )
    if league_id in (None, ""):
        league_id = _sstats_mapping_value(
            season, (
                "leagueId", "league_id", "leagueID", "LeagueId", "LeagueID",
                "competitionId", "tournamentId",
            ),
        )

    league_name = None
    for candidate in candidates:
        league_name = _sstats_mapping_value(
            candidate, ("name", "leagueName", "title", "fullName", "shortName", "Name"),
        )
        if league_name not in (None, ""):
            break
    if league_name in (None, ""):
        league_name = _sstats_mapping_value(
            game, ("leagueName", "competitionName", "tournamentName"),
        )
    if league_name in (None, ""):
        league_value = game.get("league")
        if isinstance(league_value, str):
            league_name = league_value
    if league_name in (None, ""):
        league_name = _sstats_mapping_value(
            season, ("leagueName", "competitionName", "tournamentName"),
        )

    country_value = None
    for source in candidates + [game, season]:
        country_value = _sstats_mapping_value(
            source, ("country", "countryName", "country_name", "nation"),
        )
        if country_value not in (None, ""):
            break
    country = _sstats_country_name(country_value)
    if not country:
        home_country = _sstats_team_country(game, "homeTeam")
        away_country = _sstats_team_country(game, "awayTeam")
        # Only infer the league country when both clubs explicitly agree.
        # Conflicting/missing club countries remain unresolved.
        if (
            home_country and away_country
            and _sstats_league_text_key(home_country)
            == _sstats_league_text_key(away_country)
        ):
            country = home_country
    return (
        str(league_name or "").strip(),
        str(league_id or "").strip(),
        country,
    )


def _sstats_league_text_key(value):
    return _norm_name(str(value or ""))


def _sstats_country_key(value):
    """Normalize common provider country aliases without conflating England and UK."""
    key = _sstats_league_text_key(value)
    aliases = {
        "uae": "unitedarabemirates",
        "unitedarabemirates": "unitedarabemirates",
        "usa": "unitedstates",
        "us": "unitedstates",
        "unitedstatesofamerica": "unitedstates",
        "unitedstates": "unitedstates",
        "republicofkorea": "southkorea",
        "korearepublic": "southkorea",
        "southkorea": "southkorea",
        "czechrepublic": "czechia",
        "czechia": "czechia",
        "turkiye": "turkey",
        "turkey": "turkey",
        "ivorycoast": "cotedivoire",
        "cotedivoire": "cotedivoire",
        "holland": "netherlands",
        "thenetherlands": "netherlands",
        "netherlands": "netherlands",
        "russianfederation": "russia",
        "russia": "russia",
    }
    return aliases.get(key, key)

def _sstats_division_for_game(
    game: dict, league_obj: dict, league_name: str,
) -> str:
    """Resolve a league using its country when SStats supplies it separately."""
    game = game if isinstance(game, dict) else {}
    league_obj = league_obj if isinstance(league_obj, dict) else {}
    extracted_name, extracted_id, extracted_country = _sstats_league_info(game)
    league_id = (
        _sstats_mapping_value(league_obj, ("id", "leagueId", "league_id", "leagueID"))
        or _sstats_mapping_value(game, ("leagueId", "league_id", "leagueID", "LeagueId"))
        or extracted_id
    )
    country = extracted_country
    if not country:
        country_value = _sstats_mapping_value(
            league_obj, ("country", "countryName", "country_name", "nation"),
        )
        if isinstance(country_value, dict):
            country_value = _sstats_mapping_value(country_value, ("name", "title"))
        country = str(country_value or "").strip()
    label = str(league_name or extracted_name or "").strip()
    if country and country.casefold() not in label.casefold():
        label = f"{country} {label}".strip()
    # A bare label such as "Premier League", "Ligue 1" or "Serie A" is not
    # enough to identify a country. Do not silently train Mauritania/Egypt/etc.
    # in the English/French/Italian league namespace. SStats LeagueId gives a
    # stable, competition-specific namespace and its own history is loaded below.
    ambiguous_bare_names = {
        "premier league", "serie a", "serie b", "bundesliga",
        "ligue 1", "ligue 2", "la liga", "primera division",
        "segunda division", "division 1", "division 2", "cup",
        "champions league", "europa league", "conference league",
        "super league",
    }
    normalized_label = re.sub(
        r"[^a-z0-9]+", " ",
        "".join(
            char for char in unicodedata.normalize("NFKD", str(league_name or "").casefold())
            if not unicodedata.combining(char)
        ),
    ).strip()
    if not country and normalized_label in ambiguous_bare_names:
        league_id_text = str(league_id or "").strip()
        stable_identity = (
            f"sstats-league:{league_id_text}"
            if league_id_text.isdigit()
            else f"sstats-ambiguous-label:{normalized_label}"
        )
        return "S_" + hashlib.sha1(
            stable_identity.encode("utf-8")
        ).hexdigest()[:10].upper()
    mapped = _sstats_div_code(label)
    if mapped.startswith("S_") and str(league_id or "").strip().isdigit():
        return "S_" + hashlib.sha1(
            f"sstats-league:{str(league_id).strip()}".encode("utf-8")
        ).hexdigest()[:10].upper()
    return mapped

def _sstats_div_code(league_name: str) -> str:
    """Map SStats competitions without collapsing unknown tournaments into G."""
    raw_name = str(league_name or "").casefold()
    name = "".join(
        char for char in unicodedata.normalize("NFKD", raw_name)
        if not unicodedata.combining(char)
    )
    name = re.sub(r"\s+", " ", name).strip()
    if not name:
        return "SSTATS_UNKNOWN"

    # Gender and age are resolved before competition labels. This keeps women's
    # and youth international football out of men's senior calibration/history.
    women = any(token in name for token in (
        "women", "womens", "ladies", "female", "feminine",
        "femenina", "femminile", "frauen", "serie a fem",
        "liga f", "wsl", "uwcl",
    ))
    age = next(
        (age for age in ("u21", "u-21", "under 21", "u19", "u-19", "under 19",
                         "u23", "u-23", "under 23", "u20", "u-20", "u18", "u-18",
                         "u17", "u-17")
         if age in name),
        "",
    )
    # Do not classify domestic competitions such as England's "National League"
    # as international football. Require an explicit national-team qualifier.
    international = any(token in name for token in (
        "national team", "national teams", "international", "nations league",
        "world cup", "africa cup", "african cup", "afcon",
        "copa america", "asian cup", "asian games", "friendl",
        "qualifier", "qualification",
    ))
    # "Europa League" contains the letters "euro" but is a club
    # competition. Only a standalone "Euro" token denotes the national-team
    # tournament family.
    international = international or bool(re.search(r"\beuro\b", name))
    if "club world cup" in name:
        return "S_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:10].upper()
    if international or age:
        if "nations league" in name:
            competition = "UNL"
        elif "afcon" in name or "africa cup" in name or "african cup" in name:
            competition = "AFCON"
        elif "copa america" in name:
            competition = "COPA"
        elif "asian cup" in name:
            competition = "ASIAN"
        elif any(token in name for token in (
            "world cup qualification europe", "world cup qualifiers europe",
            "world cup qualifying europe", "world cup qualifiers - europe",
        )):
            competition = "WCE"
        elif any(token in name for token in (
            "world cup qualification south america", "world cup qualification conmebol",
            "world cup qualifiers conmebol", "world cup qualifying south america",
        )):
            competition = "WCC"
        elif any(token in name for token in (
            "world cup qualification asia", "world cup qualification afc",
            "world cup qualifiers afc", "world cup qualifying asia",
        )):
            competition = "WCA"
        elif any(token in name for token in (
            "world cup qualification africa", "world cup qualification caf",
            "world cup qualifiers caf", "world cup qualifying africa",
        )):
            competition = "WCF"
        elif any(token in name for token in (
            "world cup qualification north america", "world cup qualification concacaf",
            "world cup qualifiers concacaf", "world cup qualifying north america",
        )):
            competition = "WCN"
        elif any(token in name for token in (
            "world cup", "world cup qualif", "world cup qualification",
        )):
            competition = "WC"
        elif any(token in name for token in ("euro qualifier", "euro qualification", "euro qualifying")):
            competition = "EQ"
        elif "euro" in name:
            competition = "EURO"
        elif "friendl" in name:
            competition = "FR"
        elif any(x in name for x in ("qualifier", "qualification")):
            competition = "QUAL"
        else:
            competition = "INTL_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:7].upper()
        age_code = re.sub(r"[^0-9]", "", age)
        prefix = "W_NT" if women else "NT"
        return f"{prefix}_{'U' + age_code + '_' if age_code else ''}{competition}"[:24]

    if women:
        women_mappings = (
            (("women's super league", "womens super league", "fa wsl", "wsl"), "W_E0"),
            (("liga f", "primera division femenina"), "W_SP1"),
            (("d1 feminine", "division 1 feminine"), "W_F1"),
            (("frauen bundesliga", "frauen-bundesliga", "frauen-bl"), "W_D1"),
            (("serie a women", "serie a femminile", "serie a fem"), "W_I1"),
            (("women's champions league", "womens champions league", "uwcl"), "W_C1"),
        )
        for tokens, code in women_mappings:
            if any(token in name for token in tokens):
                return code
        return "W_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:10].upper()

    # Exact, unqualified league labels retain their conventional home
    # competition. Qualified names are handled below so a Brazilian Serie B
    # or Austrian Bundesliga cannot be mistaken for an Italian/German league.
    bare_names = {
        "premier league": "E0",
        "serie a": "I1",
        "serie b": "I2",
        "bundesliga": "D1",
        "ligue 1": "F1",
        "ligue 2": "F2",
        "la liga": "SP1",
        "primera division": "SP1",
        "segunda division": "SP2",
        "eredivisie": "N1",
        "primeira liga": "P1",
        "jupiler pro league": "B1",
        "super lig": "T1",
        "champions league": "C1",
        "europa league": "EL",
        "conference league": "EC",
        "major league soccer": "MLS1",
        "mls": "MLS1",
    }
    if name in bare_names:
        return bare_names[name]

    # Country-specific competitions must precede generic labels such as
    # "Premier League", "Serie A" and "Bundesliga". SStats uses different
    # display names from football-data.co.uk; mapping to the trained division
    # is required for venue history and xG features to be found.
    mappings = (
        (("brazilian serie a", "brasileirao serie a", "brasileiro serie a",
          "campeonato brasileiro serie a", "brasil serie a", "brazil serie a"), "BR1"),
        (("argentina primera division", "argentine primera division",
          "primera division argentina", "liga profesional argentina",
          "liga profesional de futbol", "argentina liga profesional"), "AR1"),
        (("austrian bundesliga", "austria bundesliga", "admiral bundesliga"), "AT1"),
        (("swiss super league", "switzerland super league"), "CH1"),
        (("norway eliteserien", "eliteserien"), "NO1"),
        (("sweden allsvenskan", "allsvenskan"), "SE1"),
        (("denmark superliga", "danish superliga", "superligaen"), "DK1"),
        (("poland ekstraklasa", "ekstraklasa"), "PL1"),
        (("japan j1 league", "j1 league", "meiji yasuda j1"), "JP1"),
        (("k league 1", "south korea k league 1", "korea republic k league 1"), "KR1"),
        (("liga mx", "mexico liga mx", "mexican primera division"), "MX1"),
        (("colombia primera a", "primera a colombia", "categoria primera a",
          "categoría primera a", "liga betplay", "colombia primera division"), "CO1"),
        (("scottish premiership", "scotland premiership",
          "scottish premier league", "cinch premiership"), "SC1"),
        (("greek super league", "greece super league",
          "super league greece", "stoiximan super league"), "G1"),
        (("russian premier league", "russia premier league",
          "rossiyskaya premier liga", "rpl"), "R1"),
        (("major league soccer", "usa mls", "united states mls"), "MLS1"),
        (("english premier league", "premier league of england", "england premier", "epl"), "E0"),
        (("efl championship", "english championship", "sky bet championship"), "E1"),
        (("league one", "england league one", "efl league one"), "E2"),
        (("league two", "england league two", "efl league two"), "E3"),
        (("la liga spain", "spain primera", "spain primera division"), "SP1"),
        (("la liga 2", "spain segunda", "spain segunda division"), "SP2"),
        (("italy serie a", "italian serie a", "serie a italy"), "I1"),
        (("italy serie b", "italian serie b", "serie b italy"), "I2"),
        # The second tier contains the generic "bundesliga" token, so it
        # must be matched before the top-flight label.
        (("2. bundesliga", "2 bundesliga"), "D2"),
        (("germany bundesliga", "german bundesliga"), "D1"),
        (("france ligue 1", "french ligue 1"), "F1"),
        (("france ligue 2", "french ligue 2"), "F2"),
        (("netherlands eredivisie",), "N1"),
        (("portugal primeira liga", "portugal primeira"), "P1"),
        (("belgian pro league",), "B1"),
        (("turkey super lig", "turkish super lig"), "T1"),
        (("uefa champions league",), "C1"),
        (("uefa europa league",), "EL"),
        (("uefa conference league",), "EC"),
        (("usl", "united soccer league"), "US_USL"),
        (("mls", "major league soccer"), "MLS1"),
    )
    for tokens, code in mappings:
        if any(token in name for token in tokens):
            return code

    # Stable per-competition namespace: no unknown league may fall back to the
    # shared "G" bucket and contaminate another competition's team samples.
    return "S_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:10].upper()
