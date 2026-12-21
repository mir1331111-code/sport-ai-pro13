from datetime import date, datetime, timedelta
import unittest
from unittest.mock import Mock, patch

from betting.market_ranking import is_strong_model_1x2
from data import sources
from model.scan_prediction import latest_league_dates, stale_history
from data.seasonal import country_seasons, season_start
from data.team_names import normalize_team
from ui import scanner_engine
from ui.tabs import backtest


class VerifiedLeagueTests(unittest.TestCase):
    def test_wrong_tournament_never_becomes_training_data(self):
        with patch.object(sources, "_public_get") as request, patch.object(sources, "cache_get") as read:
            for league in ("C1", "EC", "EL", "CO1", "KR1", "D3"):
                self.assertEqual(sources.load_seasonal(league, "2627"), [])
            request.assert_not_called()
            read.assert_not_called()

    def test_scottish_top_tier_uses_sc0_and_rejects_wrong_cache(self):
        payload = b"Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nSC0,01/08/2026,Celtic,Rangers,1,0\n"
        with patch.object(sources, "_public_get", return_value=Mock(status_code=200, content=payload)) as get, \
                patch.object(sources, "cache_get", return_value=None) as read, \
                patch.object(sources, "cache_put") as write:
            row, = sources.load_seasonal("SC1", "2627")
            self.assertTrue(get.call_args.args[0].endswith("/2627/SC0.csv"))
            self.assertEqual(row["Div"], "SC1")
            self.assertEqual(write.call_args.args[1][0]["Div"], "SC0")
            read.return_value = [row]
            self.assertEqual(sources.load_seasonal("SC1", "2627"), [])
            get.return_value.content = payload + b"E0,02/08/2026,Home,Away,2,1\n"
            self.assertEqual(sources.load_seasonal("SC1", "2627", force_refresh=True), [])
            self.assertEqual(write.call_count, 1)

    def test_country_archive_requires_country_tournament_season_and_scores(self):
        row = dict(Country="Brazil", League="Serie A", Season="2026", Home="Team A", Away="Team B",
                   HG="2", AG="0", Date="01/08/2026", AvgCH="2.11")
        rows = [row, dict(row, Country="Italy"), dict(row, League="Serie B"),
                dict(row, AG=""), dict(row, Season="2026/2028")]
        results = country_seasons("BR1", rows)
        self.assertEqual(len(results["2026"]), 1)
        sample = results["2026"][0]
        self.assertEqual((sample["Div"], sample["FTHG"]), ("BR1", "2"))
        self.assertFalse(any(k.startswith("Avg") for k in sample))
        self.assertEqual(season_start("BR1", date(2026, 2, 1)), 2026)
        self.assertEqual(season_start("DK1", date(2026, 2, 1)), 2025)

    def test_five_seasons_of_country_history_are_loaded_once(self):
        with patch.object(scanner_engine, "_history_catalog", return_value=([2022, 2023, 2024, 2025, 2026], ["DK1"])), \
                patch.object(scanner_engine, "_HISTORY_SNAPSHOT_CACHE", {}), \
                patch.object(scanner_engine, "load_country_archive", return_value={}) as fetch:
            scanner_engine._load_seasonal_history([], lambda *_: None, force_refresh=True)
            fetch.assert_called_once_with("DK1", force_refresh=True)

    def test_future_rows_and_others_leagues_are_excluded_before_enrichment(self):
        today = datetime.now(sources.app_timezone()).date()
        row = dict(Date=str(today - timedelta(days=1)), Div="E0", HomeTeam="A", AwayTeam="B", FTHG=2, FTAG=1)
        snapshot = dict(history={"E0": [[row, dict(row, Div="D1"), dict(row, Date=str(today))]]}, train_divs=["E0"])
        later = dict(row, Date=str(today + timedelta(days=1)))
        history, _ = scanner_engine._prepare_training_history(snapshot, custom_historical_rows=[later])
        self.assertEqual(history["E0"], [[row]])
        self.assertEqual(len(snapshot["history"]["E0"][0]), 3)

    def test_aliases_do_not_merge_reserves_or_second_divisions(self):
        for a, b in [("Sporting CP", "Sp Lisbon"), ("Braga", "Sp Braga"), ("Mansfield Town", "Mansfield"),
                     ("Académico de Viseu", "Academico Viseu"), ("RC Celta Fortuna", "Celta B")]:
            self.assertEqual(normalize_team(a), normalize_team(b))
        self.assertNotEqual(normalize_team("RC Celta Fortuna"), normalize_team("Celta Vigo"))
        for name, code in [("Scottish Premiership", "SC1"), ("2. Bundesliga", "D2"),
                           ("Austrian Bundesliga", "AT1"), ("La Liga 2", "SP2"),
                           ("UEFA Europa League", "EL"), ("Club Friendly", "CLUB_FR")]:
            self.assertEqual(sources._tsdb_league_meta(name)[0], code)
        self.assertNotEqual(sources._tsdb_league_meta("Scottish Championship")[0], "SC1")

    def test_stale_league_results_are_excluded_from_strong_model_picks(self):
        engine = Mock(lg_hg_dates={"R1": ["2026-08-02", "2026-07-31"]})
        last = latest_league_dates(engine, ["R1", "E0"])
        self.assertEqual(last, {"R1": date(2026, 8, 2), "E0": None})
        self.assertFalse(stale_history(last["R1"], date(2026, 11, 30)))
        self.assertTrue(stale_history(last["R1"], date(2026, 12, 1)))
        card = dict(model_support_status="team_supported", p1=.7, px=.2, p2=.1, games=20)
        self.assertTrue(is_strong_model_1x2(card))
        self.assertFalse(is_strong_model_1x2(dict(card, model_history_stale=True)))

    def test_espn_uses_competition_id_and_configured_timezone(self):
        comp = {"competitors": [{"team": {"displayName": team}, "homeAway": side}
                                for team, side in [("Internacional", "home"), ("Bahia", "away")]]}
        event = {"id": "12", "uid": "s:600~l:630~e:12", "date": "2026-09-15T20:00Z",
                 "name": "Internacional vs Bahia", "competitions": [comp]}
        response = Mock(status_code=200)
        response.json.return_value = {"events": [event]}
        with patch.dict("os.environ", {"APP_TIMEZONE": "Asia/Yekaterinburg"}), \
                patch.object(sources, "cache_get", return_value=None), patch.object(sources, "cache_put"), \
                patch.object(sources, "_public_get", return_value=response):
            row, = sources.espn_matches(1)
        self.assertEqual((row["Div"], row["Date"], row["Time"]), ("BR1", "2026-09-16", "01:00"))


class BacktestTests(unittest.TestCase):
    def test_line_is_wholly_from_one_bookmaker(self):
        mixed = dict(PSH="2.0", PSD="3.0", B365A="4.0")
        self.assertEqual(backtest._pick_historical_odds(mixed), {})
        complete = dict(mixed, B365H="2.1", B365D="3.2")
        self.assertEqual(backtest._pick_historical_odds(complete), {"П1": 2.1, "X": 3.2, "П2": 4.0})

    def test_no_intra_day_feedback_or_reinvestment(self):
        game = dict(home="H", away="A", home_goals=2, away_goals=1, match_date=datetime(2026, 12, 1),
                    row=dict(PSH=2, PSD=3, PSA=4))
        games = [game, *[dict(game, match_date=datetime(2026, 12, 2), home=h) for h in ("B", "C")]]
        engine = Mock()
        engine.learn_batch.side_effect = lambda batch: [
            dict(p1=.7, x=.2, p2=.1, model_support_status="team_supported") for item in batch]
        log, curve = backtest._simulate(engine, games, min_train=1, min_edge=.03, min_ev=.03,
                                        mode="Flat", flat_pct=2, kelly_frac=.25, initial_bank=100,
                                        progress=lambda *_: None)
        self.assertEqual([len(call.args[0]) for call in engine.learn_batch.call_args_list], [1, 2])
        self.assertEqual([row["stake"] for row in log], [2, 2])
        self.assertEqual(curve, [100, 100, 104])
