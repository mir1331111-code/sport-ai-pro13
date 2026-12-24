import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from data.scores import archive_1x2_score, completed_matches_for_day, _source_local_day
from data.fixture_time import app_timezone


class CompletedMatchArchiveTests(unittest.TestCase):
    def test_source_utc_date_converts_to_local_day(self):
        with patch.dict("os.environ", {"APP_TIMEZONE": "Europe/Warsaw"}):
            self.assertEqual(
                _source_local_day("2026-11-06T23:30:00Z"), "2026-11-07"
            )

    def test_merges_provider_duplicates_and_calculates_daily_summary(self):
        with (
            patch("data.scores._espn_day", return_value=[
                {"home": "Bayern Munich", "away": "Borussia Dortmund",
                 "hs": 2, "as": 1, "status": "FT", "date": "2026-11-06",
                 "league": "Bundesliga"}
            ]),
            patch("data.scores._fdorg_range", return_value=[
                {"home": "Bayern", "away": "Borussia Dortmund",
                 "hs": 2, "as": 1, "status": "FT", "date": "2026-11-06",
                 "league": "Bundesliga"}
            ]),
            patch("data.scores._olb_season", return_value=2026),
            patch("data.scores._olb_league", return_value=[]),
        ):
            result = completed_matches_for_day(
                "2026-11-06", token="test-token"
            )

        self.assertEqual(result["total"], 1)
        self.assertEqual(result["goals"], 3)
        self.assertEqual(result["home_wins"], 1)
        self.assertEqual(result["draws"], 0)
        self.assertEqual(result["away_wins"], 0)
        self.assertEqual(result["matches"][0]["sources"], ["ESPN", "football-data.org"])

    def test_keeps_conflicting_scores_visible_instead_of_silently_overwriting(self):
        with (
            patch("data.scores._espn_day", return_value=[
                {"home": "Bayern Munich", "away": "Borussia Dortmund",
                 "hs": 2, "as": 1, "status": "FT", "date": "2026-11-06"}
            ]),
            patch("data.scores._fdorg_range", return_value=[
                {"home": "Bayern", "away": "Borussia Dortmund",
                 "hs": 1, "as": 1, "status": "FT", "date": "2026-11-06"}
            ]),
            patch("data.scores._olb_season", return_value=2026),
            patch("data.scores._olb_league", return_value=[]),
        ):
            result = completed_matches_for_day("2026-11-06", token="test-token")

        self.assertEqual(result["total"], 1)
        self.assertEqual(result["score_conflicts"], 1)
        self.assertEqual(result["matches"][0]["score"], "2:1")
        self.assertEqual(
            result["matches"][0]["alternate_scores"],
            [{"score": "1:1", "source": "football-data.org"}],
        )
        self.assertIsNone(archive_1x2_score(result["matches"][0]))

    def test_filters_out_results_from_other_dates(self):
        with (
            patch("data.scores._espn_day", return_value=[
                {"home": "Home FC", "away": "Away FC", "hs": 1, "as": 0,
                 "status": "FT", "date": "2026-11-05"}
            ]),
            patch("data.scores._fdorg_range", return_value=[]),
            patch("data.scores._olb_season", return_value=2026),
            patch("data.scores._olb_league", return_value=[]),
        ):
            result = completed_matches_for_day("2026-11-06", token="test-token")
        self.assertEqual(result["total"], 0)
        self.assertEqual(result["goals"], 0)

    def test_legacy_espn_cache_rows_without_date_are_recovered(self):
        with (
            patch("data.scores._espn_day", return_value=[
                {"home": "Legacy Home", "away": "Legacy Away",
                 "hs": 2, "as": 0, "status": "FT"}
            ]),
            patch("data.scores._fdorg_range", return_value=[]),
            patch("data.scores._olb_season", return_value=2026),
            patch("data.scores._olb_league", return_value=[]),
        ):
            result = completed_matches_for_day("2026-11-06")
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["matches"][0]["score"], "2:0")
        self.assertEqual(result["source_counts"]["ESPN"], 1)

    def test_provider_utc_timestamp_is_grouped_by_local_calendar_day(self):
        with (
            patch.dict("os.environ", {"APP_TIMEZONE": "Europe/Warsaw"}),
            patch("data.scores._espn_day", return_value=[]),
            patch("data.scores._fdorg_range", return_value=[
                {"home": "Late Home", "away": "Late Away",
                 "hs": 0, "as": 1, "status": "FT",
                 "date": "2026-11-06T23:30:00Z"}
            ]),
            patch("data.scores._olb_season", return_value=2026),
            patch("data.scores._olb_league", return_value=[]),
        ):
            result = completed_matches_for_day("2026-11-07", token="test-token")
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["matches"][0]["date"], "2026-11-07")

    def test_espn_adjacent_day_rows_are_included_by_local_event_date(self):
        previous_day = [
            {"home": "Midnight Home", "away": "Midnight Away",
             "hs": 1, "as": 0, "status": "FT", "date": "2026-11-07T00:30:00+01:00"}
        ]
        with (
            patch.dict("os.environ", {"APP_TIMEZONE": "Europe/Warsaw"}),
            patch("data.scores._espn_day", side_effect=lambda d: previous_day if d == "2026-11-06" else []),
            patch("data.scores._fdorg_range", return_value=[]),
            patch("data.scores._olb_season", return_value=2026),
            patch("data.scores._olb_league", return_value=[]),
        ):
            result = completed_matches_for_day("2026-11-07")
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["matches"][0]["date"], "2026-11-07")

    def test_rejects_invalid_calendar_dates(self):
        with self.assertRaises(ValueError):
            completed_matches_for_day("2026-02-30")

    def test_fdorg_extra_time_keeps_regular_and_official_scores_separate(self):
        payload = {
            "matches": [{
                "status": "FINISHED",
                "id": 123,
                "utcDate": "2026-11-06T19:00:00Z",
                "homeTeam": {"name": "Cup Home"},
                "awayTeam": {"name": "Cup Away"},
                "competition": {"name": "Cup"},
                "score": {
                    "duration": "EXTRA_TIME",
                    "fullTime": {"home": 2, "away": 1},
                    "regularTime": {"home": 1, "away": 1},
                    "extraTime": {"home": 1, "away": 0},
                },
            }]
        }
        response = type("Response", (), {
            "status_code": 200, "json": lambda self: payload,
        })()
        with (
            patch("data.scores.cache_get", return_value=None),
            patch("data.scores.cache_put"),
            patch("data.scores._fdorg_rate_limit"),
            patch("data.scores._sess.get", return_value=response),
        ):
            rows = __import__("data.scores", fromlist=["_fdorg_range"])._fdorg_range(
                "2026-11-06", token="test-token"
            )
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["hs"], rows[0]["as"]), (1, 1))
        self.assertEqual((rows[0]["official_hs"], rows[0]["official_as"]), (2, 1))
        self.assertEqual(rows[0]["status"], "AET")
        self.assertTrue(rows[0]["regulation_time"])

    def test_archive_uses_official_score_for_extra_time_matches(self):
        with (
            patch("data.scores._espn_day", return_value=[]),
            patch("data.scores._fdorg_range", return_value=[
                {"home": "Cup Home", "away": "Cup Away",
                 "hs": 1, "as": 1, "official_hs": 2, "official_as": 1,
                 "status": "AET", "duration": "EXTRA_TIME", "regulation_time": True,
                 "date": "2026-11-06"}
            ]),
            patch("data.scores._olb_season", return_value=2026),
            patch("data.scores._olb_league", return_value=[]),
        ):
            result = completed_matches_for_day("2026-11-06", token="test-token")
        self.assertEqual(result["matches"][0]["score"], "2:1")
        self.assertEqual(result["matches"][0]["duration"], "EXTRA_TIME")
        self.assertEqual(archive_1x2_score(result["matches"][0]), [1, 1])
        self.assertIsNone(archive_1x2_score({"status": "AET", "home_score": 2, "away_score": 1}))

    def test_openligadb_selects_final_result_stage_not_only_90_minutes(self):
        payload = [{
            "matchIsFinished": True,
            "matchID": 456,
            "matchDateTimeUTC": "2026-11-06T19:00:00Z",
            "team1": {"teamName": "Cup Home"},
            "team2": {"teamName": "Cup Away"},
            "matchResults": [
                {"resultTypeID": 1, "resultOrderID": 1, "pointsTeam1": 0, "pointsTeam2": 0},
                {"resultTypeID": 2, "resultOrderID": 2, "pointsTeam1": 1, "pointsTeam2": 1},
                {"resultTypeID": 3, "resultOrderID": 3, "pointsTeam1": 2, "pointsTeam2": 1},
            ],
        }]
        response = type("Response", (), {
            "status_code": 200, "json": lambda self: payload,
        })()
        with (
            patch("data.scores.cache_get", return_value=None),
            patch("data.scores.cache_put"),
            patch("data.scores._sess.get", return_value=response),
        ):
            rows = __import__("data.scores", fromlist=["_olb_league"])._olb_league("bl1", 2026)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["hs"], rows[0]["as"]), (2, 1))
        self.assertEqual(rows[0]["status"], "AET")
        self.assertEqual(rows[0]["duration"], "EXTRA_TIME")
        self.assertEqual(rows[0]["score_90_minutes"], [1, 1])

    def test_archive_includes_verified_sstats_full_time_results(self):
        from unittest.mock import patch

        game = {
            "id": 991,
            "date": "2026-11-06T18:00:00Z",
            "status": 8,
            "homeResult": 3,
            "awayResult": 1,
            "homeTeam": {"name": "SStats Home"},
            "awayTeam": {"name": "SStats Away"},
        }
        with (
            patch("data.scores._espn_day", return_value=[]),
            patch("data.scores._fdorg_range", return_value=[]),
            patch("data.scores._olb_season", return_value=2026),
            patch("data.scores._olb_league", return_value=[]),
            patch("data.sstats._sstats_completed_games_for_day", return_value=[game]),
            patch("data.sstats._sstats_league_info", return_value=("Local League", "15", "Country")),
        ):
            result = completed_matches_for_day(
                "2026-11-06", sstats_api_key="test-sstats-key",
            )
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["source_counts"]["SStats"], 1)
        self.assertEqual(result["matches"][0]["score"], "3:1")
        self.assertEqual(result["matches"][0]["sources"], ["SStats"])
        self.assertEqual(result["matches"][0]["league"], "Local League")

    def test_archive_rejects_non_full_time_sstats_scores(self):
        from unittest.mock import patch

        game = {
            "id": 992,
            "date": "2026-11-06T18:00:00Z",
            "status": 7,
            "homeResult": 1,
            "awayResult": 0,
            "homeTeam": {"name": "Live Home"},
            "awayTeam": {"name": "Live Away"},
        }
        with (
            patch("data.scores._espn_day", return_value=[]),
            patch("data.scores._fdorg_range", return_value=[]),
            patch("data.scores._olb_season", return_value=2026),
            patch("data.scores._olb_league", return_value=[]),
            patch("data.sstats._sstats_completed_games_for_day", return_value=[game]),
        ):
            result = completed_matches_for_day(
                "2026-11-06", sstats_api_key="test-sstats-key",
            )
        self.assertEqual(result["total"], 0)
        self.assertEqual(result["source_counts"]["SStats"], 0)

    def test_missing_fdorg_token_does_not_block_other_sources(self):
        with (
            patch("data.scores._get_token", return_value=""),
            patch("data.scores._espn_day", return_value=[
                {"home": "Home FC", "away": "Away FC", "hs": 1, "as": 0,
                 "status": "FT", "date": "2026-11-06"}
            ]),
            patch("data.scores._fdorg_range") as fdorg,
            patch("data.scores._olb_season", return_value=2026),
            patch("data.scores._olb_league", return_value=[]),
        ):
            result = completed_matches_for_day("2026-11-06")
        fdorg.assert_not_called()
        self.assertEqual(result["total"], 1)
        self.assertEqual(
            result["source_errors"]["football-data.org"],
            "API token not configured",
        )


class DailyForecastAccuracyTests(unittest.TestCase):
    def test_statistics_use_verified_timing_and_only_regulation_scores(self):
        from streamlit.testing.v1 import AppTest

        now = datetime.now(app_timezone())
        day = now.date().isoformat()
        kickoff = now.replace(hour=17, minute=0, second=0, microsecond=0)
        matches = [
            {"home": "Cup Home", "away": "Cup Away", "status": "AET",
             "score": "2:1", "score_90_minutes": [1, 1], "kickoff_at": kickoff.isoformat()},
            {"home": "Other Home", "away": "Other Away", "status": "FT",
             "score": "1:0", "score_90_minutes": [1, 0], "score_conflict": True},
            {"home": "Late Home", "away": "Late Away", "status": "FT",
             "score": "1:0", "score_90_minutes": [1, 0]},
        ]
        forecasts = [
            {"fixture_id": str(index), "home_team": item["home"], "away_team": item["away"],
             "model_version": "main-model-test", "timing_verified": True,
             "probabilities": {"H": .3, "D": .5, "A": .2},
             "kickoff_at": kickoff.isoformat(),
             "forecast_at": (kickoff - timedelta(hours=2)).isoformat(),
             "created_at": (kickoff + timedelta(minutes=1) if index == 2 else kickoff - timedelta(hours=1)).isoformat()}
            for index, item in enumerate(matches)
        ]
        forecasts.append({
            **forecasts[0], "model_version": "independent-llm-test",
            "probabilities": {"A": .4, "D": .4, "H": .2},
        })
        archive = {"date": day, "matches": matches, "total": len(matches),
                   "score_conflicts": 1, "archive_updated_at": now.astimezone(timezone.utc).isoformat()}
        with (
            patch("ui.tabs.stats.ForecastLedger") as ledger,
            patch("ui.tabs.stats.db.fetch_completed_results", return_value=archive),
        ):
            ledger.return_value.rows.return_value = forecasts
            ledger.return_value.market_snapshot_rows.return_value = []
            app = AppTest.from_string("from ui.tabs.stats import _render_results_archive\n_render_results_archive()").run()

        self.assertFalse(app.exception)
        totals = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(totals["Матчей найдено"], "3")
        self.assertEqual(totals["Совпало с фактом · модель"], "1/1 · 100.0%")
        self.assertEqual(totals["Совпало с фактом · ИИ"], "1/1 · 100.0%")
        self.assertEqual(app.dataframe[1].value.iloc[0]["Попадания"], "1/1")
        self.assertEqual(app.dataframe[0].value["Факт"].tolist(), ["X", "—", "П1"])
        self.assertEqual(app.dataframe[0].value.iloc[2]["Прогноз модели"], "Нет подтверждённого прогноза")


class EspnRatingResultsTests(unittest.TestCase):
    def test_day_feed_only_settles_explicit_regulation_scores(self):
        from data.scores import _espn_day
        from unittest.mock import Mock

        events = []
        for name, detail in [("STATUS_FULL_TIME", "FT"), ("STATUS_FINAL", "After Penalties"),
                             ("STATUS_ABANDONED", "Abandoned"), ("STATUS_UNKNOWN", "")]:
            events.append({"id": name, "competitions": [{
                "status": {"type": {"name": name, "completed": True, "detail": detail}},
                "competitors": [{"homeAway": side, "team": {"displayName": side}, "score": "1"}
                                for side in ("home", "away")],
            }]})
        response = Mock(status_code=200)
        response.json.return_value = {"events": events}
        with (
            patch("data.scores.cache_get", return_value=None),
            patch("data.scores.cache_put"),
            patch("data.scores.public_proxies", return_value={"https": "https://example.org"}),
            patch.dict("os.environ", {"REQUESTS_CA_BUNDLE": "local-ca.pem"}),
            patch("data.scores._sess.get", return_value=response) as request,
        ):
            rows = _espn_day("2026-12-20")
        self.assertEqual([r["status"] for r in rows], ["FT", "AET"])
        self.assertEqual(request.call_args.kwargs["verify"], "local-ca.pem")
        self.assertEqual(request.call_args.kwargs["proxies"], {"https": "https://example.org"})


if __name__ == "__main__":
    unittest.main()
