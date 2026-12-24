import unittest
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from unittest.mock import Mock, patch

from data import sources
from data.scan_schedule import _scan_fixture_window


class _Response:
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


class SourceOptimizationTests(unittest.TestCase):

    @patch("data.sources.cache_get", side_effect=[None, None, [{"fixture_id": "cached"}]])
    @patch("data.sources._sess.get", return_value=Mock(status_code=429))
    def test_tsdb_rate_limit_keeps_cached_days_without_blocking_other_feeds(self, get, _cache):
        attempts = []
        matches = sources.tsdb_matches(3, request_results=attempts,
                                       scan_now=datetime(2026, 12, 20, 12, tzinfo=timezone.utc))
        self.assertEqual(matches, [{"fixture_id": "cached"}])
        self.assertEqual(attempts, [False, False, True])
        get.assert_called_once()
        adapter = sources._sess.get_adapter(get.call_args.args[0])
        self.assertEqual(adapter.max_retries.total, 0)


    @patch("data.sources.cache_get", return_value=None)
    @patch("data.sources.cache_put")
    @patch("data.sources._public_get")
    def test_espn_all_soccer_resolves_competition_and_skips_unavailable_games(self, get, *_):
        comp = {"competitors": [{"team": {"displayName": "A"}, "homeAway": "home"},
                                {"team": {"displayName": "B"}, "homeAway": "away"}]}
        event = {"id": 42, "date": "2026-12-20T14:00Z", "uid": "s:600~l:700~e:42",
                 "status": {"type": {"state": "pre", "name": "STATUS_SCHEDULED"}},
                 "competitions": [comp]}
        get.return_value = _Response({"events": [
            event, dict(event, competitions=[dict(comp, timeValid=False)]),
            dict(event, status={"type": {"name": "STATUS_POSTPONED", "state": "pre"}}),
            dict(event, status={"type": {"state": "in"}}),
        ]})
        status = []
        rows = sources.espn_matches(1, preview=True, request_results=status)
        self.assertEqual(status, [True])
        self.assertEqual([row["Div"] for row in rows], ["E0"])
        self.assertEqual(rows[0]["kickoff_utc"], event["date"])
        self.assertTrue(get.call_args.kwargs["fast"])

    @patch("data.sources.cache_get", return_value=None)
    @patch("data.sources.cache_put")
    @patch("data.sources._public_get")
    def test_sportsdb_uses_utc_date_and_time_not_host_clock(self, get, *_):
        event = {"idEvent": 1, "dateEvent": "2026-12-20", "strTime": "17:00:00",
                 "strTimestamp": "2026-12-20T17:00:00", "strTimeLocal": "18:00:00",
                 "strHomeTeam": "A", "strAwayTeam": "B", "strStatus": "NS"}
        get.return_value = _Response({"events": [event, dict(event, strStatus="FT")]})
        rows = sources.tsdb_matches(1, scan_now=datetime(2026, 12, 20, 12, tzinfo=timezone.utc))
        self.assertEqual([row["kickoff_utc"] for row in rows], ["2026-12-20T17:00:00Z"])

    def test_sportsdb_utc_days_cover_local_horizon_near_midnight(self):
        zone = ZoneInfo("Asia/Yekaterinburg")
        now = datetime(2026, 12, 24, 0, 10, tzinfo=zone)

        for days in (1, 3, 7):
            with self.subTest(days=days):
                end = now.replace(hour=0, minute=0) + timedelta(days=days)
                events = []
                for fixture_id, kickoff in (
                    ("past", now - timedelta(minutes=1)),
                    ("previous-utc-day", now.replace(hour=1, minute=0)),
                    ("last-day", end - timedelta(minutes=1)),
                    ("outside", end),
                ):
                    utc = kickoff.astimezone(timezone.utc)
                    events.append({"idEvent": fixture_id, "dateEvent": utc.date().isoformat(),
                                   "strTime": utc.strftime("%H:%M:%S"), "strStatus": "NS",
                                   "strHomeTeam": fixture_id, "strAwayTeam": "Other"})

                def fetch(_url, *, params, **_kwargs):
                    return _Response({"events": [e for e in events if e["dateEvent"] == params["d"]]})

                with (patch.object(sources, "app_timezone", return_value=zone),
                      patch.object(sources, "datetime", wraps=datetime) as clock,
                      patch.object(sources, "cache_get", return_value=None),
                      patch.object(sources, "cache_put"),
                      patch.object(sources, "_public_get", side_effect=fetch) as get):
                    clock.now.return_value = now
                    status = []
                    rows = sources.tsdb_matches(days, request_results=status)
                    requested = [call.kwargs["params"]["d"] for call in get.call_args_list]
                expected = [(now.date() - timedelta(days=1) + timedelta(days=i)).isoformat()
                            for i in range(days + 1)]
                self.assertEqual(requested, expected)
                self.assertEqual(status, [True] * len(expected))
                selected, _ = _scan_fixture_window(rows, now, days)
                self.assertEqual([row[0]["fixture_id"] for row in selected], ["previous-utc-day", "last-day"])

    @patch("data.sources.cache_get", side_effect=[None, None])
    @patch("data.sources.cache_put")
    @patch("data.sources._sess.get")
    def test_team_badge_lookup_uses_provider_id_and_reads_str_badge(
        self, get_mock, cache_put_mock, _cache_get
    ):
        get_mock.return_value = _Response({
            "teams": [{
                "idTeam": "146458",
                "strTeam": "Arnavutköy Belediyespor",
                "strSport": "Soccer",
                "strBadge": "https://assets.test/arnavutkoy.png",
            }]
        })
        logs = []

        badge = sources.team_badge_url_by_id("146458", logs=logs)

        self.assertEqual(badge, "https://assets.test/arnavutkoy.png")
        self.assertEqual(get_mock.call_args.args[0], sources._TSDB_TEAM_LOOKUP_URL)
        self.assertIn("/123/lookupteam.php", get_mock.call_args.args[0])
        self.assertEqual(get_mock.call_args.kwargs["params"], {"id": "146458"})
        self.assertTrue(any(
            "tsdb_team_id_badge_v1_found_146458" == call.args[0]
            for call in cache_put_mock.call_args_list
        ))
        self.assertTrue(any("эмблема найдена" in line for line in logs))

    @patch("data.sources.cache_get", return_value=None)
    @patch("data.sources.cache_put")
    @patch("data.sources._sess.get")
    def test_team_badge_lookup_refuses_a_different_provider_team_id(
        self, get_mock, cache_put_mock, _cache_get
    ):
        get_mock.return_value = _Response({
            "teams": [{
                "idTeam": "999999",
                "strTeam": "Arnavutköy Belediyespor",
                "strSport": "Soccer",
                "strBadge": "https://assets.test/wrong-team.png",
            }]
        })

        badge = sources.team_badge_url_by_id("146458")

        self.assertIsNone(badge)
        self.assertTrue(cache_put_mock.called)

    @patch("data.sources.cache_get", return_value=None)
    @patch("data.sources.cache_put")
    @patch("data.sources._sess.get")
    @patch("data.sources._tsdb_venue_metadata")
    def test_tsdb_venue_enrichment_resolves_event_ids_without_cross_matching(
        self, venue_mock, get_mock, _cache_put, _cache_get
    ):
        events = [
            {
                "idEvent": "event-1", "idVenue": "venue-1",
                "strSport": "Soccer", "strLeague": "Premier League",
                "strHomeTeam": "Home One", "strAwayTeam": "Away One",
                "strHomeTeamBadge": "https://assets.test/home-one.png",
                "strAwayTeamBadge": "https://assets.test/away-one.png",
                "idHomeTeam": "133604", "idAwayTeam": "133602",
                "dateEvent": "2026-11-16", "strVenueThumb": "",
            },
            {
                "idEvent": "event-2", "idVenue": "venue-2",
                "strSport": "Soccer", "strLeague": "Premier League",
                "strHomeTeam": "Home Two", "strAwayTeam": "Away Two",
                "dateEvent": "2026-11-16", "strVenueThumb": "existing-image",
            },
            {
                "idEvent": "event-3", "idVenue": "venue-3",
                "strSport": "Soccer", "strLeague": "Premier League",
                "strHomeTeam": "Home Three", "strAwayTeam": "Away Three",
                "dateEvent": "2026-11-16", "strVenueThumb": "",
            },
        ]
        get_mock.return_value = _Response({"events": events})
        venue_mock.side_effect = lambda venue_id, _logs: {
            "stadium_image": f"enriched:{venue_id}"
        }

        rows = sources.tsdb_matches(days=1, logs=[],
                                    scan_now=datetime(2026, 11, 16, 12, tzinfo=timezone.utc))

        self.assertEqual(
            [row["fixture_id"] for row in rows],
            ["event-1", "event-2", "event-3"],
        )
        self.assertEqual(
            [call.args[0] for call in venue_mock.call_args_list],
            ["venue-1", "venue-3"],
        )
        self.assertEqual(rows[0]["stadium_image"], "enriched:venue-1")
        self.assertEqual(rows[1]["stadium_image"], "existing-image")
        self.assertEqual(rows[2]["stadium_image"], "enriched:venue-3")
        self.assertEqual(rows[0]["home_badge"], "https://assets.test/home-one.png")
        self.assertEqual(rows[0]["away_badge"], "https://assets.test/away-one.png")
        self.assertEqual(rows[0]["home_team_tsdb_id"], "133604")
        self.assertEqual(rows[0]["away_team_tsdb_id"], "133602")
        self.assertIn("/api/v1/json/123/eventsday.php", get_mock.call_args.args[0])
        self.assertTrue(any(
            call.args[0].startswith("tsdb_day_v16_")
            for call in _cache_put.call_args_list
        ))


if __name__ == "__main__":
    unittest.main()
