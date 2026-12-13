import json
import unittest
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

from data.sstats import _parse_sstats_timed_1x2
from model.engine import Engine
from model.historical_match_stats import HistoricalMatchStats
from model.incremental import append_recent_training_rows, recent_training_rows, record_training_manifest
from model.independent_forecasts import _market_snapshot_line
from model.prematch_benchmark import prematch_cohorts
from model.training import prepare_completed_training_rows, train_engine_chronologically


class DailyTrainingTests(unittest.TestCase):
    def row(self, day, home="Home", away="Away", goals="2", xg=("1.6", "0.91")):
        return {
            "Date": day, "HomeTeam": home, "AwayTeam": away,
            "FTHG": goals, "FTAG": "1", "HxG": xg[0], "AxG": xg[1],
        }

    def setUp(self):
        self.engine = Engine()
        self.engine.match_stats = HistoricalMatchStats()
        past, _ = prepare_completed_training_rows({
            "E0": [[self.row("2026-12-01", xg=("", ""))]],
            "D1": [[self.row("2026-12-08", xg=("", ""))]],
        }, ["E0", "D1"])
        train_engine_chronologically(self.engine, self.engine.match_stats, past)
        record_training_manifest(self.engine, past)
        self.today = date(2026, 12, 9)
        self.source = {
            "E0": [[self.row("2026-12-01"), self.row("2026-12-03"), self.row("2026-12-03"),
                    self.row("2026-12-05", goals=""), self.row("2026-12-09")]],
            "D1": [[self.row("2026-12-07"), self.row("2026-12-09")]],
        }

    def test_only_new_completed_days_per_league_are_appended(self):
        rows = recent_training_rows(self.engine, self.source, self.today)
        self.assertEqual([(row["league"], row["match_date"].date()) for row in rows], [
            ("E0", date(2026, 12, 3)),
        ])
        append_recent_training_rows(self.engine, rows)
        self.assertEqual(list(self.engine.lg_hxg["E0"]), [1.6])
        self.assertEqual(self.engine.trained_n, 3)
        self.assertEqual(self.engine._incremental_cutoff, "2026-12-08")
        self.assertEqual(recent_training_rows(self.engine, self.source, self.today), [])

    def test_refresh_keeps_the_warm_engine_and_throttles_source_reads(self):
        from ui.scanner_engine import _refresh_recent_league_results

        with (
            patch("ui.scanner_engine._shared_engine_cache", return_value={"engines": {"main": self.engine}}),
            patch("ui.scanner_engine.load_seasonal", side_effect=lambda div, *_args, **_kw: self.source[div][0]) as fetch,
            patch("ui.scanner_engine._promote_stable_engine_cache") as publish,
        ):
            updated = _refresh_recent_league_results(self.engine, "main", self.today, [])
            self.assertIsNot(updated, self.engine)
            self.assertEqual(self.engine.trained_n, 2)
            self.assertEqual(updated.trained_n, 3)
            publish.assert_called_once()
            _refresh_recent_league_results(updated, "main", self.today, [])
            self.assertEqual(fetch.call_count, 2)


class SStatsDatedOddsTests(unittest.TestCase):
    received = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)

    def market(self, book, period=3, scope="FULL_TIME", away="4.3"):
        return {
            "bookmakerName": book, "bettingType": "HOME_DRAW_AWAY", "periodType": period, "bettingScope": scope,
            "outcomes": [{"key": "winner=home", "value": "2.1"},
                         {"parameters": {"winner": "draw"}, "value": "3.2"},
                         {"key": "team=away", "value": away}],
        }

    def test_snapshot_matches_the_event_and_has_only_full_time_lines(self):
        data = {
            "gameId": "ABCd1234", "updated": "2026-12-09T11:48:00Z",
            "markets": [self.market("Book A"), self.market("Book B", away="4.0"),
                        self.market("Half Book", 1, "FIRST_HALF"), self.market("Cup Book", 4, "FULL_TIME")],
        }
        result, status = _parse_sstats_timed_1x2({"data": data}, data["gameId"], self.received)
        self.assertEqual(status, "confirmed")
        self.assertEqual(result["odds_received_at"], self.received.isoformat())
        self.assertEqual(result["odds_provider_updated_at"], "2026-12-09T11:48:00+00:00")
        self.assertEqual(result["one_x_two_diagnostics"]["complete_bookmaker_count"], 2)
        self.assertEqual(
            _parse_sstats_timed_1x2({"data": data}, "XYZd1234", self.received), (None, "wrong_fixture"),
        )
        data["updated"] = "2026-12-09T12:05:00Z"
        self.assertEqual(
            _parse_sstats_timed_1x2({"data": data}, data["gameId"], self.received), (None, "invalid_timestamp"),
        )

    def test_unknown_labels_require_exact_bookmaker_prices_and_consistent_known_picks(self):
        market = self.market("Book A")
        market["outcomes"] = [
            {"key": "other-id-1", "value": "4.30"}, {"key": "other-id-2", "value": "3.20"},
            {"key": "team=home", "value": "2.10"},
        ]
        payload = {"data": {"gameId": "ABCd1234", "updated": "2026-12-09T11:48:00Z", "markets": [market]}}
        reference = [{"bookmaker": "book a", "quotes": {"П1": 2.1, "X": 3.2, "П2": 4.3}}]
        result, status = _parse_sstats_timed_1x2(payload, "ABCd1234", self.received, reference_lines=reference)
        self.assertEqual(status, "confirmed")
        self.assertEqual((result["П1"], result["X"], result["П2"]), (2.1, 3.2, 4.3))

        reference[0]["quotes"]["П2"] = 4.4
        self.assertEqual(
            _parse_sstats_timed_1x2(payload, "ABCd1234", self.received, reference_lines=reference),
            (None, "incomplete"),
        )
        reference[0]["quotes"]["П2"] = 4.3
        market["outcomes"][-1]["key"] = "team=away"
        self.assertEqual(
            _parse_sstats_timed_1x2(payload, "ABCd1234", self.received, reference_lines=reference),
            (None, "incomplete"),
        )

    def test_flashfootball_market_one_labels_a_keyless_draw_by_catalog_ids(self):
        market = {**self.market("Bet365"), "marketId": 1}
        market["outcomes"] = [
            {"outcomeId": 3, "key": "", "parameters": {}, "value": 3.8},
            {"outcomeId": 2, "key": "team=away", "parameters": {"team": "away"}, "value": 5.5},
            {"outcomeId": 1, "key": "team=home", "parameters": {"team": "home"}, "value": 1.62},
        ]
        payload = {"data": {"gameId": "ABCd1234", "updated": "2026-12-09T11:48:00Z", "markets": [market]}}
        reference = [{"bookmaker": "Bet365", "quotes": {"П1": 1.62, "X": 3.9, "П2": 5.5}}]
        result, status = _parse_sstats_timed_1x2(payload, "ABCd1234", self.received, reference_lines=reference)
        self.assertEqual(status, "confirmed")
        self.assertEqual((result["П1"], result["X"], result["П2"]), (1.62, 3.8, 5.5))
        for field, value in (("marketId", 2), ("periodType", 4)):
            with self.subTest(field=field):
                payload["data"]["markets"] = [{**market, field: value}]
                result, _ = _parse_sstats_timed_1x2(payload, "ABCd1234", self.received)
                self.assertIsNone(result)
        payload["data"]["markets"] = [market]
        market["outcomes"][1]["outcomeId"] = 4
        self.assertEqual(_parse_sstats_timed_1x2(payload, "ABCd1234", self.received), (None, "incomplete"))

    def test_dated_benchmark_distinguishes_provider_time_from_receipt_time(self):
        data = {"gameId": "ABCd1234", "updated": "2026-12-09T11:48:00Z",
                "markets": [self.market("Book A"), self.market("Book B", away="4.0")]}
        result, status = _parse_sstats_timed_1x2({"data": data}, data["gameId"], self.received)
        self.assertEqual(status, "confirmed")
        card = {
            **result, "div": "E0", "odds_source": "sstats",
            "market_odds": {key: result[key] for key in ("П1", "X", "П2")},
            "odds_received_at_by_pick": dict.fromkeys(("П1", "X", "П2"), result["odds_received_at"]),
        }
        recorded = self.received + timedelta(minutes=2)
        line = _market_snapshot_line(card, self.received, recorded)
        self.assertEqual(line["market_context"]["provider_updated_at"], result["odds_provider_updated_at"])
        self.assertIsNone(_market_snapshot_line(card, self.received, self.received + timedelta(minutes=19)))
        row = {
            "fixture_id": "match", "kickoff_at": (self.received + timedelta(hours=4)).isoformat(),
            "recorded_at": recorded.isoformat(), "model_at": self.received.isoformat(),
            "odds_received_at": line["odds_received_at"].isoformat(), "bookmaker": line["bookmaker"],
            "odds_json": json.dumps(line["odds"]), "probabilities_json": '{"H":0.5,"D":0.3,"A":0.2}',
            "market_context_json": json.dumps(line["market_context"]),
        }
        snapshots, = prematch_cohorts([row], provider_time_only=True)["От 2 до 6 часов"]
        self.assertEqual(snapshots["provider_updated_at"].isoformat(), result["odds_provider_updated_at"])
        legacy = dict(line["market_context"])
        legacy.pop("provider_updated_at")
        row["market_context_json"] = json.dumps(legacy)
        self.assertEqual(prematch_cohorts([row], provider_time_only=True)["От 2 до 6 часов"], [])
        self.assertEqual(len(prematch_cohorts([row])["От 2 до 6 часов"]), 1)
