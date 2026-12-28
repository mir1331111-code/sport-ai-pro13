"""End-to-end data integrity guards for snapshots, prices and results."""

import io
import json
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

from data import sstats
from model.team_form import VERSION, seasonal_estimates
from storage import remote_backup as backup
from ui.tabs import dashboard


class TestBackupRecovery(unittest.TestCase):
    def setUp(self):
        self.target = {
            "format": "neuro-sqlite-fernet-chunks-v1",
            "parts": 1,
            "raw_sha256": "new",
        }
        self.body = io.BytesIO(b"payload")

    def send(self):
        return backup._upload_snapshot("id", "token", self.body, None, self.target)

    def remote(self, version):
        return {
            "public": False,
            "files": {backup.MANIFEST_NAME: {"content": json.dumps(version)}},
        }

    def test_gateway_error_after_commit_is_not_replayed(self):
        latest = self.remote(self.target)
        with (
            patch.object(backup, "_get_gist", return_value=latest),
            patch.object(
                backup.requests, "patch", side_effect=backup.requests.Timeout
            ) as send,
        ):
            self.assertEqual(self.send(), latest)
            send.assert_called_once()

    def test_concurrent_backup_is_not_overwritten(self):
        latest = self.remote(dict(self.target, raw_sha256="other"))
        with (
            patch.object(backup, "_get_gist", return_value=latest),
            patch.object(
                backup.requests, "patch", side_effect=backup.requests.ConnectionError
            ) as send,
        ):
            with self.assertRaisesRegex(ValueError, "preserved"):
                self.send()
            send.assert_called_once()

    def test_rewind_once_and_never_retry_denied_write(self):
        def upload(url, **kwargs):
            self.assertEqual(kwargs["data"].read(), b"payload")
            response = MagicMock()
            response.__enter__.return_value = response
            response.status_code = next(codes)
            response.json.return_value = self.remote(self.target)
            return response

        for statuses in [(503, 200), (503, 502), (403,)]:
            codes = iter(statuses)
            with (
                patch.object(
                    backup, "_get_gist", return_value={"public": False, "files": {}}
                ),
                patch.object(backup.requests, "patch", side_effect=upload) as send,
            ):
                if statuses[-1] == 200:
                    self.assertEqual(self.send(), self.remote(self.target))
                else:
                    with self.assertRaisesRegex(RuntimeError, str(statuses[-1])):
                        self.send()
                self.assertEqual(send.call_count, len(statuses))


class TestMatchData(unittest.TestCase):
    now = datetime(2026, 12, 28, 12, tzinfo=UTC)

    def test_provider_must_confirm_correct_id_and_exact_status(self):
        with (
            patch.object(sstats, "cache_get", return_value={"game_id": "2"}),
            patch.object(sstats, "cache_put") as put,
            patch.object(sstats, "_sstats_request") as fetch,
        ):
            fetch.return_value.status_code = 200
            for game in [
                {"id": 2, "status": 8},
                {"status": 8},
                {"id": 1, "status": 8.5},
            ]:
                fetch.return_value.json.return_value = {
                    "status": "success",
                    "data": {
                        "game": game,
                        "statistics": {"cornerKicksHome": 3, "cornerKicksAway": 2},
                    },
                }
                self.assertFalse(
                    (sstats.sstats_match_statistics(1, "demo") or {}).get("finished")
                )
            put.assert_not_called()

    def test_stale_price_replaced_only_by_fresh_complete_line(self):
        old = (self.now - timedelta(hours=2)).isoformat()
        prices = {"П1": 1.8, "X": 3.6, "П2": 4.2}
        books = dict.fromkeys(prices, "Book")
        card = {
            "match": "Home vs Away",
            "fixture_id": "one",
            "p1": 0.6,
            "px": 0.2,
            "p2": 0.2,
            "odds_source": "sstats",
            "market_odds": prices,
            "bookmaker_by_pick": books,
            "odds_received_at_by_pick": dict.fromkeys(prices, old),
            "kickoff_utc": (self.now + timedelta(hours=1)).isoformat(),
        }
        fixtures = dashboard._focus_fixtures([card], self.now)
        fixture = next(iter(fixtures.values()))
        self.assertIsNone(dashboard._board_rows(fixtures, {}, self.now)[0]["Коэф."])
        snapshot = {
            **prices,
            "П1": 1.92,
            "odds_received_at": self.now.isoformat(),
            "bookmaker_by_pick": books,
            "one_x_two_diagnostics": {"status": "confirmed"},
        }
        for invalid in [
            dict(snapshot, odds_provider_updated_at=old),
            dict(snapshot, П1=None),
        ]:
            self.assertIs(
                dashboard._attach_visible_board_odds(fixture, invalid, self.now),
                fixture,
            )
        updated = dashboard._attach_visible_board_odds(fixture, snapshot, self.now)
        self.assertEqual(updated["forecast"], fixture["forecast"])
        self.assertEqual(
            dashboard._board_rows({"one": updated}, {}, self.now)[0]["Коэф."], 1.92
        )
        self.assertEqual(card["market_odds"]["П1"], 1.8)
        self.assertTrue(updated["refreshed"])

    def test_seasonal_form_uses_only_finished_games_and_does_not_override(self):
        row = {
            "Div": "E2",
            "HomeTeam": "Home",
            "AwayTeam": "Away",
            "FTHG": 1,
            "FTAG": 0,
        }
        archive = [
            dict(row, Date=self.now.date() - timedelta(days=i)) for i in range(2, 7)
        ]
        kickoff = self.now + timedelta(hours=2)
        games = [(row, None, kickoff, ""), (row, None, None, "")]
        prob, unknown = seasonal_estimates(archive, games, self.now.date())
        self.assertIsNotNone(prob)
        self.assertIsNone(unknown)
        self.assertEqual(
            seasonal_estimates(
                archive[1:] + [dict(row, Date=self.now.date())], games, self.now.date()
            ),
            [None, None],
        )
        card = {
            "seasonal_form": prob,
            "seasonal_form_version": VERSION,
            "model_forecast_at": self.now.isoformat(),
            "model_support_status": "team_supported",
        }
        fixture = {"card": card, "kickoff": kickoff}
        dashboard._attach_form(fixture, None, kickoff)
        self.assertNotIn("form_v1", fixture)
        dashboard._attach_form(fixture, None, self.now)
        self.assertEqual(fixture["form_source"], "seasonal")
        dashboard._attach_form(fixture, {"H": 0.5, "D": 0.25, "A": 0.25}, self.now)
        self.assertEqual(fixture["form_source"], "archive")
