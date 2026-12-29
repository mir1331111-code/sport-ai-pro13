import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from data.prematch_context import enrich_match_context, link_fdorg_context_ids
from data.sstats import sstats_context_enrich
from llm.deep_analysis import build_match_dossier, merge_context_snapshots
from model.context_model import assess_context_quality
from storage.context_store import ContextStore


NOW = datetime(2026, 12, 9, 18, tzinfo=timezone.utc)
EVENT = "abCD1234"
ROW = {
    "HomeTeam": "Arsenal", "AwayTeam": "Liverpool", "Div": "E0",
    "date_iso": "2026-12-09", "kickoff_utc": "2026-12-09T19:00:00Z",
    "sstats_game_id": 823, "sstats_event_id": EVENT,
}


def players(prefix, start=0, stop=11):
    return [
        {"playerId": f"{prefix}{i}", "playerName": f"{prefix} Player {i}", "kind": 0}
        for i in range(start, stop)
    ]


def ls_lineup(side, players, **changes):
    return {
        "gameId": EVENT, "side": side, "formation": "4-3-3",
        "updatedAt": "2026-12-09T17:50:00Z", "players": players, **changes,
    }


class PrematchContextTests(unittest.TestCase):
    @patch("data.sstats_context._sstats_context_cache_get")
    def test_priority_fixture_uses_expected_lineups_two_days_before_kickoff(self, get):
        kickoff = NOW + timedelta(hours=36)
        major = dict(ROW, kickoff_utc=kickoff.isoformat(), date_iso=kickoff.date().isoformat())
        minor = dict(ROW, Div="OTHER", sstats_event_id="abCD1235", HomeTeam="Other Team")
        get.return_value = {"data": {"lineups": [ls_lineup(1, players("H")), ls_lineup(2, players("A"))]}}
        mapping, _ = sstats_context_enrich(
            [minor, major], "key", date_from="", date_to="", now=NOW,
            timezone_offset=0, max_injury_checks=0, max_detail_checks=0, max_lineup_checks=1,
        )
        get.assert_called_once_with("Ls/GamePredictedLineups", "key", {"id": EVENT}, ttl=900)
        saved = next(context for context in mapping.values() if context["sstats_event_id"] == EVENT)
        self.assertTrue(saved["predicted_lineup"]["home"]["starting_xi"])
        self.assertFalse(assess_context_quality(saved)["lineup_confirmed"])

    @patch("data.sstats_context._sstats_context_cache_get")
    def test_both_lineup_shapes_and_direct_event_id_survive_game_info_error(self, get):
        def fake(endpoint, _key, _params, **kwargs):
            if endpoint == "Ls/GameInfo":
                raise TimeoutError
            if endpoint == "Ls/GameLineups":
                self.assertEqual(kwargs["ttl"], 120)
                return {"data": {"lineups": [ls_lineup("2", players("A") + [
                    {"playerName": "Reserve", "kind": 1},
                    {"playerName": "Injured", "kind": 3, "missingReason": "Injury"},
                ]), ls_lineup(1, players("H"), gameId="different")]}}
            if endpoint == "Ls/GamePredictedLineups":
                return {"data": {"lineups": [ls_lineup(1, players("H")), ls_lineup(
                    2, players("A"), hasOfficialLineup=True,
                )]}}
            self.fail(f"unexpected endpoint {endpoint}")

        get.side_effect = fake
        mapping, _ = sstats_context_enrich(
            [ROW], "key", date_from="2026-12-09", date_to="2026-12-09", now=NOW,
            timezone_offset=0, max_injury_checks=0, max_detail_checks=0,
        )
        context = next(iter(mapping.values()))
        self.assertTrue(context["lineup"]["away"]["confirmed"])
        self.assertFalse(context["lineup"]["home"]["confirmed"])
        self.assertNotIn("Reserve", context["lineup"]["away"]["starting_xi"])
        self.assertEqual(context["lineup_absences"][0]["player_name"], "Injured")
        self.assertFalse(context["injuries_is_confirmed"])
        self.assertFalse(context["predicted_lineup"]["home"]["confirmed"])
        self.assertNotIn("away", context["predicted_lineup"])
        self.assertFalse(assess_context_quality(context)["strong_value_eligible"])
        dossier = build_match_dossier({
            "api_context": context, "home_team": "Arsenal", "away_team": "Liverpool",
            "div": "E0", "date_iso": "2026-12-09", "kickoff_utc": ROW["kickoff_utc"],
        })
        self.assertEqual(len(dossier["sstats_context"]["expected_lineup"]["home"]["players"]), 11)
        self.assertFalse(dossier["source_status"]["starting_xi_both_teams_confirmed"])

    @patch("data.sstats_context._sstats_context_cache_get")
    def test_kickoff_and_provider_timestamps(self, get):
        def fake(endpoint, *_args, **_kwargs):
            if endpoint == "Ls/GamePredictedLineups":
                return {"data": {"lineups": [
                    ls_lineup(1, players("H"), updatedAt="2026-12-09T18:05:00Z"),
                ]}}
            return {"data": {}}
        get.side_effect = fake
        future, _ = sstats_context_enrich(
            [ROW], "key", date_from="", date_to="", now=NOW, timezone_offset=0,
            max_injury_checks=0, max_detail_checks=0,
        )
        self.assertNotIn("predicted_lineup", next(iter(future.values())))
        get.reset_mock()
        started, _ = sstats_context_enrich(
            [ROW], "key", date_from="", date_to="", now=NOW + timedelta(hours=1),
            timezone_offset=0,
        )
        self.assertEqual(started, {})
        get.assert_not_called()

    @patch("data.sstats_context._sstats_context_cache_get")
    def test_numeric_details_supply_xi_without_flashscore_link(self, get):
        roster = [
            {"teamId": team, "playerName": f"{team} Player {i}", "startXI": i < 11}
            for team in (10, 20) for i in range(12)
        ]
        get.return_value = {"data": {
            "game": {"id": 823, "homeTeam": {"id": 10}, "awayTeam": {"id": 20}},
            "lineupPlayers": roster, "refereeName": "Main Ref",
        }}
        row = dict(ROW, sstats_event_id=None)
        mapping, _ = sstats_context_enrich(
            [row], "key", date_from="", date_to="", now=NOW, timezone_offset=0,
            max_injury_checks=0, max_lineup_checks=0,
        )
        context = next(iter(mapping.values()))
        self.assertTrue(context["lineup"]["is_confirmed"])
        self.assertEqual(context["referee"]["name"], "Main Ref")
        self.assertNotIn("10 Player 11", context["lineup"]["home"]["starting_xi"])
        self.assertEqual(get.call_args.args[0], "Games/823")

    @patch("data.prematch_context.cache_put")
    @patch("data.prematch_context.cache_get", return_value=None)
    @patch("data.prematch_context._fdorg_get")
    def test_reserve_provider_links_exact_competition_and_main_referee(self, get, _cache_get, _cache_put):
        primary = dict(ROW)
        alternate_league = dict(ROW, Div="C1")
        schedule = [dict(ROW, competition="PL", fixture_id=52)]
        link_fdorg_context_ids([primary, alternate_league], schedule)
        self.assertEqual(primary["fdorg_match_id"], "52")
        self.assertNotIn("fdorg_match_id", alternate_league)
        get.return_value = {
            "id": 52, "utcDate": ROW["kickoff_utc"], "status": "TIMED", "competition": {"code": "PL"},
            "homeTeam": {"name": "Arsenal", "lineup": [{"name": f"Starter {i}"} for i in range(11)]},
            "awayTeam": {"name": "Liverpool", "lineup": []},
            "referees": [{"name": "Assistant", "type": "ASSISTANT_REFEREE"}, {"name": "Head Ref", "type": "REFEREE"}],
        }
        mapping, _ = enrich_match_context([primary], "", "token", now=NOW)
        context = next(iter(mapping.values()))
        self.assertEqual(context["referee"]["name"], "Head Ref")
        self.assertEqual(context["lineup"]["home"]["source"], "football-data.org")
        self.assertFalse(assess_context_quality(context)["strong_value_eligible"])
        get.return_value["utcDate"] = "2026-12-09T19:45:00Z"
        self.assertEqual(enrich_match_context([primary], "", "token", now=NOW)[0], {})
        get.assert_called_with("matches/52", {}, "token")

    def test_audit_counts_unique_lineups_and_matches_provider_player_ids(self):
        with tempfile.TemporaryDirectory() as root:
            store = ContextStore(Path(root) / "context.db")
            predicted = {"player_ids": [str(i) for i in range(11)]}
            actual = {"player_ids": [str(i) for i in range(3, 14)], "confirmed": True}
            early = {"sstats_event_id": EVENT, "predicted_lineup": {"home": predicted}}
            late = merge_context_snapshots(early, {
                "sstats_event_id": EVENT, "lineup": {"home": actual},
            })
            self.assertEqual(late["predicted_lineup"]["home"], predicted)
            for minutes, context in ((0, early), (30, late), (50, late)):
                store.record_snapshot(
                    fixture_id="fixture", kickoff_at=ROW["kickoff_utc"],
                    observed_at=(NOW + timedelta(minutes=minutes)).isoformat(), context=context,
                )
            audit = store.lineup_audit(as_of=NOW + timedelta(hours=2))
            self.assertEqual(audit, {
                "expected_teams": 1, "paired_teams": 1, "matching_players": 8, "possible_players": 11,
            })
