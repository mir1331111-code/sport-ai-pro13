import json
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from model.prematch_challenger import VERSION
from model.prematch_selection import (
    HIGH_FAVORITE_PROBABILITY, SELECTION_LABEL, TOP_MARKET_PROBABILITY, evaluate_live_selection, qualifying_favorite,
    verified_market_probabilities,
)
from ui.tabs.dashboard import _focus_fixtures, _overview_match, _preferred_board_forecast


NOW = datetime(2026, 12, 12, 14, tzinfo=timezone.utc)
KICKOFF = NOW + timedelta(hours=2)
ODDS = {"H": 1.15, "D": 7.5, "A": 14.0}


class PrematchSelectionTests(unittest.TestCase):
    def test_dashboard_uses_saved_catboost_only_after_live_validation(self):
        card = {
            "fixture_id": "test", "kickoff_utc": KICKOFF.isoformat(),
            "home_team": "Arsenal", "away_team": "Liverpool", "div": "E0",
            "model_support_status": "team_supported", "model_forecast_at": NOW.isoformat(),
            "p1": .62, "px": .20, "p2": .18,
            "challenger_forecast": {"version": VERSION, "probabilities": {"H": .56, "D": .27, "A": .17}},
        }
        fixture, = _focus_fixtures([card], NOW).values()
        self.assertIs(_preferred_board_forecast(fixture, NOW), fixture)
        self.assertIn("CatBoost · для сравнения", _overview_match(fixture, []))
        shown = _preferred_board_forecast(fixture, NOW, challenger_promoted=True)
        self.assertEqual(shown["display_source"], "catboost")
        self.assertAlmostEqual(shown["forecast"]["П1"], .56)
        self.assertAlmostEqual(fixture["forecast"]["П1"], .62)
        self.assertEqual(shown["model_for_audit"], {"H": .62, "D": .20, "A": .18})
        card["model_forecast_at"] = (NOW + timedelta(minutes=5)).isoformat()
        future, = _focus_fixtures([card], NOW).values()
        self.assertIs(_preferred_board_forecast(future, NOW, challenger_promoted=True), future)
        self.assertNotIn("CatBoost · для сравнения", _overview_match(future, []))

    def test_selects_verified_favorite_only_on_supported_recent_lines(self):
        source = {
            "division": "E0", "bookmaker": "Pinnacle", "odds": ODDS,
            "kickoff": KICKOFF, "observed_at": NOW,
            "provider_updated_at": NOW - timedelta(minutes=5),
        }
        self.assertEqual(qualifying_favorite(verified_market_probabilities(**source)), "H")
        for change in (
            {"division": "unvalidated"}, {"bookmaker": "unvalidated"},
            {"provider_updated_at": None}, {"provider_updated_at": NOW + timedelta(seconds=1)},
            {"provider_updated_at": NOW - timedelta(minutes=31)}, {"kickoff": NOW},
            {"odds": {"H": 1.15}}, {"odds": {"H": 1.50, "D": 4.0, "A": 7.0}},
        ):
            with self.subTest(change=change):
                self.assertIsNone(qualifying_favorite(verified_market_probabilities(**{**source, **change})))
        line = verified_market_probabilities(**{**source, "odds": {"H": 1.32, "D": 5.40, "A": 10.00}})
        self.assertIsNone(qualifying_favorite(line))
        self.assertEqual(qualifying_favorite(line, minimum=TOP_MARKET_PROBABILITY), "H")

    def test_live_audit_freezes_first_pick_and_requires_a_later_final_score(self):
        def row(fixture_id, *, minutes=0, odds=ODDS, result="H", final=True):
            at = NOW + timedelta(minutes=minutes)
            return {
                "fixture_id": fixture_id, "kickoff_at": KICKOFF.isoformat(),
                "recorded_at": at.isoformat(), "odds_received_at": at.isoformat(),
                "market_context_json": json.dumps({"division": "E0", "provider_updated_at": at.isoformat()}),
                "odds_json": json.dumps(odds), "bookmaker": "bet365", "result": result,
                "home_score": 1 if final else None, "away_score": 0 if final else None,
                "settled_at": (KICKOFF + timedelta(hours=3)).isoformat() if final else None,
            }

        report = evaluate_live_selection([
            row("same", minutes=20, odds={"H": 14.0, "D": 7.5, "A": 1.15}),
            row("same"), row("pending", final=False),
            row("weak", odds={"H": 2.0, "D": 3.0, "A": 4.0}),
            row("after-start", minutes=120),
        ])
        self.assertEqual(report, {"eligible": 3, "selected": 2, "settled": 1, "hits": 1})
        high = evaluate_live_selection([
            row("low", odds={"H": 1.24, "D": 6.0, "A": 10.0}),
            row("high"), row("after-start", minutes=120),
        ], minimum=HIGH_FAVORITE_PROBABILITY)
        self.assertEqual(high, {"eligible": 2, "selected": 1, "settled": 1, "hits": 1})

    def test_dashboard_keeps_original_forecast_and_adds_fresh_market_selection(self):
        book = "Bet365"
        quotes = dict(zip(("П1", "X", "П2"), ODDS.values()))
        stamp = NOW.isoformat()
        card = {
            "fixture_id": "test", "date_iso": "2026-12-12", "kickoff_utc": KICKOFF.isoformat(),
            "home_team": "Arsenal", "away_team": "Liverpool", "div": "E0",
            "model_support_status": "team_supported", "model_forecast_at": stamp,
            "p1": .62, "px": .20, "p2": .18,
            "odds_source": "sstats", "odds_provider_updated_at": stamp,
            "odds_received_at_by_pick": dict.fromkeys(quotes, stamp),
            "market_odds": quotes, "bookmaker_by_pick": dict.fromkeys(quotes, book),
            "one_x_two_diagnostics": {"status": "confirmed", "complete_lines": [{"bookmaker": book, "quotes": quotes}]},
        }
        fixture = next(iter(_focus_fixtures([card], NOW).values()))
        self.assertAlmostEqual(fixture["forecast"]["П1"], .62)
        self.assertGreater(fixture["verified_forecast"]["П1"], .75)
        stale = next(iter(_focus_fixtures([card], NOW + timedelta(minutes=31)).values()))
        self.assertIsNone(stale["verified_forecast"])

        model_top = {
            "fixture_id": "model-top", "kickoff_utc": (KICKOFF - timedelta(minutes=15)).isoformat(),
            "match_ru": "Сильный прогноз модели — Гости", "model_support_status": "team_supported",
            "p1": .70, "px": .20, "p2": .10,
            "independent_features": {"home_home_sample": 12, "away_away_sample": 12},
        }
        app = AppTest.from_string("from ui.tabs.dashboard import render\nrender()")
        app.session_state["data"] = {"cards": [card, model_top]}
        with patch("ui.tabs.dashboard.datetime", wraps=datetime) as clock:
            clock.now.return_value = NOW
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value[SELECTION_LABEL].tolist(), ["—", fixture["selection_summary"]])
            app.button_group(key="mc_match_filter").set_value("Топ").run()
            self.assertFalse(app.exception)
            top = app.dataframe[0].value
            self.assertEqual(top[SELECTION_LABEL].tolist(), [fixture["selection_summary"], "—"])
            self.assertAlmostEqual(top.iloc[0]["П1"], fixture["verified_forecast"]["П1"])
            row_key = app.dataframe[0].proto.id.rsplit("-", 1)[-1]
            app.session_state[row_key] = {"selection": {"rows": [0], "columns": [], "cells": []}}
            app.run()
            self.assertTrue(any(f"{SELECTION_LABEL} · линия без маржи" in block.proto.body for block in app.get("html")))
            app.button_group(key="mc_match_filter").set_value(SELECTION_LABEL).run()
            self.assertAlmostEqual(app.dataframe[0].value.iloc[0]["П1"], fixture["verified_forecast"]["П1"])
            clock.now.return_value = NOW + timedelta(minutes=31)
            app.button_group(key="mc_match_filter").set_value("Топ").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value[SELECTION_LABEL].tolist(), ["—"])
            app.button_group(key="mc_match_filter").set_value(SELECTION_LABEL).run()
            self.assertFalse(app.exception)
            self.assertIn("лучшие прогнозы с историей команд", app.caption[-1].value)
            self.assertEqual(app.dataframe[0].value["Фаворит"].tolist(), ["П1 · 70,0%"])

            near = {"П1": 1.50, "X": 4.0, "П2": 7.0}
            near_card = dict(card, market_odds=near, one_x_two_diagnostics={
                "status": "confirmed", "complete_lines": [{"bookmaker": book, "quotes": near}],
            })
            app.session_state["data"] = {"cards": [near_card, model_top]}
            clock.now.return_value = NOW
            app.run()
            self.assertFalse(app.exception)
            self.assertIn("Отбор 75% · 0", app.caption[-1].value)
            self.assertIn("по свежим линиям без маржи", app.caption[-1].value)
            self.assertEqual(app.dataframe[0].value["Фаворит"].tolist(), ["П1 · 62,9%"])
