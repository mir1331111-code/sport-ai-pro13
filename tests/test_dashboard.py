import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from data.fixture_time import app_timezone
from ui.tabs.dashboard import (
    DASHBOARD_DEFAULT_PERIOD, DASHBOARD_PERIOD_OPTIONS,
    DASHBOARD_FORECAST_VISIBLE_LIMIT,
    _daily_model_accuracy, _dashboard_real_1x2_quotes, _dashboard_market_quotes, _dashboard_latest_ai_status,
    dashboard_recommendation_groups, dashboard_schedule_diagnostics,
    dashboard_needs_fresh_schedule,
    dashboard_primary_statuses_to_render, dashboard_model_coverage_diagnostics,
    dashboard_unique_fixture_count, recommendation_group_html,
)


class DashboardHelperTests(unittest.TestCase):
    def test_daily_accuracy_uses_verified_results_and_local_kickoff_date(self):
        now = datetime(2026, 12, 13, 9, tzinfo=timezone(timedelta(hours=5)))
        # 12 December in UTC, 13 December in the application's timezone.
        kickoff = datetime(2026, 12, 12, 20, tzinfo=timezone.utc)
        row = {
            "fixture_id": "verified",
            "kickoff_at": kickoff.isoformat(),
            "forecast_at": (kickoff - timedelta(hours=8)).isoformat(),
            "created_at": (kickoff - timedelta(hours=7)).isoformat(),
            "settled_at": (kickoff + timedelta(hours=2)).isoformat(),
            "probabilities": {"H": .56, "D": .22, "A": .22},
            "timing_verified": True,
            "result": "H", "home_score": 2, "away_score": 1,
        }
        buckets = _daily_model_accuracy([
            row, dict(row), dict(row, fixture_id="miss", result="A", home_score=0),
            dict(row, fixture_id="unverified", timing_verified=False),
            dict(row, fixture_id="future", settled_at=(now + timedelta(hours=2)).isoformat()),
        ], now)
        self.assertEqual(len(buckets), 7)
        self.assertEqual(buckets[now.date()], [1, 2])
        self.assertEqual(buckets[now.date() - timedelta(days=1)], [0, 0])

    def test_selected_fixture_fetches_sstats_odds_without_changing_the_forecast(self):
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest

        now = datetime(2026, 12, 13, 12, tzinfo=timezone.utc)
        quotes = {"П1": 1.84, "X": 3.60, "П2": 4.20}
        payload = {
            **quotes, "odds_received_at": now.isoformat(),
            "bookmaker_by_pick": dict.fromkeys(quotes, "Pinnacle"),
            "one_x_two_diagnostics": {"status": "confirmed"},
        }
        card = {
            "fixture_id": "test-board-odds", "sstats_game_id": 9231,
            "kickoff_utc": (now + timedelta(hours=2)).isoformat(),
            "home_team": "Home", "away_team": "Away", "p1": .62, "px": .23, "p2": .15,
        }
        app = AppTest.from_string("from ui.tabs.dashboard import render\nrender()")
        app.session_state["data"] = {"cards": [card]}
        with (
            patch("ui.tabs.dashboard.datetime", wraps=datetime) as clock,
            patch("ui.tabs.scanner._runtime_secret", return_value="fixture-test"),
            patch("data.sstats.sstats_odds_fixture", return_value=payload) as fetch,
        ):
            clock.now.return_value = now
            app.run()
            app.button_group(key="mc_match_filter").set_value("С коэффициентами").run()

        self.assertFalse(app.exception)
        fetch.assert_called_once()
        row = app.dataframe[0].value.iloc[0]
        self.assertAlmostEqual(row["П1"], .62)
        self.assertAlmostEqual(row["Коэф."], 1.84)
        self.assertEqual(row["Линия 1X2"], "1.84 / 3.60 / 4.20")
        self.assertNotIn("market_odds", app.session_state["data"]["cards"][0])

    def test_dashboard_prompts_for_a_fresh_scan_when_every_saved_fixture_has_started(self):
        self.assertTrue(dashboard_needs_fresh_schedule({
            "total": 204,
            "in_period": 0,
            "already_started": 204,
        }))
        self.assertFalse(dashboard_needs_fresh_schedule({
            "total": 204,
            "in_period": 2,
            "already_started": 202,
        }))
        self.assertFalse(dashboard_needs_fresh_schedule({
            "total": 0,
            "in_period": 0,
            "already_started": 0,
        }))
        self.assertFalse(dashboard_needs_fresh_schedule(None))

    def test_dashboard_defaults_to_the_full_scan_horizon(self):
        self.assertEqual(DASHBOARD_DEFAULT_PERIOD, DASHBOARD_PERIOD_OPTIONS[-1])
        self.assertEqual(DASHBOARD_FORECAST_VISIBLE_LIMIT, 50)

    def test_dashboard_hides_empty_primary_panels_when_only_forecast_only_items_exist(self):
        groups = {
            "approved": [],
            "forecast": [],
            "near_strong": [],
            "provisional": [{"fixture_id": "thin-history"}],
            "background": [{"fixture_id": "lower-probability"}],
        }
        self.assertEqual(dashboard_primary_statuses_to_render(groups), ())

    def test_dashboard_keeps_nonempty_primary_categories_visible(self):
        groups = {
            "approved": [],
            "forecast": [{"fixture_id": "strong-but-not-value"}],
            "near_strong": [],
            "provisional": [{"fixture_id": "thin-history"}],
            "background": [],
        }
        self.assertEqual(
            dashboard_primary_statuses_to_render(groups),
            ("forecast",),
        )

    def test_dashboard_model_coverage_diagnostics_explain_missing_history_and_probability(self):
        cards = [
            {
                "home_team": "Supported FC", "away_team": "Visitor FC",
                "league": "Premier League",
                "model_support_status": "team_supported",
                "p1": .70, "px": .18, "p2": .12,
                "independent_features": {
                    "home_home_sample": 12, "away_away_sample": 11,
                },
            },
            {
                "home_team": "Thin FC", "away_team": "Away FC",
                "league": "Championship",
                "model_support_status": "team_supported",
                "p1": .75, "px": .15, "p2": .10,
                "independent_features": {
                    "home_home_sample": 4, "away_away_sample": 9,
                },
            },
            {
                "home_team": "Prior FC", "away_team": "Other FC",
                "league": "Unknown League",
                "model_support_status": "prior_only",
                "p1": .60, "px": .25, "p2": .15,
                "independent_features": {
                    "home_home_sample": 0, "away_away_sample": 0,
                },
            },
        ]
        report = dashboard_model_coverage_diagnostics(cards)
        self.assertEqual(report["total"], 3)
        self.assertEqual(report["support_counts"]["team_supported"], 2)
        self.assertEqual(report["support_counts"]["prior_only"], 1)
        self.assertEqual(report["sufficient_team_history"], 1)
        self.assertEqual(report["insufficient_history"], 2)
        self.assertEqual(report["strong_1x2_forecasts"], 1)
        self.assertEqual(report["below_strong_probability"], 0)
        self.assertEqual(len(report["examples"]), 2)
        self.assertEqual(report["examples"][0]["home_sample"], 4)


    def test_dashboard_keeps_value_gates_and_displays_all_upcoming_forecasts(self):
        from data.fixture_time import app_timezone

        now = datetime(2026, 11, 23, 10, 0, tzinfo=app_timezone())

        def card(name, probability, *, approved=False, goals=False):
            value = {
                "fixture_id": f"fixture:{name}",
                "date_iso": "2026-11-24",
                "time": "18:00",
                "league": "Premier League",
                "home_team": name,
                "away_team": "Away FC",
                "p1": probability,
                "px": (1.0 - probability) * 0.55,
                "p2": (1.0 - probability) * 0.45,
                "model_support_status": "team_supported",
                "context_quality": {"strong_value_eligible": True},
                "independent_features": {
                    "home_home_sample": 14,
                    "away_away_sample": 12,
                },
                "winner_market_validation": bool(approved),
                "winner_market_validation_report": {"n": 520 if approved else 0},
                "odds_source": "sstats",
                "market_odds": {"П1": 1.85, "X": 3.5, "П2": 4.5},
                "market_odds_source_by_pick": {
                    "П1": "sstats", "X": "sstats", "П2": "sstats",
                },
                "bookmaker_by_pick": {
                    "П1": "Book A", "X": "Book A", "П2": "Book A",
                },
            }
            if approved:
                value["best_by_market"] = {
                    "winner": {
                        "best": ("1X2", "П1", 1.85, 0.12, probability, 10.0),
                        "verdict": {
                            "real_odds": True, "value_passed": True, "is_bet": True,
                            "prob": probability, "ev": 0.12, "edge": 0.08,
                            "stake": 10.0,
                        },
                    },
                }
            if goals:
                value.update({
                    "lam_h": 1.0, "lam_a": 1.0,
                    "total_odds_source": "SStats",
                    "total_market_odds": {"ТБ 2.5": 1.90, "ТМ 2.5": 1.95},
                })
            return value

        approved = card("Approved FC", .68, approved=True, goals=True)
        approved["odds_received_at_by_pick"] = dict.fromkeys(approved["market_odds"], now.isoformat())
        strong = card("Strong FC", .70)
        near = card("Near FC", .61)
        background = card("Background FC", .50)
        strong["deep_analysis"] = {"probabilities": {"П1": 19.5, "X": 18, "П2": 62.5}}
        near["llm_opinion"] = "Оценка ИИ: П1 28.0% · X 49.0% · П2 23.0%."
        background["deep_analysis"] = {"probabilities": {"П1": 90}}
        groups = dashboard_recommendation_groups(
            [approved, strong, near, background],
            now=now,
            period_end=now + timedelta(days=3),
        )

        self.assertEqual([item["card"]["home_team"] for item in groups["approved"]],
                         ["Approved FC"])
        self.assertEqual(
            {item["card"]["home_team"] for item in groups["forecast"]},
            {"Strong FC", "Approved FC"},
        )
        self.assertEqual([item["card"]["home_team"] for item in groups["near_strong"]],
                         ["Near FC"])
        all_visible = [
            item["card"]["home_team"]
            for group in groups.values() for item in group
        ]
        self.assertEqual([item["card"]["home_team"] for item in groups["background"]],
                         ["Background FC"])
        visible_signals = [
            (item["card"]["home_team"], item["family"])
            for group in groups.values() for item in group
        ]
        self.assertEqual(len(visible_signals), len(set(visible_signals)))
        self.assertEqual(
            sum(item["card"]["home_team"] == "Approved FC" for group in groups.values() for item in group),
            2,
        )
        self.assertEqual(dashboard_unique_fixture_count(
            [item for group in groups.values() for item in group]
        ), 4)

        # An approved flag cannot let a different, weaker outcome through.
        weaker_pick = card("Weaker Approved FC", .70, approved=True)
        winner = weaker_pick["best_by_market"]["winner"]
        winner["best"] = ("1X2", "П1", 1.85, .12, .61, 10.0)
        winner["verdict"]["prob"] = .61
        selection = dashboard_recommendation_groups(
            [approved, strong, near, background, weaker_pick],
            now=now, approved_only=True,
        )
        self.assertEqual(
            [(item["card"]["home_team"], item["family"]) for item in selection["approved"]],
            [("Approved FC", "winner")],
        )
        self.assertFalse(any(selection[status] for status in selection if status != "approved"))

        from streamlit.testing.v1 import AppTest
        from unittest.mock import patch

        ui_data = {"cards": [approved, strong, near, background, weaker_pick]}
        app = AppTest.from_string(
            "from ui.tabs.dashboard import render\nrender()"
        )
        app.session_state["data"] = ui_data
        with patch("ui.tabs.dashboard.datetime", SimpleNamespace(now=lambda tz: now, combine=datetime.combine)):
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Матчи и прогнозы" in block.proto.body for block in app.get("html")))
            blocks = [block.proto.body for block in app.get("html")]
            self.assertLess(
                next(i for i, block in enumerate(blocks) if "Точность модели 1X2" in block),
                next(i for i, block in enumerate(blocks) if "class='mc-board-title'" in block),
            )
            table = app.dataframe[0]
            self.assertEqual(len(table.value), 5)
            self.assertEqual(table.value["Value"].notna().sum(), 1)
            self.assertIn("Strong FC", table.value.iloc[1]["Матч"])
            self.assertEqual(
                table.value["Прогноз ИИ"].tolist(),
                ["—", "П2 · 62,5%", "X · 49,0%", "—", "—"],
            )
            self.assertAlmostEqual(table.value.iloc[1]["П1"], .70)
            table_key = table.proto.id.rsplit("-", 1)[-1]
            app.session_state[table_key] = {"selection": {"rows": [1], "columns": [], "cells": []}}
            app.run()
            self.assertEqual(app.session_state["mc_selected_fixture"], "fixture:Strong FC")
            selected_html = "\n".join(block.proto.body for block in app.get("html"))
            self.assertIn("П2 · 62,5%", selected_html)
            self.assertIn("Независимый ИИ", selected_html)
            app.button_group(key="mc_match_filter").set_value("Топ").run()
            self.assertIn("П2 · 62,5%", app.dataframe[0].value["Прогноз ИИ"].tolist())
            search = app.text_input(key="mc_match_search")
            search.set_value("sTRONG fć").run()
            self.assertEqual(app.dataframe[0].value["Матч"].tolist(), ["Strong FC — Away FC"])
            self.assertEqual(app.session_state["mc_selected_fixture"], "fixture:Strong FC")
            search = app.text_input(key="mc_match_search")
            search.set_value("Нет такой команды").run()
            self.assertFalse(app.dataframe)
            self.assertFalse(any("<header class='mc-match-head'>" in block.proto.body for block in app.get("html")))
            app.text_input(key="mc_match_search").set_value("").run()
            app.button_group(key="mc_match_filter").set_value("Value 1X2").run()
            self.assertEqual(len(app.dataframe[0].value), 1)
        self.assertFalse(app.exception)
        html = "\n".join(block.proto.body for block in app.get("html"))
        self.assertIn("Approved FC", html)
        self.assertIn("Подтверждённый Value", html)
        self.assertIn("1.85", html)
        self.assertIn("3.50", html)

    def test_dashboard_displays_real_bookmaker_quotes_for_each_market_family(self):
        card = {
            "market_odds": {"П1": 1.91, "X": 3.40, "П2": 4.20},
            "total_market_odds": {"ТБ 2.5": 1.88, "ТМ 2.5": 1.96},
            "btts_market_odds": {"BTTS Да": 1.72, "BTTS Нет": 2.12},
            "stat_market_odds": {
                "Угл ТБ 9.5": 1.90,
                "Карты ТБ 3.5": 1.85,
            },
            "odds_source": "SStats",
            "total_odds_source": "SStats",
            "btts_odds_source": "SStats",
            "extra_market_source": "SStats",
            "market_odds_source_by_pick": {
                "П1": "SStats", "X": "SStats", "П2": "SStats",
                "ТБ 2.5": "SStats", "ТМ 2.5": "SStats",
                "BTTS Да": "SStats", "BTTS Нет": "SStats",
                "Угл ТБ 9.5": "SStats", "Карты ТБ 3.5": "SStats",
            },
            "bookmaker_by_pick": {
                "П1": "Book One", "X": "Book One", "П2": "Book One",
                "ТБ 2.5": "Book Two", "ТМ 2.5": "Book Two",
                "BTTS Да": "Book Three", "BTTS Нет": "Book Three",
                "Угл ТБ 9.5": "Book Four", "Карты ТБ 3.5": "Book Five",
            },
        }
        self.assertEqual(len(_dashboard_market_quotes(card, "winner")), 3)
        self.assertEqual(
            [item["pick"] for item in _dashboard_market_quotes(card, "goals")],
            ["ТБ 2.5", "ТМ 2.5"],
        )
        self.assertEqual(
            _dashboard_market_quotes(card, "goals")[0]["bookmaker"],
            "Book Two",
        )
        self.assertEqual(
            [item["pick"] for item in _dashboard_market_quotes(card, "corners")],
            ["Угл ТБ 9.5"],
        )
        self.assertEqual(
            [item["pick"] for item in _dashboard_market_quotes(card, "cards")],
            ["Карты ТБ 3.5"],
        )
        self.assertEqual(_dashboard_market_quotes(card, "handicap"), [])

    def test_dashboard_keeps_1x2_and_total_forecasts_for_the_same_fixture(self):
        from data.fixture_time import app_timezone

        now = datetime(2026, 11, 23, 10, 0, tzinfo=app_timezone())
        card = {
            "fixture_id": "same-match-multiple-markets",
            "date_iso": "2026-11-24", "time": "18:00",
            "league": "Premier League", "div": "E0",
            "home_team": "Home FC", "away_team": "Away FC",
            "p1": .68, "px": .17, "p2": .15,
            "lam_h": 1.8, "lam_a": 1.7,
            "model_support_status": "team_supported",
            "independent_features": {
                "home_home_sample": 12, "away_away_sample": 12,
            },
            "winner_market_validation": False,
            "winner_market_validation_report": {"n": 120},
            "odds_source": "SStats",
            "market_odds": {"П1": 1.91, "X": 3.40, "П2": 4.20},
            "market_odds_source_by_pick": {
                "П1": "SStats", "X": "SStats", "П2": "SStats",
            },
            "bookmaker_by_pick": {
                "П1": "Bet365", "X": "Bet365", "П2": "Bet365",
            },
            "total_odds_source": "SStats",
            "total_market_odds": {"ТБ 2.5": 1.90, "ТМ 2.5": 1.95},
        }
        groups = dashboard_recommendation_groups(
            [card], now=now, period_end=now + timedelta(days=3),
        )
        strong_rows = groups["forecast"]
        self.assertEqual(
            {item["family"] for item in strong_rows},
            {"winner", "goals"},
        )
        self.assertEqual(
            {item["pick"] for item in strong_rows},
            {"П1", "ТБ 2.5"},
        )
        self.assertEqual(dashboard_unique_fixture_count(strong_rows), 1)
        self.assertEqual(len(strong_rows), 2)

        rendered = recommendation_group_html("forecast", strong_rows)
        self.assertIn("Исход 1X2<br><b>П1</b>", rendered)
        self.assertIn("Тотал голов<br><b>ТБ 2.5</b>", rendered)

    def test_recommendation_groups_keep_real_market_price_for_nonapproved_matches(self):
        from data.fixture_time import app_timezone

        now = datetime(2026, 11, 23, 10, 0, tzinfo=app_timezone())
        strong = {
            "fixture_id": "priced-strong",
            "date_iso": "2026-11-24", "time": "18:00",
            "league": "Premier League",
            "home_team": "Strong FC", "away_team": "Away FC",
            "p1": .70, "px": .18, "p2": .12,
            "odds_source": "SStats",
            "market_odds": {"П1": 1.90, "X": 3.40, "П2": 4.30},
            "market_odds_source_by_pick": {
                "П1": "SStats", "X": "SStats", "П2": "SStats",
            },
            "bookmaker_by_pick": {
                "П1": "Bet365", "X": "Bet365", "П2": "Bet365",
            },
            "model_support_status": "team_supported",
            "context_quality": {"strong_value_eligible": True},
            "independent_features": {
                "home_home_sample": 14, "away_away_sample": 12,
            },
            "winner_market_validation": False,
            "winner_market_validation_report": {"n": 120},
            "odds_source": "SStats",
            "market_odds": {"П1": 1.91, "X": 3.40, "П2": 4.20},
            "market_odds_source_by_pick": {
                "П1": "SStats", "X": "SStats", "П2": "SStats",
            },
            "bookmaker_by_pick": {
                "П1": "Bet365", "X": "Bet365", "П2": "Bet365",
            },
        }
        groups = dashboard_recommendation_groups(
            [strong], now=now, period_end=now + timedelta(days=3),
        )
        self.assertEqual(len(groups["forecast"]), 1)
        item = groups["forecast"][0]
        self.assertEqual(item["pick"], "П1")
        self.assertEqual(item["odds"], 1.91)
        self.assertEqual(item["bookmaker"], "Bet365")
        self.assertEqual(item["odds_source"], "SStats")

        rendered = recommendation_group_html("forecast", groups["forecast"])
        self.assertIn("1.91", rendered)
        self.assertIn("Bet365", rendered)
        self.assertIn("SStats", rendered)
        self.assertIn("Реальные коэффициенты 1X2", rendered)
        self.assertIn("Цена выбранного рынка", rendered)

    def test_compact_recommendation_rows_keep_all_three_real_odds_badges_and_ai_context(self):
        from data.fixture_time import app_timezone

        now = datetime(2026, 11, 23, 10, 0, tzinfo=app_timezone())
        card = {
            "fixture_id": "full-recommendation-row",
            "date_iso": "2026-11-24", "time": "18:00",
            "league": "Premier League", "div": "E0",
            "home_team": "Home FC", "away_team": "Away FC",
            "home_badge": "https://assets.example/home.png",
            "away_badge": "https://assets.example/away.png",
            "league_badge": "https://assets.example/league.png",
            "p1": .70, "px": .18, "p2": .12,
            "model_support_status": "team_supported",
            "context_quality": {"strong_value_eligible": True},
            "independent_features": {
                "home_home_sample": 14, "away_away_sample": 12,
            },
            "winner_market_validation": False,
            "winner_market_validation_report": {"n": 120},
            "odds_source": "SStats",
            "market_odds": {"П1": 1.91, "X": 3.40, "П2": 4.20},
            "market_odds_source_by_pick": {
                "П1": "SStats", "X": "SStats", "П2": "SStats",
            },
            "bookmaker_by_pick": {
                "П1": "Bet365", "X": "Pinnacle", "П2": "Betano",
            },
            "deep_analysis_provider": "Groq GPT-OSS 120B",
            "deep_analysis_model": "openai/gpt-oss-120b",
            "deep_analysis": {
                "independent_pick": "П1",
                "probabilities": {"П1": 62, "X": 24, "П2": 14},
                "lineup_assessment": "PREDICTED XI · https://club.example/lineup",
                "injury_assessment": "Один игрок под вопросом",
                "referee_assessment": "Назначение пока не опубликовано",
                "match_assessment": "Фактор домашнего поля положительный",
                "risks": "Стартовый XI ещё не подтверждён",
                "data_quality": "medium",
            },
        }
        self.assertEqual(
            [item["odds"] for item in _dashboard_real_1x2_quotes(card)],
            [1.91, 3.40, 4.20],
        )
        groups = dashboard_recommendation_groups(
            [card], now=now, period_end=now + timedelta(days=3),
        )
        self.assertEqual(len(groups["forecast"]), 1)
        rendered = recommendation_group_html("forecast", groups["forecast"])
        for value in (
            "1.91", "3.40", "4.20",
            "Bet365", "Pinnacle", "Betano",
            "assets.example/home.png", "assets.example/away.png",
            "assets.example/league.png",
            "Groq GPT-OSS 120B", "openai/gpt-oss-120b",
            "PREDICTED XI", "Один игрок под вопросом",
            "Назначение пока не опубликовано",
        ):
            self.assertIn(value, rendered)

    def test_dashboard_latest_ai_status_extracts_most_recent_provider_reason(self):
        report = [
            "🏆 TOP MATCHES · AI STATUS: completed · Groq · 3/7 analyses",
            "intermediate log",
            "🏆 TOP MATCHES · AI STATUS: rate_limited · Groq · HTTP 429",
        ]
        self.assertEqual(
            _dashboard_latest_ai_status(report),
            "rate_limited · Groq · HTTP 429",
        )
        self.assertEqual(_dashboard_latest_ai_status([]), "")
        self.assertEqual(_dashboard_latest_ai_status(None), "")

    def test_dashboard_keeps_unknown_model_support_in_provisional_section(self):
        from data.fixture_time import app_timezone

        now = datetime(2026, 11, 23, 10, 0, tzinfo=app_timezone())
        unsupported = {
            "fixture_id": "unknown-support",
            "date_iso": "2026-11-24", "time": "18:00",
            "league": "Premier League",
            "home_team": "Unknown FC", "away_team": "Away FC",
            "p1": .61, "px": .23, "p2": .16,
            "model_support_status": "unknown",
            "independent_features": {
                "home_home_sample": 12, "away_away_sample": 12,
            },
            "odds_source": "SStats",
            "market_odds": {"П1": 1.9, "X": 3.5, "П2": 4.0},
        }
        groups = dashboard_recommendation_groups(
            [unsupported], now=now, period_end=now + timedelta(days=3),
        )
        self.assertEqual(len(groups["near_strong"]), 0)
        self.assertEqual(len(groups["approved"]), 0)
        self.assertEqual(len(groups["provisional"]), 1)
        self.assertIn("поддержка модели: unknown", groups["provisional"][0]["reason"])

    def test_dashboard_schedule_diagnostics_explain_missing_started_and_outside_window(self):
        now = datetime(2026, 11, 23, 10, 0, tzinfo=app_timezone())
        cards = [
            {
                "fixture_id": "future",
                "date_iso": "2026-11-23", "time": "12:00",
                "p1": .5, "px": .3, "p2": .2,
                "winner_market_validation_report": {"state": "deferred"},
            },
            {
                "fixture_id": "missing-time",
                "date_iso": "2026-11-23",
                "p1": .5, "px": .3, "p2": .2,
            },
            {
                "fixture_id": "started",
                "date_iso": "2026-11-23", "time": "09:00",
                "p1": .5, "px": .3, "p2": .2,
                "context_quality": {"strong_value_eligible": True},
            },
            {
                "fixture_id": "outside",
                "date_iso": "2026-11-26", "time": "12:00",
                "p1": .5, "px": .3, "p2": .2,
            },
        ]
        result = dashboard_schedule_diagnostics(
            cards, now=now, period_end=now + timedelta(days=1),
        )
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["in_period"], 1)
        self.assertEqual(result["missing_kickoff"], 1)
        self.assertEqual(result["already_started"], 1)
        self.assertEqual(result["outside_period"], 1)
        self.assertEqual(result["valid_1x2"], 4)
        self.assertEqual(result["upcoming_1x2"], 1)
        self.assertEqual(result["winner_validation_deferred"], 1)
        self.assertEqual(result["context_confirmed"], 0)

    def test_dashboard_preserves_low_history_forecasts_as_non_actionable(self):
        now = datetime(2026, 11, 23, 10, 0, tzinfo=app_timezone())
        card = {
            "fixture_id": "thin-history",
            "date_iso": "2026-11-24",
            "time": "18:00",
            "home_team": "Thin FC",
            "away_team": "Away FC",
            "p1": .62, "px": .23, "p2": .15,
            "odds_source": "SStats",
            "market_odds": {"П1": 1.95, "X": 3.20, "П2": 4.10},
            "market_odds_source_by_pick": {
                "П1": "SStats", "X": "SStats", "П2": "SStats",
            },
            "bookmaker_by_pick": {
                "П1": "Bet365", "X": "Bet365", "П2": "Bet365",
            },
            "model_support_status": "team_supported",
            "independent_features": {
                "home_home_sample": 4,
                "away_away_sample": 6,
            },
        }
        groups = dashboard_recommendation_groups(
            [card], now=now, period_end=now + timedelta(days=2),
        )
        self.assertEqual(len(groups["provisional"]), 1)
        self.assertIn("4/10", groups["provisional"][0]["reason"])
        self.assertIn("Ставка заблокирована", groups["provisional"][0]["reason"])

    def test_model_only_prices_are_not_rendered_as_real_1x2_quotes(self):
        card = {
            "market_odds": {"П1": 1.9, "X": 3.5, "П2": 4.0},
            "odds_source": "model_only",
        }
        self.assertEqual(_dashboard_real_1x2_quotes(card), [])

    def test_approved_recommendation_uses_exact_value_price_not_recomputed_price(self):
        from data.fixture_time import app_timezone

        now = datetime(2026, 11, 23, 10, 0, tzinfo=app_timezone())
        approved = {
            "fixture_id": "approved-exact-price",
            "date_iso": "2026-11-24", "time": "18:00",
            "league": "Premier League",
            "home_team": "Approved FC", "away_team": "Away FC",
            "p1": .70, "px": .18, "p2": .12,
            "model_support_status": "team_supported",
            "context_quality": {"strong_value_eligible": True},
            "independent_features": {
                "home_home_sample": 14, "away_away_sample": 12,
            },
            "winner_market_validation": True,
            "winner_market_validation_report": {"n": 520},
            "odds_source": "SStats",
            "market_odds": {"П1": 1.91, "X": 3.40, "П2": 4.20},
            "market_odds_source_by_pick": {
                "П1": "SStats", "X": "SStats", "П2": "SStats",
            },
            "bookmaker_by_pick": {"П1": "Bet365", "X": "Bet365", "П2": "Bet365"},
            "best_by_market": {
                "winner": {
                    "best": ("1X2", "П1", 1.87, 0.12, .70, 10.0),
                    "verdict": {
                        "real_odds": True, "value_passed": True, "is_bet": True,
                        "prob": .70, "ev": .12, "edge": .08, "stake": 10.0,
                    },
                },
            },
        }
        groups = dashboard_recommendation_groups(
            [approved], now=now, period_end=now + timedelta(days=3),
        )
        self.assertEqual(len(groups["approved"]), 1)
        self.assertEqual(groups["approved"][0]["odds"], 1.87)

    def test_dashboard_recommendation_filter_omits_started_and_out_of_period_matches(self):
        from data.fixture_time import app_timezone

        now = datetime(2026, 11, 23, 10, 0, tzinfo=app_timezone())
        future = {
            "fixture_id": "future",
            "date_iso": "2026-11-23",
            "time": "18:00",
            "league": "Premier League",
            "home_team": "Future FC",
            "away_team": "Away FC",
            "p1": .70, "px": .18, "p2": .12,
            "odds_source": "SStats",
            "market_odds": {"П1": 1.90, "X": 3.40, "П2": 4.30},
            "market_odds_source_by_pick": {
                "П1": "SStats", "X": "SStats", "П2": "SStats",
            },
            "bookmaker_by_pick": {
                "П1": "Bet365", "X": "Bet365", "П2": "Bet365",
            },
            "model_support_status": "team_supported",
            "independent_features": {
                "home_home_sample": 12, "away_away_sample": 12,
            },
        }
        started = {**future, "fixture_id": "started", "time": "09:00"}
        later = {**future, "fixture_id": "later", "date_iso": "2026-11-27"}
        groups = dashboard_recommendation_groups(
            [future, started, later],
            now=now,
            period_end=now + timedelta(days=1),
        )
        visible = [
            item["card"]["fixture_id"]
            for group in groups.values() for item in group
        ]
        self.assertEqual(visible, ["future"])

    def test_recommendation_group_html_displays_only_requested_status_heading(self):
        rendered = recommendation_group_html("approved", [])
        self.assertIn("Одобрено к ставке", rendered)
        self.assertIn("Сейчас нет матчей", rendered)
        self.assertNotIn("Фоновый прогноз", rendered)
        self.assertIn("Фоновый прогноз", recommendation_group_html("background", []))
