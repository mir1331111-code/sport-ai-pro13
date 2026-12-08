import json
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

from llm.deep_analysis import (
    analyze_top_matches,
    build_match_dossier,
    format_top_match_opinion,
    merge_context_snapshots,
    select_top_matches,
    top_match_shortlist_diagnostics,
)


def make_card(
    *,
    match="Home FC vs Away FC",
    date="2026-11-20",
    p1=0.72,
    px=0.18,
    p2=0.10,
    home_sample=7,
    away_sample=6,
    odds=None,
    context=None,
):
    return {
        "fixture_id": f"sstats:{match}:{date}",
        "sstats_game_id": 789,
        "home_team": "Home FC",
        "away_team": "Away FC",
        "match": match,
        "match_ru": "Home FC — Away FC",
        "league": "Test League",
        "date_iso": date,
        "time": "19:00",
        "odds_source": "sstats",
        "market_odds": odds or {"П1": 2.10, "X": 3.40, "П2": 3.60},
        "p1": p1,
        "px": px,
        "p2": p2,
        "games": min(home_sample, away_sample),
        "fh": "ВВПВВ",
        "fa": "ППВНП",
        "xg_used": True,
        "independent_features": {
            "home_scored_at_home_avg": 1.8,
            "home_conceded_at_home_avg": 0.7,
            "away_scored_away_avg": 1.1,
            "away_conceded_away_avg": 1.4,
            "home_home_sample": home_sample,
            "away_away_sample": away_sample,
            "markets": {
                "corners": {
                    "home_for_avg": 5.4,
                    "home_against_avg": 3.8,
                    "away_for_avg": 4.1,
                    "away_against_avg": 4.7,
                    "history_matches": 240,
                    "home_team_games": 8,
                    "away_team_games": 7,
                },
                "cards": {
                    "home_for_avg": 2.0,
                    "home_against_avg": 1.8,
                    "away_for_avg": 2.1,
                    "away_against_avg": 2.0,
                    "history_matches": 220,
                    "home_team_games": 8,
                    "away_team_games": 7,
                },
            },
        },
        "historical_stats": {
            "cards": {
                "referee": {"available": True, "n": 18, "mean": 4.2, "variance": 1.4}
            }
        },
        "api_context": context or {
            "provider": "sstats",
            "sstats_game_id": "789",
            "sstats_event_id": "event-789",
            "kickoff_at": "2026-11-20T19:00:00Z",
            "timestamp": "2026-11-20T12:00:00Z",
            "lineup": {
                "home": {"starting_xi": [f"Home Player {i}" for i in range(11)], "confirmed": True},
                "away": {"starting_xi": [f"Away Player {i}" for i in range(11)], "confirmed": True},
                "is_confirmed": True,
            },
            "referee": {
                "name": "Referee Example",
                "is_confirmed": True,
            },
            "injuries_is_confirmed": True,
            "injuries": [{
                "player_name": "Injured Example",
                "team_name": "Home FC",
                "type": "Missing Fixture",
                "reason": "Injury",
            }],
        },
    }


class TopMatchSelectionTests(unittest.TestCase):
    def test_dashboard_ai_refresh_prioritizes_upcoming_top_matches_without_a_forecast(self):
        from streamlit.testing.v1 import AppTest

        earlier = make_card(match="Earlier vs Away", home_sample=12, away_sample=12)
        later = make_card(match="Later vs Away", home_sample=20, away_sample=20)
        already_analyzed = make_card(match="Analyzed vs Away", home_sample=12, away_sample=12)
        richer = make_card(match="Other vs Away", p1=.50, px=.28, p2=.22,
                           home_sample=30, away_sample=30)
        cards = [later, richer, already_analyzed, earlier]
        for card in cards:
            card["model_support_status"] = "team_supported"
        later["time"] = "21:00"
        already_analyzed["llm_opinion"] = "Оценка ИИ: П1 58.0% · X 27.0% · П2 15.0%."

        automatic = [
            item["card"]["match"] for item in select_top_matches(cards, prioritize_dashboard_top=True)
        ]
        self.assertLess(automatic.index("Earlier vs Away"), automatic.index("Later vs Away"))
        self.assertEqual(automatic[-1], "Other vs Away")

        app = AppTest.from_string(
            "import streamlit as st\nfrom ui.tabs.ai_analysis import _render_dossiers\n"
            "_render_dossiers(st.session_state.data)"
        )
        app.session_state["data"] = {"cards": cards}
        with patch("ui.tabs.ai_analysis.datetime") as clock, patch(
            "ui.tabs.ai_analysis.scanner.render_ai_refresh"
        ) as refresh:
            clock.now.side_effect = lambda tz: datetime(2026, 11, 20, 12, 0, tzinfo=tz)
            app.run()
        self.assertFalse(app.exception)
        candidates = refresh.call_args.args[1]
        self.assertEqual([item["card"]["match"] for item in candidates], ["Earlier vs Away", "Later vs Away"])

    def test_independent_shortlist_does_not_require_model_favourite_or_odds(self):
        low_probability = make_card(
            match="Low FC vs Mid FC", p1=0.45, px=0.30, p2=0.25,
            odds={"П1": 1.5},
        )
        low_probability.pop("sstats_game_id")
        poor_history = make_card(
            match="No History FC vs Away FC", home_sample=3,
        )
        selected = select_top_matches([low_probability, poor_history])
        self.assertEqual(len(selected), 1)
        self.assertIs(selected[0]["card"], low_probability)
        self.assertEqual(selected[0]["home_sample_games"], 7)
        self.assertEqual(selected[0]["away_sample_games"], 6)

    def test_shortlist_prioritizes_evidence_not_primary_model_probability(self):
        thin_high_probability = make_card(
            match="Thin FC vs Thin Away FC", p1=0.95, px=0.03, p2=0.02,
            home_sample=5, away_sample=5,
        )
        rich_lower_probability = make_card(
            match="Rich FC vs Rich Away FC", p1=0.50, px=0.28, p2=0.22,
            home_sample=12, away_sample=11,
        )
        selected = select_top_matches([thin_high_probability, rich_lower_probability])
        self.assertEqual(selected[0]["card"], rich_lower_probability)

    def test_returns_at_most_seven_unique_matches_and_does_not_fill_slots(self):
        cards = [
            make_card(
                match=f"Home {i} FC vs Away {i} FC",
                date=f"2026-11-{20 + i:02d}",
                p1=0.75 - i * 0.01,
                px=0.15 + i * 0.005,
                p2=0.10 + i * 0.005,
            )
            for i in range(9)
        ]
        duplicate = dict(cards[0])
        duplicate["p1"] = 0.01
        duplicate["px"] = 0.01
        duplicate["p2"] = 0.98
        result = select_top_matches(cards + [duplicate], limit=7)
        self.assertEqual(len(result), 7)
        self.assertEqual(len({
            (item["card"]["date_iso"], item["card"]["match"])
            for item in result
        }), 7)
        self.assertEqual(len(result), 7)
        self.assertTrue(all("evidence_score" in item for item in result))

    def test_generic_overall_games_count_does_not_override_venue_samples(self):
        card = make_card(home_sample=6, away_sample=7)
        card["games"] = 2
        selected = select_top_matches([card])
        self.assertEqual(len(selected), 1)
        self.assertIs(selected[0]["card"], card)

    def test_non_sstats_fixture_can_enter_independent_shortlist(self):
        card = make_card()
        card.pop("sstats_game_id")
        self.assertEqual(len(select_top_matches([card])), 1)

    def test_missing_prices_do_not_exclude_independent_analysis(self):
        card = make_card()
        card["market_odds"] = {}
        card["total_market_odds"] = {}
        card["btts_market_odds"] = {}
        card["stat_market_odds"] = {}
        card["asian_handicap_market_odds"] = {}
        self.assertEqual(len(select_top_matches([card])), 1)

    def test_low_history_fallback_keeps_fixtures_for_cautious_ai_review(self):
        card = make_card(home_sample=1, away_sample=2)
        features = card["independent_features"]
        for field in (
            "home_scored_at_home_avg", "home_conceded_at_home_avg",
            "away_scored_away_avg", "away_conceded_away_avg",
        ):
            features.pop(field, None)

        self.assertEqual(select_top_matches([card]), [])
        selected = select_top_matches([card], allow_low_history=True)
        self.assertEqual(len(selected), 1)
        self.assertFalse(selected[0]["history_ready"])
        self.assertEqual(selected[0]["history_status"], "insufficient")
        self.assertIn("ознакомительный", selected[0]["label"])
        self.assertEqual(build_match_dossier(card)["quality_cap"], "low")

    def test_diagnostics_explain_history_and_market_coverage(self):
        cards = [
            make_card(),
            make_card(match="No History FC vs Away FC", home_sample=2),
            make_card(
                match="No Corners FC vs Away FC",
                home_sample=8, away_sample=8,
                odds={},
            ),
        ]
        cards[2]["independent_features"]["markets"]["corners"] = {}
        result = top_match_shortlist_diagnostics(cards)
        self.assertEqual(result["fixtures"], 3)
        self.assertEqual(result["enough_venue_history"], 2)
        self.assertEqual(result["with_corners_history"], 1)
        self.assertEqual(result["eligible"], 2)
        self.assertEqual(result["insufficient_venue_history"], 1)
        self.assertEqual(result["division_coverage"][0]["fixtures"], 3)
        self.assertEqual(result["division_coverage"][0]["eligible"], 2)


class MatchDossierTests(unittest.TestCase):
    def test_dossier_contains_sstats_facts_but_never_model_pick_or_bookmaker_prices(self):
        card = make_card()
        card["independent_features"]["xg_history"] = {
            "provider": {
                "home_xg_for_avg": 1.42, "home_xga_avg": 0.92,
                "away_xg_for_avg": 1.11, "away_xga_avg": 1.31,
                "home_xg_samples": 8, "home_xga_samples": 8,
                "away_xg_samples": 7, "away_xga_samples": 7,
            },
            "proxy": {"home_xg_for_avg": 1.30, "home_xga_avg": 1.05,
                      "away_xg_for_avg": 1.05, "away_xga_avg": 1.22,
                      "home_xg_samples": 9, "home_xga_samples": 9,
                      "away_xg_samples": 8, "away_xga_samples": 8},
        }
        dossier = build_match_dossier(card)
        self.assertEqual(dossier["xg"]["provider_history"]["home_xg_for_avg"], 1.42)
        self.assertEqual(dossier["xg"]["proxy_history"]["home_xg_for_avg"], 1.3)
        self.assertEqual(dossier["sstats_context"]["referee"]["name"], "Referee Example")
        self.assertTrue(dossier["sstats_context"]["lineup"]["home_confirmed"])
        self.assertEqual(len(dossier["sstats_context"]["lineup"]["home_players"]), 11)
        self.assertEqual(
            dossier["sstats_context"]["injuries_listed"][0]["player"],
            "Injured Example",
        )
        self.assertEqual(dossier["history"]["goals"]["home_home_sample"], 7)
        self.assertNotIn("market_odds", repr(dossier))
        self.assertNotIn('"p1"', dossier)
        self.assertNotIn("model_pick_code", dossier)

    def test_quality_is_capped_when_lineups_or_referee_are_unconfirmed(self):
        context = {
            "provider": "sstats",
            "lineup": {
                "home": {"starting_xi": [], "confirmed": False},
                "away": {"starting_xi": [], "confirmed": False},
            },
            "referee": {"name": None, "is_confirmed": False},
            "injuries_is_confirmed": False,
            "injuries": [],
        }
        dossier = build_match_dossier(make_card(context=context))
        self.assertEqual(dossier["quality_cap"], "medium")
        self.assertFalse(dossier["source_status"]["starting_xi_both_teams_confirmed"])

    def test_context_merge_preserves_confirmed_old_data_when_refresh_is_empty(self):
        from llm.deep_analysis import merge_context_snapshots
        old = {
            "provider": "sstats",
            "referee": {"name": "Referee A", "is_confirmed": True},
            "lineup": {
                "home": {"starting_xi": ["H1"], "confirmed": True},
                "away": {"starting_xi": ["A1"], "confirmed": True},
                "is_confirmed": True,
            },
            "injuries_is_confirmed": True,
            "injuries": [{"player_name": "Player A"}],
        }
        fresh = {
            "provider": "sstats",
            "referee": {"name": None, "is_confirmed": False},
            "lineup": {
                "home": {"starting_xi": [], "confirmed": False},
                "away": {"starting_xi": [], "confirmed": False},
                "is_confirmed": False,
            },
            "injuries_is_confirmed": False,
            "injuries": [],
        }
        merged = merge_context_snapshots(old, fresh)
        self.assertTrue(merged["referee"]["is_confirmed"])
        self.assertEqual(merged["referee"]["name"], "Referee A")
        self.assertTrue(merged["lineup"]["is_confirmed"])
        self.assertTrue(merged["injuries_is_confirmed"])
        self.assertEqual(merged["injuries"][0]["player_name"], "Player A")


class BatchGroqAnalysisTests(unittest.TestCase):
    def test_groq_retries_http_413_in_smaller_groups(self):
        from llm import deep_analysis

        ids = ["fixture-a", "fixture-b", "fixture-c"]
        dossiers = [{"fixture_id": item} for item in ids]

        def accepted(group):
            payload = {"analyses": [{"fixture_id": key, "probabilities": {"П1": 60, "X": 25, "П2": 15}}
                                    for key in group]}
            response = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}]}
            return SimpleNamespace(status_code=200, json=lambda: response)

        with (
            patch.object(deep_analysis, "cache_get", return_value=None),
            patch.object(deep_analysis, "cache_put"),
            patch.object(deep_analysis.usage, "llm_remaining", return_value=15),
            patch.object(deep_analysis.usage, "llm_increment"),
            patch.object(deep_analysis._sess, "post", side_effect=[
                SimpleNamespace(status_code=413), accepted(ids[:1]), accepted(ids[1:]),
            ]) as post,
        ):
            result = analyze_top_matches({"api_key": "key", "provider": "Groq GPT-OSS 20B", "candidates": dossiers})
        self.assertEqual(list(result), ids)
        self.assertEqual(post.call_count, 3)
        self.assertLess(post.call_args_list[1].kwargs["json"]["max_completion_tokens"],
                        post.call_args_list[0].kwargs["json"]["max_completion_tokens"])
        self.assertEqual(deep_analysis.last_top_matches_status()["analysis_count"], 3)

    def test_one_batch_request_returns_validated_analysis_and_caps_quality(self):
        from llm import deep_analysis

        card = make_card(home_sample=9, away_sample=10)
        dossier = build_match_dossier(card)
        response_content = json.dumps({
            "analyses": [{
                "fixture_id": dossier["fixture_id"],
                "independent_pick": "П1",
                "probabilities": {"П1": 52, "X": 28, "П2": 20},
                "goal_markets": {
                    "expected_home_goals": 1.7, "expected_away_goals": 1.0,
                    "over_1_5": 78, "over_2_5": 56, "over_3_5": 34,
                    "over_4_5": 17, "btts_yes": 49,
                },
                "corner_markets": {
                    "expected_home_corners": 5.4, "expected_away_corners": 4.2,
                    "over_8_5": 62, "over_9_5": 51, "over_10_5": 40,
                    "over_11_5": 29,
                },
                "card_markets": {
                    "expected_home_cards": 2.0, "expected_away_cards": 2.1,
                    "over_2_5": 77, "over_3_5": 62, "over_4_5": 43,
                    "over_5_5": 25,
                },
                "lineup_assessment": "Оба стартовых XI подтверждены.",
                "injury_assessment": "В фиде SStats перечислен один отсутствующий игрок.",
                "referee_assessment": "Назначение арбитра подтверждено.",
                "form_assessment": "Домашняя и выездная выборки достаточны для базового сравнения.",
                "match_assessment": "У хозяев умеренное преимущество, но исход не выглядит безрисковым.",
                "risks": "Нужна повторная проверка перед началом матча.",
                "data_quality": "high",
            }]
        }, ensure_ascii=False)
        response = SimpleNamespace(
            status_code=200,
            text=response_content,
            json=lambda: {"choices": [{
                "message": {"content": response_content},
                "finish_reason": "stop",
            }]},
        )
        with (
            patch.object(deep_analysis, "cache_get", return_value=None),
            patch.object(deep_analysis, "cache_put") as cache_write,
            patch.object(deep_analysis.usage, "llm_remaining", return_value=10),
            patch.object(deep_analysis.usage, "llm_increment") as increment,
            patch.object(deep_analysis._sess, "post", return_value=response) as post,
        ):
            result = deep_analysis.analyze_top_matches({
                "api_key": "private-unit-test-key",
                "provider": "Groq GPT-OSS 20B",
                "model": "openai/gpt-oss-20b",
                "candidates": [dossier],
            })

        self.assertIn(dossier["fixture_id"], result)
        analysis = result[dossier["fixture_id"]]
        self.assertEqual(analysis["independent_pick"], "П1")
        self.assertEqual(sum(analysis["probabilities"].values()), 100.0)
        self.assertEqual(analysis["data_quality"], "high")
        self.assertEqual(analysis["goal_markets"]["over_2_5"], 56.0)
        self.assertEqual(analysis["corner_markets"]["expected_home_corners"], 5.4)
        self.assertEqual(analysis["card_markets"]["over_4_5"], 43.0)
        request = post.call_args.kwargs["json"]
        self.assertEqual(request["reasoning_effort"], "low")
        self.assertEqual(request["reasoning_format"], "hidden")
        self.assertNotIn("include_reasoning", request)
        self.assertEqual(request["response_format"]["type"], "json_schema")
        prompt = request["messages"][0]["content"]
        self.assertIn("Referee Example", prompt)
        self.assertIn("Injured Example", prompt)
        self.assertNotIn("private-unit-test-key", prompt)
        self.assertNotIn("market_odds", prompt)
        self.assertNotIn("model_pick_code", prompt)
        increment.assert_called_once_with(1)
        cache_write.assert_called_once()

    def test_groq_gpt_oss_120b_searches_exact_fixture_before_structured_analysis(self):
        from llm import deep_analysis

        dossier = build_match_dossier(make_card(date="2026-11-24"))
        browser_text = (
            f"fixture_id: {dossier['fixture_id']}\n"
            "OFFICIAL XI: NOT PUBLISHED as of 2026-11-23 12:00 UTC. "
            "Predicted XI is not confirmed. Source: https://club.example/match-preview"
        )
        analysis_text = json.dumps({
            "analyses": [{
                "fixture_id": dossier["fixture_id"],
                "independent_pick": "П1",
                "probabilities": {"П1": 48, "X": 29, "П2": 23},
                "goal_markets": None,
                "corner_markets": None,
                "card_markets": None,
                "lineup_assessment": (
                    "NOT PUBLISHED: официальный XI не объявлен. "
                    "Предварительный материал: https://club.example/match-preview"
                ),
                "injury_assessment": "Подтверждённых сведений не найдено.",
                "referee_assessment": "Назначение судьи не подтверждено.",
                "form_assessment": "История команд доступна.",
                "match_assessment": "Матч требует осторожной оценки.",
                "risks": "Стартовые составы пока неизвестны.",
                "data_quality": "medium",
            }]
        }, ensure_ascii=False)
        browser_response = SimpleNamespace(
            status_code=200,
            text=browser_text,
            json=lambda: {"choices": [{
                "message": {"content": browser_text},
                "finish_reason": "stop",
            }]},
        )
        structured_response = SimpleNamespace(
            status_code=200,
            text=analysis_text,
            json=lambda: {"choices": [{
                "message": {"content": analysis_text},
                "finish_reason": "stop",
            }]},
        )
        with (
            patch.object(deep_analysis, "cache_get", return_value=None),
            patch.object(deep_analysis, "cache_put") as cache_write,
            patch.object(deep_analysis.usage, "llm_remaining", return_value=10),
            patch.object(deep_analysis.usage, "llm_increment") as increment,
            patch.object(
                deep_analysis._sess, "post",
                side_effect=[browser_response, structured_response],
            ) as post,
        ):
            result = deep_analysis.analyze_top_matches({
                "api_key": "groq-unit-test-key",
                "provider": "Groq GPT-OSS 120B",
                "model": "openai/gpt-oss-120b",
                "candidates": [dossier],
            })

        self.assertIn(dossier["fixture_id"], result)
        self.assertEqual(post.call_count, 2)
        browser_request = post.call_args_list[0].kwargs["json"]
        self.assertEqual(browser_request["model"], "openai/gpt-oss-120b")
        self.assertEqual(browser_request["tool_choice"], "required")
        self.assertEqual(browser_request["tools"], [{"type": "browser_search"}])
        self.assertNotIn("response_format", browser_request)
        search_prompt = browser_request["messages"][1]["content"]
        self.assertIn("Home FC", search_prompt)
        self.assertIn("Away FC", search_prompt)
        self.assertIn("2026-11-24", search_prompt)

        analysis_request = post.call_args_list[1].kwargs["json"]
        self.assertEqual(analysis_request["model"], "openai/gpt-oss-120b")
        self.assertEqual(analysis_request["response_format"]["type"], "json_schema")
        analysis_prompt = analysis_request["messages"][0]["content"]
        self.assertIn("OFFICIAL XI: NOT PUBLISHED", analysis_prompt)
        self.assertIn("https://club.example/match-preview", analysis_prompt)
        self.assertEqual(
            deep_analysis.last_top_matches_status()["browser_search_status"],
            "completed",
        )
        self.assertEqual(increment.call_count, 2)
        cache_write.assert_called_once()

    def test_groq_120b_rate_limit_falls_back_to_20b_with_same_dossier(self):
        from llm import deep_analysis

        dossier = build_match_dossier(make_card())
        holder = {
            "state": "rate_limited",
            "provider": "Groq GPT-OSS 120B",
            "model": "openai/gpt-oss-120b",
            "message": "HTTP 429 test limit",
        }
        analysis = {"fixture_id": dossier["fixture_id"], "independent_pick": "П1"}
        calls = []

        def run_once(ctx):
            calls.append(ctx)
            if len(calls) == 1:
                holder.update({
                    "state": "rate_limited",
                    "provider": "Groq GPT-OSS 120B",
                    "model": "openai/gpt-oss-120b",
                    "message": "Browser Search HTTP 429",
                })
                return {}
            holder.update({
                "state": "completed",
                "provider": "Groq GPT-OSS 20B",
                "model": "openai/gpt-oss-20b",
                "message": "structured analysis completed",
            })
            return {dossier["fixture_id"]: analysis}

        with (
            patch.object(deep_analysis, "_analyze_top_matches_single", side_effect=run_once),
            patch.object(deep_analysis, "last_top_matches_status", side_effect=lambda: dict(holder)),
            patch.object(deep_analysis, "_set_top_matches_status", side_effect=lambda **kw: holder.update(kw)),
            patch.object(deep_analysis.usage, "llm_remaining", return_value=5),
        ):
            result = deep_analysis.analyze_top_matches({
                "api_key": "same-groq-key",
                "provider": "Groq GPT-OSS 120B",
                "model": "openai/gpt-oss-120b",
                "candidates": [dossier],
            })

        self.assertEqual(result[dossier["fixture_id"]], analysis)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["provider"], "Groq GPT-OSS 20B")
        self.assertEqual(calls[1]["model"], "openai/gpt-oss-20b")
        self.assertEqual(calls[1]["api_key"], "same-groq-key")
        self.assertEqual(calls[1]["candidates"], [dossier])
        self.assertEqual(holder["state"], "completed_with_fallback")
        self.assertTrue(holder["used_fallback"])
        self.assertIn("Browser Search не использовался", holder["message"])

    def test_drops_unknown_fixture_ids_and_rejects_bad_probability_distributions(self):
        from llm import deep_analysis

        dossier = build_match_dossier(make_card())
        response_content = json.dumps({
            "analyses": [
                {
                    "fixture_id": dossier["fixture_id"],
                    "independent_pick": "П1",
                    "probabilities": {"П1": 100, "X": 100, "П2": 100},
                    "goal_markets": None, "corner_markets": None, "card_markets": None,
                    "lineup_assessment": "x", "injury_assessment": "x",
                    "referee_assessment": "x", "form_assessment": "x",
                    "match_assessment": "x", "risks": "x", "data_quality": "high",
                },
                {
                    "fixture_id": "unknown-fixture",
                    "independent_pick": "П1",
                    "probabilities": {"П1": 50, "X": 30, "П2": 20},
                    "goal_markets": None, "corner_markets": None, "card_markets": None,
                    "lineup_assessment": "x", "injury_assessment": "x",
                    "referee_assessment": "x", "form_assessment": "x",
                    "match_assessment": "x", "risks": "x", "data_quality": "low",
                },
            ]
        }, ensure_ascii=False)
        response = SimpleNamespace(
            status_code=200, text=response_content,
            json=lambda: {"choices": [{"message": {"content": response_content}}]},
        )
        with (
            patch.object(deep_analysis, "cache_get", return_value=None),
            patch.object(deep_analysis, "cache_put"),
            patch.object(deep_analysis.usage, "llm_remaining", return_value=10),
            patch.object(deep_analysis.usage, "llm_increment"),
            patch.object(deep_analysis._sess, "post", return_value=response),
        ):
            result = deep_analysis.analyze_top_matches({
                "api_key": "test",
                "provider": "Groq GPT-OSS 20B",
                "model": "openai/gpt-oss-20b",
                "candidates": [dossier],
            })
        self.assertEqual(result, {})

    def test_xai_grok_uses_responses_api_and_discards_a_stale_groq_model_id(self):
        from llm import deep_analysis

        dossier = build_match_dossier(make_card())
        response_content = json.dumps({
            "analyses": [{
                "fixture_id": dossier["fixture_id"],
                "independent_pick": "X",
                "probabilities": {"П1": 30, "X": 45, "П2": 25},
                "goal_markets": None,
                "corner_markets": None,
                "card_markets": None,
                "lineup_assessment": "Составы не подтверждены.",
                "injury_assessment": "Нет подтверждённых записей.",
                "referee_assessment": "Назначение не подтверждено.",
                "form_assessment": "Исторические выборки доступны.",
                "match_assessment": "Матч выглядит равным.",
                "risks": "Нет подтверждённых составов и судьи.",
                "data_quality": "medium",
            }]
        }, ensure_ascii=False)
        response = SimpleNamespace(
            status_code=200, text=response_content,
            json=lambda: {"output": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": response_content}],
            }]},
        )
        with (
            patch.object(deep_analysis, "cache_get", return_value=None),
            patch.object(deep_analysis, "cache_put"),
            patch.object(deep_analysis.usage, "llm_remaining", return_value=10),
            patch.object(deep_analysis.usage, "llm_increment"),
            patch.object(deep_analysis._sess, "post", return_value=response) as post,
        ):
            result = deep_analysis.analyze_top_matches({
                "api_key": "xai-unit-test-key",
                "provider": "Grok (x.ai)",
                # Regression: an older saved meta.llm_model may still be Groq's model.
                "model": "openai/gpt-oss-20b",
                "candidates": [dossier],
            })
        self.assertIn(dossier["fixture_id"], result)
        request = post.call_args.kwargs["json"]
        self.assertEqual(post.call_args.args[0], "https://api.x.ai/v1/responses")
        self.assertEqual(request["model"], "grok-4.7")
        self.assertEqual(request["store"], False)
        self.assertEqual(request["text"]["format"]["type"], "json_schema")
        self.assertEqual(request["text"]["format"]["name"],
                         "top_match_independent_multimarket_analysis")
        self.assertEqual(deep_analysis.last_top_matches_status()["state"], "completed")

    def test_gemini_38_flash_uses_supported_openai_compatible_payload(self):
        from llm import deep_analysis

        dossier = build_match_dossier(make_card())
        response_content = json.dumps({
            "analyses": [{
                "fixture_id": dossier["fixture_id"],
                "independent_pick": "X",
                "probabilities": {"П1": 30, "X": 45, "П2": 25},
                "goal_markets": None,
                "corner_markets": None,
                "card_markets": None,
                "lineup_assessment": "Составы не подтверждены.",
                "injury_assessment": "Нет подтверждённых записей.",
                "referee_assessment": "Назначение не подтверждено.",
                "form_assessment": "Исторические выборки доступны.",
                "match_assessment": "Матч выглядит равным.",
                "risks": "Нет подтверждённых составов и судьи.",
                "data_quality": "medium",
            }]
        }, ensure_ascii=False)
        response = SimpleNamespace(
            status_code=200,
            text=response_content,
            json=lambda: {"choices": [{
                "message": {"content": response_content},
                "finish_reason": "stop",
            }]},
        )
        with (
            patch.object(deep_analysis, "cache_get", return_value=None),
            patch.object(deep_analysis, "cache_put"),
            patch.object(deep_analysis.usage, "llm_remaining", return_value=10),
            patch.object(deep_analysis.usage, "llm_increment"),
            patch.object(deep_analysis._sess, "post", return_value=response) as post,
        ):
            result = deep_analysis.analyze_top_matches({
                "api_key": "gemini-unit-test-key",
                "provider": "Gemini (Google, бесплатно)",
                # Older saved model ids must not override the selected provider.
                "model": "gemini-2.0-flash-exp",
                "candidates": [dossier],
            })

        self.assertIn(dossier["fixture_id"], result)
        request = post.call_args.kwargs["json"]
        self.assertEqual(
            post.call_args.args[0],
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )
        self.assertEqual(request["model"], "gemini-3.8-flash")
        self.assertNotIn("temperature", request)
        self.assertEqual(request["response_format"], {"type": "json_object"})

    def test_provider_connection_check_uses_the_selected_model_and_reports_auth_errors(self):
        from llm import deep_analysis

        success_response = SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"output": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": '{"ok":true}'}],
            }]},
        )
        with patch.object(deep_analysis._sess, "post", return_value=success_response) as post:
            result = deep_analysis.check_provider_connection(
                "Grok (x.ai)", "xai-unit-test-key"
            )
        self.assertTrue(result["ok"])
        self.assertEqual(result["model"], "grok-4.7")
        self.assertEqual(post.call_args.args[0], "https://api.x.ai/v1/responses")

        unauthorized = SimpleNamespace(status_code=401, text='{"error":"invalid_api_key"}')
        with patch.object(deep_analysis._sess, "post", return_value=unauthorized):
            result = deep_analysis.check_provider_connection(
                "Grok (x.ai)", "bad-unit-test-key"
            )
        self.assertFalse(result["ok"])
        self.assertEqual(result["http_status"], 401)
        self.assertIn("HTTP 401", result["message"])

    def test_gemini_38_connection_check_uses_current_model_without_temperature(self):
        from llm import deep_analysis

        response = SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"choices": [{
                "message": {"content": '{"ok":true}'},
            }]},
        )
        with patch.object(deep_analysis._sess, "post", return_value=response) as post:
            result = deep_analysis.check_provider_connection(
                "Gemini (Google, бесплатно)", "gemini-unit-test-key",
            )

        self.assertTrue(result["ok"])
        self.assertEqual(result["model"], "gemini-3.8-flash")
        self.assertEqual(
            post.call_args.args[0],
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )
        request = post.call_args.kwargs["json"]
        self.assertEqual(request["model"], "gemini-3.8-flash")
        self.assertNotIn("temperature", request)
        self.assertEqual(request["response_format"], {"type": "json_object"})

    def test_groq_gpt_oss_120b_connection_check_uses_supported_chat_model(self):
        from llm import deep_analysis

        success_response = SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"choices": [{
                "message": {"content": '{"ok":true}'},
            }]},
        )
        with patch.object(
            deep_analysis._sess, "post", return_value=success_response
        ) as post:
            result = deep_analysis.check_provider_connection(
                "Groq GPT-OSS 120B", "groq-unit-test-key"
            )

        self.assertTrue(result["ok"])
        self.assertEqual(result["model"], "openai/gpt-oss-120b")
        self.assertEqual(
            post.call_args.args[0],
            "https://api.groq.com/openai/v1/chat/completions",
        )
        request = post.call_args.kwargs["json"]
        self.assertEqual(request["model"], "openai/gpt-oss-120b")
        self.assertEqual(request["max_completion_tokens"], 128)
        self.assertEqual(request["reasoning_effort"], "low")
        self.assertEqual(request["reasoning_format"], "hidden")
        self.assertNotIn("include_reasoning", request)
        self.assertNotIn("max_tokens", request)

    def test_non_monotone_market_probabilities_are_discarded_without_losing_1x2(self):
        from llm.deep_analysis import _normalize_analysis

        dossier = build_match_dossier(make_card())
        result = _normalize_analysis({
            "fixture_id": dossier["fixture_id"],
            "independent_pick": "П1",
            "probabilities": {"П1": 50, "X": 30, "П2": 20},
            "goal_markets": {
                "expected_home_goals": 1.5, "expected_away_goals": 1.0,
                "over_1_5": 50, "over_2_5": 60, "over_3_5": 30,
                "over_4_5": 10, "btts_yes": 45,
            },
            "corner_markets": None, "card_markets": None,
            "lineup_assessment": "x", "injury_assessment": "x",
            "referee_assessment": "x", "form_assessment": "x",
            "match_assessment": "x", "risks": "x", "data_quality": "medium",
        }, {dossier["fixture_id"]: dossier})
        self.assertIsNotNone(result)
        self.assertIsNone(result["goal_markets"])
        self.assertEqual(result["independent_pick"], "П1")

    def test_nullable_market_fields_preserve_1x2_when_corner_history_is_incomplete(self):
        from llm import deep_analysis
        from llm.deep_analysis import _normalize_analysis

        dossier = build_match_dossier(make_card())
        raw = {
            "fixture_id": dossier["fixture_id"],
            "independent_pick": "П1",
            "probabilities": {"П1": 50, "X": 30, "П2": 20},
            "goal_markets": None,
            "corner_markets": {
                "expected_home_corners": 5.4,
                "expected_away_corners": 4.2,
                "over_8_5": 65,
                "over_9_5": None,
                "over_10_5": 35,
                "over_11_5": 20,
            },
            "card_markets": None,
            "lineup_assessment": "x",
            "injury_assessment": "x",
            "referee_assessment": "x",
            "form_assessment": "x",
            "match_assessment": "x",
            "risks": "Недостаточно истории угловых для одной линии.",
            "data_quality": "medium",
        }

        result = _normalize_analysis(raw, {dossier["fixture_id"]: dossier})

        self.assertIsNotNone(result)
        self.assertEqual(result["probabilities"], {"П1": 50.0, "X": 30.0, "П2": 20.0})
        self.assertIsNone(result["corner_markets"])
        self.assertIsNone(result["goal_markets"])
        schema = deep_analysis._DEEP_ANALYSIS_RESPONSE_FORMAT["json_schema"]["schema"]
        market_properties = schema["properties"]["analyses"]["items"]["properties"]
        for group in ("goal_markets", "corner_markets", "card_markets"):
            properties = market_properties[group]["properties"]
            self.assertTrue(all(
                field_schema["type"] == ["number", "null"]
                for field_schema in properties.values()
            ))

    def test_formatted_opinion_remains_compatible_with_forecast_ledger(self):
        from model.independent_forecasts import parse_llm_probabilities
        analysis = {
            "independent_pick": "X",
            "probabilities": {"П1": 30.0, "X": 45.0, "П2": 25.0},
            "data_quality": "medium",
            "match_assessment": "Матч близкий.",
            "risks": "Составы не подтверждены.",
            "goal_markets": {
                "expected_home_goals": 1.4, "expected_away_goals": 1.1,
                "over_1_5": 78, "over_2_5": 56, "over_3_5": 34,
                "over_4_5": 17, "btts_yes": 52,
            },
        }
        formatted = format_top_match_opinion(analysis, model_pick_code="П1")
        self.assertIn("РАСХОЖДЕНИЕ", formatted)
        self.assertIn("ТБ 2.5 56.0%", formatted)
        parsed = parse_llm_probabilities(formatted)
        self.assertEqual(parsed, {"H": 0.30, "D": 0.45, "A": 0.25})

    def test_fractional_market_probabilities_are_converted_on_receipt_and_for_saved_cards(self):
        from llm.deep_analysis import _normalize_analysis, saved_top_match_opinion

        dossier = build_match_dossier(make_card())
        raw = {
            "fixture_id": dossier["fixture_id"],
            "independent_pick": "П1",
            "probabilities": {"П1": 58, "X": 27, "П2": 15},
            "goal_markets": {
                "expected_home_goals": 1.5, "expected_away_goals": 1.7,
                "over_1_5": 0.83, "over_2_5": 0.6, "over_3_5": 0.3,
                "over_4_5": 0.1, "btts_yes": 0.5,
            },
            "corner_markets": {
                "expected_home_corners": 5, "expected_away_corners": 4,
                "over_8_5": 60, "over_9_5": 30, "over_10_5": 5, "over_11_5": 0.3,
            },
        }
        normalized = _normalize_analysis(raw, {dossier["fixture_id"]: dossier})
        self.assertEqual(normalized["goal_markets"]["over_1_5"], 83)
        self.assertEqual(normalized["goal_markets"]["expected_home_goals"], 1.5)
        self.assertEqual(normalized["corner_markets"], raw["corner_markets"])

        for analysis in (raw, normalized):
            with self.subTest(normalized=analysis is normalized):
                opinion = saved_top_match_opinion({
                    "deep_analysis": analysis, "ai_crosscheck": {"main_pick": "П2"},
                    "llm_opinion": "ТБ 1.5 0.8%",
                })
                self.assertIn("ТБ 1.5 83.0%", opinion)
                self.assertIn("ТБ 11.5 0.3%", opinion)
                self.assertIn("П1 58.0%", opinion)
                self.assertIn("независимый ИИ — П1, основная модель — П2", opinion)


if __name__ == "__main__":
    unittest.main()
