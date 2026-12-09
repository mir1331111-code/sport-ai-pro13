import unittest

from data.sstats import _sstats_parse_markets


def bookmaker(name, market_name, home, draw, away):
    return {
        "bookmakerName": name,
        "odds": [{
            "marketName": market_name,
            "odds": [
                {"name": "Home", "value": str(home)},
                {"name": "Draw", "value": str(draw)},
                {"name": "Away", "value": str(away)},
            ],
        }],
    }


class SStatsMarketParserTests(unittest.TestCase):
    def test_uses_one_complete_bookmaker_line_not_best_prices_mixed_across_books(self):
        parsed = _sstats_parse_markets([
            bookmaker("Book A", "Match Result", 2.10, 3.50, 3.80),
            bookmaker("Book B", "Match Result", 2.30, 3.10, 3.50),
        ])
        # Book A has the lower overround and is selected as a coherent line.
        self.assertEqual(
            (parsed.get("П1"), parsed.get("X"), parsed.get("П2")),
            (2.10, 3.50, 3.80),
        )
        self.assertEqual(
            parsed["bookmaker_by_pick"],
            {"П1": "Book A", "X": "Book A", "П2": "Book A"},
        )
        self.assertEqual(parsed["one_x_two_diagnostics"]["status"], "confirmed")

    def test_requires_an_intact_unambiguous_market_row_per_bookmaker(self):
        combined_only = {"bookmakerName": "Split Book", "odds": [
            {"marketName": "1X2", "odds": [{"name": "Home", "value": 2.0}, {"name": "Draw", "value": 3.4}]},
            {"marketName": "Full Time Result", "odds": [{"name": "Away", "value": 4.0}]},
        ]}
        parsed = _sstats_parse_markets([
            combined_only, bookmaker("Book A", "1X2", 2.10, 3.50, 3.80),
            bookmaker("book a", "Full Time Result", 2.10, 3.50, 3.80),
            bookmaker("Book B", "1X2", 2.05, 3.55, 3.75),
            bookmaker(" BOOK B ", "Full Time Result", 1.95, 3.60, 3.80),
        ])
        self.assertEqual(parsed["bookmaker_by_pick"]["П1"], "Book A")
        self.assertEqual(parsed["one_x_two_diagnostics"]["complete_lines"], [{
            "bookmaker": "Book A", "quotes": {"П1": 2.10, "X": 3.50, "П2": 3.80},
        }])

    def test_reports_partial_1x2_outcomes_without_publishing_a_market_line(self):
        parsed = _sstats_parse_markets([{
            "bookmakerName": "Book A",
            "odds": [{
                "marketName": "Match Result",
                "odds": [
                    {"name": "Home", "value": "2.10"},
                    {"name": "Draw", "value": "3.40"},
                ],
            }],
        }])
        self.assertNotIn("П1", parsed)
        self.assertNotIn("X", parsed)
        self.assertNotIn("П2", parsed)
        diagnostic = parsed["one_x_two_diagnostics"]
        self.assertEqual(diagnostic["status"], "partial")
        self.assertEqual(diagnostic["quotes_by_bookmaker"][0]["missing_outcomes"], ["П2"])

    def test_reports_invalid_or_anonymous_complete_1x2_lines(self):
        invalid = _sstats_parse_markets([
            bookmaker("Bad Book", "Match Result", 8.25, 15.00, 7.60),
        ])
        self.assertEqual(invalid["one_x_two_diagnostics"]["status"], "invalid_overround")

        anonymous = _sstats_parse_markets([{
            "odds": [{
                "marketName": "Match Result",
                "odds": [
                    {"name": "Home", "value": "2.10"},
                    {"name": "Draw", "value": "3.40"},
                    {"name": "Away", "value": "3.60"},
                ],
            }],
        }])
        self.assertEqual(anonymous["one_x_two_diagnostics"]["status"], "unverified_bookmaker")
        self.assertNotIn("П1", anonymous)

    def test_reports_missing_1x2_market_explicitly(self):
        parsed = _sstats_parse_markets([])
        self.assertEqual(parsed["one_x_two_diagnostics"]["status"], "missing")

    def test_rejects_ambiguous_winner_and_first_half_markets(self):
        parsed = _sstats_parse_markets([
            bookmaker("Book A", "Winner", 2.10, 3.50, 3.80),
            bookmaker("Book B", "1st Half Match Winner", 2.10, 3.50, 3.80),
        ])
        self.assertNotIn("П1", parsed)
        self.assertNotIn("X", parsed)
        self.assertNotIn("П2", parsed)

    def test_rejects_implausible_1x2_line(self):
        parsed = _sstats_parse_markets([
            bookmaker("Book A", "Match Result", 8.25, 15.00, 7.60),
        ])
        self.assertNotIn("П1", parsed)
        self.assertNotIn("X", parsed)
        self.assertNotIn("П2", parsed)

    def test_rejects_extreme_total_price_outlier(self):
        def total_book(name, price):
            return {
                "bookmakerName": name,
                "odds": [{
                    "marketName": "Total Goals",
                    "odds": [{"name": "Over 2.5", "value": str(price)}],
                }],
            }

        parsed = _sstats_parse_markets([
            total_book("Book A", 1.55),
            total_book("Book B", 1.62),
            total_book("Book C", 1.58),
            total_book("Bad feed", 10.25),
        ])
        self.assertEqual(parsed["total_market_odds"]["ТБ 2.5"], 1.62)
        self.assertNotEqual(parsed["total_market_odds"]["ТБ 2.5"], 10.25)

    def test_bookmaker_name_case_and_spacing_do_not_count_as_two_books(self):
        parsed = _sstats_parse_markets([
            {
                "bookmakerName": "Book A",
                "odds": [{
                    "marketName": "Total Goals",
                    "odds": [{"name": "Over 2.5", "value": "1.85"}],
                }],
            },
            {
                "bookmakerName": "  book   a  ",
                "odds": [{
                    "marketName": "Total Goals",
                    "odds": [{"name": "Over 2.5", "value": "1.90"}],
                }],
            },
        ])
        self.assertEqual(parsed["total_market_book_count"]["ТБ 2.5"], 0)
        self.assertFalse(parsed["total_market_confirmed"]["ТБ 2.5"])

    def test_anonymous_total_quote_cannot_override_named_book_price(self):
        parsed = _sstats_parse_markets([
            {
                "bookmakerName": "Named Book",
                "odds": [{
                    "marketName": "Total Goals",
                    "odds": [{"name": "Over 2.5", "value": "2.00"}],
                }],
            },
            {
                "odds": [{
                    "marketName": "Total Goals",
                    "odds": [{"name": "Over 2.5", "value": "2.40"}],
                }],
            },
        ])
        self.assertEqual(parsed["total_market_odds"]["ТБ 2.5"], 2.00)
        self.assertEqual(parsed["bookmaker_by_pick"]["ТБ 2.5"], "Named Book")
        self.assertEqual(parsed["total_market_book_count"]["ТБ 2.5"], 0)
        self.assertFalse(parsed["total_market_confirmed"]["ТБ 2.5"])

    def test_flat_market_rows_keep_inline_bookmaker_names(self):
        parsed = _sstats_parse_markets([
            {
                "marketId": 99, "marketName": "Total Goals",
                "bookmakerName": "Book A",
                "odds": [{"name": "Over 2.5", "value": "1.85"}],
            },
            {
                "marketId": 99, "marketName": "Total Goals",
                "bookmakerName": "Book B",
                "odds": [{"name": "Over 2.5", "value": "1.90"}],
            },
        ])
        self.assertEqual(parsed["total_market_book_count"]["ТБ 2.5"], 0)
        self.assertFalse(parsed["total_market_confirmed"]["ТБ 2.5"])

    def test_falls_back_to_odd_field_when_value_is_null(self):
        parsed = _sstats_parse_markets([
            {
                "bookmakerName": "Book A",
                "odds": [{
                    "marketName": "Total Goals",
                    "odds": [{"name": "Over 2.5", "value": None, "odd": "1.85"}],
                }],
            },
        ])
        self.assertEqual(parsed["total_market_odds"]["ТБ 2.5"], 1.85)

    def test_two_named_books_confirm_total_quote(self):
        parsed = _sstats_parse_markets([
            {
                "bookmakerName": "Book A",
                "odds": [{
                    "marketName": "Total Goals",
                    "odds": [
                        {"name": "Over 2.5", "value": "1.85"},
                        {"name": "Under 2.5", "value": "1.95"},
                    ],
                }],
            },
            {
                "bookmakerName": "Book B",
                "odds": [{
                    "marketName": "Total Goals",
                    "odds": [
                        {"name": "Over 2.5", "value": "1.90"},
                        {"name": "Under 2.5", "value": "1.90"},
                    ],
                }],
            },
        ])
        self.assertEqual(parsed["total_market_book_count"]["ТБ 2.5"], 2)
        self.assertTrue(parsed["total_market_confirmed"]["ТБ 2.5"])


        self.assertEqual(
            parsed["bookmaker_by_pick"]["ТБ 2.5"],
            parsed["bookmaker_by_pick"]["ТМ 2.5"],
        )
    def test_does_not_publish_extreme_total_longshot(self):
        parsed = _sstats_parse_markets([{
            "bookmakerName": "Bad feed",
            "odds": [{
                "marketName": "Total Goals",
                "odds": [{"name": "Over 4.5", "value": "41.00"}],
            }],
        }])
        self.assertNotIn("ТБ 4.5", parsed["total_market_odds"])


    def test_rejects_total_from_asian_handicap_market(self):
        parsed = _sstats_parse_markets([{
            "bookmakerName": "Book A",
            "odds": [{
                "marketName": "Asian Handicap Goals",
                "odds": [{"name": "Over 3.5", "value": "8.00"}],
            }],
        }, {
            "bookmakerName": "Book B",
            "odds": [{
                "marketName": "Asian Handicap Goals",
                "odds": [{"name": "Over 3.5", "value": "7.80"}],
            }],
        }])
        self.assertNotIn("ТБ 3.5", parsed["total_market_odds"])

    def test_rejects_total_from_first_half_market(self):
        parsed = _sstats_parse_markets([{
            "bookmakerName": "Book A",
            "odds": [{
                "marketName": "1st Half Total Goals",
                "odds": [{"name": "Over 1.5", "value": "2.00"}],
            }],
        }, {
            "bookmakerName": "Book B",
            "odds": [{
                "marketName": "1st Half Total Goals",
                "odds": [{"name": "Over 1.5", "value": "2.10"}],
            }],
        }])
        self.assertNotIn("ТБ 1.5", parsed["total_market_odds"])

    def test_keeps_single_named_book_total_as_unconfirmed_quote(self):
        parsed = _sstats_parse_markets([{
            "bookmakerName": "Only Book",
            "odds": [{
                "marketName": "Total Goals",
                "odds": [{"name": "Over 3.5", "value": "2.05"}],
            }],
        }])
        self.assertEqual(parsed["total_market_odds"]["ТБ 3.5"], 2.05)
        # A one-sided total quote has no complete same-book pair.
        self.assertEqual(parsed["total_market_book_count"]["ТБ 3.5"], 0)
        self.assertFalse(parsed["total_market_confirmed"]["ТБ 3.5"])

    def test_allows_explicit_full_time_result_alias(self):
        parsed = _sstats_parse_markets([
            bookmaker("Book A", "Full Time Result", 2.10, 3.50, 3.80),
        ])
        self.assertEqual(parsed.get("П1"), 2.10)
        self.assertEqual(parsed.get("X"), 3.50)
        self.assertEqual(parsed.get("П2"), 3.80)


    def test_accepts_explicit_goals_over_under_market_alias(self):
        def total_book(name, price):
            return {
                "bookmakerName": name,
                "odds": [{
                    "marketName": "Goals Over/Under",
                    "odds": [{"name": "Over 2.5", "value": str(price)}],
                }],
            }

        parsed = _sstats_parse_markets([
            total_book("Book A", 1.85),
            total_book("Book B", 1.90),
        ])
        self.assertEqual(parsed["total_market_odds"]["ТБ 2.5"], 1.90)

    def test_goals_over_under_alias_does_not_accept_period_or_handicap(self):
        for market_name in ("1st Half Goals Over/Under", "Asian Handicap Goals Over/Under"):
            parsed = _sstats_parse_markets([
                {"bookmakerName": "Book A", "odds": [{
                    "marketName": market_name,
                    "odds": [{"name": "Over 2.5", "value": "1.85"}],
                }]},
                {"bookmakerName": "Book B", "odds": [{
                    "marketName": market_name,
                    "odds": [{"name": "Over 2.5", "value": "1.90"}],
                }]},
            ])
            self.assertNotIn("ТБ 2.5", parsed["total_market_odds"])


    def test_accepts_standard_total_market_name_and_rejects_team_total(self):
        def total_book(name, market_name, price):
            return {
                "bookmakerName": name,
                "odds": [{
                    "marketName": market_name,
                    "odds": [{"name": "Over 0.5", "value": str(price)}],
                }],
            }

        parsed = _sstats_parse_markets([
            total_book("Book A", "Total", 1.08),
            total_book("Book B", "Total", 1.09),
        ])
        self.assertEqual(parsed["total_market_odds"]["ТБ 0.5"], 1.09)

        team_total = _sstats_parse_markets([
            total_book("Book A", "Home Team Total", 1.08),
            total_book("Book B", "Home Team Total", 1.09),
        ])
        self.assertNotIn("ТБ 0.5", team_total["total_market_odds"])


    def test_reads_structured_line_when_market_and_outcome_are_generic(self):
        def total_book(name, line):
            return {
                "bookmakerName": name,
                "odds": [{
                    "marketName": "Total",
                    "odds": [
                        {"name": "Over", "point": line, "value": "1.85"},
                        {"name": "Under", "point": line, "value": "1.95"},
                    ],
                }],
            }

        parsed = _sstats_parse_markets([
            total_book("Book A", 2.5),
            total_book("Book B", 2.5),
        ])
        self.assertEqual(parsed["total_market_odds"]["ТБ 2.5"], 1.85)
        self.assertEqual(parsed["total_market_odds"]["ТМ 2.5"], 1.95)

    def test_accepts_reversed_and_russian_total_outcome_labels(self):
        def total_book(name):
            return {
                "bookmakerName": name,
                "odds": [{
                    "marketName": "Total Goals",
                    "odds": [
                        {"name": "2.5 Over", "value": "1.85"},
                        {"name": "2.5 Under", "value": "1.95"},
                        {"name": "ТБ 3.5", "value": "2.20"},
                        {"name": "ТМ 3.5", "value": "1.65"},
                    ],
                }],
            }

        parsed = _sstats_parse_markets([
            total_book("Book A"),
            total_book("Book B"),
        ])
        self.assertEqual(parsed["total_market_odds"]["ТБ 2.5"], 1.85)
        self.assertEqual(parsed["total_market_odds"]["ТМ 2.5"], 1.95)
        self.assertEqual(parsed["total_market_odds"]["ТБ 3.5"], 2.20)
        self.assertEqual(parsed["total_market_odds"]["ТМ 3.5"], 1.65)

    def test_two_way_prices_never_mix_best_over_and_under_from_different_books(self):
        parsed = _sstats_parse_markets([
            {
                "bookmakerName": "Book A",
                "odds": [{
                    "marketName": "Total Goals",
                    "odds": [
                        {"name": "Over 2.5", "value": "1.95"},
                        {"name": "Under 2.5", "value": "1.75"},
                    ],
                }],
            },
            {
                "bookmakerName": "Book B",
                "odds": [{
                    "marketName": "Total Goals",
                    "odds": [
                        {"name": "Over 2.5", "value": "1.80"},
                        {"name": "Under 2.5", "value": "1.95"},
                    ],
                }],
            },
        ])
        # Book A has the highest Over, but Book B has the lowest overround.
        self.assertEqual(parsed["total_market_odds"]["ТБ 2.5"], 1.80)
        self.assertEqual(parsed["total_market_odds"]["ТМ 2.5"], 1.95)
        self.assertEqual(parsed["bookmaker_by_pick"]["ТБ 2.5"], "Book B")
        self.assertEqual(parsed["bookmaker_by_pick"]["ТМ 2.5"], "Book B")
        self.assertEqual(parsed["total_market_book_count"]["ТБ 2.5"], 2)
        self.assertTrue(parsed["total_market_confirmed"]["ТБ 2.5"])

    def test_btts_and_stat_pairs_keep_one_bookmaker(self):
        parsed = _sstats_parse_markets([
            {
                "bookmakerName": "Book A",
                "odds": [
                    {"marketName": "Both Teams to Score", "odds": [
                        {"name": "Yes", "value": "1.90"},
                        {"name": "No", "value": "1.90"},
                    ]},
                    {"marketName": "Total Corners", "odds": [
                        {"name": "Over 9.5", "value": "1.95"},
                        {"name": "Under 9.5", "value": "1.75"},
                    ]},
                ],
            },
            {
                "bookmakerName": "Book B",
                "odds": [
                    {"marketName": "Both Teams to Score", "odds": [
                        {"name": "Yes", "value": "1.85"},
                        {"name": "No", "value": "2.00"},
                    ]},
                    {"marketName": "Total Corners", "odds": [
                        {"name": "Over 9.5", "value": "1.80"},
                        {"name": "Under 9.5", "value": "1.95"},
                    ]},
                ],
            },
        ])
        self.assertEqual(
            parsed["bookmaker_by_pick"]["BTTS Да"],
            parsed["bookmaker_by_pick"]["BTTS Нет"],
        )
        self.assertEqual(parsed["bookmaker_by_pick"]["Угл ТБ 9.5"], "Book B")
        self.assertEqual(parsed["bookmaker_by_pick"]["Угл ТМ 9.5"], "Book B")

    def test_structured_line_does_not_allow_handicap_market_into_totals(self):
        parsed = _sstats_parse_markets([
            {"bookmakerName": "Book A", "odds": [{
                "marketName": "Asian Handicap Goals",
                "odds": [{"name": "Over", "point": 2.5, "value": "1.85"}],
            }]},
            {"bookmakerName": "Book B", "odds": [{
                "marketName": "Asian Handicap Goals",
                "odds": [{"name": "Over", "point": 2.5, "value": "1.90"}],
            }]},
        ])
        self.assertNotIn("ТБ 2.5", parsed["total_market_odds"])

if __name__ == "__main__":
    unittest.main()
