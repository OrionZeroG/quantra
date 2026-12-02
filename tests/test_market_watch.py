from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from sports_edge_engine.adapters.the_odds_api import OddsApiMarketOutcome
from sports_edge_engine.market_watch import build_market_consensus_callouts, render_market_watch_discord
from sports_edge_engine.odds import MarketOutcome


def row(*, book: str, odds: int, fair: float, start: datetime) -> OddsApiMarketOutcome:
    return OddsApiMarketOutcome(
        outcome=MarketOutcome(
            event_id="evt-1",
            sport="NBA",
            market="moneyline",
            selection="Boston Celtics",
            american_odds=odds,
            model_prob=fair,
        ),
        bookmaker_key=book,
        bookmaker_title=book.title(),
        commence_time=start.isoformat().replace("+00:00", "Z"),
        home_team="Boston Celtics",
        away_team="New York Knicks",
        provider_market_key="h2h",
    )


class MarketConsensusWatchTests(unittest.TestCase):
    def test_uses_other_books_consensus_and_best_price(self):
        now = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
        rows = [
            row(book="draftkings", odds=125, fair=0.455, start=now + timedelta(hours=3)),
            row(book="fanduel", odds=105, fair=0.490, start=now + timedelta(hours=3)),
            row(book="betmgm", odds=100, fair=0.500, start=now + timedelta(hours=3)),
            row(book="caesars", odds=-105, fair=0.510, start=now + timedelta(hours=3)),
        ]

        calls = build_market_consensus_callouts(
            rows,
            sport_key="basketball_nba",
            now=now,
            min_books=3,
            min_edge=0.03,
            min_ev=0.05,
        )

        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(call.bookmaker, "Draftkings")
        self.assertEqual(call.american_odds, 125)
        self.assertAlmostEqual(call.consensus_probability, 0.50, places=6)
        self.assertGreater(call.ev_per_unit, 0.12)
        self.assertEqual(call.label, "market-consensus watch")

    def test_requires_independent_peer_books_and_future_start(self):
        now = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
        too_few = [
            row(book="draftkings", odds=125, fair=0.455, start=now + timedelta(hours=3)),
            row(book="fanduel", odds=-110, fair=0.53, start=now + timedelta(hours=3)),
        ]
        self.assertEqual(
            build_market_consensus_callouts(too_few, sport_key="basketball_nba", now=now, min_books=3),
            [],
        )

        started = [
            row(book="draftkings", odds=125, fair=0.455, start=now - timedelta(minutes=1)),
            row(book="fanduel", odds=105, fair=0.490, start=now - timedelta(minutes=1)),
            row(book="betmgm", odds=100, fair=0.500, start=now - timedelta(minutes=1)),
            row(book="caesars", odds=-105, fair=0.510, start=now - timedelta(minutes=1)),
        ]
        self.assertEqual(
            build_market_consensus_callouts(started, sport_key="basketball_nba", now=now, min_books=3),
            [],
        )

    def test_discord_copy_is_honestly_labeled_and_signed(self):
        now = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
        rows = [
            row(book="draftkings", odds=125, fair=0.455, start=now + timedelta(hours=3)),
            row(book="fanduel", odds=105, fair=0.490, start=now + timedelta(hours=3)),
            row(book="betmgm", odds=100, fair=0.500, start=now + timedelta(hours=3)),
            row(book="caesars", odds=-105, fair=0.510, start=now + timedelta(hours=3)),
        ]
        calls = build_market_consensus_callouts(rows, sport_key="basketball_nba", now=now, min_edge=0.03, min_ev=0.05)
        text = render_market_watch_discord(calls, report_date="2026-12-01")
        self.assertIn("Market-Consensus Watch", text)
        self.assertIn("not an independent predictive model", text)
        self.assertIn("Boston Celtics +125", text)
        self.assertTrue(text.endswith("- Atlas ⚡"))
        self.assertLessEqual(len(text), 2000)


if __name__ == "__main__":
    unittest.main()
