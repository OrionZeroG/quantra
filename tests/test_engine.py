import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from typing import Any, cast

from sports_edge_engine.adapters.http import AdapterError, _redact_url
from sports_edge_engine.adapters.kalshi import KalshiMarketData
from sports_edge_engine.adapters.mlb_statsapi import MlbGame
from sports_edge_engine.adapters.the_odds_api import OddsApiMarketOutcome, TheOddsApi, normalize_odds_api_payload
from sports_edge_engine.backtest import render_walk_forward, run_backtest, run_walk_forward
from sports_edge_engine.bankroll import BankrollPolicy, kelly_fraction
from sports_edge_engine.edges import best_price_per_selection, filter_positive_edges, join_model_probabilities, load_model_probabilities
from sports_edge_engine.daily_live import build_daily_live_slate, render_daily_live_markdown, render_world_cup_live_markdown
from sports_edge_engine.discord import DISCORD_CONTENT_LIMIT, post_discord_webhook, render_discord_summary
from sports_edge_engine.learning import odds_range, render_paper_learning_report, soccer_selection_type, summarize_learning_buckets
from sports_edge_engine.cli import demo_outcomes, main, records_from_outcomes
from sports_edge_engine.mlb import PitcherProfile, StrikeoutProp, sample_mlb_card, strikeout_outcomes
from sports_edge_engine.model_probabilities import (
    MlbGameContext,
    build_mlb_moneyline_model_probability_records,
    build_soccer_model_probability_records,
    parse_mlb_context_adjustments,
    parse_mlb_standings_ratings,
    write_model_probabilities,
)
from sports_edge_engine.odds import MarketOutcome, american_to_decimal, american_to_implied_prob, no_vig_probabilities
from sports_edge_engine.risk import RiskPolicy, apply_exposure_caps
from sports_edge_engine.settlement import apply_closing_line_snapshot, apply_results, load_results_csv, mlb_results_from_final_games, soccer_results_from_scores
from sports_edge_engine.soccer_calibration import calibrate_total_market, total_market_decision
from sports_edge_engine.storage import BetRecord, JsonStore, PaperPickStore, calculate_clv_prob, settle_profit, utc_now_iso, with_closing_line
from sports_edge_engine.adapters.mlb_statsapi import MlbGame
from soccer_edge.data import RatingDataError, load_ratings, load_world_cup_ratings
from soccer_edge.engine import analyze_fixture
from soccer_edge.data import FixtureOdds
from soccer_edge.ratings import TeamRating, project_lambdas


class HttpAdapterSafetyTests(unittest.TestCase):
    def test_redact_url_hides_api_key_like_query_params(self):
        redacted = _redact_url("https://example.test/path?apiKey=secret123&token=abc&regions=us")
        self.assertIn("apiKey=%5BREDACTED%5D", redacted)
        self.assertIn("token=%5BREDACTED%5D", redacted)
        self.assertIn("regions=us", redacted)
        self.assertNotIn("secret123", redacted)
        self.assertNotIn("token=abc", redacted)


class OddsTests(unittest.TestCase):
    def test_american_odds_conversion(self):
        self.assertAlmostEqual(american_to_decimal(150), 2.5)
        self.assertAlmostEqual(american_to_decimal(-120), 1.8333333333)
        self.assertAlmostEqual(american_to_implied_prob(150), 0.4)
        self.assertAlmostEqual(american_to_implied_prob(-120), 120 / 220)

    def test_no_vig_two_way_and_three_way(self):
        probs = no_vig_probabilities([-110, -110])
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertAlmostEqual(probs[0], 0.5)
        soccer = no_vig_probabilities([110, 260, 250])
        self.assertAlmostEqual(sum(soccer), 1.0)
        self.assertEqual(len(soccer), 3)

    def test_edge_and_ev(self):
        o = MarketOutcome("e1", "MLB", "moneyline", "A", 150, 0.45)
        self.assertAlmostEqual(o.edge_vs_implied, 0.05)
        self.assertAlmostEqual(o.expected_value_per_unit, 0.125)


class BankrollRiskTests(unittest.TestCase):
    def test_kelly_and_fractional_policy(self):
        self.assertAlmostEqual(kelly_fraction(2.5, 0.45), 0.0833333333)
        policy = BankrollPolicy(bankroll=1000, kelly_multiplier=0.25, max_bet_fraction=0.02)
        stake = policy.stake_for(2.5, 0.45, 0.125)
        self.assertEqual(stake, 20.0)  # capped below 25% Kelly recommendation

    def test_exposure_caps_reduce_stakes(self):
        outcomes = [
            (MarketOutcome("e1", "MLB", "moneyline", "A", 150, 0.45), 50.0),
            (MarketOutcome("e2", "MLB", "moneyline", "B", 120, 0.50), 50.0),
        ]
        capped = apply_exposure_caps(outcomes, 1000, RiskPolicy(daily_exposure_cap_fraction=0.06, per_sport_cap_fraction=0.05))
        self.assertLessEqual(sum(stake for _, stake, _ in capped), 50.0)


class StorageCliTests(unittest.TestCase):
    def test_json_store_and_settlement(self):
        with tempfile.TemporaryDirectory() as d:
            record = BetRecord(
                id="r1", created_at=utc_now_iso(), event_id="e", sport="MLB", market="moneyline",
                selection="A", american_odds=100, decimal_odds=2.0, model_prob=0.55,
                implied_prob=0.5, edge_vs_implied=0.05, ev_per_unit=0.1, stake=10.0,
            )
            store = JsonStore(Path(d) / "bets.json")
            store.append_bet(record)
            self.assertEqual(len(store.load()), 1)
            self.assertEqual(settle_profit(10, 2.0, "won"), 10.0)
            self.assertEqual(settle_profit(10, 2.0, "lost"), -10.0)

    def test_clv_helpers(self):
        record = BetRecord(
            id="r1", created_at=utc_now_iso(), event_id="e", sport="MLB", market="moneyline",
            selection="A", american_odds=-120, decimal_odds=1.833333, model_prob=0.58,
            implied_prob=0.545455, edge_vs_implied=0.034545, ev_per_unit=0.063333, stake=10.0,
        )
        updated = with_closing_line(record, -145)
        self.assertGreater(calculate_clv_prob(-120, -145), 0)
        self.assertEqual(updated.clv_notes, "positive_clv")
        self.assertIsNotNone(updated.closing_implied_prob)

    def test_cli_record_generation(self):
        records = records_from_outcomes([MarketOutcome("e", "Soccer", "1X2", "Home", 110, 0.50)], 1000)
        self.assertEqual(len(records), 1)
        self.assertGreater(records[0].stake, 0)
        self.assertIn("analysis_only", records[0].notes)

    def test_paper_pick_store_tracks_extended_schema_and_settlement_clv(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "paper_picks.csv"
            store = PaperPickStore(path)
            record = BetRecord(
                id="p1", created_at=utc_now_iso(), event_id="evt", sport="MLB", market="moneyline",
                selection="Dodgers", american_odds=-120, decimal_odds=1.833333, model_prob=0.61,
                implied_prob=0.545455, edge_vs_implied=0.064545, ev_per_unit=0.118333, stake=3.0,
                label="model-backed +EV pick", source="unit-test", confidence="medium", bookmaker="DraftKings",
            )
            store.append(record)

            settled = store.settle("p1", result="won", closing_american_odds=-150)
            rows = store.load()

        self.assertEqual(len(rows), 1)
        self.assertEqual(settled.status, "won")
        self.assertEqual(settled.result, "won")
        self.assertEqual(settled.profit, 2.5)
        self.assertGreater(settled.clv_prob or 0, 0)
        self.assertEqual(rows[0].label, "model-backed +EV pick")
        self.assertEqual(rows[0].bookmaker, "DraftKings")

    def test_paper_pick_store_loads_legacy_csv_rows(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "paper_picks.csv"
            path.write_text(
                "created_at,event_id,sport,market,selection,american_odds,model_prob,stake,status,notes\n"
                "2026-06-19T00:56:22+00:00,legacy1,Soccer,totals,Under 2.5,-130,,3.00,won,legacy note\n",
                encoding="utf-8",
            )
            rows = PaperPickStore(path).load()

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].id, "legacy1:totals:Under 2.5")
        self.assertEqual(rows[0].label, "paper pick")
        self.assertEqual(rows[0].status, "won")
        self.assertEqual(rows[0].profit, 2.31)

    def test_cli_paper_add_settle_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "paper_picks.csv"
            rc = main([
                "paper-add", "--paper-path", str(path), "--event-id", "evt", "--sport", "MLB",
                "--market", "moneyline", "--selection", "Dodgers", "--odds", "-120",
                "--model-prob", "0.61", "--stake", "3", "--label", "model-backed +EV pick",
                "--source", "manual", "--confidence", "high", "--bookmaker", "FanDuel",
            ])
            self.assertEqual(rc, 0)
            pick_id = PaperPickStore(path).load()[0].id
            rc = main(["paper-settle", "--paper-path", str(path), "--id", pick_id, "--result", "lost", "--closing-odds", "-105"])
            self.assertEqual(rc, 0)
            rc = main(["paper-report", "--paper-path", str(path)])
            self.assertEqual(rc, 0)
            rows = PaperPickStore(path).load()

        self.assertEqual(rows[0].status, "lost")
        self.assertEqual(rows[0].profit, -3.0)
        self.assertLess(rows[0].clv_prob or 0, 0)

    def test_paper_learning_report_buckets_results_and_small_samples(self):
        rows = [
            BetRecord(
                id="mlb1", created_at=utc_now_iso(), event_id="e1", sport="MLB", market="moneyline",
                selection="Dodgers", american_odds=-140, decimal_odds=1.714286, model_prob=0.62,
                implied_prob=0.583333, edge_vs_implied=0.036667, ev_per_unit=0.062857, stake=3.0,
                label="model-backed +EV pick", confidence="high", bookmaker="DraftKings",
                clv_prob=0.025, status="won", result="won", profit=2.14, result_profit=2.14,
            ),
            BetRecord(
                id="soc1", created_at=utc_now_iso(), event_id="e2", sport="Soccer", market="h2h",
                selection="Draw", american_odds=320, decimal_odds=4.2, model_prob=0.28,
                implied_prob=0.238095, edge_vs_implied=0.041905, ev_per_unit=0.176, stake=3.0,
                label="market lean", confidence="low", bookmaker="FanDuel",
                clv_prob=-0.01, status="lost", result="lost", profit=-3.0, result_profit=-3.0,
            ),
            BetRecord(
                id="soc2", created_at=utc_now_iso(), event_id="e3", sport="Soccer", market="btts",
                selection="Yes", american_odds=115, decimal_odds=2.15, model_prob=0.50,
                implied_prob=0.465116, edge_vs_implied=0.034884, ev_per_unit=0.075, stake=3.0,
                label="model-backed +EV pick", confidence="medium", bookmaker="DraftKings",
                status="open",
            ),
        ]

        report = render_paper_learning_report(rows, small_sample=3)
        odds_buckets = summarize_learning_buckets(rows, odds_range, small_sample=3)

        self.assertIn("Bucketed Paper Learning Report", report)
        self.assertIn("By soccer selection type", report)
        self.assertIn("Draw: 1 picks, 1 settled", report)
        self.assertIn("BTTS: 1 picks, 0 settled", report)
        self.assertIn("Big dog (+250 to +499): 1 picks, 1 settled", report)
        self.assertIn("⚠ small sample (<3)", report)
        self.assertIn("profit $-3.00", report)
        self.assertTrue(any(bucket.name == "Favorite (< -120)" for bucket in odds_buckets))
        self.assertEqual(soccer_selection_type(rows[1]), "Draw")

    def test_cli_paper_learn_report_reads_local_csv_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "paper_picks.csv"
            store = PaperPickStore(path)
            store.append(BetRecord(
                id="p1", created_at=utc_now_iso(), event_id="evt", sport="Soccer", market="totals",
                selection="Under 2.5", american_odds=-110, decimal_odds=1.909091, model_prob=0.55,
                implied_prob=0.52381, edge_vs_implied=0.02619, ev_per_unit=0.05, stake=3.0,
                confidence="medium", bookmaker="DraftKings", status="push", result="push",
            ))
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main(["paper-learn-report", "--paper-path", str(path), "--small-sample", "2"])

        self.assertEqual(rc, 0)
        rendered = out.getvalue()
        self.assertIn("By sport", rendered)
        self.assertIn("Total: 1 picks", rendered)
        self.assertIn("Analysis only. No bets placed.", rendered)

    def test_closing_line_snapshot_updates_matching_open_picks(self):
        record = BetRecord(
            id="p1", created_at=utc_now_iso(), event_id="evt1", sport="MLB", market="moneyline",
            selection="Dodgers", american_odds=-120, decimal_odds=1.833333, model_prob=0.61,
            implied_prob=0.545455, edge_vs_implied=0.064545, ev_per_unit=0.118333, stake=3.0,
            label="model-backed +EV pick", bookmaker="DraftKings",
        )
        live = [
            OddsApiMarketOutcome(MarketOutcome("evt1", "MLB", "moneyline", "Dodgers", -150, 0.60), "dk", "DraftKings"),
            OddsApiMarketOutcome(MarketOutcome("evt1", "MLB", "moneyline", "Mets", 130, 0.40), "dk", "DraftKings"),
        ]
        updated, changed = apply_closing_line_snapshot([record], live)
        self.assertEqual(changed, 1)
        self.assertEqual(updated[0].closing_american_odds, -150)
        self.assertGreater(updated[0].clv_prob or 0, 0)
        self.assertEqual(updated[0].status, "open")

    def test_apply_results_settles_matching_picks_and_keeps_unmatched_open(self):
        records = [
            BetRecord(
                id="p1", created_at=utc_now_iso(), event_id="evt1", sport="MLB", market="moneyline",
                selection="Dodgers", american_odds=-120, decimal_odds=1.833333, model_prob=0.61,
                implied_prob=0.545455, edge_vs_implied=0.064545, ev_per_unit=0.118333, stake=3.0,
            ),
            BetRecord(
                id="p2", created_at=utc_now_iso(), event_id="evt2", sport="MLB", market="moneyline",
                selection="Mets", american_odds=130, decimal_odds=2.3, model_prob=0.45,
                implied_prob=0.434783, edge_vs_implied=0.015217, ev_per_unit=0.035, stake=3.0,
            ),
        ]
        updated, settled = apply_results(records, {("evt1", "moneyline", "Dodgers"): "won"})
        self.assertEqual(settled, 1)
        self.assertEqual(updated[0].status, "won")
        self.assertEqual(updated[0].profit, 2.5)
        self.assertEqual(updated[1].status, "open")

    def test_load_results_csv(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.csv"
            path.write_text("event_id,market,selection,result\nevt1,moneyline,Dodgers,won\n", encoding="utf-8")
            results = load_results_csv(path)
        self.assertEqual(results[("evt1", "moneyline", "Dodgers")], "won")

    def test_mlb_results_from_final_games_maps_unique_team_final(self):
        records = [
            BetRecord(
                id="p1", created_at=utc_now_iso(), event_id="odds_evt", sport="MLB", market="moneyline",
                selection="Atlanta Braves", american_odds=159, decimal_odds=2.59, model_prob=0.53,
                implied_prob=0.3861, edge_vs_implied=0.142, ev_per_unit=0.36, stake=6.0,
            )
        ]
        games = [MlbGame(
            game_pk=1, date="2026-06-19", away_team="Milwaukee Brewers", home_team="Atlanta Braves",
            away_probable_pitcher=None, home_probable_pitcher=None, venue=None, status="Final",
            away_score=1, home_score=3, away_winner=False, home_winner=True,
        )]
        self.assertEqual(mlb_results_from_final_games(records, games)[("odds_evt", "moneyline", "Atlanta Braves")], "won")

    def test_soccer_results_from_scores_maps_draw_btts_and_totals(self):
        records = [
            BetRecord(
                id="draw", created_at=utc_now_iso(), event_id="wc1", sport="Soccer", market="moneyline",
                selection="Draw", american_odds=950, decimal_odds=10.5, model_prob=0.14,
                implied_prob=0.0952, edge_vs_implied=0.045, ev_per_unit=0.47, stake=3.73,
            ),
            BetRecord(
                id="btts", created_at=utc_now_iso(), event_id="wc1", sport="Soccer", market="both_teams_to_score",
                selection="Yes", american_odds=185, decimal_odds=2.85, model_prob=0.43,
                implied_prob=0.3509, edge_vs_implied=0.077, ev_per_unit=0.22, stake=6.0,
            ),
            BetRecord(
                id="under", created_at=utc_now_iso(), event_id="wc1", sport="Soccer", market="totals",
                selection="Under 2.5", american_odds=-130, decimal_odds=1.769231, model_prob=0.60,
                implied_prob=0.5652, edge_vs_implied=0.035, ev_per_unit=0.06, stake=3.0, point=2.5,
            ),
        ]
        scores = [{
            "id": "wc1", "completed": True, "home_team": "Spain", "away_team": "Saudi Arabia",
            "scores": [{"name": "Spain", "score": "1"}, {"name": "Saudi Arabia", "score": "1"}],
        }]
        results = soccer_results_from_scores(records, scores)
        self.assertEqual(results[("wc1", "moneyline", "Draw")], "won")
        self.assertEqual(results[("wc1", "both_teams_to_score", "Yes")], "won")
        self.assertEqual(results[("wc1", "totals", "Under 2.5")], "won")


class ModelIntegrationTests(unittest.TestCase):
    def test_mlb_sample_card_generates_moneyline_and_prop(self):
        outcomes, notes = sample_mlb_card()
        markets = {outcome.market for outcome in outcomes}
        self.assertIn("moneyline", markets)
        self.assertIn("pitcher_ks", markets)
        self.assertTrue(notes)

    def test_strikeout_projection_moves_over_probability_above_half(self):
        pitcher = PitcherProfile("Ace", "T", "RHP", k_rate=0.32, projected_innings=6.0)
        prop = StrikeoutProp("e", pitcher, "Opponent", opponent_k_rate_vs_hand=0.26, line=5.5, over_odds=-110, under_odds=-110)
        outcomes, ctx = strikeout_outcomes(prop)
        over = next(o for o in outcomes if "Over" in o.selection)
        self.assertGreater(over.model_prob, 0.55)
        projected_ks = cast(dict[str, Any], ctx)["projected_ks"]
        self.assertGreater(float(projected_ks), 6.0)

    def test_all_sports_demo_generates_records(self):
        outcomes, notes = demo_outcomes("all", "data")
        records = records_from_outcomes(outcomes, 1000)
        self.assertGreaterEqual(len(outcomes), 4)
        self.assertTrue(notes)
        self.assertTrue(records)


class ModelProbabilityGenerationTests(unittest.TestCase):
    def _mlb_row(self, event_id: str, selection: str, odds: int, home: str = "Los Angeles Dodgers", away: str = "New York Mets") -> OddsApiMarketOutcome:
        return OddsApiMarketOutcome(
            outcome=MarketOutcome(event_id, "MLB", "moneyline", selection, odds, 0.5),
            bookmaker_key="dk",
            bookmaker_title="DraftKings",
            commence_time="2099-06-19T23:10:00Z",
            home_team=home,
            away_team=away,
            provider_market_key="h2h",
        )

    def _soccer_row(
        self,
        event_id: str,
        market: str,
        selection: str,
        odds: int,
        *,
        home: str = "France",
        away: str = "Germany",
        point: float | None = None,
    ) -> OddsApiMarketOutcome:
        provider_market = "h2h" if market == "moneyline" else market
        return OddsApiMarketOutcome(
            outcome=MarketOutcome(event_id, "Soccer", market, selection, odds, 0.5),
            bookmaker_key="dk",
            bookmaker_title="DraftKings",
            commence_time="2099-06-19T20:00:00Z",
            home_team=home,
            away_team=away,
            point=point,
            provider_market_key=provider_market,
        )

    def test_mlb_standings_probability_records_are_not_no_vig_copies(self):
        standings = {
            "records": [{
                "teamRecords": [
                    {"team": {"name": "Los Angeles Dodgers"}, "wins": 50, "losses": 30, "winningPercentage": ".625", "runsScored": 410, "runsAllowed": 330},
                    {"team": {"name": "New York Mets"}, "wins": 38, "losses": 42, "winningPercentage": ".475", "runsScored": 360, "runsAllowed": 370},
                ]
            }]
        }
        ratings = parse_mlb_standings_ratings(standings)
        rows = [
            self._mlb_row("evt1", "New York Mets", 110),
            self._mlb_row("evt1", "Los Angeles Dodgers", -120),
        ]
        records = build_mlb_moneyline_model_probability_records(rows, ratings, min_games=20)

        self.assertEqual(len(records), 2)
        by_selection = {record["selection"]: record for record in records}
        self.assertGreater(by_selection["Los Angeles Dodgers"]["model_prob"], 0.535)
        self.assertAlmostEqual(
            by_selection["Los Angeles Dodgers"]["model_prob"] + by_selection["New York Mets"]["model_prob"],
            1.0,
            places=6,
        )
        self.assertEqual(by_selection["Los Angeles Dodgers"]["method"], "mlb_standings_probables_adjustable_v2")
        self.assertIn("odds/no-vig not used", by_selection["Los Angeles Dodgers"]["rationale"])
        self.assertNotAlmostEqual(by_selection["Los Angeles Dodgers"]["model_prob"], american_to_implied_prob(-120), places=3)

    def test_mlb_probable_pitcher_metadata_and_adjustment_hooks_are_explicit(self):
        standings = {
            "records": [{"teamRecords": [
                {"team": {"name": "Los Angeles Dodgers"}, "wins": 50, "losses": 30, "winningPercentage": ".625", "runsScored": 410, "runsAllowed": 330},
                {"team": {"name": "New York Mets"}, "wins": 38, "losses": 42, "winningPercentage": ".475", "runsScored": 360, "runsAllowed": 370},
            ]}]
        }
        ratings = parse_mlb_standings_ratings(standings)
        rows = [self._mlb_row("evt1", "New York Mets", 110), self._mlb_row("evt1", "Los Angeles Dodgers", -120)]
        contexts = [MlbGameContext(
            game_pk=99,
            away_team="New York Mets",
            home_team="Los Angeles Dodgers",
            away_probable_pitcher="Mets Starter",
            home_probable_pitcher="Dodgers Starter",
            venue="Dodger Stadium",
            status="Scheduled",
        )]
        adjustments = parse_mlb_context_adjustments({
            "events": {
                "evt1": {
                    "bullpen_logit_delta": 0.04,
                    "weather_logit_delta": -0.01,
                    "lineup_logit_delta": 0.20,
                    "rationale": "fixture verified local public inputs",
                    "source": "unit_test_fixture",
                }
            }
        })

        records = build_mlb_moneyline_model_probability_records(rows, ratings, game_contexts=contexts, context_adjustments=adjustments)
        dodgers = next(record for record in records if record["selection"] == "Los Angeles Dodgers")

        self.assertEqual(dodgers["metadata"]["probable_pitchers"]["home_probable_pitcher"], "Dodgers Starter")
        self.assertIn("pitcher names not scored without verified stats", dodgers["rationale"])
        self.assertEqual([item["category"] for item in dodgers["metadata"]["adjustments"]], ["bullpen", "weather", "lineup"])
        self.assertEqual(dodgers["metadata"]["adjustments"][2]["home_logit_delta"], 0.08)
        self.assertIn("caller-supplied hooks", dodgers["rationale"])

    def test_mlb_probability_generation_matches_odds_api_full_names_to_statsapi_nicknames(self):
        standings = {"records": [{"teamRecords": [
            {"team": {"name": "Dodgers"}, "wins": 50, "losses": 30, "winningPercentage": ".625"},
            {"team": {"name": "Mets"}, "wins": 38, "losses": 42, "winningPercentage": ".475"},
            {"team": {"name": "D-backs"}, "wins": 42, "losses": 38, "winningPercentage": ".525"},
            {"team": {"name": "Twins"}, "wins": 40, "losses": 40, "winningPercentage": ".500"},
        ]}]}
        ratings = parse_mlb_standings_ratings(standings)
        rows = [
            self._mlb_row("evt1", "New York Mets", 110),
            self._mlb_row("evt1", "Los Angeles Dodgers", -120),
            self._mlb_row("evt2", "Arizona Diamondbacks", -105, home="Arizona Diamondbacks", away="Minnesota Twins"),
        ]
        records = build_mlb_moneyline_model_probability_records(rows, ratings, min_games=20)
        selections = {record["selection"] for record in records}
        self.assertIn("Los Angeles Dodgers", selections)
        self.assertIn("New York Mets", selections)
        self.assertIn("Arizona Diamondbacks", selections)

    def test_mlb_probability_generation_skips_insufficient_public_data(self):
        standings = {"records": [{"teamRecords": [
            {"team": {"name": "Los Angeles Dodgers"}, "wins": 5, "losses": 4, "winningPercentage": ".556"},
            {"team": {"name": "New York Mets"}, "wins": 4, "losses": 5, "winningPercentage": ".444"},
        ]}]}
        ratings = parse_mlb_standings_ratings(standings)
        rows = [self._mlb_row("evt1", "New York Mets", 110), self._mlb_row("evt1", "Los Angeles Dodgers", -120)]
        self.assertEqual(build_mlb_moneyline_model_probability_records(rows, ratings, min_games=20), [])

    def test_soccer_probability_generation_builds_h2h_and_totals_from_ratings(self):
        ratings = {
            "France": TeamRating("France", elo=1880, attack=1.10, defense=0.92, tempo=1.00),
            "Germany": TeamRating("Germany", elo=1820, attack=1.05, defense=0.98, tempo=1.02),
        }
        rows = [
            self._soccer_row("soc1", "moneyline", "France", 110),
            self._soccer_row("soc1", "moneyline", "Draw", 240),
            self._soccer_row("soc1", "moneyline", "Germany", 250),
            self._soccer_row("soc1", "totals", "Over 2.5", -105, point=2.5),
            self._soccer_row("soc1", "totals", "Under 2.5", -115, point=2.5),
        ]
        records = build_soccer_model_probability_records(rows, ratings, neutral_site=True)

        self.assertEqual(len(records), 5)
        by_key = {(record["market"], record["selection"]): record for record in records}
        self.assertIn(("moneyline", "Draw"), by_key)
        self.assertIn(("totals", "Under 2.5"), by_key)
        self.assertAlmostEqual(
            by_key[("moneyline", "France")]["model_prob"]
            + by_key[("moneyline", "Draw")]["model_prob"]
            + by_key[("moneyline", "Germany")]["model_prob"],
            1.0,
            places=5,
        )
        self.assertAlmostEqual(
            by_key[("totals", "Over 2.5")]["model_prob"] + by_key[("totals", "Under 2.5")]["model_prob"],
            1.0,
            places=5,
        )
        self.assertEqual(by_key[("moneyline", "France")]["method"], "soccer_poisson_ratings_v1")
        self.assertIn("odds/no-vig not used", by_key[("moneyline", "France")]["rationale"])
        self.assertNotAlmostEqual(by_key[("moneyline", "France")]["model_prob"], american_to_implied_prob(110), places=3)

    def test_soccer_goal_markets_model_btts_and_team_totals_but_skip_player_props(self):
        payload = [{
            "id": "soc-props",
            "commence_time": "2099-06-19T20:00:00Z",
            "home_team": "France",
            "away_team": "Germany",
            "bookmakers": [{
                "key": "dk",
                "title": "DraftKings",
                "markets": [
                    {"key": "btts", "outcomes": [{"name": "Yes", "price": -120}, {"name": "No", "price": 100}]},
                    {"key": "team_totals", "outcomes": [
                        {"name": "Over", "description": "France", "point": 1.5, "price": 130},
                        {"name": "Under", "description": "France", "point": 1.5, "price": -160},
                    ]},
                    {"key": "player_shots", "outcomes": [
                        {"name": "Over", "description": "Kylian Mbappe", "point": 2.5, "price": 110},
                        {"name": "Under", "description": "Kylian Mbappe", "point": 2.5, "price": -140},
                    ]},
                ],
            }],
        }]
        rows = normalize_odds_api_payload(payload, "soccer_fifa_world_cup")
        by_key = {(row.outcome.market, row.outcome.selection): row for row in rows}

        self.assertIn(("both_teams_to_score", "Yes"), by_key)
        self.assertIn(("team_totals", "France Over 1.5 team goals"), by_key)
        self.assertIn(("player_shots", "Kylian Mbappe Over 2.5"), by_key)
        self.assertEqual(by_key[("player_shots", "Kylian Mbappe Over 2.5")].player, "Kylian Mbappe")

        ratings = {
            "France": TeamRating("France", elo=1880, attack=1.10, defense=0.92, tempo=1.00),
            "Germany": TeamRating("Germany", elo=1820, attack=1.05, defense=0.98, tempo=1.02),
        }
        records = build_soccer_model_probability_records(rows, ratings, neutral_site=True)
        by_record = {(record["market"], record["selection"]): record for record in records}

        self.assertEqual(len(records), 4)
        self.assertIn(("both_teams_to_score", "Yes"), by_record)
        self.assertIn(("both_teams_to_score", "No"), by_record)
        self.assertIn(("team_totals", "France Over 1.5 team goals"), by_record)
        self.assertIn(("team_totals", "France Under 1.5 team goals"), by_record)
        self.assertNotIn(("player_shots", "Kylian Mbappe Over 2.5"), by_record)
        self.assertAlmostEqual(
            by_record[("both_teams_to_score", "Yes")]["model_prob"]
            + by_record[("both_teams_to_score", "No")]["model_prob"],
            1.0,
            places=6,
        )
        self.assertAlmostEqual(
            by_record[("team_totals", "France Over 1.5 team goals")]["model_prob"]
            + by_record[("team_totals", "France Under 1.5 team goals")]["model_prob"],
            1.0,
            places=6,
        )
        self.assertEqual(by_record[("both_teams_to_score", "Yes")]["method"], "soccer_poisson_ratings_v1")
        self.assertIn("odds/no-vig not used", by_record[("team_totals", "France Over 1.5 team goals")]["rationale"])

    def test_soccer_probability_generation_skips_missing_ratings(self):
        ratings = {"France": TeamRating("France", elo=1880)}
        rows = [self._soccer_row("soc1", "moneyline", "France", 110)]
        self.assertEqual(build_soccer_model_probability_records(rows, ratings), [])

    def test_write_model_probabilities_uses_supported_wrapper_shape(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model_probabilities.json"
            write_model_probabilities([
                {"event_id": "evt1", "market": "moneyline", "selection": "Los Angeles Dodgers", "model_prob": 0.58}
            ], path, generated_at="2026-06-19T00:00:00+00:00")
            loaded = load_model_probabilities(path)
        self.assertEqual(loaded[("evt1", "moneyline", "Los Angeles Dodgers")], 0.58)

    def test_generate_model_probs_cli_writes_fixture_backed_json(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "model_probabilities.json"
            from sports_edge_engine import cli as cli_mod

            old_rows = cli_mod._live_rows_for_market
            old_stats_api = cli_mod.MlbStatsApi
            cli_mod._live_rows_for_market = lambda args: [
                self._mlb_row("evt1", "New York Mets", 110),
                self._mlb_row("evt1", "Los Angeles Dodgers", -120),
            ]

            class FakeMlbStatsApi:
                def standings(self, season: int | None = None) -> dict[str, Any]:
                    return {
                        "records": [{"teamRecords": [
                            {"team": {"name": "Los Angeles Dodgers"}, "wins": 50, "losses": 30, "winningPercentage": ".625", "runsScored": 410, "runsAllowed": 330},
                            {"team": {"name": "New York Mets"}, "wins": 38, "losses": 42, "winningPercentage": ".475", "runsScored": 360, "runsAllowed": 370},
                        ]}]
                    }

                def schedule(self, date: str, hydrate: str = "probablePitcher,team,venue") -> list[MlbGame]:
                    return [MlbGame(1, f"{date}T23:10:00Z", "New York Mets", "Los Angeles Dodgers", "Mets Starter", "Dodgers Starter", "Dodger Stadium", "Scheduled")]

            cli_mod.MlbStatsApi = FakeMlbStatsApi
            try:
                rc = main(["generate-model-probs", "--date", "2026-06-19", "--output", str(output)])
            finally:
                cli_mod._live_rows_for_market = old_rows
                cli_mod.MlbStatsApi = old_stats_api

            self.assertEqual(rc, 0)
            self.assertTrue(output.exists())
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(len(payload["probabilities"]), 2)
            self.assertEqual(payload["probabilities"][0]["source"], "mlb_statsapi_standings_schedule_public_no_odds")
            self.assertEqual(payload["probabilities"][0]["metadata"]["probable_pitchers"]["away_probable_pitcher"], "Mets Starter")

    def test_generate_model_probs_cli_supports_soccer_fixture_rows(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "model_probabilities.json"
            from sports_edge_engine import cli as cli_mod

            old_rows = cli_mod._live_rows_for_market
            old_loader = cli_mod.load_world_cup_ratings
            cli_mod._live_rows_for_market = lambda args: [
                self._soccer_row("soc1", "moneyline", "France", 110),
                self._soccer_row("soc1", "moneyline", "Draw", 240),
                self._soccer_row("soc1", "moneyline", "Germany", 250),
                self._soccer_row("soc1", "totals", "Over 2.5", -105, point=2.5),
                self._soccer_row("soc1", "totals", "Under 2.5", -115, point=2.5),
            ]
            cli_mod.load_world_cup_ratings = lambda path: {
                "France": TeamRating("France", elo=1880, attack=1.10, defense=0.92, tempo=1.00),
                "Germany": TeamRating("Germany", elo=1820, attack=1.05, defense=0.98, tempo=1.02),
            }
            try:
                rc = main(["generate-model-probs", "--market", "soccer", "--output", str(output)])
            finally:
                cli_mod._live_rows_for_market = old_rows
                cli_mod.load_world_cup_ratings = old_loader

            self.assertEqual(rc, 0)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["probabilities"]), 5)
            self.assertEqual(payload["probabilities"][0]["method"], "soccer_poisson_ratings_v1")

    def test_world_cup_slate_cli_writes_dedicated_model_and_report_with_market_sections(self):
        with tempfile.TemporaryDirectory() as d:
            model_output = Path(d) / "world_cup_probs.json"
            report_dir = Path(d) / "reports"
            from sports_edge_engine import cli as cli_mod

            old_rows = cli_mod._live_rows_for_market
            old_loader = cli_mod.load_world_cup_ratings
            cli_mod._live_rows_for_market = lambda args: [
                self._soccer_row("wc1", "moneyline", "France", 110),
                self._soccer_row("wc1", "moneyline", "Draw", 240),
                self._soccer_row("wc1", "moneyline", "Germany", 250),
                self._soccer_row("wc1", "totals", "Over 2.5", -105, point=2.5),
                self._soccer_row("wc1", "totals", "Under 2.5", -115, point=2.5),
            ]
            cli_mod.load_world_cup_ratings = lambda path: {
                "France": TeamRating("France", elo=1880, attack=1.10, defense=0.92, tempo=1.00),
                "Germany": TeamRating("Germany", elo=1820, attack=1.05, defense=0.98, tempo=1.02),
            }
            buf = io.StringIO()
            try:
                with redirect_stdout(buf):
                    rc = main([
                        "world-cup-slate",
                        "--date", "2026-06-19",
                        "--model-output", str(model_output),
                        "--output-dir", str(report_dir),
                        "--lockout-minutes", "0",
                        "--discord", "print",
                    ])
            finally:
                cli_mod._live_rows_for_market = old_rows
                cli_mod.load_world_cup_ratings = old_loader

            self.assertEqual(rc, 0)
            report = report_dir / "2026-06-19-world_cup.md"
            self.assertTrue(model_output.exists())
            self.assertTrue(report.exists())
            self.assertFalse((report_dir / "2026-06-19-soccer.md").exists())
            payload = json.loads(model_output.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["probabilities"]), 5)
            text = report.read_text(encoding="utf-8")
            self.assertIn("# World Cup Live Slate", text)
            self.assertIn("## Moneyline (1X2)", text)
            self.assertIn("## Goals / Totals", text)
            self.assertIn("## BTTS", text)
            self.assertIn("## Team totals", text)
            self.assertIn("Under 2.5", text)
            output = buf.getvalue()
            self.assertIn("Sport key: soccer_fifa_world_cup", output)
            self.assertIn("Discord-ready summary", output)

    def test_world_cup_event_enrichment_adds_btts_team_totals_and_unmodeled_player_props(self):
        from sports_edge_engine import cli as cli_mod

        base_rows = [
            self._soccer_row("wc1", "moneyline", "France", 110),
            self._soccer_row("wc2", "moneyline", "Brazil", -105, home="Brazil", away="Spain"),
        ]
        event_rows = normalize_odds_api_payload([{
            "id": "wc1",
            "commence_time": "2099-06-19T20:00:00Z",
            "home_team": "France",
            "away_team": "Germany",
            "bookmakers": [{
                "key": "dk",
                "title": "DraftKings",
                "markets": [
                    {"key": "h2h", "outcomes": [{"name": "France", "price": 110}]},
                    {"key": "btts", "outcomes": [{"name": "Yes", "price": -120}, {"name": "No", "price": 100}]},
                    {"key": "team_totals", "outcomes": [{"name": "Over", "description": "France", "point": 1.5, "price": 130}]},
                    {"key": "player_shots", "outcomes": [{"name": "Over", "description": "Kylian Mbappe", "point": 2.5, "price": 110}]},
                ],
            }],
        }], "soccer_fifa_world_cup")

        class FakeAdapter:
            def soccer_event_odds(self, sport_key: str, event_id: str, markets: list[str], bookmakers: str | None = None) -> list[OddsApiMarketOutcome]:
                self.last_markets = markets
                if event_id == "wc2":
                    raise AdapterError("redacted failure")
                return event_rows

        args = type("Args", (), {
            "event_markets": "all",
            "max_event_enrichment_events": 2,
            "sport_key": "soccer_fifa_world_cup",
            "bookmakers": None,
        })()
        rows, attempts, failures = cli_mod._enrich_world_cup_event_rows(cast(Any, FakeAdapter()), cast(Any, args), base_rows)
        keys = [(row.outcome.event_id, row.bookmaker_key, row.outcome.market, row.outcome.selection, row.outcome.american_odds) for row in rows]

        self.assertEqual(attempts, 2)
        self.assertEqual(failures, 1)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertIn(("wc1", "dk", "both_teams_to_score", "Yes", -120), keys)
        self.assertIn(("wc1", "dk", "team_totals", "France Over 1.5 team goals", 130), keys)
        self.assertIn(("wc1", "dk", "player_shots", "Kylian Mbappe Over 2.5", 110), keys)

        slate = build_daily_live_slate(
            rows,
            {("wc1", "moneyline", "France"): 0.55},
            bankroll=300.0,
            config={"max_bet": 6.0, "unit_size": 3.0},
            limit=20,
            as_of=datetime(2026, 6, 19, tzinfo=timezone.utc),
            lockout_minutes=0,
        )
        markdown = render_world_cup_live_markdown(slate, report_date="2026-06-19")
        self.assertIn("## BTTS", markdown)
        self.assertIn("## Team totals", markdown)
        self.assertIn("## Player props (model unavailable)", markdown)
        self.assertIn("model unavailable: Kylian Mbappe Over 2.5", markdown)


class EdgeJoinTests(unittest.TestCase):

    def test_join_model_probabilities_replaces_no_vig_baseline_and_keeps_metadata(self):
        raw = OddsApiMarketOutcome(
            outcome=MarketOutcome("evt1", "MLB", "moneyline", "Dodgers", -120, 0.5238),
            bookmaker_key="draftkings",
            bookmaker_title="DraftKings",
            home_team="Dodgers",
            away_team="Mets",
            provider_market_key="h2h",
        )
        joined = join_model_probabilities([raw], {("evt1", "moneyline", "Dodgers"): 0.61})
        self.assertEqual(len(joined), 1)
        self.assertEqual(joined[0].bookmaker_title, "DraftKings")
        self.assertEqual(joined[0].home_team, "Dodgers")
        self.assertAlmostEqual(joined[0].outcome.model_prob, 0.61)
        self.assertGreater(joined[0].outcome.expected_value_per_unit, 0)

    def test_filter_positive_edges_applies_edge_ev_and_price_guards(self):
        rows = [
            OddsApiMarketOutcome(MarketOutcome("evt1", "MLB", "moneyline", "Dodgers", -120, 0.61), "dk", "DraftKings"),
            OddsApiMarketOutcome(MarketOutcome("evt1", "MLB", "moneyline", "Mets", 105, 0.45), "dk", "DraftKings"),
            OddsApiMarketOutcome(MarketOutcome("evt2", "MLB", "moneyline", "Huge Favorite", -7000, 0.98), "fd", "FanDuel"),
        ]
        edges = filter_positive_edges(rows, min_edge=0.03, min_ev=0.02, min_american_odds=-500)
        self.assertEqual([edge.outcome.selection for edge in edges], ["Dodgers"])


    def test_best_price_per_selection_keeps_best_book_line(self):
        rows = [
            OddsApiMarketOutcome(MarketOutcome("evt1", "MLB", "moneyline", "Dodgers", -140, 0.62), "dk", "DraftKings"),
            OddsApiMarketOutcome(MarketOutcome("evt1", "MLB", "moneyline", "Dodgers", -120, 0.62), "fd", "FanDuel"),
            OddsApiMarketOutcome(MarketOutcome("evt1", "MLB", "moneyline", "Mets", 115, 0.44), "dk", "DraftKings"),
            OddsApiMarketOutcome(MarketOutcome("evt1", "MLB", "moneyline", "Mets", 105, 0.44), "fd", "FanDuel"),
        ]
        best = best_price_per_selection(rows)
        self.assertEqual(len(best), 2)
        by_selection = {row.outcome.selection: row for row in best}
        self.assertEqual(by_selection["Dodgers"].bookmaker_title, "FanDuel")
        self.assertEqual(by_selection["Dodgers"].outcome.american_odds, -120)
        self.assertEqual(by_selection["Mets"].bookmaker_title, "DraftKings")
        self.assertEqual(by_selection["Mets"].outcome.american_odds, 115)

    def test_load_model_probabilities_missing_file_returns_empty(self):
        probs = load_model_probabilities("/tmp/sports-edge-engine-missing-model-probs.json")
        self.assertEqual(probs, {})

    def test_load_model_probabilities_from_json_records(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model-probs.json"
            path.write_text(json.dumps([
                {"event_id": "evt1", "market": "moneyline", "selection": "Dodgers", "model_prob": 0.61},
                {"event_id": "evt2", "market": "pitcher_ks", "selection": "Tarik Skubal Over 6.5 Ks", "model_prob": 0.556},
            ]), encoding="utf-8")
            probs = load_model_probabilities(path)
        self.assertEqual(probs[("evt1", "moneyline", "Dodgers")], 0.61)
        self.assertEqual(probs[("evt2", "pitcher_ks", "Tarik Skubal Over 6.5 Ks")], 0.556)


class DailyLiveSlateTests(unittest.TestCase):
    def _row(self, event_id: str, selection: str, odds: int, baseline: float = 0.5) -> OddsApiMarketOutcome:
        return OddsApiMarketOutcome(
            outcome=MarketOutcome(event_id, "MLB", "moneyline", selection, odds, baseline),
            bookmaker_key="dk",
            bookmaker_title="DraftKings",
            commence_time="2026-06-19T23:10:00Z",
            home_team="Dodgers",
            away_team="Mets",
            provider_market_key="h2h",
        )

    def test_no_model_probabilities_creates_no_fake_picks(self):
        slate = build_daily_live_slate(
            [self._row("evt1", "Dodgers", -120), self._row("evt1", "Mets", 110)],
            {},
            bankroll=300.0,
            config={"unit_size": 3.0, "max_bet": 6.0, "max_daily_exposure": 15.0},
            min_edge=0.03,
            min_ev=0.02,
        )
        self.assertEqual(len(slate.model_backed_picks), 0)
        self.assertEqual(len(slate.paper_picks), 0)
        self.assertEqual(len(slate.official_picks), 0)
        self.assertEqual({row.label for row in slate.market_leans}, {"market lean"})
        markdown = render_daily_live_markdown(slate, report_date="2026-06-19")
        self.assertIn("No model probabilities loaded; no paper/model-backed picks are created", markdown)
        self.assertIn("Official picks: none", markdown)
        self.assertIn("Analysis only. No bets placed.", markdown)
        self.assertIn("no-vig", markdown)
        self.assertIn("nv edge", markdown)
        self.assertIn("hold", markdown)

    def test_partial_model_probabilities_mark_unmodeled_rows_unavailable(self):
        rows = [self._row("evt1", "Dodgers", -120), self._row("evt1", "Mets", 110)]
        slate = build_daily_live_slate(
            rows,
            {("evt1", "moneyline", "Dodgers"): 0.61},
            bankroll=300.0,
            config={"unit_size": 3.0, "max_bet": 6.0, "max_daily_exposure": 15.0},
            min_edge=0.03,
            min_ev=0.02,
        )
        self.assertEqual([row.selection for row in slate.model_backed_picks], ["Dodgers"])
        self.assertEqual([(row.selection, row.label) for row in slate.market_leans], [("Mets", "model unavailable")])
        self.assertIsNotNone(slate.model_backed_picks[0].no_vig_prob)
        self.assertIsNotNone(slate.model_backed_picks[0].edge_vs_no_vig)
        self.assertIsNotNone(slate.model_backed_picks[0].sportsbook_hold)
        self.assertEqual(len(slate.paper_picks), 0)
        markdown = render_daily_live_markdown(slate, report_date="2026-06-19")
        self.assertIn("model unavailable", markdown)
        self.assertIn("market baseline (model unavailable)", markdown)

    def test_model_probabilities_classify_pass_paper_and_model_backed_picks(self):
        rows = [
            self._row("evt1", "Dodgers", -120),
            self._row("evt2", "Yankees", 120),
            self._row("evt3", "Cubs", -110),
        ]
        probs = {
            ("evt1", "moneyline", "Dodgers"): 0.61,  # strong +EV
            ("evt2", "moneyline", "Yankees"): 0.46,  # small +EV, paper only
            ("evt3", "moneyline", "Cubs"): 0.50,     # no edge, pass
        }
        slate = build_daily_live_slate(
            rows,
            probs,
            bankroll=300.0,
            config={"unit_size": 3.0, "max_bet": 6.0, "max_daily_exposure": 15.0},
            min_edge=0.03,
            min_ev=0.02,
        )
        self.assertEqual([row.selection for row in slate.model_backed_picks], ["Dodgers"])
        self.assertEqual([row.selection for row in slate.paper_picks], ["Yankees"])
        self.assertEqual([row.selection for row in slate.passes], ["Cubs"])
        self.assertEqual(slate.model_backed_picks[0].stake, 6.0)
        markdown = render_daily_live_markdown(slate, report_date="2026-06-19")
        self.assertIn("## Model-backed +EV picks", markdown)
        self.assertIn("model-backed +EV pick", markdown)
        self.assertIn("## Paper picks", markdown)
        self.assertIn("## PASS", markdown)
        self.assertIn("Official picks: none", markdown)

    def test_soccer_draw_and_btts_report_labels_include_matchup(self):
        rows = [
            OddsApiMarketOutcome(
                MarketOutcome("wc1", "Soccer", "moneyline", "Draw", 240, 0.5),
                "dk", "DraftKings",
                commence_time="2099-06-19T20:00:00Z",
                home_team="Spain",
                away_team="Saudi Arabia",
                provider_market_key="h2h",
            ),
            OddsApiMarketOutcome(
                MarketOutcome("wc1", "Soccer", "both_teams_to_score", "Yes", 185, 0.5),
                "dk", "DraftKings",
                commence_time="2099-06-19T20:00:00Z",
                home_team="Spain",
                away_team="Saudi Arabia",
                provider_market_key="btts",
            ),
        ]
        slate = build_daily_live_slate(
            rows,
            {
                ("wc1", "moneyline", "Draw"): 0.40,
                ("wc1", "both_teams_to_score", "Yes"): 0.43,
            },
            bankroll=300.0,
            config={"unit_size": 3.0, "max_bet": 6.0},
            min_edge=0.03,
            min_ev=0.02,
            lockout_minutes=0,
        )
        # Keep raw selection stable for tracking/settlement.
        self.assertIn("Draw", [row.selection for row in slate.model_backed_picks])
        markdown = render_world_cup_live_markdown(slate, report_date="2026-06-19")
        self.assertIn("Draw (Saudi Arabia @ Spain) +240", markdown)
        self.assertIn("BTTS Yes (Saudi Arabia @ Spain) +185", markdown)
        discord = render_discord_summary(markdown)
        self.assertIn("Draw (Saudi Arabia @ Spain) +240", discord)
        self.assertIn("BTTS Yes (Saudi Arabia @ Spain) +185", discord)

    def test_daily_slate_learned_quality_guards_bad_buckets(self):
        btts = OddsApiMarketOutcome(
            MarketOutcome("wc1", "Soccer", "both_teams_to_score", "Yes", 185, 0.55),
            "dk", "DraftKings",
            commence_time="2099-06-19T20:00:00Z",
            home_team="Spain",
            away_team="Saudi Arabia",
            provider_market_key="btts",
        )
        longshot = OddsApiMarketOutcome(
            MarketOutcome("wc2", "Soccer", "moneyline", "Tunisia", 600, 0.25),
            "dk", "DraftKings",
            commence_time="2099-06-19T20:00:00Z",
            home_team="Brazil",
            away_team="Tunisia",
            provider_market_key="h2h",
        )
        weak_edge = self._row("evt1", "Yankees", 120, baseline=0.50)
        slate = build_daily_live_slate(
            [btts, longshot, weak_edge],
            {
                ("wc1", "both_teams_to_score", "Yes"): 0.55,
                ("wc2", "moneyline", "Tunisia"): 0.25,
                ("evt1", "moneyline", "Yankees"): 0.50,
            },
            bankroll=300.0,
            config={
                "unit_size": 1.0,
                "max_bet": 3.0,
                "disabled_recommendation_markets": ["both_teams_to_score"],
                "max_recommended_american_odds": 400,
                "min_model_backed_edge": 0.10,
                "min_model_backed_ev": 0.08,
                "disable_positive_ev_paper": True,
            },
            min_edge=0.03,
            min_ev=0.02,
            lockout_minutes=0,
        )
        self.assertEqual(len(slate.model_backed_picks), 0)
        self.assertEqual(len(slate.paper_picks), 0)
        self.assertEqual(
            [row.guard_reason for row in slate.passes],
            [
                "disabled_by_learning_market_filter",
                "outside_learned_price_guard",
                "below_model_backed_threshold",
            ],
        )

    def test_daily_slate_guards_started_and_lockout_markets(self):
        rows = [self._row("evt1", "Dodgers", -120), self._row("evt2", "Yankees", 120)]
        rows[0] = OddsApiMarketOutcome(
            rows[0].outcome, rows[0].bookmaker_key, rows[0].bookmaker_title,
            commence_time="2026-06-19T00:00:00Z", home_team=rows[0].home_team, away_team=rows[0].away_team,
        )
        rows[1] = OddsApiMarketOutcome(
            rows[1].outcome, rows[1].bookmaker_key, rows[1].bookmaker_title,
            commence_time="2026-06-19T12:05:00Z", home_team=rows[1].home_team, away_team=rows[1].away_team,
        )
        probs = {
            ("evt1", "moneyline", "Dodgers"): 0.61,
            ("evt2", "moneyline", "Yankees"): 0.56,
        }
        slate = build_daily_live_slate(
            rows,
            probs,
            bankroll=300.0,
            config={"unit_size": 3.0, "max_bet": 6.0},
            as_of=datetime(2026, 6, 19, 12, 0, tzinfo=timezone.utc),
            lockout_minutes=10,
        )
        self.assertEqual(len(slate.model_backed_picks), 0)
        self.assertEqual([row.guard_reason for row in slate.passes], ["event_already_started", "inside_10m_lockout_window"])
        markdown = render_daily_live_markdown(slate, report_date="2026-06-19")
        self.assertIn("guard event_already_started", markdown)

    def test_cli_live_slate_uses_fixtures_writes_daily_report_and_auto_tracks(self):
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d) / "reports" / "daily"
            paper_path = Path(d) / "paper_picks.csv"
            model_path = Path(d) / "model.json"
            model_path.write_text(json.dumps([
                {"event_id": "evt1", "market": "moneyline", "selection": "Dodgers", "model_prob": 0.61},
                {"event_id": "evt2", "market": "moneyline", "selection": "Yankees", "model_prob": 0.48},
            ]), encoding="utf-8")
            config_path = Path(d) / "bankroll.json"
            config_path.write_text(json.dumps({
                "bankroll": 300,
                "unit_size": 3,
                "max_bet": 6,
                "max_daily_exposure": 15,
            }), encoding="utf-8")

            from sports_edge_engine import cli as cli_mod
            old = cli_mod._live_rows_for_market
            cli_mod._live_rows_for_market = lambda args: [
                OddsApiMarketOutcome(self._row("evt1", "Dodgers", -120).outcome, "dk", "DraftKings", commence_time="2099-06-19T23:10:00Z"),
                OddsApiMarketOutcome(self._row("evt2", "Yankees", 120).outcome, "dk", "DraftKings", commence_time="2099-06-19T23:10:00Z"),
                OddsApiMarketOutcome(self._row("evt3", "Cubs", -110).outcome, "dk", "DraftKings", commence_time="2099-06-19T23:10:00Z"),
            ]
            try:
                rc = main([
                    "live-slate", "--date", "2026-06-19", "--model-probs", str(model_path),
                    "--config", str(config_path),
                    "--output-dir", str(out_dir), "--paper-path", str(paper_path), "--auto-track-paper",
                    "--lockout-minutes", "0",
                ])
            finally:
                cli_mod._live_rows_for_market = old

            self.assertEqual(rc, 0)
            report = out_dir / "2026-06-19-mlb_moneyline.md"
            self.assertTrue(report.exists())
            text = report.read_text(encoding="utf-8")
            self.assertIn("## Model-backed +EV picks", text)
            tracked = PaperPickStore(paper_path).load()
            self.assertEqual([row.selection for row in tracked], ["Dodgers", "Yankees"])
            self.assertTrue(all("analysis_only" in row.notes for row in tracked))

    def test_cli_live_slate_does_not_duplicate_when_only_odds_move(self):
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d) / "reports" / "daily"
            paper_path = Path(d) / "paper_picks.csv"
            model_path = Path(d) / "model.json"
            model_path.write_text(json.dumps([
                {"event_id": "evt1", "market": "moneyline", "selection": "Dodgers", "model_prob": 0.61},
            ]), encoding="utf-8")
            config_path = Path(d) / "bankroll.json"
            config_path.write_text(json.dumps({
                "bankroll": 300,
                "unit_size": 3,
                "max_bet": 6,
                "max_daily_exposure": 15,
            }), encoding="utf-8")

            from sports_edge_engine import cli as cli_mod
            old = cli_mod._live_rows_for_market
            try:
                cli_mod._live_rows_for_market = lambda args: [
                    OddsApiMarketOutcome(self._row("evt1", "Dodgers", -120).outcome, "dk", "DraftKings", commence_time="2099-06-19T23:10:00Z"),
                ]
                self.assertEqual(main([
                    "live-slate", "--date", "2026-06-19", "--model-probs", str(model_path),
                    "--config", str(config_path),
                    "--output-dir", str(out_dir), "--paper-path", str(paper_path), "--auto-track-paper",
                    "--lockout-minutes", "0",
                ]), 0)
                cli_mod._live_rows_for_market = lambda args: [
                    OddsApiMarketOutcome(self._row("evt1", "Dodgers", -115).outcome, "dk", "DraftKings", commence_time="2099-06-19T23:10:00Z"),
                ]
                self.assertEqual(main([
                    "live-slate", "--date", "2026-06-19", "--model-probs", str(model_path),
                    "--config", str(config_path),
                    "--output-dir", str(out_dir), "--paper-path", str(paper_path), "--auto-track-paper",
                    "--lockout-minutes", "0",
                ]), 0)
            finally:
                cli_mod._live_rows_for_market = old

            tracked = PaperPickStore(paper_path).load()
            self.assertEqual(len(tracked), 1)
            self.assertEqual(tracked[0].selection, "Dodgers")
            self.assertEqual(tracked[0].american_odds, -120)


class DiscordReportTests(unittest.TestCase):
    def test_discord_summary_is_capped_and_analysis_only(self):
        markdown = "\n".join([
            "# Daily Live Slate — 2026-06-19",
            "",
            "Analysis only. No bets placed.",
            "",
            "Rows: raw=2, best_price=2, model_probs=1",
            "",
            "## Model-backed +EV picks",
            "",
            "- model-backed +EV pick: Dodgers -120 at DraftKings | model 61.00% | edge 6.45% | EV 11.83% | stake $6.00",
        ])
        summary = render_discord_summary(markdown)
        self.assertLessEqual(len(summary), DISCORD_CONTENT_LIMIT)
        self.assertIn("**🏟️ Daily Live Slate", summary)
        self.assertIn("⚠️ **Analysis only:** no bets placed", summary)
        self.assertIn("💰 **Bankroll note:**", summary)
        self.assertIn("**🏆 Official picks**", summary)
        self.assertIn("**📈 Model-backed +EV**", summary)
        self.assertIn("**📝 Paper picks**", summary)
        self.assertIn("**👀 Market leans**", summary)
        self.assertIn("**⛔ PASS**", summary)
        self.assertIn("• `+EV` **Dodgers -120 at DraftKings**", summary)

    def test_discord_summary_sanitizes_secrets_and_mentions(self):
        markdown = "\n".join([
            "# Daily Live Slate — @everyone",
            "Analysis only. No bets placed.",
            "Rows: raw=1, best_price=1, model_probs=1 token=super-secret https://discord.com/api/webhooks/123/secret-token",
            "## Official picks",
            "- official pick: <@123456789> Dodgers -120 at DraftKings | model 61.00% | edge 6.45% | EV 11.83% | stake $6.00",
        ])
        summary = render_discord_summary(markdown)
        self.assertNotIn("@everyone", summary)
        self.assertNotIn("<@123456789>", summary)
        self.assertIn("@\u200beveryone", summary)
        self.assertIn("<@\u200b123456789>", summary)
        self.assertNotIn("super-secret", summary)
        self.assertNotIn("secret-token", summary)
        self.assertIn("[redacted Discord webhook]", summary)

    def test_discord_summary_truncates_after_formatting(self):
        bullets = [
            f"- market lean: Team {i} +120 at DraftKings | baseline 45.00% | edge -1.00% | EV -2.00% | start 2026-06-19T23:10:00Z"
            for i in range(50)
        ]
        markdown = "\n".join(["# Daily Live Slate — 2026-06-19", "Analysis only. No bets placed.", "## Market leans", *bullets])
        summary = render_discord_summary(markdown, max_chars=500)
        self.assertLessEqual(len(summary), 500)
        self.assertTrue(summary.endswith("See full report file."))

    def test_discord_webhook_dry_run_does_not_send(self):
        result = post_discord_webhook("https://discord.com/api/webhooks/example/token", "hello", dry_run=True)
        self.assertFalse(result.sent)
        self.assertTrue(result.dry_run)

    def test_discord_webhook_sanitizes_content_before_send_without_printing_url(self):
        import urllib.request

        captured: dict[str, bytes] = {}

        class FakeResponse:
            status = 204

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def getcode(self):
                return 204

        old_urlopen = urllib.request.urlopen
        try:
            def fake_urlopen(request, timeout=10.0):
                captured["data"] = request.data
                return FakeResponse()

            urllib.request.urlopen = fake_urlopen
            result = post_discord_webhook(
                "https://discord.com/api/webhooks/example/token",
                "@everyone token=super-secret https://discord.com/api/webhooks/123/secret-token",
                dry_run=False,
            )
        finally:
            urllib.request.urlopen = old_urlopen

        self.assertTrue(result.sent)
        payload = json.loads(captured["data"].decode("utf-8"))
        self.assertNotIn("@everyone", payload["content"])
        self.assertNotIn("super-secret", payload["content"])
        self.assertNotIn("secret-token", payload["content"])
        self.assertIn("@\u200beveryone", payload["content"])
        self.assertIn("[redacted Discord webhook]", payload["content"])

    def test_discord_report_cli_prints_summary_without_webhook_url(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "report.md"
            path.write_text("# Daily Live Slate — test\n\nAnalysis only. No bets placed.\n", encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["discord-report", "--input", str(path), "--mode", "print"])
        output = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("Discord-ready summary", output)
        self.assertNotIn("discord.com/api/webhooks", output)

    def test_discord_report_cli_send_dry_run_uses_env_without_printing_secret(self):
        previous = os.environ.get("TEST_DISCORD_WEBHOOK_URL")
        os.environ["TEST_DISCORD_WEBHOOK_URL"] = "https://discord.com/api/webhooks/secret/token"
        try:
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "report.md"
                path.write_text("# Daily Live Slate — test\n\nAnalysis only. No bets placed.\n", encoding="utf-8")
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = main([
                        "discord-report", "--input", str(path), "--mode", "send",
                        "--webhook-env", "TEST_DISCORD_WEBHOOK_URL", "--dry-run",
                    ])
            output = buf.getvalue()
        finally:
            if previous is None:
                os.environ.pop("TEST_DISCORD_WEBHOOK_URL", None)
            else:
                os.environ["TEST_DISCORD_WEBHOOK_URL"] = previous
        self.assertEqual(rc, 0)
        self.assertIn("Discord dry run", output)
        self.assertNotIn("secret/token", output)
        self.assertNotIn("discord.com/api/webhooks", output)


class SoccerRatingsInputTests(unittest.TestCase):
    def test_world_cup_ratings_cover_mexico_south_korea_with_richer_inputs(self):
        ratings = load_world_cup_ratings()
        self.assertGreaterEqual(len(ratings), 32)
        self.assertIn("Mexico", ratings)
        self.assertIn("South Korea", ratings)
        self.assertAlmostEqual(ratings["Mexico"].elo, 1881.0)
        self.assertAlmostEqual(ratings["South Korea"].elo, 1786.0)
        self.assertNotEqual(ratings["South Korea"].attack, 1.0)
        self.assertNotEqual(ratings["South Korea"].defense, 1.0)
        self.assertNotEqual(ratings["South Korea"].tempo, 1.0)
        fixture = FixtureOdds("Mexico", "South Korea", True, 125, 225, 240, odds_over25=130, odds_under25=-130)
        result = analyze_fixture(fixture, ratings)
        self.assertIn("South Korea", result["expected_goals"])
        self.assertGreater(result["expected_goals"]["South Korea"], 0.8)

    def test_tempo_rating_changes_total_goal_projection(self):
        mexico = TeamRating("Mexico", elo=1881, attack=1.03, defense=0.97, tempo=0.95)
        korea_fast = TeamRating("South Korea", elo=1786, attack=0.99, defense=1.01, tempo=1.08)
        korea_slow = TeamRating("South Korea", elo=1786, attack=0.99, defense=1.01, tempo=0.90)
        fast_total = sum(project_lambdas(mexico, korea_fast))
        slow_total = sum(project_lambdas(mexico, korea_slow))
        self.assertGreater(fast_total, slow_total)

    def test_ratings_loader_rejects_invalid_or_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad_ratings.csv"
            path.write_text(
                "team,elo,attack,defense,tempo\n"
                "Mexico,1881,1.03,0.97,0.95\n"
                "Mexico,1786,0.99,1.01,1.02\n",
                encoding="utf-8",
            )
            with self.assertRaises(RatingDataError):
                load_ratings(path)

            path.write_text("team,elo,attack,defense,tempo\nBad,9999,1.0,1.0,1.0\n", encoding="utf-8")
            with self.assertRaises(RatingDataError):
                load_ratings(path)


class SoccerCalibrationTests(unittest.TestCase):
    def test_market_aware_calibration_blocks_mexico_korea_false_over(self):
        # Regression from Mexico vs South Korea: raw Poisson made Over +130 look +EV,
        # but market was strongly shaded Under and the Under won. The calibrated layer
        # should not force an Over unless the model edge is large enough to overcome
        # uncertainty around international low-total games.
        calibrated = calibrate_total_market(
            model_under_prob=0.5033,
            under_odds=-130,
            over_odds=130,
            market_weight=0.45,
            uncertainty_penalty=0.025,
        )
        decision = total_market_decision(calibrated, min_ev=0.02)
        self.assertEqual(decision.pick, "pass")
        self.assertLess(decision.over_ev, 0.02)
        self.assertLess(decision.under_ev, 0.02)

    def test_clear_model_edge_can_still_take_total(self):
        calibrated = calibrate_total_market(
            model_under_prob=0.64,
            under_odds=-105,
            over_odds=-115,
            market_weight=0.35,
            uncertainty_penalty=0.015,
        )
        decision = total_market_decision(calibrated, min_ev=0.02)
        self.assertEqual(decision.pick, "Under 2.5")
        self.assertGreater(decision.under_ev, 0.02)


class BacktestTests(unittest.TestCase):
    def test_run_backtest_from_historical_csv(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "historical_picks.csv"
            path.write_text(
                "date,event_id,sport,market,selection,american_odds,model_prob,result\n"
                "2026-06-01,e1,MLB,moneyline,Dodgers,-120,0.61,won\n"
                "2026-06-02,e2,MLB,moneyline,Mets,140,0.48,lost\n"
                "2026-06-03,e3,MLB,moneyline,Yankees,110,0.54,won\n",
                encoding="utf-8",
            )
            result = run_backtest(path, bankroll=300.0, config={"unit_size": 3.0, "max_bet": 6.0, "max_daily_exposure": 15.0})
        self.assertEqual(result.total_bets, 3)
        self.assertEqual(result.wins, 2)
        self.assertEqual(result.losses, 1)
        self.assertGreater(result.net_profit, 0)
        self.assertGreater(result.roi, 0)
        self.assertLessEqual(result.max_stake, 6.0)

    def test_walk_forward_sorts_filters_tracks_bankroll_skips_drawdown_and_clv(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "walk_forward.csv"
            path.write_text(
                "timestamp,event_id,sport,market,selection,american_odds,model_prob,result,closing_american_odds\n"
                "2026-06-03T20:00:00Z,wf3,MLB,moneyline,Yankees,110,0.54,won,100\n"
                "2026-06-01T18:00:00Z,wf1,MLB,moneyline,Dodgers,-120,0.61,won,-150\n"
                "2026-06-01T19:00:00Z,wf2,MLB,moneyline,Mets,140,0.39,lost,130\n"
                "2026-06-02T18:00:00Z,wf4,MLB,moneyline,Braves,-105,0.55,lost,-115\n"
                "2026-06-02T20:00:00Z,wf5,MLB,moneyline,Mariners,125,0.50,won,105\n"
                "2026-06-04T18:00:00Z,wf6,MLB,moneyline,Padres,-700,0.90,won,-750\n"
                "bad-date,wf7,MLB,moneyline,Giants,100,0.55,lost,90\n"
                "2026-06-05T18:00:00Z,wf8,MLB,moneyline,Reds,120,,won,110\n",
                encoding="utf-8",
            )
            result = run_walk_forward(
                path,
                bankroll=300.0,
                config={"unit_size": 3.0, "max_bet": 6.0, "max_daily_exposure": 9.0},
            )
            rendered = render_walk_forward(result)

        self.assertEqual(result.rows_read, 8)
        self.assertEqual(result.valid_rows, 7)
        self.assertEqual([bet.event_id for bet in result.bets], ["wf1", "wf4", "wf5", "wf3", "wf7"])
        self.assertEqual(result.skips["edge_below_threshold"], 1)
        self.assertEqual(result.skips["odds_outside_bounds"], 1)
        self.assertGreater(result.net_profit, 0)
        self.assertGreater(result.roi, 0)
        self.assertGreater(result.max_drawdown, 0)
        self.assertGreater(result.avg_clv_prob, 0)
        self.assertIn("invalid_or_unsettled_rows: 1", rendered)
        self.assertIn("Chronological bets", rendered)

    def test_walk_forward_cli_uses_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "walk_forward.csv"
            path.write_text(
                "timestamp,event_id,sport,market,selection,american_odds,model_prob,result\n"
                "2026-06-01T18:00:00Z,wf1,MLB,moneyline,Dodgers,-120,0.61,won\n",
                encoding="utf-8",
            )
            output = io.StringIO()
            with redirect_stdout(output):
                rc = main(["walk-forward", "--input", str(path), "--bankroll", "300", "--max-rows", "5"])
        self.assertEqual(rc, 0)
        self.assertIn("Walk-Forward Test Summary", output.getvalue())


class AdapterUnitTests(unittest.TestCase):
    def test_kalshi_quote_normalization(self):
        adapter = KalshiMarketData()
        quote = adapter.quote_from_market({"ticker": "TEST", "title": "Test", "yes_bid": 42, "yes_ask": 48, "last_price": 45, "status": "active"})
        self.assertEqual(quote.ticker, "TEST")
        self.assertAlmostEqual(quote.implied_probability_mid or 0, 0.45)

    def test_mlb_game_dataclass(self):
        game = MlbGame(1, "2024-06-01", "Away", "Home", "A Pitcher", "H Pitcher", "Park", "Scheduled")
        self.assertEqual(game.home_team, "Home")

    def test_the_odds_api_can_be_constructed_without_key(self):
        adapter = TheOddsApi()
        self.assertFalse(adapter.available)
        with self.assertRaises(AdapterError):
            adapter.odds("baseball_mlb", ["h2h"])

    def test_normalize_mlb_moneyline_payload(self):
        payload = [
            {
                "id": "evt1",
                "sport_key": "baseball_mlb",
                "commence_time": "2026-06-18T23:10:00Z",
                "home_team": "Dodgers",
                "away_team": "Mets",
                "bookmakers": [
                    {
                        "key": "draftkings",
                        "title": "DraftKings",
                        "markets": [
                            {"key": "h2h", "outcomes": [{"name": "Mets", "price": 135}, {"name": "Dodgers", "price": -150}]}
                        ],
                    }
                ],
            }
        ]
        rows = normalize_odds_api_payload(payload, "baseball_mlb")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].outcome.market, "moneyline")
        self.assertEqual(rows[0].outcome.sport, "MLB")
        self.assertEqual(rows[0].bookmaker_key, "draftkings")
        self.assertAlmostEqual(sum(row.outcome.model_prob for row in rows), 1.0)

    def test_normalize_pitcher_strikeouts_and_soccer_payloads(self):
        prop_payload = {
            "id": "evt2",
            "home_team": "Tigers",
            "away_team": "Guardians",
            "bookmakers": [
                {
                    "key": "fanduel",
                    "title": "FanDuel",
                    "markets": [
                        {
                            "key": "pitcher_strikeouts",
                            "outcomes": [
                                {"name": "Over", "description": "Tarik Skubal", "point": 6.5, "price": 115},
                                {"name": "Under", "description": "Tarik Skubal", "point": 6.5, "price": -145},
                            ],
                        }
                    ],
                }
            ],
        }
        prop_rows = normalize_odds_api_payload(prop_payload, "baseball_mlb")
        self.assertEqual(len(prop_rows), 2)
        self.assertEqual(prop_rows[0].outcome.market, "pitcher_ks")
        self.assertEqual(prop_rows[0].player, "Tarik Skubal")
        self.assertIn("Over 6.5 Ks", prop_rows[0].outcome.selection)

        soccer_payload = [
            {
                "id": "evt3",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "bookmakers": [
                    {
                        "key": "betmgm",
                        "title": "BetMGM",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Arsenal", "price": 110},
                                    {"name": "Draw", "price": 260},
                                    {"name": "Chelsea", "price": 250},
                                ],
                            }
                        ],
                    }
                ],
            }
        ]
        soccer_rows = normalize_odds_api_payload(soccer_payload, "soccer_epl")
        self.assertEqual(len(soccer_rows), 3)
        self.assertEqual(soccer_rows[1].outcome.selection, "Draw")
        self.assertEqual(soccer_rows[1].outcome.sport, "Soccer")
        self.assertAlmostEqual(sum(row.outcome.model_prob for row in soccer_rows), 1.0)


if __name__ == "__main__":
    unittest.main()
