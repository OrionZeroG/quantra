"""Top-level soccer edge engine orchestration."""
from __future__ import annotations

from .data import FixtureOdds
from .odds import edge_record, no_vig_from_american
from .poisson import fair_american, market_probs
from .ratings import ProjectionConfig, TeamRating, project_lambdas


def analyze_fixture(fixture: FixtureOdds, ratings: dict[str, TeamRating],
                    cfg: ProjectionConfig = ProjectionConfig()) -> dict:
    home = ratings[fixture.home_team]
    away = ratings[fixture.away_team]
    lam_h, lam_a = project_lambdas(home, away, fixture.neutral_site, cfg)
    probs = market_probs(lam_h, lam_a)

    bets = [
        edge_record("1X2", fixture.home_team, probs["home"], fixture.odds_home),
        edge_record("1X2", "Draw", probs["draw"], fixture.odds_draw),
        edge_record("1X2", fixture.away_team, probs["away"], fixture.odds_away),
    ]
    if fixture.odds_dnb_home is not None:
        bets.append(edge_record("DNB", fixture.home_team, probs["dnb_home"], fixture.odds_dnb_home))
    if fixture.odds_dnb_away is not None:
        bets.append(edge_record("DNB", fixture.away_team, probs["dnb_away"], fixture.odds_dnb_away))
    if fixture.odds_over25 is not None:
        bets.append(edge_record("Total 2.5", "Over", probs["over"], fixture.odds_over25))
    if fixture.odds_under25 is not None:
        bets.append(edge_record("Total 2.5", "Under", probs["under"], fixture.odds_under25))
    if fixture.odds_btts_yes is not None:
        bets.append(edge_record("BTTS", "Yes", probs["btts_yes"], fixture.odds_btts_yes))
    if fixture.odds_btts_no is not None:
        bets.append(edge_record("BTTS", "No", probs["btts_no"], fixture.odds_btts_no))

    book_1x2_no_vig = no_vig_from_american({
        fixture.home_team: fixture.odds_home,
        "Draw": fixture.odds_draw,
        fixture.away_team: fixture.odds_away,
    })

    return {
        "match": f"{fixture.home_team} vs {fixture.away_team}",
        "expected_goals": {fixture.home_team: lam_h, fixture.away_team: lam_a},
        "model_probs": probs,
        "fair_odds": {k: fair_american(v) for k, v in probs.items() if 0 < v < 1},
        "book_1x2_no_vig": book_1x2_no_vig,
        "edges": sorted(bets, key=lambda r: float(r["ev_per_unit"]), reverse=True),
    }


def explain_pick(edge: dict) -> str:
    stake_pct = 100.0 * float(edge["kelly_25pct_capped"])
    return (
        f"{edge['market']} {edge['selection']} at {edge['odds']:+.0f}: "
        f"model {100*float(edge['model_prob']):.1f}% vs book implied "
        f"{100*float(edge['book_implied']):.1f}%, EV {100*float(edge['ev_per_unit']):+.1f}%/unit, "
        f"suggested bankroll stake {stake_pct:.2f}% (25% Kelly capped)."
    )
