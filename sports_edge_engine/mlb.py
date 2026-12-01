from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

from .odds import MarketOutcome, no_vig_probabilities


@dataclass(frozen=True)
class TeamProfile:
    name: str
    offense_index: float = 1.0      # 1.10 = 10% better than league average
    bullpen_index: float = 1.0      # lower is better run prevention
    rest_edge: float = 0.0          # small logit adjustment


@dataclass(frozen=True)
class PitcherProfile:
    name: str
    team: str
    handedness: str
    era_index: float = 1.0          # lower is better
    whip_index: float = 1.0         # lower is better
    k_rate: float = 0.225
    bb_rate: float = 0.08
    projected_innings: float = 5.7


@dataclass(frozen=True)
class MoneylineGame:
    event_id: str
    away_team: TeamProfile
    home_team: TeamProfile
    away_pitcher: PitcherProfile
    home_pitcher: PitcherProfile
    away_odds: int
    home_odds: int
    park_note: str = "neutral park/weather adjustment"


@dataclass(frozen=True)
class StrikeoutProp:
    event_id: str
    pitcher: PitcherProfile
    opponent_team: str
    opponent_k_rate_vs_hand: float
    line: float
    over_odds: int
    under_odds: int
    league_k_rate: float = 0.225
    batters_per_inning: float = 4.25


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def pitcher_quality_index(pitcher: PitcherProfile) -> float:
    """Lower is better. Transparent v1 blend; not a black box."""
    return (
        0.38 * pitcher.era_index
        + 0.27 * pitcher.whip_index
        - 0.22 * (pitcher.k_rate / 0.225)
        + 0.13 * (pitcher.bb_rate / 0.08)
    )


def project_moneyline(game: MoneylineGame) -> tuple[float, list[str]]:
    """Return home win probability and plain-English drivers."""
    home_field = 0.15
    starter_delta = pitcher_quality_index(game.away_pitcher) - pitcher_quality_index(game.home_pitcher)
    starter_edge = clamp(starter_delta * 0.55, -0.35, 0.35)
    bullpen_edge = clamp((game.away_team.bullpen_index - game.home_team.bullpen_index) * 0.22, -0.18, 0.18)
    offense_edge = clamp((game.home_team.offense_index - game.away_team.offense_index) * 0.45, -0.25, 0.25)
    rest_edge = clamp(game.home_team.rest_edge - game.away_team.rest_edge, -0.08, 0.08)
    score = home_field + starter_edge + bullpen_edge + offense_edge + rest_edge
    prob_home = sigmoid(score)
    drivers = [
        f"home field logit +{home_field:.2f}",
        f"starter edge {starter_edge:+.2f} ({game.home_pitcher.name} vs {game.away_pitcher.name})",
        f"bullpen edge {bullpen_edge:+.2f}",
        f"offense edge {offense_edge:+.2f}",
        f"rest/travel edge {rest_edge:+.2f}",
        game.park_note,
    ]
    return prob_home, drivers


def moneyline_outcomes(game: MoneylineGame) -> tuple[list[MarketOutcome], dict[str, object]]:
    prob_home, drivers = project_moneyline(game)
    prob_away = 1.0 - prob_home
    fair_away, fair_home = no_vig_probabilities([game.away_odds, game.home_odds])
    outcomes = [
        MarketOutcome(game.event_id, "MLB", "moneyline", game.away_team.name, game.away_odds, prob_away),
        MarketOutcome(game.event_id, "MLB", "moneyline", game.home_team.name, game.home_odds, prob_home),
    ]
    context = {
        "home_probability": prob_home,
        "away_probability": prob_away,
        "book_fair_home_probability": fair_home,
        "book_fair_away_probability": fair_away,
        "drivers": drivers,
    }
    return outcomes, context


def blended_k_rate(prop: StrikeoutProp) -> float:
    return (
        0.55 * prop.pitcher.k_rate
        + 0.35 * prop.opponent_k_rate_vs_hand
        + 0.10 * prop.league_k_rate
    )


def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def poisson_cdf(k: int, lam: float) -> float:
    return sum(poisson_pmf(i, lam) for i in range(k + 1))


def probability_over_line(expected_ks: float, line: float) -> float:
    # For 5.5, over wins at 6+. For whole-number lines, this treats push risk conservatively.
    threshold = math.floor(line)
    raw = 1.0 - poisson_cdf(threshold, expected_ks)
    # Shrink toward 50% because pitch count/news variance makes raw Poisson overconfident.
    return 0.92 * raw + 0.08 * 0.50


def strikeout_outcomes(prop: StrikeoutProp) -> tuple[list[MarketOutcome], dict[str, object]]:
    k_per_batter = blended_k_rate(prop)
    batters_faced = prop.pitcher.projected_innings * prop.batters_per_inning
    expected_ks = batters_faced * k_per_batter
    p_over = probability_over_line(expected_ks, prop.line)
    p_under = 1.0 - p_over
    fair_over, fair_under = no_vig_probabilities([prop.over_odds, prop.under_odds])
    outcomes = [
        MarketOutcome(prop.event_id, "MLB", "pitcher_ks", f"{prop.pitcher.name} Over {prop.line} Ks", prop.over_odds, p_over),
        MarketOutcome(prop.event_id, "MLB", "pitcher_ks", f"{prop.pitcher.name} Under {prop.line} Ks", prop.under_odds, p_under),
    ]
    context = {
        "projected_ks": expected_ks,
        "projected_batters_faced": batters_faced,
        "projected_k_rate": k_per_batter,
        "book_fair_over_probability": fair_over,
        "book_fair_under_probability": fair_under,
        "drivers": [
            f"pitcher K rate {prop.pitcher.k_rate:.1%}",
            f"opponent K rate vs {prop.pitcher.handedness} {prop.opponent_k_rate_vs_hand:.1%}",
            f"projected batters faced {batters_faced:.1f}",
            f"projected strikeouts {expected_ks:.2f}",
        ],
    }
    return outcomes, context


def sample_mlb_card() -> tuple[list[MarketOutcome], list[str]]:
    """Offline demo slate. Replace with MLB Stats API + sportsbook odds later."""
    dodgers = TeamProfile("Dodgers", offense_index=1.13, bullpen_index=0.92, rest_edge=0.02)
    mets = TeamProfile("Mets", offense_index=1.01, bullpen_index=1.04, rest_edge=0.00)
    yamamoto = PitcherProfile("Yoshinobu Yamamoto", "Dodgers", "RHP", era_index=0.82, whip_index=0.86, k_rate=0.282, bb_rate=0.061, projected_innings=5.9)
    senga = PitcherProfile("Kodai Senga", "Mets", "RHP", era_index=0.98, whip_index=1.02, k_rate=0.265, bb_rate=0.098, projected_innings=5.4)
    game = MoneylineGame("MLB-DEMO-001", away_team=mets, home_team=dodgers, away_pitcher=senga, home_pitcher=yamamoto, away_odds=135, home_odds=-150)

    pitcher = PitcherProfile("Tarik Skubal", "Tigers", "LHP", era_index=0.72, whip_index=0.78, k_rate=0.305, bb_rate=0.048, projected_innings=6.1)
    prop = StrikeoutProp("MLB-DEMO-002", pitcher=pitcher, opponent_team="Guardians", opponent_k_rate_vs_hand=0.236, line=6.5, over_odds=115, under_odds=-145)

    outcomes_1, ctx_1 = moneyline_outcomes(game)
    outcomes_2, ctx_2 = strikeout_outcomes(prop)
    drivers_1 = [str(item) for item in cast(list[Any], ctx_1["drivers"])]
    drivers_2 = [str(item) for item in cast(list[Any], ctx_2["drivers"])]
    explanations = [
        "Dodgers/Mets moneyline: " + "; ".join(drivers_1),
        "Skubal K prop: " + "; ".join(drivers_2),
    ]
    return outcomes_1 + outcomes_2, explanations
