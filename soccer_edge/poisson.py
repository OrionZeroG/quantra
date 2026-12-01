"""Poisson score model for soccer 1X2, totals, BTTS, and draw-no-bet.

This v1 intentionally uses independent Poisson team goals. It is simple,
explainable, works offline, and can later be upgraded to Dixon-Coles/bivariate
Poisson once historical data volume is available.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class MatchProjection:
    home_team: str
    away_team: str
    lambda_home: float
    lambda_away: float
    neutral_site: bool = True


def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def score_matrix(lambda_home: float, lambda_away: float, max_goals: int = 10) -> list[list[float]]:
    """P(home_goals=i, away_goals=j); tail beyond max_goals is usually tiny."""
    hp = [poisson_pmf(i, lambda_home) for i in range(max_goals + 1)]
    ap = [poisson_pmf(j, lambda_away) for j in range(max_goals + 1)]
    return [[hp[i] * ap[j] for j in range(max_goals + 1)] for i in range(max_goals + 1)]


def market_probs(lambda_home: float, lambda_away: float, total_line: float = 2.5,
                 max_goals: int = 10) -> dict[str, float]:
    matrix = score_matrix(lambda_home, lambda_away, max_goals)
    home = draw = away = over = under = btts_yes = 0.0
    for hg, row in enumerate(matrix):
        for ag, p in enumerate(row):
            if hg > ag:
                home += p
            elif hg == ag:
                draw += p
            else:
                away += p
            if hg + ag > total_line:
                over += p
            else:
                under += p
            if hg > 0 and ag > 0:
                btts_yes += p
    # Add tiny truncation tail back proportionally to maintain sane sums.
    x12_sum = home + draw + away
    if x12_sum > 0:
        home, draw, away = home / x12_sum, draw / x12_sum, away / x12_sum
    ou_sum = over + under
    if ou_sum > 0:
        over, under = over / ou_sum, under / ou_sum
    btts_no = 1.0 - btts_yes  # exact-ish at max 10; tail mostly both teams scored
    return {
        "home": home,
        "draw": draw,
        "away": away,
        "dnb_home": home / (home + away) if home + away else 0.0,
        "dnb_away": away / (home + away) if home + away else 0.0,
        "over": over,
        "under": under,
        "btts_yes": btts_yes,
        "btts_no": btts_no,
    }


def fair_american(prob: float) -> float:
    if not 0 < prob < 1:
        raise ValueError("prob must be between 0 and 1")
    dec = 1.0 / prob
    return -100.0 / (dec - 1.0) if dec < 2 else (dec - 1.0) * 100.0
