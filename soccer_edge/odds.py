"""Odds, vig removal, edge, and Kelly utilities for soccer markets.

Stdlib-only. American odds are accepted as ints (e.g. -110, +175).
"""
from __future__ import annotations


def american_to_decimal(american: float) -> float:
    if american == 0:
        raise ValueError("American odds cannot be zero")
    return 1.0 + (american / 100.0 if american > 0 else 100.0 / abs(american))


def american_to_implied(american: float) -> float:
    dec = american_to_decimal(american)
    return 1.0 / dec


def normalize_probs(raw: dict[str, float]) -> dict[str, float]:
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("probabilities must sum positive")
    return {k: v / total for k, v in raw.items()}


def no_vig_from_american(odds_by_outcome: dict[str, float]) -> dict[str, float]:
    """Proportional vig removal for 2-way or 3-way markets."""
    return normalize_probs({k: american_to_implied(v) for k, v in odds_by_outcome.items()})


def expected_value_per_unit(prob: float, american: float) -> float:
    """Expected profit per 1 unit staked, including losing stake on losses."""
    dec = american_to_decimal(american)
    return prob * (dec - 1.0) - (1.0 - prob)


def kelly_fraction(prob: float, american: float, fraction: float = 0.25, cap: float = 0.03) -> float:
    """Fractional Kelly stake as bankroll fraction, capped for model uncertainty.

    Full Kelly for decimal odds d: f = (p*d - 1)/(d - 1).
    Negative edges return 0.
    """
    dec = american_to_decimal(american)
    b = dec - 1.0
    full = (prob * dec - 1.0) / b
    return max(0.0, min(cap, full * fraction))


def edge_record(market: str, selection: str, model_prob: float, odds: float,
                min_edge: float = 0.02) -> dict[str, float | str | bool]:
    ev = expected_value_per_unit(model_prob, odds)
    implied = american_to_implied(odds)
    return {
        "market": market,
        "selection": selection,
        "odds": odds,
        "model_prob": model_prob,
        "book_implied": implied,
        "edge_prob_points": model_prob - implied,
        "ev_per_unit": ev,
        "kelly_25pct_capped": kelly_fraction(model_prob, odds),
        "bet": ev >= min_edge,
    }
