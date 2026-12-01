from __future__ import annotations

from dataclasses import dataclass


class BankrollError(ValueError):
    """Raised when bankroll or stake inputs are invalid."""


def kelly_fraction(decimal_odds: float, model_prob: float) -> float:
    """Full Kelly fraction of bankroll.

    Formula: f* = (b*p - q) / b, where b = decimal_odds - 1 and q = 1-p.
    Negative values are clipped to 0 because this engine only reports long bets.
    """
    if decimal_odds <= 1.0:
        raise BankrollError("Decimal odds must be > 1.0")
    if not 0.0 <= model_prob <= 1.0:
        raise BankrollError("Model probability must be between 0 and 1")
    b = decimal_odds - 1.0
    q = 1.0 - model_prob
    return max(0.0, (b * model_prob - q) / b)


def fractional_kelly_fraction(decimal_odds: float, model_prob: float, fraction: float) -> float:
    if not 0.0 <= fraction <= 1.0:
        raise BankrollError("Kelly fraction multiplier must be between 0 and 1")
    return kelly_fraction(decimal_odds, model_prob) * fraction


@dataclass(frozen=True)
class BankrollPolicy:
    bankroll: float
    kelly_multiplier: float = 0.25
    max_bet_fraction: float = 0.02
    min_edge_ev: float = 0.0
    min_stake: float = 1.0

    def validate(self) -> None:
        if self.bankroll <= 0:
            raise BankrollError("Bankroll must be positive")
        if not 0 <= self.kelly_multiplier <= 1:
            raise BankrollError("Kelly multiplier must be between 0 and 1")
        if not 0 <= self.max_bet_fraction <= 1:
            raise BankrollError("Max bet fraction must be between 0 and 1")
        if self.min_stake < 0:
            raise BankrollError("Minimum stake cannot be negative")

    def stake_for(self, decimal_odds: float, model_prob: float, ev_per_unit: float) -> float:
        self.validate()
        if ev_per_unit <= self.min_edge_ev:
            return 0.0
        fraction = fractional_kelly_fraction(decimal_odds, model_prob, self.kelly_multiplier)
        capped_fraction = min(fraction, self.max_bet_fraction)
        stake = self.bankroll * capped_fraction
        if stake < self.min_stake:
            return 0.0
        return round(stake, 2)
