from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


class OddsError(ValueError):
    """Raised when odds are invalid."""


def american_to_decimal(american: int) -> float:
    """Convert American odds to decimal odds.

    +150 -> 2.50, -120 -> 1.833333...
    American odds of 0 are invalid.
    """
    if american == 0:
        raise OddsError("American odds cannot be 0")
    if american > 0:
        return 1.0 + american / 100.0
    return 1.0 + 100.0 / abs(american)


def american_to_implied_prob(american: int) -> float:
    """Convert American odds to raw implied probability including sportsbook margin."""
    if american == 0:
        raise OddsError("American odds cannot be 0")
    if american > 0:
        return 100.0 / (american + 100.0)
    return abs(american) / (abs(american) + 100.0)


def decimal_to_american(decimal_odds: float) -> int:
    """Convert decimal odds to nearest integer American odds."""
    if decimal_odds <= 1.0:
        raise OddsError("Decimal odds must be > 1.0")
    if decimal_odds >= 2.0:
        return round((decimal_odds - 1.0) * 100.0)
    return round(-100.0 / (decimal_odds - 1.0))


def no_vig_probabilities(american_odds: Iterable[int]) -> list[float]:
    """Remove vig by normalizing implied probabilities to sum to 1.

    This supports two-way markets and N-way markets such as soccer 1X2.
    """
    raw = [american_to_implied_prob(o) for o in american_odds]
    total = sum(raw)
    if total <= 0:
        raise OddsError("Market implied probability total must be positive")
    return [p / total for p in raw]


@dataclass(frozen=True)
class MarketOutcome:
    event_id: str
    sport: str
    market: str
    selection: str
    american_odds: int
    model_prob: float

    @property
    def decimal_odds(self) -> float:
        return american_to_decimal(self.american_odds)

    @property
    def implied_prob(self) -> float:
        return american_to_implied_prob(self.american_odds)

    @property
    def expected_value_per_unit(self) -> float:
        """EV per 1 unit risked: p*(decimal-1) - (1-p)."""
        return self.model_prob * (self.decimal_odds - 1.0) - (1.0 - self.model_prob)

    @property
    def edge_vs_implied(self) -> float:
        """Model probability minus raw implied probability."""
        return self.model_prob - self.implied_prob

    def validate(self) -> None:
        if not self.event_id or not self.sport or not self.market or not self.selection:
            raise OddsError("Outcome identity fields are required")
        if not 0.0 <= self.model_prob <= 1.0:
            raise OddsError("Model probability must be between 0 and 1")
        american_to_decimal(self.american_odds)
