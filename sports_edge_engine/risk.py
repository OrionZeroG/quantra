from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable

from .odds import MarketOutcome


class RiskError(ValueError):
    """Raised when risk configuration is invalid."""


@dataclass(frozen=True)
class RiskPolicy:
    daily_exposure_cap_fraction: float = 0.08
    per_sport_cap_fraction: float = 0.05
    per_event_cap_fraction: float = 0.03
    min_model_prob: float = 0.01
    max_model_prob: float = 0.99
    max_recommendations_per_day: int = 20

    def validate(self) -> None:
        for name in ("daily_exposure_cap_fraction", "per_sport_cap_fraction", "per_event_cap_fraction"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise RiskError(f"{name} must be between 0 and 1")
        if not 0.0 <= self.min_model_prob <= self.max_model_prob <= 1.0:
            raise RiskError("Model probability bounds are invalid")
        if self.max_recommendations_per_day < 1:
            raise RiskError("At least one recommendation must be allowed")


def apply_exposure_caps(
    candidates: Iterable[tuple[MarketOutcome, float]],
    bankroll: float,
    policy: RiskPolicy,
) -> list[tuple[MarketOutcome, float, list[str]]]:
    """Apply daily, sport, and event caps to proposed stakes.

    Returns (outcome, final_stake, warnings). Stakes may be reduced to fit caps.
    """
    if bankroll <= 0:
        raise RiskError("Bankroll must be positive")
    policy.validate()
    daily_cap = bankroll * policy.daily_exposure_cap_fraction
    sport_cap = bankroll * policy.per_sport_cap_fraction
    event_cap = bankroll * policy.per_event_cap_fraction
    daily_used = 0.0
    sport_used: dict[str, float] = {}
    event_used: dict[str, float] = {}
    accepted: list[tuple[MarketOutcome, float, list[str]]] = []

    # Highest EV first, then largest edge, so scarce daily capacity goes to best signals.
    ordered = sorted(candidates, key=lambda x: (x[0].expected_value_per_unit, x[0].edge_vs_implied), reverse=True)
    for outcome, proposed in ordered:
        warnings: list[str] = []
        if len(accepted) >= policy.max_recommendations_per_day:
            continue
        outcome.validate()
        if not policy.min_model_prob <= outcome.model_prob <= policy.max_model_prob:
            warnings.append("model_probability_outside_safety_bounds")
            proposed = 0.0
        available = min(
            proposed,
            daily_cap - daily_used,
            sport_cap - sport_used.get(outcome.sport, 0.0),
            event_cap - event_used.get(outcome.event_id, 0.0),
        )
        final = round(max(0.0, available), 2)
        if final < proposed:
            warnings.append("stake_reduced_by_exposure_cap")
        if final <= 0:
            continue
        daily_used += final
        sport_used[outcome.sport] = sport_used.get(outcome.sport, 0.0) + final
        event_used[outcome.event_id] = event_used.get(outcome.event_id, 0.0) + final
        accepted.append((outcome, final, warnings))
    return accepted


def today_key() -> str:
    return date.today().isoformat()
