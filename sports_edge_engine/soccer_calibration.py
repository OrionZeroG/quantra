from __future__ import annotations

from dataclasses import dataclass

from .odds import american_to_decimal, no_vig_probabilities


@dataclass(frozen=True)
class CalibratedTotalMarket:
    raw_under_prob: float
    market_under_prob: float
    calibrated_under_prob: float
    under_odds: int
    over_odds: int
    uncertainty_penalty: float
    market_contradiction_penalty: float

    @property
    def calibrated_over_prob(self) -> float:
        return 1.0 - self.calibrated_under_prob


@dataclass(frozen=True)
class TotalDecision:
    pick: str
    under_ev: float
    over_ev: float
    calibrated_under_prob: float
    market_under_prob: float


def _clamp_prob(prob: float) -> float:
    return max(0.001, min(0.999, prob))


def _ev(prob: float, american_odds: int) -> float:
    return prob * american_to_decimal(american_odds) - 1.0


def calibrate_total_market(
    *,
    model_under_prob: float,
    under_odds: int,
    over_odds: int,
    market_weight: float = 0.45,
    uncertainty_penalty: float = 0.025,
    market_contradiction_penalty: float = 0.55,
) -> CalibratedTotalMarket:
    """Blend raw soccer total probability with the no-vig totals market.

    Soccer totals are fragile when the model lacks lineups, tempo, manager setup,
    and team-specific xG inputs. This keeps the model from aggressively fighting
    the market unless it has a real edge after uncertainty penalty.
    """

    market_over, market_under = no_vig_probabilities([over_odds, under_odds])
    weight = max(0.0, min(1.0, market_weight))
    raw = _clamp_prob(model_under_prob)
    calibrated_under = (raw * (1.0 - weight)) + (market_under * weight)
    return CalibratedTotalMarket(
        raw_under_prob=raw,
        market_under_prob=market_under,
        calibrated_under_prob=_clamp_prob(calibrated_under),
        under_odds=under_odds,
        over_odds=over_odds,
        uncertainty_penalty=max(0.0, uncertainty_penalty),
        market_contradiction_penalty=max(0.0, market_contradiction_penalty),
    )


def total_market_decision(calibrated: CalibratedTotalMarket, *, min_ev: float = 0.02) -> TotalDecision:
    under_ev = _ev(calibrated.calibrated_under_prob, calibrated.under_odds) - calibrated.uncertainty_penalty
    over_ev = _ev(calibrated.calibrated_over_prob, calibrated.over_odds) - calibrated.uncertainty_penalty

    # If the no-vig market is clearly shaded to one side, require a stronger
    # model edge to bet the opposite side. This is the Mexico/Korea lesson:
    # raw Poisson can hallucinate an Over edge when the market is telling us
    # tournament/game context is lower scoring.
    market_bias = calibrated.market_under_prob - 0.5
    if market_bias > 0 and over_ev > 0:
        over_ev -= market_bias * calibrated.market_contradiction_penalty
    elif market_bias < 0 and under_ev > 0:
        under_ev -= abs(market_bias) * calibrated.market_contradiction_penalty

    pick = "pass"
    if under_ev >= min_ev and under_ev >= over_ev:
        pick = "Under 2.5"
    elif over_ev >= min_ev and over_ev > under_ev:
        pick = "Over 2.5"

    return TotalDecision(
        pick=pick,
        under_ev=round(under_ev, 6),
        over_ev=round(over_ev, 6),
        calibrated_under_prob=round(calibrated.calibrated_under_prob, 6),
        market_under_prob=round(calibrated.market_under_prob, 6),
    )
