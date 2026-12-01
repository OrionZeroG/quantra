"""Small Elo/xG-ish projection layer for international soccer.

Inputs can come from a local CSV of team ratings, SPI-like ratings, or scraped
fixtures. V1 defaults are conservative and explainable.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TeamRating:
    team: str
    elo: float
    attack: float = 1.0   # >1 means stronger attack than average
    defense: float = 1.0  # <1 means better defense; multiplier on opponent goals
    tempo: float = 1.0    # >1 means more open/high-event games; <1 suppresses totals


@dataclass(frozen=True)
class ProjectionConfig:
    base_goals_per_team: float = 1.25  # international tournaments are lower scoring
    elo_goal_scale: float = 0.32       # 100 Elo ~= +/-0.32 expected-goal ratio in log space
    home_field_goals: float = 0.0      # World Cup mostly neutral; set ~0.18 for home nation
    min_lambda: float = 0.15
    max_lambda: float = 4.0


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def project_lambdas(home: TeamRating, away: TeamRating, neutral_site: bool = True,
                    cfg: ProjectionConfig = ProjectionConfig()) -> tuple[float, float]:
    """Convert Elo + attack/defense multipliers to expected goals.

    Formula:
      strength = 10 ** ((home_elo - away_elo) / 400)
      log adjustment is symmetric and softened by elo_goal_scale.
      lambda_home = base * attack_home * defense_away * strength_adj * tempo_adj + HFA
      lambda_away = base * attack_away * defense_home / strength_adj * tempo_adj

    This is not meant to be a perfect soccer model; it is a transparent v1 prior.
    """
    elo_diff = home.elo - away.elo
    strength_adj = 10 ** ((elo_diff / 400.0) * cfg.elo_goal_scale)
    tempo_adj = clamp((home.tempo * away.tempo) ** 0.5, 0.80, 1.20)
    hfa = 0.0 if neutral_site else cfg.home_field_goals
    lam_home = cfg.base_goals_per_team * home.attack * away.defense * strength_adj * tempo_adj + hfa
    lam_away = cfg.base_goals_per_team * away.attack * home.defense / strength_adj * tempo_adj
    return clamp(lam_home, cfg.min_lambda, cfg.max_lambda), clamp(lam_away, cfg.min_lambda, cfg.max_lambda)
