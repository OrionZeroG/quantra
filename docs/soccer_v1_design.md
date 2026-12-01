# v1 Soccer / World Cup Betting Edge Engine

Practical v1 goal: produce explainable local picks for World Cup-style soccer markets with no paid data or API keys required. It is **not** a guaranteed-profit system; it identifies when our model probability is higher than the sportsbook implied probability.

## Markets covered

1. **1X2 / moneyline**: home win, draw, away win. Soccer can end in draws, so this is a 3-way market.
2. **Draw No Bet (DNB)**: team wins = win; draw = stake refunded; team loses = loss. Model probability is `P(team win) / (P(team win) + P(opponent win))` because draws push.
3. **Totals 2.5**: over/under total goals from Poisson score matrix.
4. **BTTS**: both teams to score yes/no from same score matrix. Keep as secondary in v1 because independent Poisson misses correlation/style effects.

## Model approach

### Team expected goals

Use a transparent Elo/xG-ish prior:

```text
strength_adj = 10 ** (((home_elo - away_elo) / 400) * elo_goal_scale)
lambda_home = base_goals_per_team * home_attack * away_defense * strength_adj + home_field
lambda_away = base_goals_per_team * away_attack * home_defense / strength_adj
```

Defaults:
- `base_goals_per_team = 1.25` for international tournaments.
- `elo_goal_scale = 0.32` to soften Elo translation into goal expectation.
- `home_field_goals = 0.0` for neutral World Cup matches; set about `0.18` for actual host-country home edge.
- Attack/defense multipliers default to `1.0`; can be hand-rated or learned from historical goals/xG later.

### Score probabilities

Assume independent Poisson goals:

```text
P(score h-a) = Pois(h; lambda_home) * Pois(a; lambda_away)
```

Then sum the score matrix:
- 1X2: h>a, h=a, h<a.
- Totals: h+a > 2.5.
- BTTS yes: h>0 and a>0.
- DNB: condition win probability on non-draw outcomes.

Upgrade path: Dixon-Coles low-score adjustment, bivariate Poisson/shared covariance, or time-decay fit from match history.

## Odds/edge logic

- Convert American odds to implied probability.
- Remove vig from 1X2 market for comparison using proportional normalization.
- Expected value per 1 unit staked: `p * profit_if_win - (1-p)`.
- Stake sizing: 25% Kelly, capped at 3% bankroll per bet, and only bet if EV exceeds a configured threshold such as +2%.

## Free/no-key data sources

Offline/no-key v1:
- Local CSV of ratings and fixtures/odds; sample files included.
- Kaggle/FiveThirtyEight-style historical international data if already downloaded manually.
- football-data.co.uk CSVs for club leagues (no key) for model development patterns; World Cup coverage is limited.
- worldfootballR / openfootball GitHub datasets can be manually downloaded into CSV form.

Optional live/free-ish later:
- The Odds API, API-Football, Sportmonks etc. usually need keys/free tiers; put adapters behind `adapters/` and cache responses locally.
- OddsPortal scraping may violate terms and is brittle; avoid for a production app.

## Implemented stdlib-only modules

- `soccer_edge.ratings`: `TeamRating`, `ProjectionConfig`, `project_lambdas()`.
- `soccer_edge.poisson`: `market_probs()`, `score_matrix()`, `fair_american()`.
- `soccer_edge.odds`: American odds conversion, no-vig, EV, fractional Kelly.
- `soccer_edge.data`: CSV loaders for ratings and fixture odds.
- `soccer_edge.engine`: `analyze_fixture()` and `explain_pick()`.
- `run_soccer_demo.py`: offline sample run.

## User-facing pick explanation template

For a non-expert user, every pick should include:

```text
Market/selection at offered odds.
Our model win probability vs sportsbook implied probability.
Expected value per $1 staked.
Suggested fractional Kelly stake.
Plain-language reason: e.g. stronger rating/attack creates higher expected goals; draw risk handled separately for DNB.
```

## Risk controls for v1

- Do not bet negative EV even if the team is likely to win.
- Use minimum EV threshold, e.g. +2% or +3%.
- Cap each bet at 1-3% of bankroll; soccer models are noisy.
- Prefer DNB/Asian handicap style markets for casual users because draw risk is easier to explain.
- Flag BTTS/totals as lower confidence until calibrated with historical totals.
