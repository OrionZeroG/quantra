# Sports Edge Engine API/Data Roadmap

This project runs offline with sample data first, then plugs into live APIs behind adapters.

## Best MVP stack

| Need | Recommended source | Cost/key | Notes |
|---|---|---|---|
| MLB schedule, scores, probable pitchers | MLB Stats API | No key | `https://statsapi.mlb.com/api/`; great for schedules/game feeds/probables, not odds |
| MLB historical/player stats | pybaseball / Baseball Savant / FanGraphs | No key/package | Statcast, pitching/batting features, strikeout modeling |
| Live odds + MLB props + soccer odds | The Odds API | API key; free/paid tiers | Simple JSON API; supports MLB h2h and selected MLB player props like pitcher Ks |
| Soccer historical odds/results | football-data.co.uk | No key | CSV historical results and odds for model backtests |
| Soccer fixtures/lineups/injuries/World Cup | API-Football or Sportmonks | API key; free/paid tiers | Better soccer context than generic odds APIs |
| Production odds/props/line movement | OpticOdds / OddsJam / SportsDataIO / Sportradar | Paid/sales | Deeper props, historical line movement, settlement, broad book coverage |

## Coverage matrix

| Source | MLB ML | MLB props | Soccer/WC odds | Injuries/lineups | Historical results | Odds history |
|---|---:|---:|---:|---:|---:|---:|
| MLB Stats API | No odds | No odds | No | Probables/lineups near game | Yes | No |
| pybaseball | No odds | No odds | No | No | Yes/player stats | No |
| football-data.co.uk | No | No | Historical soccer odds | No | Yes | CSV odds |
| The Odds API | Yes | Yes, selected MLB props | Yes | No | Limited scores | Yes |
| API-Football | No MLB | Limited/no props | Yes | Yes | Yes | Some odds |
| Sportmonks | No MLB | No MLB | Yes | Yes | Yes | Odds plans |
| SportsDataIO | Yes | Yes | Depends package | Yes | Yes | Yes |
| OpticOdds/OddsJam | Yes | Yes | Yes | Some | Settlement/results | Yes |
| Sportradar | Yes | Yes | Yes | Yes | Yes | Yes |

## Algorithm roadmap

### MLB moneyline

1. Baseline: Elo/Glicko with starting pitcher adjustment.
2. V1 model: transparent logistic model using:
   - starter quality
   - bullpen quality/rest
   - offense vs pitcher handedness
   - home field
   - travel/rest
   - park/weather later
3. V2 model: LightGBM/XGBoost/CatBoost classifier once we have historical feature tables.
4. Calibration: Platt scaling or isotonic regression.
5. Evaluation: closing line value (CLV), Brier score, log loss, ROI after vig.

### MLB player props

#### Pitcher strikeouts

- Project batters faced.
- Project K probability per batter.
- Use Poisson/negative-binomial distribution for over/under lines.
- Upgrade later with pitcher pitch count, umpire, lineup K rates, weather, recent velocity.

#### Batter props

- Project plate appearances.
- Simulate hit/total-base/home-run event probabilities.
- Use pitcher handedness, batter splits, park HR factor, weather, lineup slot.

### Soccer / World Cup

1. Baseline: Elo/xG adjusted independent Poisson goals.
2. Markets: 1X2, draw-no-bet, totals, BTTS.
3. Upgrade: Dixon-Coles low-score correction, bivariate Poisson, xG-based team attack/defense ratings.
4. World Cup-specific: neutral site, tournament incentives, rotation risk, knockout extra-time handling.

## Adapter plan

Create adapters under `sports_edge_engine/adapters/`:

```text
mlb_statsapi.py       # schedule/probable pitchers/game feed
pybaseball_loader.py  # optional package adapter for statcast/player features
odds_api.py           # The Odds API current odds + props + historical odds
football_data.py      # football-data.co.uk CSV loader
api_football.py       # soccer fixtures/lineups/injuries
```

All adapters should return internal dataclasses, not raw provider JSON. That keeps the model stable if providers change.

## Safety / betting constraints

- Analysis only; no automatic sportsbook execution.
- No guaranteed-profit claims.
- Track every recommendation, result, and closing line.
- Use fractional Kelly, capped per bet.
- No parlays/chasing/martingale in v1.
- Bet only when edge clears threshold and input data is fresh.
