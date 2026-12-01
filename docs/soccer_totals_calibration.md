# Soccer Totals Calibration

This module exists because the raw Poisson totals model missed Mexico vs South Korea.

## What happened

The original raw model saw:

```text
Under 2.5 -130
Over 2.5 +130
Raw model Under: ~50.3%
Raw model Over: ~49.7%
```

That made `Over 2.5 +130` look positive EV.

The actual better read was the market/human lean: Under. The market was already shaded strongly Under, which likely captured tournament/game-context information our simple Elo Poisson model did not know.

## Fix

` sports_edge_engine/soccer_calibration.py` blends the raw model with the no-vig market total and applies an uncertainty penalty. If the model wants to bet against a strong market totals signal, it must clear a higher bar.

## Command

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli soccer-total \
  --model-under 0.5033 \
  --under-odds -130 \
  --over-odds 130
```

Mexico/Korea replay now returns:

```text
Raw model Under 2.5: 50.33%
Market no-vig Under 2.5: 56.52%
Calibrated Under 2.5: 53.12%
Under odds: -130 | EV after penalties: -8.53%
Over odds: +130 | EV after penalties: 1.75%
Decision: pass
```

## Meaning

The improved model would **not** have fired Over 2.5. It would have said:

```text
PASS — no model-backed bet
```

This is better than forcing an Over call when the edge is marginal and contradicts a strong Under market.

## Still needed

- lineup/news inputs
- closing-line tracking
- walk-forward paper record across many matches
- separate logic for live/in-game totals

## Ratings input coverage

A broader offline national-team ratings file now lives at `data/world_cup_team_ratings.csv`, with loader validation in `soccer_edge.data.load_world_cup_ratings()`. See `docs/international_team_ratings.md` for provenance and the explicit note that attack/defense/tempo fields are approximate priors. The Mexico/South Korea regression pair is covered directly (Mexico Elo `1881`, South Korea Elo `1786`) so those runs no longer depend on missing local ratings or neutral defaults.
