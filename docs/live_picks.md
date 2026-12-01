# Live Picks Flow

This engine is analysis-only. It does not place wagers.

## Purpose

`live-picks` turns live sportsbook odds into model-backed candidates only when a model probability exists for the exact event/market/selection.

It deliberately avoids using no-vig sportsbook probability as a fake model edge.

## Flow

```text
The Odds API live odds
  -> normalize to OddsApiMarketOutcome
  -> load model probabilities from JSON
  -> join exact event_id + market + selection
  -> keep best available book line per selection
  -> filter by edge/EV/price guards
  -> size with bankroll config
```

## Bankroll defaults

Current local config:

```text
Bankroll: $300
Unit size: $3
Max bet: $6
Max daily exposure: $15
Risk profile: beginner_conservative
```

## Projection file format

Default path:

```text
data/model_probabilities.json
```

Shape:

```json
[
  {
    "event_id": "the-odds-api-event-id",
    "market": "moneyline",
    "selection": "New York Mets",
    "model_prob": 0.575
  }
]
```

Supported wrapper shape:

```json
{
  "probabilities": [
    {
      "event_id": "the-odds-api-event-id",
      "market": "moneyline",
      "selection": "New York Mets",
      "model_prob": 0.575
    }
  ]
}
```

## Generating MLB or soccer model probabilities

Use `generate-model-probs` before `live-slate` when you want the daily Discord/report flow to use real model-backed probabilities instead of market leans:

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli generate-model-probs \
  --market mlb_moneyline \
  --output data/model_probabilities.json
```

For soccer live slates:

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli generate-model-probs \
  --market soccer \
  --sport-key soccer_fifa_world_cup \
  --soccer-ratings data/world_cup_team_ratings.csv \
  --soccer-neutral-site \
  --output data/model_probabilities.json
```

What MLB generation does:

- pulls live MLB moneyline rows from The Odds API to get event IDs and team selections;
- pulls public no-key MLB Stats API standings for team records/runs;
- projects each game with `mlb_standings_probables_adjustable_v2`: shrunken team strength plus home-field advantage, public probable-pitcher schedule metadata, and optional caller-supplied verified local adjustments;
- writes exact `(event_id, market, selection, model_prob)` rows for `live-picks`/`live-slate`.

What soccer generation does:

- pulls live soccer `h2h`, `totals`, and `spreads` rows from The Odds API to get event IDs, teams, selections, and total points;
- matches teams to a local ratings CSV (default `data/world_cup_team_ratings.csv`);
- projects 1X2/moneyline and totals with `soccer_poisson_ratings_v1` using the existing Elo/attack/defense/tempo ratings and independent Poisson goal model;
- writes exact soccer `(event_id, market, selection, model_prob)` rows compatible with `live-picks`/`live-slate`.

What it does **not** do:

- it does not copy no-vig sportsbook probabilities into `model_prob`;
- it does not use American odds to form probabilities;
- MLB skips events when public standings data is missing or teams have fewer than `--min-games` games;
- soccer skips events when either team is missing from the configured ratings CSV.

These baselines are labeled `low_approximate` because they are intentionally transparent and conservative; they do not yet include confirmed starters, injuries, weather, or lineup news. Use them for analysis-only paper tracking unless/until a stronger model is added.

## Commands

Inspect live odds without making picks:

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli live-odds --market mlb_moneyline --limit 20
```

Rank model-backed picks:

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli live-picks \
  --market mlb_moneyline \
  --model-probs data/model_probabilities.json \
  --limit 10
```

Soccer example:

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli live-picks \
  --market soccer \
  --sport-key soccer_epl \
  --model-probs data/model_probabilities.json
```

## Safety guards

Defaults:

```text
min edge: 3 percentage points over book implied
min EV: 2% per unit
min odds: -500
max odds: +2000
best-line dedupe: enabled
```

If no model probability is present, output says no picks instead of generating fake edges.
