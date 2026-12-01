# The Odds API ingestion path

This project treats The Odds API as an optional, read-only odds feed. It never stores API keys and it can be imported/tested without `THE_ODDS_API_KEY`.

## Implemented adapter surface

File: `sports_edge_engine/adapters/the_odds_api.py`

- `TheOddsApi()`
  - Reads `THE_ODDS_API_KEY` from the environment if present.
  - `available` is `False` when the key is absent.
  - Live methods raise `AdapterError("THE_ODDS_API_KEY is not configured; live The Odds API ingestion is disabled")` when no key is configured.
- `mlb_moneylines(bookmakers=None)`
  - Calls `/sports/baseball_mlb/odds` with market `h2h`.
  - Normalizes team prices to `MarketOutcome(..., sport="MLB", market="moneyline", selection=<team>)`.
- `mlb_pitcher_strikeout_props(event_id, bookmakers=None)`
  - Calls `/sports/baseball_mlb/events/{event_id}/odds` with market `pitcher_strikeouts`.
  - Normalizes outcomes like `Over/Under + description + point` to selections such as `Tarik Skubal Over 6.5 Ks` and market `pitcher_ks`.
- `soccer_odds(sport_key="soccer_epl", bookmakers=None)`
  - Calls soccer sport keys with the stable core markets `h2h`, `totals`, and `spreads`.
  - Normalizes soccer 1X2 `h2h` rows, including `Draw`, as a 3-way `moneyline` market for compatibility with the existing no-vig logic.
  - Normalizes totals as `market="totals"`, selections like `Over 2.5` / `Under 2.5`, and preserves the line in `OddsApiMarketOutcome.point`.
  - Normalizes spreads/handicap rows as `market="spreads"` when present; these are model-unavailable for picks until a spread model is added.
- `soccer_event_odds(sport_key, event_id, markets, bookmakers=None)`
  - Fetches explicit per-event soccer markets, including `btts`, `team_totals`, or opt-in player/prop market keys when the API plan and bookmaker expose them.
  - Normalizes BTTS as `market="both_teams_to_score"`, team totals as `market="team_totals"` (for example `France Over 1.5 team goals`), and player prop payloads with a provider `description` to selections such as `Kylian Mbappe Over 2.5`, preserving `player="Kylian Mbappe"`.

## Normalization model

The Odds API payload shape is:

```text
event -> bookmakers[] -> markets[] -> outcomes[]
```

`normalize_odds_api_payload(payload, sport_key, model_probabilities=None)` returns `OddsApiMarketOutcome` rows. Each row contains:

- `outcome`: the core `MarketOutcome` used by the engine.
- `bookmaker_key` / `bookmaker_title`: provider metadata retained outside `MarketOutcome`.
- `commence_time`, `home_team`, `away_team`: event context.
- `point`: spread/total/prop line where present.
- `player`: for player props, sourced from The Odds API `description` field.
- `provider_market_key`: the original provider market key (`h2h`, `pitcher_strikeouts`, etc.).

Provider market mapping:

| The Odds API market | Engine market |
|---|---|
| `h2h` | `moneyline` |
| `pitcher_strikeouts` | `pitcher_ks` |
| `btts` | `both_teams_to_score` |
| `team_totals` | `team_totals` |
| soccer `player_*` props | provider key preserved, with player name in selection/player metadata |
| other keys | preserved as-is |

`MarketOutcome` requires `model_prob`. Raw odds feeds do not include a model probability, so normalization follows this rule:

1. If `model_probabilities` is supplied, lookup by `(event_id, canonical_market, selection)`.
2. Otherwise, use the no-vig probability from sibling outcomes in the same bookmaker/market as a neutral baseline.

The fallback is intentionally neutral: it lets rows validate and flow through demos/tests, but it should not be interpreted as a model edge. Live pick/slate commands join explicit model probabilities and omit/mark rows without a matching model probability as model-unavailable so no paper/model-backed picks are created from no-vig baselines.

## Soccer World Cup market/model readiness

Current normalization is World-Cup-ready for provider payloads in these soccer market families:

| Family | Provider keys | Normalized status | Local model status |
|---|---|---|---|
| 1X2 / moneyline | `h2h` | supported as `moneyline` including `Draw` | modeled by `soccer_poisson_ratings_v1` |
| Full-match goal totals | `totals` | supported as `totals` with `point` | modeled by `soccer_poisson_ratings_v1` |
| Spreads/handicap | `spreads` | normalized/preserved | model-unavailable; skipped for picks |
| Both teams to score | `btts` | supported as `both_teams_to_score` | modeled by `soccer_poisson_ratings_v1` from projected team goal lambdas |
| Team totals | `team_totals` | supported with team in selection and `point` | modeled by `soccer_poisson_ratings_v1` from the selected team's projected goal lambda |
| Player props | opt-in `player_*` event markets when payload appears | normalized with player metadata | model-unavailable; skipped for picks until player-level data/model exists |

`build_soccer_model_probability_records` emits records for `moneyline`, full-match `totals`, `both_teams_to_score`, and `team_totals` when matching normalized rows are present and both teams have ratings. It does not copy provider implied/no-vig probabilities into unsupported player prop markets. Downstream `join_model_probabilities` omits unmodeled rows, and daily live slates label partial-coverage rows as `model unavailable` rather than fabricating picks.

## No-key local behavior

No real API key is required for development or tests. Example:

```python
from sports_edge_engine.adapters.the_odds_api import TheOddsApi

adapter = TheOddsApi()
if not adapter.available:
    print("The Odds API not configured; use sample data or fixture tests")
```

## Future integration points

- Add a CLI command that prints normalized odds rows when `THE_ODDS_API_KEY` is configured and otherwise prints the no-key guidance above.
- Join MLB moneyline rows to MLB Stats API probable pitchers by team/event time before model scoring.
- For pitcher props, fetch event IDs from the MLB moneyline slate, then call event odds for `pitcher_strikeouts` per event.
- Extend `MarketOutcome` or downstream storage if bookmaker/line-point metadata must be persisted with recommendations.
