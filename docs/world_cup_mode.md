# World Cup slate mode

`world-cup-slate` is the user-facing shortcut for World Cup soccer markets. It wraps the existing soccer probability generator and live slate report with World Cup-safe defaults:

```bash
python -m sports_edge_engine.cli world-cup-slate
```

Defaults:

- `--sport-key soccer_fifa_world_cup`
- `--soccer-ratings data/world_cup_team_ratings.csv`
- `--model-output data/model_probabilities_soccer_world_cup.json`
- `--output-dir reports/daily`
- report filename: `<date>-world_cup.md` so it does not overwrite generic soccer or MLB slates
- neutral-site soccer projections by default (`--soccer-neutral-site`; use `--no-soccer-neutral-site` only when the fixture should receive home-field xG)
- event-level enrichment is opt-in with `--event-markets {none,goals,props,all}` (default `none`) and bounded by `--max-event-enrichment-events 8`

The command first pulls bulk World Cup odds. When `--event-markets goals` or `all` is set, it also queries the event odds endpoint for up to the configured maximum events and appends any provider-returned `h2h`, `totals`, `spreads`, `btts`, and `team_totals` rows. Existing bulk rows are not overwritten, exact duplicate event/book/market/selection/price rows are removed, and per-event `AdapterError`s are skipped without printing request details. When `--event-markets props` or `all` is set, supported soccer player prop rows are included as **model unavailable** only; no player-prop probabilities are generated.

The command pulls live World Cup odds, generates local model probabilities from the ratings + Poisson xG model, writes the model JSON, then writes a World Cup-specific Markdown slate report. The report explicitly separates:

- `Moneyline (1X2)` markets
- `Goals / Totals` markets
- `BTTS` markets
- `Team totals` markets
- `Other World Cup markets` when present

Examples:

```bash
# Generate model probabilities and a dated World Cup report
python -m sports_edge_engine.cli world-cup-slate --date 2026-06-19

# Print the Discord-compatible summary without sending anything
python -m sports_edge_engine.cli world-cup-slate --discord print

# Explicit send path; webhook URL is read from the env var and never printed
python -m sports_edge_engine.cli world-cup-slate --discord send --dry-run
```

This remains analysis-only. It does not connect to sportsbooks, place wagers, print secrets, or fabricate picks when model probabilities cannot be generated. Soccer player props may be normalized when explicitly fetched from event markets, but they remain model-unavailable and are skipped for picks until a player-level model/data source exists.
