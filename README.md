# Quantra

An analysis-only sports betting edge research engine for MLB and soccer. Quantra does not connect to sportsbooks or execute real-money wagers.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Quick start

Requires Python 3.11+ and uses the standard library.

```bash
cp .env.example .env
python3 -m unittest tests.test_engine -v
python3 -m sports_edge_engine.cli demo
```

Live-data and Discord features are optional; add provider credentials to `.env` and export them before use.

The committed bankroll configuration contains illustrative values, not personal account data. Keep API keys, webhook URLs, local reports, and runtime betting records out of Git; the included `.gitignore` excludes their expected paths.

## Design

- `sports_edge_engine/odds.py`
  - American odds conversion: `american_to_decimal`, `american_to_implied_prob`, `decimal_to_american`.
  - No-vig probabilities for two-way and N-way markets: normalize raw implied probabilities.
  - `MarketOutcome` with EV and edge helpers.
- `sports_edge_engine/bankroll.py`
  - Full Kelly: `f* = (b*p - (1-p)) / b`, `b = decimal_odds - 1`.
  - Fractional Kelly multiplier, default 25% Kelly.
  - Per-bet cap and minimum stake filters.
- `sports_edge_engine/risk.py`
  - Daily exposure cap, per-sport cap, per-event cap.
  - Model probability safety bounds and max recommendation count.
  - Highest-EV ordering before allocating scarce daily risk budget.
- `sports_edge_engine/storage.py`
  - Local JSON append store and CSV export.
  - Result tracking schema via `BetRecord`:
    - IDs/timestamps, event/sport/market/selection, odds, model probability, implied probability, edge, EV/unit, stake, status, result P&L, notes.
  - Settlement helper for `won/lost/push/void/open`.
- `sports_edge_engine/report.py`
  - CLI-friendly text report with disclaimer, exposure, and expected value summary.
- `sports_edge_engine/edges.py`
  - Joins exact model probabilities to live odds by `(event_id, market, selection)`.
  - Filters by minimum edge/EV and price guards.
  - Keeps the best available book line per selection before sizing.
- `sports_edge_engine/backtest.py`
  - Historical CSV backtest runner with bankroll sizing, ROI, win rate, drawdown, and stake metrics.
- `sports_edge_engine/settlement.py`
  - Closing-line snapshot, result CSV settlement, CLV updates, and open-pick settlement automation.
- `sports_edge_engine/soccer_calibration.py`
  - Market-aware soccer totals calibration so marginal raw Poisson reads do not fight a strong totals market.
- `sports_edge_engine/cli.py`
  - Working `demo` command for MLB and soccer.
  - `daily` command writes dated Markdown reports.
  - `live-odds` command pulls normalized live odds.
  - `live-picks` command ranks model-backed +EV candidates from live odds + projection JSON.
  - `live-slate` command writes a dated PASS/paper/model-backed slate report and can print or explicitly send a Discord-ready summary.
  - `world-cup-slate` command generates World Cup soccer model probabilities and a dedicated report with Moneyline (1X2), Goals/Totals, BTTS, Team totals, optional player props (model unavailable), and other market sections.
  - `discord-report` command prints or explicitly sends a Discord-ready summary from an existing Markdown report; webhook URL is read from env only and never printed.
  - `backtest` command replays historical CSV picks with the same bankroll rules.
  - `soccer-total` command calibrates raw Over/Under 2.5 reads against market totals.
  - `paper-add`, `paper-settle`, `paper-report`, `paper-snapshot-closing`, and `paper-auto-settle` operate the local paper/CLV tracker.
  - `smoke` command for no-key/configured live data adapters.
  - Optional local persistence to `data/bets.json` and `data/bets.csv`.
- `sports_edge_engine/market_watch.py`
  - Scans active NBA/NCAAB/NHL/NFL moneylines across multiple books.
  - Compares the best available price with the median no-vig probability from other books.
  - Labels output as a `market-consensus watch`, never as an independent model pick.
- `sports_edge_engine/discord.py`
  - Stdlib-only Discord webhook formatter/poster with dry-run support and no secret logging.
- `sports_edge_engine/adapters/`
  - `mlb_statsapi.py`: no-key MLB schedule/probable pitchers/game feed.
  - `the_odds_api.py`: optional API-key adapter for odds/player props/historical odds.
  - `kalshi.py`: read-only public Kalshi prediction-market data adapter.
  - `football_data.py`: football-data.co.uk CSV downloader/loader.
  - `api_football.py` / `sportmonks.py`: optional soccer fixtures/lineups/injuries/odds adapters.
- `docs/the_odds_api_ingestion.md`
  - No-key-safe The Odds API ingestion design for MLB moneylines, MLB pitcher strikeout props, and soccer odds.
  - Provider payload normalization into `MarketOutcome` plus bookmaker/point/player metadata.
- `docs/live_picks.md`
  - Live odds -> model probabilities -> best-line +EV picks flow and projection JSON format.
- `docs/world_cup_mode.md`
  - Dedicated World Cup slate command defaults, output paths, and report sections.
- `docs/soccer_totals_calibration.md`
  - Mexico/Korea regression lesson and market-aware totals calibration behavior.
- `docs/paper_automation.md`
  - Paper-pick add/snapshot/auto-settle/report workflow for CLV learning.
- `docs/discord_posting.md`
  - Safe Discord summary print/send workflow using env-only webhook URLs and dry-run checks.
- `tests/test_engine.py`
  - Stdlib `unittest` coverage for odds, no-vig, Kelly, caps, storage, edge joining, best-line selection, and CLI record generation.

## Safety constraints

- Analysis only; no sportsbook integrations or wager execution.
- Do not claim guaranteed profit; report model risk and variance.
- Only positive EV candidates are considered.
- Fractional Kelly is capped per bet.
- Daily, per-sport, and per-event exposure caps reduce or reject stakes.
- No chasing losses, no martingale logic, no parlays by default.
- Discord webhooks are opt-in only, read from environment variables, support dry-run, and are never printed.
- Every recommendation is stored with an open/settled status for auditability.

## Contributing

Issues and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting a change, and report security issues using [SECURITY.md](SECURITY.md).

## License

Quantra is open source under the [MIT License](LICENSE).
