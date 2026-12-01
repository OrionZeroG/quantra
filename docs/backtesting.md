# Sports Edge Backtesting

The backtest command replays historical model picks from a CSV and simulates the same bankroll sizing rules used by live picks.

It is analysis-only and does not place bets.

## Command

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli backtest \
  --input data/sample_historical_picks.csv
```

It uses `config/bankroll.json` by default:

```text
Bankroll: $300
Unit size: $3
Max bet: $6
Max daily exposure: $15
```

## CSV format

Required columns:

```csv
date,event_id,sport,market,selection,american_odds,model_prob,result
2026-06-01,e1,MLB,moneyline,Dodgers,-120,0.61,won
```

Allowed `result` values:

```text
won
lost
push
void
```

Rows that are not +EV under the model/bankroll rules may be skipped because the engine would not have placed those picks live.

## Output metrics

The report includes:

```text
Starting bankroll
Ending bankroll
Bets placed
Record
Win rate
Total staked
Net profit
ROI on staked
Max drawdown
Max stake
```

## Important limitations

A backtest is only useful if the historical rows are honest out-of-sample rows.

Avoid:

```text
lookahead lines
closing odds as opening odds
hand-picked winners
model probabilities made after seeing results
```

Next step is to build historical data collection so the engine can automatically save daily picks, closing lines, and results for real walk-forward testing.

## Walk-forward command

Use `walk-forward` when you want the more realistic replay: rows are sorted by `timestamp`/`date`, each row is evaluated using the bankroll available at that point in time, and skips are reported.

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli walk-forward \
  --input data/sample_walk_forward_picks.csv \
  --min-edge 0.03 \
  --min-ev 0.02
```

Additional accepted CSV aliases:

```text
timestamp/date/created_at/commence_time
american_odds/opening_american_odds/odds
result/status
closing_american_odds/closing_odds (optional, for CLV)
```

The walk-forward report includes rows read, valid settled rows, chronological bet ledger, skip counts, bankroll, record, ROI, drawdown, max stake, and CLV summary when closing lines are present. Invalid or unsettled rows are counted but not simulated.
