# Paper Pick Automation

This workflow automates the learning loop without placing bets.

## 1. Add a paper/model pick

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli paper-add \
  --event-id evt1 \
  --sport MLB \
  --market moneyline \
  --selection Dodgers \
  --odds -120 \
  --model-prob 0.61 \
  --stake 3 \
  --label "model-backed +EV pick" \
  --source live-slate \
  --confidence medium \
  --bookmaker DraftKings
```

This writes to:

```text
data/paper_picks.csv
```

## 2. Snapshot closing/current odds for CLV

Before game start, run:

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli paper-snapshot-closing \
  --market mlb_moneyline \
  --bookmakers draftkings
```

For soccer:

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli paper-snapshot-closing \
  --market soccer \
  --sport-key soccer_fifa_world_cup
```

Use `--dry-run` to preview without writing.

The command matches open picks by:

```text
event_id + market + selection
optional point
optional bookmaker
```

It records:

```text
closing_american_odds
closing_implied_prob
clv_prob
clv_notes
```

## 3. Auto-settle from results CSV

Create a results file:

```csv
event_id,market,selection,result
evt1,moneyline,Dodgers,won
```

Allowed result values:

```text
won
lost
push
void
```

Then run:

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli paper-auto-settle \
  --results data/results.csv
```

Use `--dry-run` to preview.

## 4. Report

```bash
PYTHONPATH=. python3 -m sports_edge_engine.cli paper-report
```

Shows:

```text
record
profit
ROI
average CLV
positive/negative CLV counts
breakdown by label
```

## Important

This is still analysis-only. No bets are placed.

The result-settlement step intentionally uses a CSV first because sportsbook odds event IDs and scoreboard IDs often do not match. A future adapter can map final scores automatically, but the normalized CSV route keeps the audit trail honest now.
