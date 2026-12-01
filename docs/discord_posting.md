# Discord posting for daily sports edge reports

The engine can format daily Markdown reports for Discord and can send to a Discord webhook only when explicitly requested. This is still analysis-only: it does not place bets and it does not integrate with sportsbooks.

## Safety model

- Webhook URLs are read from an environment variable only; do not put them in code, CLI args, docs examples, or committed files.
- The default env var is `DISCORD_WEBHOOK_URL`.
- The CLI never prints the webhook URL.
- Sending requires an explicit `send` mode.
- `--dry-run` performs no network request and prints the Discord-ready content for review.
- Discord content is capped to Discord's 2,000-character webhook content limit; full details remain in the Markdown report file.
- Summaries are intentionally concise and beginner-readable: title, slate metadata, bankroll/analysis disclaimer, then clear sections for Official, Model-backed +EV, Paper, Market leans, and PASS.
- The formatter redacts Discord webhook-looking URLs and common `token=` / `api_key=` style values before output.
- The formatter neutralizes `@everyone`, `@here`, user/role mentions, and channel mentions so report content cannot abuse pings.

## Print a Discord-ready summary from an existing report

```bash
python3 -m sports_edge_engine.cli discord-report \
  --input reports/2026-06-19-live-slate.md \
  --mode print
```

## Dry-run a send path without posting

```bash
export DISCORD_WEBHOOK_URL='your webhook URL from Discord'
python3 -m sports_edge_engine.cli discord-report \
  --input reports/2026-06-19-live-slate.md \
  --mode send \
  --dry-run
```

Expected behavior: the command confirms dry-run mode, prints the Discord-ready summary, and does not print the webhook URL.

## Send to Discord explicitly

Only run this after verifying the target webhook/channel out of band:

```bash
export DISCORD_WEBHOOK_URL='your webhook URL from Discord'
python3 -m sports_edge_engine.cli discord-report \
  --input reports/2026-06-19-live-slate.md \
  --mode send
```

## Generate a live slate and print/send Discord output

`live-slate` supports the same safe path while writing the full local report:

```bash
python3 -m sports_edge_engine.cli live-slate --discord print
```

Dry-run send:

```bash
export DISCORD_WEBHOOK_URL='your webhook URL from Discord'
python3 -m sports_edge_engine.cli live-slate --discord send --dry-run
```

Actual send:

```bash
export DISCORD_WEBHOOK_URL='your webhook URL from Discord'
python3 -m sports_edge_engine.cli live-slate --discord send
```

Use `--discord-webhook-env OTHER_ENV_VAR` or `--webhook-env OTHER_ENV_VAR` if your deployment stores the secret under another environment variable name.
