from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .backtest import render_backtest, render_walk_forward, run_backtest, run_walk_forward
from .bankroll import BankrollPolicy
from .daily_live import build_daily_live_slate, render_daily_live_markdown, render_world_cup_live_markdown, write_daily_live_report
from .discord import DEFAULT_DISCORD_WEBHOOK_ENV, post_discord_webhook, render_discord_summary, render_discord_summary_from_file
from .adapters.http import AdapterError
from .adapters.kalshi import KalshiMarketData
from .adapters.mlb_statsapi import MlbStatsApi
from .adapters.pybaseball_adapter import PybaseballAdapter
from .adapters.the_odds_api import SOCCER_GOAL_MARKETS, SOCCER_PLAYER_PROP_MARKETS, TheOddsApi
from .edges import best_price_per_selection, filter_positive_edges, join_model_probabilities, load_model_probabilities
from .learning import render_paper_learning_report
from .mlb import sample_mlb_card
from .model_probabilities import (
    build_mlb_moneyline_model_probability_records,
    build_soccer_model_probability_records,
    mlb_contexts_from_schedule,
    parse_mlb_context_adjustments,
    parse_mlb_standings_ratings,
    write_model_probabilities,
)
from .odds import MarketOutcome, american_to_decimal, american_to_implied_prob, no_vig_probabilities
from .report import render_report
from .risk import RiskPolicy, apply_exposure_caps
from .soccer import sample_soccer_card
from .settlement import (
    apply_closing_line_snapshot,
    apply_results,
    load_results_csv,
    mlb_results_from_final_games,
    soccer_results_from_scores,
)
from .soccer_calibration import calibrate_total_market, total_market_decision
from .storage import BetRecord, CsvStore, JsonStore, PaperPickStore, StorageError, render_paper_pick_report, utc_now_iso
from soccer_edge.data import load_world_cup_ratings
from soccer_edge.ratings import ProjectionConfig


def load_local_env(env_path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE pairs without printing secrets or overriding env."""
    path = Path(env_path)
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def stable_id(parts: list[str]) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def load_engine_config(config_path: str | Path = "config/bankroll.json") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {
            "bankroll": 300.0,
            "unit_size": 3.0,
            "max_bet": 6.0,
            "max_daily_exposure": 15.0,
            "risk_profile": "beginner_conservative",
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Config must be a JSON object")
    return data


def resolve_bankroll(args: argparse.Namespace) -> float:
    if args.bankroll is not None:
        return float(args.bankroll)
    cfg = load_engine_config(getattr(args, "config", "config/bankroll.json"))
    return float(cfg.get("bankroll", 300.0))


def print_config_summary(config_path: str | Path) -> None:
    cfg = load_engine_config(config_path)
    print("Config")
    print("======")
    print(f"Bankroll: ${float(cfg.get('bankroll', 300.0)):.2f}")
    print(f"Unit size: ${float(cfg.get('unit_size', 3.0)):.2f}")
    print(f"Max bet: ${float(cfg.get('max_bet', 6.0)):.2f}")
    print(f"Max daily exposure: ${float(cfg.get('max_daily_exposure', 15.0)):.2f}")
    print(f"Risk profile: {cfg.get('risk_profile', 'beginner_conservative')}")


def records_from_outcomes(outcomes: list[MarketOutcome], bankroll: float, config: dict[str, Any] | None = None) -> list[BetRecord]:
    config = config or {}
    max_bet = float(config.get("max_bet", bankroll * 0.02))
    max_daily = float(config.get("max_daily_exposure", bankroll * 0.05))
    bankroll_policy = BankrollPolicy(
        bankroll=bankroll,
        max_bet_fraction=max_bet / bankroll,
        min_stake=min(float(config.get("unit_size", 1.0)), max_bet),
    )
    risk_policy = RiskPolicy(
        daily_exposure_cap_fraction=max_daily / bankroll,
        per_sport_cap_fraction=max_daily / bankroll,
        per_event_cap_fraction=max_bet / bankroll,
    )
    proposed = []
    for outcome in outcomes:
        stake = bankroll_policy.stake_for(outcome.decimal_odds, outcome.model_prob, outcome.expected_value_per_unit)
        if stake > 0:
            proposed.append((outcome, stake))
    capped = apply_exposure_caps(proposed, bankroll, risk_policy)
    records: list[BetRecord] = []
    now = utc_now_iso()
    for outcome, stake, warnings in capped:
        records.append(BetRecord(
            id=stable_id([now, outcome.event_id, outcome.market, outcome.selection]),
            created_at=now,
            event_id=outcome.event_id,
            sport=outcome.sport,
            market=outcome.market,
            selection=outcome.selection,
            american_odds=outcome.american_odds,
            decimal_odds=round(outcome.decimal_odds, 6),
            model_prob=round(outcome.model_prob, 6),
            implied_prob=round(outcome.implied_prob, 6),
            edge_vs_implied=round(outcome.edge_vs_implied, 6),
            ev_per_unit=round(outcome.expected_value_per_unit, 6),
            stake=stake,
            notes=";".join(warnings) or "analysis_only_no_real_money_execution",
        ))
    return records


def demo_outcomes(sport: str, data_dir: str) -> tuple[list[MarketOutcome], list[str]]:
    if sport == "mlb":
        return sample_mlb_card()
    if sport == "soccer":
        return sample_soccer_card(Path(data_dir))
    if sport == "all":
        mlb_outcomes, mlb_notes = sample_mlb_card()
        soccer_outcomes, soccer_notes = sample_soccer_card(Path(data_dir))
        return mlb_outcomes + soccer_outcomes, mlb_notes + soccer_notes
    raise ValueError(f"Unsupported sport: {sport}")


def cmd_demo(args: argparse.Namespace) -> int:
    cfg = load_engine_config(args.config)
    bankroll = resolve_bankroll(args)
    outcomes, notes = demo_outcomes(args.sport, args.data_dir)
    records = records_from_outcomes(outcomes, bankroll, cfg)
    print_config_summary(args.config)
    print()
    print(render_report(records, bankroll))
    if notes:
        print("\nWhy the model likes/avoids these spots:")
        for note in notes:
            print(f"- {note}")
    if args.store:
        store_path = Path(args.data_dir) / "bets.json"
        csv_path = Path(args.data_dir) / "bets.csv"
        js = JsonStore(store_path)
        for record in records:
            js.append_bet(record)
        CsvStore(csv_path).export_bets(records)
        print(f"\nStored {len(records)} records in {store_path} and {csv_path}")
    if args.sport == "soccer":
        probs = no_vig_probabilities([110, 260, 250])
        print("\nSoccer 1X2 no-vig demo for [+110, +260, +250]: " + ", ".join(f"{p:.4f}" for p in probs))
    return 0


def cmd_daily(args: argparse.Namespace) -> int:
    cfg = load_engine_config(args.config)
    bankroll = resolve_bankroll(args)
    outcomes, notes = demo_outcomes(args.sport, args.data_dir)
    records = records_from_outcomes(outcomes, bankroll, cfg)
    report = render_report(records, bankroll)
    lines = [
        f"# Sports Edge Daily Report — {args.date}",
        "",
        "Analysis only. No auto-betting. Beginner conservative bankroll controls enabled.",
        "",
        "```text",
        report,
        "```",
    ]
    if notes:
        lines.extend(["", "## Why these spots", ""])
        lines.extend(f"- {note}" for note in notes)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.date}-sports-edge-report.md"
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print_config_summary(args.config)
    print()
    print(report)
    print(f"\nWrote report: {output_path}")
    return 0


def _world_cup_event_market_keys(mode: str) -> list[str]:
    if mode == "none":
        return []
    if mode == "goals":
        return list(SOCCER_GOAL_MARKETS)
    if mode == "props":
        return list(SOCCER_PLAYER_PROP_MARKETS)
    if mode == "all":
        return list(SOCCER_GOAL_MARKETS) + list(SOCCER_PLAYER_PROP_MARKETS)
    raise ValueError(f"Unsupported World Cup event markets mode: {mode}")


def _dedupe_odds_rows(rows: list[Any]) -> list[Any]:
    """Keep first provider row for each exact event/book/market/selection/price tuple."""

    seen: set[tuple[str, str, str, str, int]] = set()
    deduped: list[Any] = []
    for row in rows:
        outcome = row.outcome
        key = (outcome.event_id, row.bookmaker_key, outcome.market, outcome.selection, outcome.american_odds)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def _enrich_world_cup_event_rows(adapter: TheOddsApi, args: argparse.Namespace, base_rows: list[Any]) -> tuple[list[Any], int, int]:
    """Optionally append event-level World Cup soccer markets without failing the slate.

    Bulk World Cup odds can expose only h2h. Per-event odds may expose richer
    soccer markets (totals, BTTS, team totals, and opt-in player props). Adapter
    errors are swallowed per event so one unsupported market/event does not block
    moneyline report generation; exception text is intentionally not returned to
    avoid leaking request details or secrets.
    """

    mode = getattr(args, "event_markets", "none")
    markets = _world_cup_event_market_keys(mode)
    if not markets or not base_rows:
        return base_rows, 0, 0
    max_events = max(0, int(getattr(args, "max_event_enrichment_events", 0) or 0))
    if max_events == 0:
        return base_rows, 0, 0

    event_ids: list[str] = []
    seen_event_ids: set[str] = set()
    for row in base_rows:
        event_id = str(row.outcome.event_id)
        if event_id and event_id not in seen_event_ids:
            seen_event_ids.add(event_id)
            event_ids.append(event_id)
        if len(event_ids) >= max_events:
            break

    enriched = list(base_rows)
    attempts = failures = 0
    for event_id in event_ids:
        attempts += 1
        try:
            enriched.extend(adapter.soccer_event_odds(args.sport_key, event_id, markets, bookmakers=args.bookmakers))
        except AdapterError:
            failures += 1
            continue
    return _dedupe_odds_rows(enriched), attempts, failures


def _live_rows_for_market(args: argparse.Namespace) -> list[Any]:
    adapter = TheOddsApi()
    if args.market == "mlb_moneyline":
        return adapter.mlb_moneylines(bookmakers=args.bookmakers)
    if args.market == "soccer":
        rows = adapter.soccer_odds(args.sport_key, bookmakers=args.bookmakers)
        if getattr(args, "world_cup_event_enrichment", False):
            rows, _, _ = _enrich_world_cup_event_rows(adapter, args, rows)
        return rows
    raise ValueError(f"Unsupported live market: {args.market}")


def cmd_live_picks(args: argparse.Namespace) -> int:
    load_local_env()
    cfg = load_engine_config(args.config)
    bankroll = resolve_bankroll(args)
    raw_rows = _live_rows_for_market(args)
    model_probs = load_model_probabilities(args.model_probs)
    joined = join_model_probabilities(raw_rows, model_probs)
    best_lines = best_price_per_selection(joined)
    edges = filter_positive_edges(
        best_lines,
        min_edge=args.min_edge,
        min_ev=args.min_ev,
        min_american_odds=args.min_odds,
        max_american_odds=args.max_odds,
    )[: args.limit]
    records = records_from_outcomes([row.outcome for row in edges], bankroll, cfg)

    print_config_summary(args.config)
    print()
    print(f"Live model-backed picks: {args.market}")
    print(f"Live rows: {len(raw_rows)} | model-joined rows: {len(joined)} | best lines: {len(best_lines)} | edges after filters: {len(edges)}")
    if not edges:
        print("No model-backed +EV picks passed filters. This is good: no fake picks from no-vig baselines.")
        return 0
    print(render_report(records, bankroll))
    print("\nSource rows")
    print("-----------")
    for row, record in zip(edges, records):
        matchup = f"{row.away_team or '?'} @ {row.home_team or '?'}"
        print(
            f"{matchup} | {row.bookmaker_title} | {record.market} | {record.selection} | "
            f"odds {record.american_odds} | model {record.model_prob:.2%} | edge {record.edge_vs_implied:.2%} | stake ${record.stake:.2f}"
        )
    return 0


def _paper_record_from_daily_row(row: Any, report_date: str) -> BetRecord:
    created_at = utc_now_iso()
    return BetRecord(
        id=stable_id([report_date, row.event_id, row.market, row.selection, row.bookmaker, row.label]),
        created_at=created_at,
        event_id=row.event_id,
        sport=row.sport,
        market=row.market,
        selection=row.selection,
        american_odds=row.american_odds,
        decimal_odds=round(american_to_decimal(row.american_odds), 6),
        model_prob=row.model_prob,
        implied_prob=row.implied_prob,
        edge_vs_implied=row.edge_vs_implied,
        ev_per_unit=row.ev_per_unit,
        stake=row.stake,
        label=row.label,
        source=row.source,
        confidence=row.confidence,
        bookmaker=row.bookmaker,
        opening_american_odds=row.american_odds,
        notes="auto_tracked_from_live_slate;analysis_only_no_real_money_execution",
    )


def _auto_track_daily_slate(slate: Any, *, paper_path: str | Path, report_date: str) -> tuple[int, int]:
    store = PaperPickStore(paper_path)
    candidates = slate.official_picks + slate.model_backed_picks + slate.paper_picks
    existing_keys = {
        (record.event_id, record.market, record.selection, record.bookmaker, record.label)
        for record in store.load()
    }
    stored = 0
    skipped = 0
    for row in candidates:
        if row.guard_reason or row.stake <= 0:
            skipped += 1
            continue
        dedupe_key = (row.event_id, row.market, row.selection, row.bookmaker, row.label)
        if dedupe_key in existing_keys:
            skipped += 1
            continue
        try:
            store.append(_paper_record_from_daily_row(row, report_date))
            existing_keys.add(dedupe_key)
            stored += 1
        except StorageError:
            skipped += 1
    return stored, skipped


def cmd_live_slate(args: argparse.Namespace) -> int:
    load_local_env()
    cfg = load_engine_config(args.config)
    bankroll = resolve_bankroll(args)
    raw_rows = _live_rows_for_market(args)
    model_probs = load_model_probabilities(args.model_probs)
    report_date = args.date or date.today().isoformat()
    slate = build_daily_live_slate(
        raw_rows,
        model_probs,
        bankroll=bankroll,
        config=cfg,
        sport_key="baseball_mlb" if args.market == "mlb_moneyline" else args.sport_key,
        market=args.market,
        min_edge=args.min_edge,
        min_ev=args.min_ev,
        min_american_odds=args.min_odds,
        max_american_odds=args.max_odds,
        limit=args.limit,
        as_of=datetime.now(timezone.utc),
        lockout_minutes=args.lockout_minutes,
    )
    markdown = render_daily_live_markdown(slate, report_date=report_date)
    output_path = write_daily_live_report(markdown, output_dir=args.output_dir, report_date=report_date, report_key=args.market)

    tracked = skipped_tracking = 0
    if args.auto_track_paper:
        tracked, skipped_tracking = _auto_track_daily_slate(slate, paper_path=args.paper_path, report_date=report_date)

    print_config_summary(args.config)
    print()
    print(f"Live slate report: {args.market}")
    print(f"Rows: raw={slate.raw_row_count}, best_price={slate.best_line_count}, model_probs={slate.model_probability_count}")
    print(
        "Sections: "
        f"market_leans={len(slate.market_leans)}, passes={len(slate.passes)}, "
        f"paper={len(slate.paper_picks)}, model_backed={len(slate.model_backed_picks)}, official={len(slate.official_picks)}"
    )
    if slate.model_probability_count == 0:
        print("No model probabilities loaded; no fake picks were created from no-vig baselines.")
    if args.auto_track_paper:
        print(f"Auto-tracked paper picks: stored={tracked}, skipped={skipped_tracking}, path={args.paper_path}")
    print("Analysis only. No bets placed. No secrets printed.")
    print(f"Wrote report: {output_path}")
    if args.discord != "off":
        summary = render_discord_summary(markdown)
        _handle_discord_output(
            mode=args.discord,
            content=summary,
            webhook_env=args.discord_webhook_env,
            dry_run=args.dry_run,
        )
    return 0


def _handle_discord_output(*, mode: str, content: str, webhook_env: str, dry_run: bool) -> None:
    if mode == "print":
        print("\nDiscord-ready summary")
        print("---------------------")
        print(content)
        return
    if mode != "send":
        raise ValueError(f"Unsupported Discord mode: {mode}")

    webhook_url = os.environ.get(webhook_env, "")
    if not webhook_url:
        raise RuntimeError(f"Discord webhook env var {webhook_env} is not set")
    result = post_discord_webhook(webhook_url, content, dry_run=dry_run)
    if dry_run:
        print("Discord dry run: webhook env var is configured; no message sent. Webhook URL not printed.")
        print("\nDiscord-ready summary")
        print("---------------------")
        print(content)
    elif result.sent:
        print(f"Discord webhook sent successfully (HTTP {result.status_code}). Webhook URL not printed.")
    else:
        raise RuntimeError(f"Discord webhook send failed: {result.message}")


def cmd_discord_report(args: argparse.Namespace) -> int:
    load_local_env()
    content = render_discord_summary_from_file(args.input)
    _handle_discord_output(
        mode=args.mode,
        content=content,
        webhook_env=args.webhook_env,
        dry_run=args.dry_run,
    )
    return 0


def cmd_live_odds(args: argparse.Namespace) -> int:
    load_local_env()
    adapter = TheOddsApi()
    if args.market == "mlb_moneyline":
        rows = adapter.mlb_moneylines(bookmakers=args.bookmakers)
    elif args.market == "soccer":
        rows = adapter.soccer_odds(args.sport_key, bookmakers=args.bookmakers)
    else:
        raise ValueError(f"Unsupported live market: {args.market}")

    print(f"Live odds: {args.market}")
    print(f"Rows normalized: {len(rows)}")
    print("event | matchup | book | market | selection | odds | no-vig/model baseline")
    print("-" * 96)
    for row in rows[: args.limit]:
        outcome = row.outcome
        matchup = f"{row.away_team or '?'} @ {row.home_team or '?'}"
        print(
            f"{outcome.event_id} | {matchup} | {row.bookmaker_title} | "
            f"{outcome.market} | {outcome.selection} | {outcome.american_odds} | {outcome.model_prob:.2%}"
        )
    if rows:
        print("\nNote: live odds rows use no-vig probability as neutral baseline until model projections are joined.")
    return 0


def _build_soccer_model_probability_records_from_args(args: argparse.Namespace, raw_rows: list[Any]) -> tuple[list[dict[str, Any]], int, str, str]:
    ratings = load_world_cup_ratings(args.soccer_ratings)
    cfg = ProjectionConfig(home_field_goals=args.soccer_home_field_goals)
    records = build_soccer_model_probability_records(
        raw_rows,
        ratings,
        neutral_site=args.soccer_neutral_site,
        cfg=cfg,
        include_totals=not args.soccer_h2h_only,
    )
    method_text = "soccer_poisson_ratings_v1 (ratings + Poisson xG; odds/no-vig not used)"
    empty_reason = "No probabilities written because no live soccer events matched teams in the configured ratings CSV."
    return records, len(ratings), method_text, empty_reason


def cmd_world_cup_slate(args: argparse.Namespace) -> int:
    """Generate World Cup model probabilities and a World Cup-specific live slate report."""

    load_local_env()
    cfg = load_engine_config(args.config)
    bankroll = resolve_bankroll(args)
    raw_rows = _live_rows_for_market(args)
    records, ratings_count, method_text, empty_reason = _build_soccer_model_probability_records_from_args(args, raw_rows)
    generated_at = datetime.now(timezone.utc).isoformat()
    model_output_path = write_model_probabilities(records, args.model_output, generated_at=generated_at)
    model_probs = {
        (str(record["event_id"]), str(record["market"]), str(record["selection"])): float(record["model_prob"])
        for record in records
    }
    report_date = args.date or date.today().isoformat()
    slate = build_daily_live_slate(
        raw_rows,
        model_probs,
        bankroll=bankroll,
        config=cfg,
        sport_key=args.sport_key,
        market="soccer",
        min_edge=args.min_edge,
        min_ev=args.min_ev,
        min_american_odds=args.min_odds,
        max_american_odds=args.max_odds,
        limit=args.limit,
        as_of=datetime.now(timezone.utc),
        lockout_minutes=args.lockout_minutes,
    )
    markdown = render_world_cup_live_markdown(slate, report_date=report_date)
    output_path = write_daily_live_report(markdown, output_dir=args.output_dir, report_date=report_date, report_key="world_cup")

    tracked = skipped_tracking = 0
    if args.auto_track_paper:
        tracked, skipped_tracking = _auto_track_daily_slate(slate, paper_path=args.paper_path, report_date=report_date)

    event_count = len({record["event_id"] for record in records})
    print_config_summary(args.config)
    print()
    print("World Cup live slate")
    print(f"Sport key: {args.sport_key}")
    print(f"Live rows: {len(raw_rows)} | ratings: {ratings_count} | events covered: {event_count} | probabilities: {len(records)}")
    print(f"Method: {method_text}")
    print(
        "Sections: "
        f"moneyline={sum(1 for row in raw_rows if row.outcome.market == 'moneyline')}, "
        f"goals_totals={sum(1 for row in raw_rows if row.outcome.market == 'totals')}, "
        f"btts={sum(1 for row in raw_rows if row.outcome.market == 'both_teams_to_score')}, "
        f"team_totals={sum(1 for row in raw_rows if row.outcome.market == 'team_totals')}, "
        f"player_props={sum(1 for row in raw_rows if row.outcome.market.startswith('player_'))}"
    )
    if args.event_markets != "none":
        print(
            "Event-level enrichment: "
            f"mode={args.event_markets}, max_events={args.max_event_enrichment_events} "
            "(AdapterError per event is skipped without printing request details)"
        )
    print(
        "Slate buckets: "
        f"market_leans={len(slate.market_leans)}, passes={len(slate.passes)}, "
        f"paper={len(slate.paper_picks)}, model_backed={len(slate.model_backed_picks)}, official={len(slate.official_picks)}"
    )
    print("Confidence: low_approximate. Analysis only. No bets placed. No secrets printed.")
    print(f"Wrote model probabilities: {model_output_path}")
    print(f"Wrote report: {output_path}")
    if not records:
        print(empty_reason)
    if args.auto_track_paper:
        print(f"Auto-tracked paper picks: stored={tracked}, skipped={skipped_tracking}, path={args.paper_path}")
    if args.discord != "off":
        summary = render_discord_summary(markdown)
        _handle_discord_output(
            mode=args.discord,
            content=summary,
            webhook_env=args.discord_webhook_env,
            dry_run=args.dry_run,
        )
    return 0


def cmd_generate_model_probs(args: argparse.Namespace) -> int:
    """Generate safe local model probabilities for live slate rows."""

    load_local_env()
    raw_rows = _live_rows_for_market(args)
    ratings_count = 0
    method_text = ""
    empty_reason = "No probabilities written because no live events had sufficient public model data."

    if args.market == "mlb_moneyline":
        season = args.season
        slate_date = args.date or date.today().isoformat()
        if season is None:
            season = int(slate_date[:4])
        mlb_api = MlbStatsApi()
        standings_payload = mlb_api.standings(season=season)
        ratings = parse_mlb_standings_ratings(standings_payload)
        ratings_count = len(ratings)
        game_contexts = []
        context_status = "probable pitcher context unavailable"
        if not args.no_probable_pitchers:
            try:
                game_contexts = mlb_contexts_from_schedule(mlb_api.schedule(slate_date))
                context_status = f"probable pitcher schedule contexts: {len(game_contexts)}"
            except Exception as exc:
                context_status = f"probable pitcher context skipped ({exc})"
        context_adjustments = {}
        if args.adjustments_json:
            adjustment_payload = json.loads(Path(args.adjustments_json).read_text(encoding="utf-8"))
            context_adjustments = parse_mlb_context_adjustments(adjustment_payload)
        records = build_mlb_moneyline_model_probability_records(
            raw_rows,
            ratings,
            min_games=args.min_games,
            game_contexts=game_contexts,
            context_adjustments=context_adjustments,
        )
        adjustment_count = sum(len(items) for items in context_adjustments.values())
        method_text = (
            "mlb_standings_probables_adjustable_v2 "
            "(public standings + home field + public probable-pitcher metadata; "
            f"{adjustment_count} caller-supplied hooks; odds/no-vig not used; {context_status})"
        )
        empty_reason = "No probabilities written because no live MLB moneyline events had sufficient public standings data."
    elif args.market == "soccer":
        records, ratings_count, method_text, empty_reason = _build_soccer_model_probability_records_from_args(args, raw_rows)
    else:
        raise ValueError(f"Unsupported model probability market: {args.market}")

    generated_at = datetime.now(timezone.utc).isoformat()
    if not args.dry_run:
        output_path = write_model_probabilities(records, args.output, generated_at=generated_at)
    else:
        output_path = Path(args.output)

    event_count = len({record["event_id"] for record in records})
    print(f"Generated model probabilities: {args.market}")
    print(f"Live rows: {len(raw_rows)} | ratings: {ratings_count} | events covered: {event_count} | probabilities: {len(records)}")
    print(f"Method: {method_text}")
    print("Confidence: low_approximate. Analysis only. No bets placed. No secrets printed.")
    if args.dry_run:
        print(f"Dry run: no file written; target would be {output_path}")
    else:
        print(f"Wrote model probabilities: {output_path}")
    if not records:
        print(empty_reason)
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    cfg = load_engine_config(args.config)
    bankroll = resolve_bankroll(args)
    result = run_backtest(args.input, bankroll=bankroll, config=cfg)
    print_config_summary(args.config)
    print()
    print(render_backtest(result, bankroll))
    return 0


def cmd_walk_forward(args: argparse.Namespace) -> int:
    cfg = load_engine_config(args.config)
    bankroll = resolve_bankroll(args)
    result = run_walk_forward(
        args.input,
        bankroll=bankroll,
        config=cfg,
        min_edge=args.min_edge,
        min_ev=args.min_ev,
        min_american_odds=args.min_odds,
        max_american_odds=args.max_odds,
    )
    print_config_summary(args.config)
    print()
    print(render_walk_forward(result, max_rows=args.max_rows))
    return 0


def _paper_record_from_args(args: argparse.Namespace) -> BetRecord:
    now = utc_now_iso()
    model_prob = float(args.model_prob) if args.model_prob is not None else american_to_implied_prob(args.odds)
    implied = american_to_implied_prob(args.odds)
    decimal = american_to_decimal(args.odds)
    return BetRecord(
        id=args.id or stable_id([now, args.event_id, args.market, args.selection, str(args.odds)]),
        created_at=now,
        event_id=args.event_id,
        sport=args.sport,
        market=args.market,
        selection=args.selection,
        american_odds=args.odds,
        decimal_odds=round(decimal, 6),
        model_prob=round(model_prob, 6),
        implied_prob=round(implied, 6),
        edge_vs_implied=round(model_prob - implied, 6),
        ev_per_unit=round(model_prob * (decimal - 1.0) - (1.0 - model_prob), 6),
        stake=round(float(args.stake), 2),
        label=args.label,
        source=args.source,
        confidence=args.confidence,
        bookmaker=args.bookmaker or "",
        point=args.point,
        opening_american_odds=args.odds,
        notes=args.notes,
    )


def cmd_paper_add(args: argparse.Namespace) -> int:
    record = _paper_record_from_args(args)
    PaperPickStore(args.paper_path).append(record)
    print(f"Stored paper pick {record.id}: {record.label} | {record.selection} {record.american_odds:+d} | stake ${record.stake:.2f}")
    print("Analysis only. No bets placed.")
    return 0


def cmd_paper_settle(args: argparse.Namespace) -> int:
    record = PaperPickStore(args.paper_path).settle(args.id, result=args.result, closing_american_odds=args.closing_odds)
    clv = "n/a" if record.clv_prob is None else f"{record.clv_prob:.2%}"
    print(f"Settled paper pick {record.id}: {record.status} | profit ${record.profit:.2f} | CLV {clv}")
    return 0


def cmd_paper_report(args: argparse.Namespace) -> int:
    rows = PaperPickStore(args.paper_path).load()
    print(render_paper_pick_report(rows))
    return 0


def cmd_paper_learn_report(args: argparse.Namespace) -> int:
    rows = PaperPickStore(args.paper_path).load()
    print(render_paper_learning_report(rows, small_sample=args.small_sample))
    return 0


def cmd_paper_snapshot_closing(args: argparse.Namespace) -> int:
    load_local_env()
    store = PaperPickStore(args.paper_path)
    records = store.load()
    raw_rows = _live_rows_for_market(args)
    updated, changed = apply_closing_line_snapshot(records, raw_rows)
    if not args.dry_run:
        store.save(updated)
    print(f"Closing-line snapshot: matched {changed} open picks from {len(raw_rows)} live odds rows")
    print("Dry run: no file written" if args.dry_run else f"Updated: {args.paper_path}")
    print("Analysis only. No bets placed. No secrets printed.")
    return 0


def cmd_paper_auto_settle(args: argparse.Namespace) -> int:
    store = PaperPickStore(args.paper_path)
    records = store.load()
    results = load_results_csv(args.results)
    updated, settled = apply_results(records, results)
    if not args.dry_run:
        store.save(updated)
    print(f"Auto-settle: settled {settled} open picks from {len(results)} result rows")
    print("Dry run: no file written" if args.dry_run else f"Updated: {args.paper_path}")
    print("Analysis only. No bets placed.")
    return 0


def cmd_paper_auto_settle_live(args: argparse.Namespace) -> int:
    load_local_env()
    store = PaperPickStore(args.paper_path)
    records = store.load()
    all_results: dict[tuple[str, str, str], str] = {}
    detail_lines: list[str] = []

    if args.sport in {"all", "mlb"}:
        games = MlbStatsApi().schedule(args.date)
        mlb_results = mlb_results_from_final_games(records, games)
        all_results.update(mlb_results)
        detail_lines.append(f"MLB finals: {len(mlb_results)} settleable picks from {len(games)} games")

    if args.sport in {"all", "soccer"}:
        soccer_rows = TheOddsApi().scores(args.soccer_sport_key, days_from=args.days_from)
        soccer_results = soccer_results_from_scores(records, soccer_rows)
        all_results.update(soccer_results)
        completed = sum(1 for row in soccer_rows if isinstance(row, dict) and row.get("completed") is True)
        detail_lines.append(f"Soccer scores: {len(soccer_results)} settleable picks from {completed} completed events")

    updated, settled = apply_results(records, all_results)
    if not args.dry_run:
        store.save(updated)
    print(f"Live auto-settle: settled {settled} open picks from {len(all_results)} mapped results")
    for line in detail_lines:
        print(line)
    print("Dry run: no file written" if args.dry_run else f"Updated: {args.paper_path}")
    print("Analysis only. No bets placed. No secrets printed.")
    return 0


def cmd_soccer_total(args: argparse.Namespace) -> int:
    calibrated = calibrate_total_market(
        model_under_prob=args.model_under,
        under_odds=args.under_odds,
        over_odds=args.over_odds,
        market_weight=args.market_weight,
        uncertainty_penalty=args.uncertainty_penalty,
    )
    decision = total_market_decision(calibrated, min_ev=args.min_ev)
    print("Soccer Total Calibration")
    print("========================")
    print(f"Raw model Under 2.5: {calibrated.raw_under_prob:.2%}")
    print(f"Market no-vig Under 2.5: {calibrated.market_under_prob:.2%}")
    print(f"Calibrated Under 2.5: {decision.calibrated_under_prob:.2%}")
    print(f"Under odds: {args.under_odds:+d} | EV after penalties: {decision.under_ev:.2%}")
    print(f"Over odds: {args.over_odds:+d} | EV after penalties: {decision.over_ev:.2%}")
    print(f"Decision: {decision.pick}")
    print("Analysis only. Pass means the model edge is not strong enough after market calibration.")
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    print("Adapter smoke check")
    print("===================")
    if args.adapter in {"all", "mlb"}:
        try:
            games = MlbStatsApi().schedule(args.date)
            print(f"MLB Stats API: ok, {len(games)} games on {args.date}")
            for game in games[:3]:
                print(f"  - {game.away_team} @ {game.home_team}; probables {game.away_probable_pitcher} vs {game.home_probable_pitcher}")
        except Exception as exc:
            print(f"MLB Stats API: failed: {exc}")
        availability = PybaseballAdapter.availability()
        print(f"pybaseball/Statcast adapter: {'ok' if availability.installed else 'optional'} ({availability.message})")
    if args.adapter in {"all", "odds"}:
        try:
            sports = TheOddsApi().sports()
            count = len(sports) if isinstance(sports, list) else len(sports.get("data", sports))
            print(f"The Odds API: ok, sports payload size {count}")
        except AdapterError as exc:
            print(f"The Odds API: skipped ({exc})")
        except Exception as exc:
            print(f"The Odds API: failed: {exc}")
    if args.adapter in {"all", "kalshi"}:
        try:
            markets = KalshiMarketData().markets(limit=3)
            raw = markets.get("markets", [])
            print(f"Kalshi public market data: ok, {len(raw)} markets sampled")
            for market in raw[:3]:
                quote = KalshiMarketData().quote_from_market(market)
                print(f"  - {quote.ticker}: mid={quote.implied_probability_mid} status={quote.status}")
        except Exception as exc:
            print(f"Kalshi public market data: failed: {exc}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sports edge engine CLI demo (analysis only).")
    sub = p.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Run an MLB or soccer demo report")
    demo.add_argument("--sport", choices=["all", "mlb", "soccer"], default="mlb")
    demo.add_argument("--bankroll", type=float, default=None)
    demo.add_argument("--config", default="config/bankroll.json")
    demo.add_argument("--store", action="store_true", help="Write local JSON and CSV analysis records")
    demo.add_argument("--data-dir", default="data")
    demo.set_defaults(func=cmd_demo)

    daily = sub.add_parser("daily", help="Generate a dated daily picks report")
    daily.add_argument("--sport", choices=["all", "mlb", "soccer"], default="all")
    daily.add_argument("--bankroll", type=float, default=None)
    daily.add_argument("--config", default="config/bankroll.json")
    daily.add_argument("--data-dir", default="data")
    daily.add_argument("--date", default="2026-06-18")
    daily.add_argument("--output-dir", default="reports")
    daily.set_defaults(func=cmd_daily)

    picks = sub.add_parser("live-picks", help="Pull live odds, join model probabilities, and rank +EV picks")
    picks.add_argument("--market", choices=["mlb_moneyline", "soccer"], default="mlb_moneyline")
    picks.add_argument("--sport-key", default="soccer_epl")
    picks.add_argument("--bookmakers", default=None, help="Optional comma-separated bookmaker keys")
    picks.add_argument("--model-probs", default="data/model_probabilities.json")
    picks.add_argument("--bankroll", type=float, default=None)
    picks.add_argument("--config", default="config/bankroll.json")
    picks.add_argument("--min-edge", type=float, default=0.03)
    picks.add_argument("--min-ev", type=float, default=0.02)
    picks.add_argument("--min-odds", type=int, default=-500)
    picks.add_argument("--max-odds", type=int, default=2000)
    picks.add_argument("--limit", type=int, default=10)
    picks.set_defaults(func=cmd_live_picks)

    slate = sub.add_parser("live-slate", help="Pull live odds and write a dated PASS/paper/model-backed slate report")
    slate.add_argument("--market", choices=["mlb_moneyline", "soccer"], default="mlb_moneyline")
    slate.add_argument("--sport-key", default="soccer_epl")
    slate.add_argument("--bookmakers", default=None, help="Optional comma-separated bookmaker keys")
    slate.add_argument("--model-probs", default="data/model_probabilities.json")
    slate.add_argument("--bankroll", type=float, default=None)
    slate.add_argument("--config", default="config/bankroll.json")
    slate.add_argument("--date", default=None, help="Report date (YYYY-MM-DD); defaults to local today")
    slate.add_argument("--output-dir", default="reports/daily")
    slate.add_argument("--paper-path", default="data/paper_picks.csv")
    slate.add_argument("--auto-track-paper", action="store_true", help="Append official/model-backed/paper rows to local paper tracker")
    slate.add_argument("--lockout-minutes", type=int, default=10, help="PASS events already started or inside this start-time window")
    slate.add_argument("--min-edge", type=float, default=0.03)
    slate.add_argument("--min-ev", type=float, default=0.02)
    slate.add_argument("--min-odds", type=int, default=-500)
    slate.add_argument("--max-odds", type=int, default=2000)
    slate.add_argument("--limit", type=int, default=20)
    slate.add_argument("--discord", choices=["off", "print", "send"], default="off", help="Print or explicitly send a Discord-ready summary")
    slate.add_argument("--discord-webhook-env", default=DEFAULT_DISCORD_WEBHOOK_ENV, help="Env var containing Discord webhook URL; value is never printed")
    slate.add_argument("--dry-run", action="store_true", help="With --discord send, render summary but do not POST")
    slate.set_defaults(func=cmd_live_slate)

    world_cup = sub.add_parser(
        "world-cup-slate",
        help="Generate World Cup soccer model probabilities and a World Cup live slate report",
    )
    world_cup.add_argument("--sport-key", default="soccer_fifa_world_cup", help="The Odds API World Cup sport key")
    world_cup.add_argument("--bookmakers", default=None, help="Optional comma-separated bookmaker keys")
    world_cup.add_argument("--soccer-ratings", default="data/world_cup_team_ratings.csv", help="World Cup team ratings CSV")
    world_cup.add_argument("--soccer-neutral-site", action=argparse.BooleanOptionalAction, default=True, help="Treat fixtures as neutral-site (default: true)")
    world_cup.add_argument("--soccer-home-field-goals", type=float, default=0.18, help="Home-field expected-goal add when --no-soccer-neutral-site is used")
    world_cup.add_argument("--soccer-h2h-only", action="store_true", help="Generate only soccer 1X2/moneyline probabilities, skipping totals")
    world_cup.add_argument(
        "--event-markets",
        choices=["none", "goals", "props", "all"],
        default="none",
        help="Opt-in event-level enrichment: goals=h2h/totals/spreads/BTTS/team totals; props=player props only; all=both (default: none)",
    )
    world_cup.add_argument(
        "--max-event-enrichment-events",
        type=int,
        default=8,
        help="Maximum World Cup events to query through event-level odds when --event-markets is not none",
    )
    world_cup.add_argument("--model-output", default="data/model_probabilities_soccer_world_cup.json", help="Model probabilities JSON output path")
    world_cup.add_argument("--bankroll", type=float, default=None)
    world_cup.add_argument("--config", default="config/bankroll.json")
    world_cup.add_argument("--date", default=None, help="Report date (YYYY-MM-DD); defaults to local today")
    world_cup.add_argument("--output-dir", default="reports/daily")
    world_cup.add_argument("--paper-path", default="data/paper_picks.csv")
    world_cup.add_argument("--auto-track-paper", action="store_true", help="Append official/model-backed/paper rows to local paper tracker")
    world_cup.add_argument("--lockout-minutes", type=int, default=10, help="PASS events already started or inside this start-time window")
    world_cup.add_argument("--min-edge", type=float, default=0.03)
    world_cup.add_argument("--min-ev", type=float, default=0.02)
    world_cup.add_argument("--min-odds", type=int, default=-500)
    world_cup.add_argument("--max-odds", type=int, default=2000)
    world_cup.add_argument("--limit", type=int, default=40)
    world_cup.add_argument("--discord", choices=["off", "print", "send"], default="off", help="Print or explicitly send a Discord-ready summary")
    world_cup.add_argument("--discord-webhook-env", default=DEFAULT_DISCORD_WEBHOOK_ENV, help="Env var containing Discord webhook URL; value is never printed")
    world_cup.add_argument("--dry-run", action="store_true", help="With --discord send, render summary but do not POST")
    world_cup.set_defaults(func=cmd_world_cup_slate, market="soccer", world_cup_event_enrichment=True)

    discord_report = sub.add_parser("discord-report", help="Print or explicitly send a Discord-ready summary from a Markdown report")
    discord_report.add_argument("--input", required=True, help="Markdown report path")
    discord_report.add_argument("--mode", choices=["print", "send"], default="print")
    discord_report.add_argument("--webhook-env", default=DEFAULT_DISCORD_WEBHOOK_ENV, help="Env var containing Discord webhook URL; value is never printed")
    discord_report.add_argument("--dry-run", action="store_true", help="With --mode send, render summary but do not POST")
    discord_report.set_defaults(func=cmd_discord_report)

    live = sub.add_parser("live-odds", help="Pull and normalize configured live odds")
    live.add_argument("--market", choices=["mlb_moneyline", "soccer"], default="mlb_moneyline")
    live.add_argument("--sport-key", default="soccer_epl")
    live.add_argument("--bookmakers", default=None, help="Optional comma-separated bookmaker keys")
    live.add_argument("--limit", type=int, default=20)
    live.set_defaults(func=cmd_live_odds)

    gen_probs = sub.add_parser(
        "generate-model-probs",
        help="Generate data/model_probabilities.json for live rows using public local heuristics",
    )
    gen_probs.add_argument("--market", choices=["mlb_moneyline", "soccer"], default="mlb_moneyline")
    gen_probs.add_argument("--sport-key", default="soccer_epl")
    gen_probs.add_argument("--bookmakers", default=None, help="Optional comma-separated bookmaker keys")
    gen_probs.add_argument("--date", default=None, help="Slate date used to infer MLB season/schedule; defaults to local today")
    gen_probs.add_argument("--season", type=int, default=None, help="Override MLB standings season")
    gen_probs.add_argument("--min-games", type=int, default=20, help="Require each MLB team to have at least this many games in standings")
    gen_probs.add_argument("--no-probable-pitchers", action="store_true", help="Skip public MLB schedule/probable-pitcher context lookup")
    gen_probs.add_argument("--adjustments-json", default=None, help="Optional local MLB context-adjustment JSON file")
    gen_probs.add_argument("--soccer-ratings", default="data/world_cup_team_ratings.csv", help="Soccer ratings CSV used for live soccer team matching")
    gen_probs.add_argument("--soccer-neutral-site", action="store_true", help="Treat soccer fixtures as neutral-site (default applies home-field xG)")
    gen_probs.add_argument("--soccer-home-field-goals", type=float, default=0.18, help="Home-field expected-goal add for non-neutral soccer fixtures")
    gen_probs.add_argument("--soccer-h2h-only", action="store_true", help="Generate only soccer 1X2/moneyline probabilities, skipping totals")
    gen_probs.add_argument("--output", default="data/model_probabilities.json")
    gen_probs.add_argument("--dry-run", action="store_true", help="Compute and summarize without writing JSON")
    gen_probs.set_defaults(func=cmd_generate_model_probs)

    backtest = sub.add_parser("backtest", help="Backtest historical model picks from CSV")
    backtest.add_argument("--input", default="data/historical_picks.csv")
    backtest.add_argument("--bankroll", type=float, default=None)
    backtest.add_argument("--config", default="config/bankroll.json")
    backtest.set_defaults(func=cmd_backtest)

    walk = sub.add_parser("walk-forward", help="Chronologically replay historical CSV rows with edge/EV/staking filters")
    walk.add_argument("--input", default="data/historical_picks.csv")
    walk.add_argument("--bankroll", type=float, default=None)
    walk.add_argument("--config", default="config/bankroll.json")
    walk.add_argument("--min-edge", type=float, default=0.03)
    walk.add_argument("--min-ev", type=float, default=0.02)
    walk.add_argument("--min-odds", type=int, default=-500)
    walk.add_argument("--max-odds", type=int, default=2000)
    walk.add_argument("--max-rows", type=int, default=20, help="Max chronological bet rows to print")
    walk.set_defaults(func=cmd_walk_forward)

    paper_add = sub.add_parser("paper-add", help="Store an analysis-only paper/model pick locally")
    paper_add.add_argument("--paper-path", default="data/paper_picks.csv")
    paper_add.add_argument("--id", default=None)
    paper_add.add_argument("--event-id", required=True)
    paper_add.add_argument("--sport", required=True)
    paper_add.add_argument("--market", required=True)
    paper_add.add_argument("--selection", required=True)
    paper_add.add_argument("--odds", type=int, required=True, help="Opening American odds")
    paper_add.add_argument("--model-prob", type=float, default=None)
    paper_add.add_argument("--stake", type=float, required=True)
    paper_add.add_argument("--label", choices=["market lean", "paper pick", "model-backed +EV pick", "official pick"], default="paper pick")
    paper_add.add_argument("--source", default="manual")
    paper_add.add_argument("--confidence", default="")
    paper_add.add_argument("--bookmaker", default="")
    paper_add.add_argument("--point", type=float, default=None)
    paper_add.add_argument("--notes", default="analysis_only_no_real_money_execution")
    paper_add.set_defaults(func=cmd_paper_add)

    paper_settle = sub.add_parser("paper-settle", help="Settle a paper pick and optionally record closing odds for CLV")
    paper_settle.add_argument("--paper-path", default="data/paper_picks.csv")
    paper_settle.add_argument("--id", required=True)
    paper_settle.add_argument("--result", choices=["won", "lost", "push", "void"], required=True)
    paper_settle.add_argument("--closing-odds", type=int, default=None)
    paper_settle.set_defaults(func=cmd_paper_settle)

    paper_report = sub.add_parser("paper-report", help="Report paper pick settlement, profit, and CLV summary")
    paper_report.add_argument("--paper-path", default="data/paper_picks.csv")
    paper_report.set_defaults(func=cmd_paper_report)

    paper_learn = sub.add_parser("paper-learn-report", help="Bucket paper picks by sport/market/odds/EV/CLV to see what is working")
    paper_learn.add_argument("--paper-path", default="data/paper_picks.csv")
    paper_learn.add_argument("--small-sample", type=int, default=10, help="Settled-pick threshold for small-sample warnings")
    paper_learn.set_defaults(func=cmd_paper_learn_report)

    paper_snapshot = sub.add_parser("paper-snapshot-closing", help="Snapshot current live odds into open paper picks for CLV")
    paper_snapshot.add_argument("--paper-path", default="data/paper_picks.csv")
    paper_snapshot.add_argument("--market", choices=["mlb_moneyline", "soccer"], default="mlb_moneyline")
    paper_snapshot.add_argument("--sport-key", default="soccer_epl")
    paper_snapshot.add_argument("--bookmakers", default=None, help="Optional comma-separated bookmaker keys")
    paper_snapshot.add_argument("--dry-run", action="store_true")
    paper_snapshot.set_defaults(func=cmd_paper_snapshot_closing)

    paper_auto = sub.add_parser("paper-auto-settle", help="Settle open paper picks from a results CSV")
    paper_auto.add_argument("--paper-path", default="data/paper_picks.csv")
    paper_auto.add_argument("--results", required=True, help="CSV with event_id,market,selection,result")
    paper_auto.add_argument("--dry-run", action="store_true")
    paper_auto.set_defaults(func=cmd_paper_auto_settle)

    paper_live = sub.add_parser("paper-auto-settle-live", help="Settle open MLB/soccer picks from live/final score APIs")
    paper_live.add_argument("--paper-path", default="data/paper_picks.csv")
    paper_live.add_argument("--sport", choices=["all", "mlb", "soccer"], default="all")
    paper_live.add_argument("--date", default=date.today().isoformat(), help="MLB schedule date YYYY-MM-DD")
    paper_live.add_argument("--soccer-sport-key", default="soccer_fifa_world_cup")
    paper_live.add_argument("--days-from", type=int, default=3, help="The Odds API scores lookback window")
    paper_live.add_argument("--dry-run", action="store_true")
    paper_live.set_defaults(func=cmd_paper_auto_settle_live)

    soccer_total = sub.add_parser("soccer-total", help="Calibrate a soccer Over/Under 2.5 model read against the market")
    soccer_total.add_argument("--model-under", type=float, required=True, help="Raw model probability for Under 2.5, e.g. 0.5033")
    soccer_total.add_argument("--under-odds", type=int, required=True)
    soccer_total.add_argument("--over-odds", type=int, required=True)
    soccer_total.add_argument("--market-weight", type=float, default=0.45)
    soccer_total.add_argument("--uncertainty-penalty", type=float, default=0.015)
    soccer_total.add_argument("--min-ev", type=float, default=0.04)
    soccer_total.set_defaults(func=cmd_soccer_total)

    smoke = sub.add_parser("smoke", help="Smoke-check no-key and configured live data adapters")
    smoke.add_argument("--adapter", choices=["all", "mlb", "odds", "kalshi"], default="all")
    smoke.add_argument("--date", default="2024-06-01", help="MLB schedule date for no-key smoke check")
    smoke.set_defaults(func=cmd_smoke)
    return p


def main(argv: list[str] | None = None) -> int:
    load_local_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
