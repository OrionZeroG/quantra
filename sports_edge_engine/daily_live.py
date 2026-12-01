from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from .adapters.the_odds_api import OddsApiMarketOutcome
from .bankroll import BankrollPolicy
from .edges import best_price_per_selection, join_model_probabilities
from .odds import no_vig_probabilities


@dataclass(frozen=True)
class DailyLivePickRow:
    event_id: str
    sport: str
    market: str
    selection: str
    bookmaker: str
    american_odds: int
    model_prob: float
    implied_prob: float
    edge_vs_implied: float
    ev_per_unit: float
    stake: float
    label: str
    source: str = "live-slate"
    confidence: str = ""
    commence_time: str = ""
    guard_reason: str = ""
    display_selection: str = ""
    no_vig_prob: float | None = None
    edge_vs_no_vig: float | None = None
    sportsbook_hold: float | None = None


def _display_selection(api_row: OddsApiMarketOutcome) -> str:
    selection = api_row.outcome.selection
    matchup = ""
    if api_row.away_team and api_row.home_team:
        matchup = f"{api_row.away_team} @ {api_row.home_team}"
    if not matchup:
        return selection
    if selection.lower() == "draw":
        return f"Draw ({matchup})"
    if api_row.outcome.market == "both_teams_to_score":
        return f"BTTS {selection} ({matchup})"
    if api_row.outcome.market == "team_totals":
        return f"{selection} ({matchup})"
    return selection


@dataclass(frozen=True)
class DailyLiveSlate:
    raw_row_count: int
    best_line_count: int
    model_probability_count: int
    market_leans: list[DailyLivePickRow]
    passes: list[DailyLivePickRow]
    paper_picks: list[DailyLivePickRow]
    model_backed_picks: list[DailyLivePickRow]
    official_picks: list[DailyLivePickRow]


def _stake_for(outcome: Any, bankroll: float, config: dict[str, Any]) -> float:
    max_bet = float(config.get("max_bet", bankroll * 0.02))
    unit = float(config.get("unit_size", 1.0))
    policy = BankrollPolicy(bankroll=bankroll, max_bet_fraction=max_bet / bankroll, min_stake=min(unit, max_bet))
    return policy.stake_for(outcome.decimal_odds, outcome.model_prob, outcome.expected_value_per_unit)


MarketContextKey = tuple[str, str, str, str, Optional[float]]


def _context_key(api_row: OddsApiMarketOutcome) -> MarketContextKey:
    outcome = api_row.outcome
    return (outcome.event_id, outcome.market, outcome.selection, api_row.bookmaker_key, api_row.point)


def _market_price_context(rows: list[OddsApiMarketOutcome]) -> dict[MarketContextKey, tuple[float, float]]:
    """Return no-vig probability and sportsbook hold by exact event/market/book.

    Daily classification intentionally uses raw implied probability for continuity,
    but reports should also show the de-vigged market baseline and book hold when
    sibling prices are available. Grouping includes bookmaker and point so totals,
    props, and multiple books do not get mixed.
    """

    grouped: dict[tuple[str, str, str, Optional[float]], list[OddsApiMarketOutcome]] = {}
    for row in rows:
        outcome = row.outcome
        grouped.setdefault((outcome.event_id, outcome.market, row.bookmaker_key, row.point), []).append(row)

    context: dict[MarketContextKey, tuple[float, float]] = {}
    for siblings in grouped.values():
        if len(siblings) < 2:
            continue
        odds = [row.outcome.american_odds for row in siblings]
        raw_probs = [row.outcome.implied_prob for row in siblings]
        hold = sum(raw_probs) - 1.0
        fair_probs = no_vig_probabilities(odds)
        for row, fair_prob in zip(siblings, fair_probs):
            context[_context_key(row)] = (fair_prob, hold)
    return context


def _row(
    api_row: OddsApiMarketOutcome,
    label: str,
    stake: float = 0.0,
    guard_reason: str = "",
    market_context: dict[MarketContextKey, tuple[float, float]] | None = None,
) -> DailyLivePickRow:
    outcome = api_row.outcome
    no_vig_prob: float | None = None
    edge_vs_no_vig: float | None = None
    sportsbook_hold: float | None = None
    if market_context:
        context = market_context.get(_context_key(api_row))
        if context is not None:
            no_vig_prob, sportsbook_hold = context
            edge_vs_no_vig = outcome.model_prob - no_vig_prob
    return DailyLivePickRow(
        event_id=outcome.event_id,
        sport=outcome.sport,
        market=outcome.market,
        selection=outcome.selection,
        bookmaker=api_row.bookmaker_title,
        american_odds=outcome.american_odds,
        model_prob=round(outcome.model_prob, 6),
        implied_prob=round(outcome.implied_prob, 6),
        edge_vs_implied=round(outcome.edge_vs_implied, 6),
        ev_per_unit=round(outcome.expected_value_per_unit, 6),
        stake=round(stake, 2),
        label=label,
        commence_time=api_row.commence_time or "",
        guard_reason=guard_reason,
        display_selection=_display_selection(api_row),
        no_vig_prob=round(no_vig_prob, 6) if no_vig_prob is not None else None,
        edge_vs_no_vig=round(edge_vs_no_vig, 6) if edge_vs_no_vig is not None else None,
        sportsbook_hold=round(sportsbook_hold, 6) if sportsbook_hold is not None else None,
    )


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _market_guard_reason(api_row: OddsApiMarketOutcome, *, as_of: datetime | None, lockout_minutes: int) -> str:
    """Return stale/dead-market guard reason, or empty string when usable.

    Provider rows currently expose event commence time, not per-book last-update time.
    For daily tracking, already-started events and rows inside the configured lockout
    window are treated as stale/dead so the command cannot create stale paper picks.
    """
    if as_of is None:
        return ""
    commence = _parse_iso_datetime(api_row.commence_time)
    if commence is None:
        return "missing_or_invalid_commence_time"
    now = as_of.astimezone(timezone.utc)
    if commence <= now:
        return "event_already_started"
    if lockout_minutes > 0 and commence <= now + timedelta(minutes=lockout_minutes):
        return f"inside_{lockout_minutes}m_lockout_window"
    return ""


def _learned_quality_guard_reason(
    api_row: OddsApiMarketOutcome,
    *,
    config: dict[str, Any],
    min_american_odds: int,
    max_american_odds: int,
) -> str:
    """Return paper-learning guard reason for historically bad buckets.

    These are configurable guardrails, not model math. They prevent the daily slate
    from continuing to auto-track buckets that the local paper ledger has shown to
    be destructive, while still showing them as PASS rows for transparency.
    """
    outcome = api_row.outcome
    disabled_markets = {str(m).lower() for m in config.get("disabled_recommendation_markets", [])}
    if outcome.market.lower() in disabled_markets:
        return "disabled_by_learning_market_filter"

    learned_min_odds = int(config.get("min_recommended_american_odds", min_american_odds))
    learned_max_odds = int(config.get("max_recommended_american_odds", max_american_odds))
    if outcome.american_odds < learned_min_odds or outcome.american_odds > learned_max_odds:
        return "outside_learned_price_guard"

    return ""


def build_daily_live_slate(
    rows: list[OddsApiMarketOutcome],
    model_probabilities: dict[tuple[str, str, str], float],
    *,
    bankroll: float,
    config: dict[str, Any] | None = None,
    sport_key: str = "baseball_mlb",
    market: str = "mlb_moneyline",
    min_edge: float = 0.03,
    min_ev: float = 0.02,
    min_american_odds: int = -500,
    max_american_odds: int = 2000,
    limit: int = 20,
    as_of: datetime | None = None,
    lockout_minutes: int = 10,
) -> DailyLiveSlate:
    del sport_key, market  # retained for CLI/report metadata compatibility
    config = config or {}
    best_rows = best_price_per_selection(rows)[:limit]
    market_context = _market_price_context(rows)
    if not model_probabilities:
        market_leans: list[DailyLivePickRow] = []
        passes: list[DailyLivePickRow] = []
        for api_row in best_rows:
            guard = _market_guard_reason(api_row, as_of=as_of, lockout_minutes=lockout_minutes)
            if guard:
                passes.append(_row(api_row, "PASS", guard_reason=guard, market_context=market_context))
            else:
                market_leans.append(_row(api_row, "market lean", market_context=market_context))
        return DailyLiveSlate(
            raw_row_count=len(rows),
            best_line_count=len(best_rows),
            model_probability_count=0,
            market_leans=market_leans,
            passes=passes,
            paper_picks=[],
            model_backed_picks=[],
            official_picks=[],
        )

    joined = best_price_per_selection(join_model_probabilities(rows, model_probabilities))[:limit]
    model_keys = set(model_probabilities.keys())
    effective_min_edge = max(min_edge, float(config.get("min_model_backed_edge", min_edge)))
    effective_min_ev = max(min_ev, float(config.get("min_model_backed_ev", min_ev)))
    disable_positive_ev_paper = bool(config.get("disable_positive_ev_paper", False))
    passes: list[DailyLivePickRow] = []
    paper: list[DailyLivePickRow] = []
    model_backed: list[DailyLivePickRow] = []
    official: list[DailyLivePickRow] = []
    market_leans: list[DailyLivePickRow] = []
    joined_keys = {(row.outcome.event_id, row.outcome.market, row.outcome.selection) for row in joined}
    for api_row in best_rows:
        outcome = api_row.outcome
        key = (outcome.event_id, outcome.market, outcome.selection)
        if key in joined_keys:
            continue
        guard = _market_guard_reason(api_row, as_of=as_of, lockout_minutes=lockout_minutes)
        if guard:
            passes.append(_row(api_row, "PASS", guard_reason=guard, market_context=market_context))
        else:
            market_leans.append(_row(api_row, "model unavailable", market_context=market_context))

    for api_row in joined:
        outcome = api_row.outcome
        guard = _market_guard_reason(api_row, as_of=as_of, lockout_minutes=lockout_minutes)
        if guard:
            passes.append(_row(api_row, "PASS", guard_reason=guard, market_context=market_context))
            continue
        if (outcome.event_id, outcome.market, outcome.selection) not in model_keys:
            market_leans.append(_row(api_row, "market lean", market_context=market_context))
            continue
        if outcome.american_odds < min_american_odds or outcome.american_odds > max_american_odds:
            passes.append(_row(api_row, "PASS", guard_reason="outside_price_guard", market_context=market_context))
            continue
        learned_guard = _learned_quality_guard_reason(
            api_row,
            config=config,
            min_american_odds=min_american_odds,
            max_american_odds=max_american_odds,
        )
        if learned_guard:
            passes.append(_row(api_row, "PASS", guard_reason=learned_guard, market_context=market_context))
            continue
        stake = _stake_for(outcome, bankroll, config)
        capped_stake = min(stake, float(config.get("max_bet", stake))) if stake > 0 else 0.0
        if outcome.edge_vs_implied >= effective_min_edge and outcome.expected_value_per_unit >= effective_min_ev and stake > 0:
            if bool(config.get("enable_official_picks", False)):
                official.append(_row(api_row, "official pick", capped_stake, market_context=market_context))
            else:
                model_backed.append(_row(api_row, "model-backed +EV pick", capped_stake, market_context=market_context))
        elif outcome.expected_value_per_unit > 0 and not disable_positive_ev_paper:
            paper.append(_row(api_row, "paper pick", capped_stake, market_context=market_context))
        else:
            passes.append(_row(
                api_row,
                "PASS",
                guard_reason="below_model_backed_threshold" if outcome.expected_value_per_unit > 0 else "no_positive_ev",
                market_context=market_context,
            ))
    return DailyLiveSlate(
        raw_row_count=len(rows),
        best_line_count=len(best_rows),
        model_probability_count=len(model_probabilities),
        market_leans=market_leans,
        passes=passes,
        paper_picks=paper,
        model_backed_picks=model_backed,
        official_picks=official,
    )


def _section(title: str, rows: list[DailyLivePickRow]) -> list[str]:
    lines = [f"## {title}", ""]
    if not rows:
        lines.append("None")
        return lines
    for row in rows:
        stake = f" | stake ${row.stake:.2f}" if row.stake else ""
        if row.label == "market lean":
            prob_label = "baseline"
        elif row.label == "model unavailable":
            prob_label = "market baseline (model unavailable)"
        else:
            prob_label = "model"
        start = f" | start {row.commence_time}" if row.commence_time else ""
        guard = f" | guard {row.guard_reason}" if row.guard_reason else ""
        no_vig = ""
        if row.no_vig_prob is not None and row.edge_vs_no_vig is not None and row.sportsbook_hold is not None:
            no_vig = f" | no-vig {row.no_vig_prob:.2%} | nv edge {row.edge_vs_no_vig:.2%} | hold {row.sportsbook_hold:.2%}"
        selection = row.display_selection or row.selection
        lines.append(
            f"- {row.label}: {selection} {row.american_odds:+d} at {row.bookmaker} | "
            f"{prob_label} {row.model_prob:.2%} | raw edge {row.edge_vs_implied:.2%}{no_vig} | EV {row.ev_per_unit:.2%}{stake}{start}{guard}"
        )
    return lines


def render_daily_live_markdown(slate: DailyLiveSlate, *, report_date: str) -> str:
    lines = [
        f"# Daily Live Slate — {report_date}",
        "",
        "Analysis only. No bets placed.",
        "",
        f"Rows: raw={slate.raw_row_count}, best_price={slate.best_line_count}, model_probs={slate.model_probability_count}",
        "",
    ]
    if slate.model_probability_count == 0:
        lines.extend(["No model probabilities loaded; no paper/model-backed picks are created from no-vig baselines.", ""])
    if not slate.official_picks:
        lines.extend(["Official picks: none", ""])
    lines.extend(_section("Official picks", slate.official_picks))
    lines.append("")
    lines.extend(_section("Market leans", slate.market_leans))
    lines.append("")
    lines.extend(_section("Model-backed +EV picks", slate.model_backed_picks))
    lines.append("")
    lines.extend(_section("Paper picks", slate.paper_picks))
    lines.append("")
    lines.extend(_section("PASS", slate.passes))
    return "\n".join(lines) + "\n"


def _filter_rows(rows: list[DailyLivePickRow], market: str) -> list[DailyLivePickRow]:
    return [row for row in rows if row.market == market]


def _filter_rows_any(rows: list[DailyLivePickRow], markets: set[str]) -> list[DailyLivePickRow]:
    return [row for row in rows if row.market in markets]


def _market_group_section(title: str, slate: DailyLiveSlate, *, market: str | None = None, markets: set[str] | None = None) -> list[str]:
    selected_markets = set(markets or ({market} if market else set()))
    lines = [f"## {title}", ""]
    official = _filter_rows_any(slate.official_picks, selected_markets)
    leans = _filter_rows_any(slate.market_leans, selected_markets)
    backed = _filter_rows_any(slate.model_backed_picks, selected_markets)
    paper = _filter_rows_any(slate.paper_picks, selected_markets)
    passes = _filter_rows_any(slate.passes, selected_markets)
    if not (official or leans or backed or paper or passes):
        lines.append("None")
        return lines
    lines.extend(_section("Official picks", official))
    lines.append("")
    lines.extend(_section("Market leans", leans))
    lines.append("")
    lines.extend(_section("Model-backed +EV picks", backed))
    lines.append("")
    lines.extend(_section("Paper picks", paper))
    lines.append("")
    lines.extend(_section("PASS", passes))
    return lines


def render_world_cup_live_markdown(slate: DailyLiveSlate, *, report_date: str) -> str:
    lines = [
        f"# World Cup Live Slate — {report_date}",
        "",
        "Analysis only. No bets placed.",
        "",
        f"Rows: raw={slate.raw_row_count}, best_price={slate.best_line_count}, model_probs={slate.model_probability_count}",
        "",
    ]
    if slate.model_probability_count == 0:
        lines.extend(["No model probabilities loaded; no paper/model-backed picks are created from no-vig baselines.", ""])
    if not slate.official_picks:
        lines.extend(["Official picks: none", ""])
    lines.extend(_market_group_section("Moneyline (1X2)", slate, market="moneyline"))
    lines.append("")
    lines.extend(_market_group_section("Goals / Totals", slate, market="totals"))
    lines.append("")
    lines.extend(_market_group_section("BTTS", slate, market="both_teams_to_score"))
    lines.append("")
    lines.extend(_market_group_section("Team totals", slate, market="team_totals"))
    lines.append("")
    lines.extend(_market_group_section(
        "Player props (model unavailable)",
        slate,
        markets={"player_shots", "player_shots_on_target", "player_assists", "player_goalscorer_anytime"},
    ))
    lines.append("")
    lines.extend(_market_group_section("Other World Cup markets", slate, market="spreads"))
    return "\n".join(lines) + "\n"


def write_daily_live_report(markdown: str, *, output_dir: str | Path, report_date: str, report_key: str | None = None) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    safe_key = "" if not report_key else "-" + "".join(ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in report_key)
    output_path = path / f"{report_date}{safe_key}.md"
    output_path.write_text(markdown, encoding="utf-8")
    return output_path
