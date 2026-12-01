from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .bankroll import BankrollPolicy
from .odds import MarketOutcome
from .risk import RiskPolicy, apply_exposure_caps
from .storage import calculate_clv_prob, settle_profit


@dataclass(frozen=True)
class BacktestPick:
    date: str
    event_id: str
    sport: str
    market: str
    selection: str
    american_odds: int
    model_prob: float
    result: str
    closing_american_odds: int | None = None


@dataclass(frozen=True)
class BacktestResult:
    total_bets: int
    wins: int
    losses: int
    pushes: int
    voids: int
    total_staked: float
    net_profit: float
    roi: float
    win_rate: float
    ending_bankroll: float
    max_drawdown: float
    max_stake: float


@dataclass(frozen=True)
class WalkForwardBet:
    date: str
    event_id: str
    sport: str
    market: str
    selection: str
    american_odds: int
    model_prob: float
    implied_prob: float
    edge_vs_implied: float
    ev_per_unit: float
    stake: float
    result: str
    profit: float
    bankroll_after: float
    clv_prob: float | None = None


@dataclass(frozen=True)
class WalkForwardResult:
    rows_read: int
    valid_rows: int
    bets: list[WalkForwardBet]
    skips: dict[str, int]
    starting_bankroll: float
    ending_bankroll: float
    wins: int
    losses: int
    pushes: int
    voids: int
    total_staked: float
    net_profit: float
    roi: float
    win_rate: float
    max_drawdown: float
    max_drawdown_pct: float
    max_stake: float
    avg_clv_prob: float
    positive_clv: int
    negative_or_flat_clv: int


_VALID_RESULTS = {"won", "lost", "push", "void"}


def _first_present(row: dict[str, str], names: tuple[str, ...], default: str = "") -> str:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return default


def _sort_key(pick: BacktestPick) -> tuple[datetime, str, str, str]:
    raw = pick.date.strip()
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is not None:
            parsed = parsed.replace(tzinfo=None)
    except ValueError:
        parsed = datetime.max
    return (parsed, pick.event_id, pick.market, pick.selection)


def _parse_pick(row: dict[str, str]) -> BacktestPick | None:
    try:
        result = _first_present(row, ("result", "status")).lower()
        if result not in _VALID_RESULTS:
            return None
        closing_raw = _first_present(row, ("closing_american_odds", "closing_odds"))
        pick = BacktestPick(
            date=_first_present(row, ("timestamp", "date", "created_at", "commence_time")),
            event_id=_first_present(row, ("event_id",)),
            sport=_first_present(row, ("sport",)),
            market=_first_present(row, ("market",)),
            selection=_first_present(row, ("selection",)),
            american_odds=int(float(_first_present(row, ("american_odds", "opening_american_odds", "odds")))),
            model_prob=float(_first_present(row, ("model_prob",))),
            result=result,
            closing_american_odds=int(float(closing_raw)) if closing_raw else None,
        )
    except (KeyError, TypeError, ValueError):
        return None
    if not pick.event_id or not pick.sport or not pick.market or not pick.selection:
        return None
    if not 0.0 <= pick.model_prob <= 1.0:
        return None
    return pick


def load_historical_picks(path: str | Path) -> list[BacktestPick]:
    csv_path = Path(path)
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return [pick for row in csv.DictReader(f) if (pick := _parse_pick(row))]


def load_historical_rows(path: str | Path) -> tuple[int, list[BacktestPick]]:
    csv_path = Path(path)
    if not csv_path.exists():
        return 0, []
    rows_read = 0
    picks: list[BacktestPick] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows_read += 1
            pick = _parse_pick(row)
            if pick is not None:
                picks.append(pick)
    return rows_read, picks


def _stakes_for_outcomes(
    outcomes: list[MarketOutcome],
    bankroll: float,
    config: dict[str, Any] | None = None,
) -> list[tuple[MarketOutcome, float]]:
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
    proposed: list[tuple[MarketOutcome, float]] = []
    for outcome in outcomes:
        stake = bankroll_policy.stake_for(outcome.decimal_odds, outcome.model_prob, outcome.expected_value_per_unit)
        if stake > 0:
            proposed.append((outcome, stake))
    return [(outcome, stake) for outcome, stake, _warnings in apply_exposure_caps(proposed, bankroll, risk_policy)]


def run_backtest(path: str | Path, *, bankroll: float, config: dict[str, Any] | None = None) -> BacktestResult:
    picks = load_historical_picks(path)
    outcomes = [
        MarketOutcome(
            event_id=pick.event_id,
            sport=pick.sport,
            market=pick.market,
            selection=pick.selection,
            american_odds=pick.american_odds,
            model_prob=pick.model_prob,
        )
        for pick in picks
    ]
    staked_outcomes = _stakes_for_outcomes(outcomes, bankroll, config)

    result_by_key = {(pick.event_id, pick.market, pick.selection): pick.result for pick in picks}
    equity = bankroll
    peak = bankroll
    max_drawdown = 0.0
    net_profit = 0.0
    total_staked = 0.0
    wins = losses = pushes = voids = 0
    max_stake = 0.0

    for outcome, stake in staked_outcomes:
        result = result_by_key[(outcome.event_id, outcome.market, outcome.selection)]
        profit = settle_profit(stake, outcome.decimal_odds, result)
        net_profit += profit
        total_staked += stake
        max_stake = max(max_stake, stake)
        equity += profit
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
        if result == "won":
            wins += 1
        elif result == "lost":
            losses += 1
        elif result == "push":
            pushes += 1
        elif result == "void":
            voids += 1

    total_bets = len(staked_outcomes)
    decided = wins + losses
    return BacktestResult(
        total_bets=total_bets,
        wins=wins,
        losses=losses,
        pushes=pushes,
        voids=voids,
        total_staked=round(total_staked, 2),
        net_profit=round(net_profit, 2),
        roi=round(net_profit / total_staked, 6) if total_staked else 0.0,
        win_rate=round(wins / decided, 6) if decided else 0.0,
        ending_bankroll=round(equity, 2),
        max_drawdown=round(max_drawdown, 2),
        max_stake=round(max_stake, 2),
    )


def _add_skip(skips: dict[str, int], reason: str) -> None:
    skips[reason] = skips.get(reason, 0) + 1


def run_walk_forward(
    path: str | Path,
    *,
    bankroll: float,
    config: dict[str, Any] | None = None,
    min_edge: float = 0.03,
    min_ev: float = 0.02,
    min_american_odds: int = -500,
    max_american_odds: int = 2000,
) -> WalkForwardResult:
    """Chronologically replay historical rows using only bankroll known at each step."""

    if bankroll <= 0:
        raise ValueError("Bankroll must be positive")
    config = config or {}
    rows_read, loaded = load_historical_rows(path)
    picks = sorted(loaded, key=_sort_key)
    equity = bankroll
    peak = bankroll
    max_drawdown = 0.0
    total_staked = 0.0
    net_profit = 0.0
    wins = losses = pushes = voids = 0
    max_stake = 0.0
    bets: list[WalkForwardBet] = []
    skips: dict[str, int] = {}
    current_day = ""
    daily_used = 0.0
    sport_used: dict[str, float] = {}
    event_used: dict[str, float] = {}

    for pick in picks:
        day = pick.date[:10]
        if day != current_day:
            current_day = day
            daily_used = 0.0
            sport_used = {}
            event_used = {}
        if equity <= 0:
            _add_skip(skips, "bankroll_depleted")
            continue
        if not min_american_odds <= pick.american_odds <= max_american_odds:
            _add_skip(skips, "odds_outside_bounds")
            continue
        try:
            outcome = MarketOutcome(
                event_id=pick.event_id,
                sport=pick.sport,
                market=pick.market,
                selection=pick.selection,
                american_odds=pick.american_odds,
                model_prob=pick.model_prob,
            )
            outcome.validate()
        except ValueError:
            _add_skip(skips, "invalid_outcome")
            continue
        if outcome.edge_vs_implied < min_edge:
            _add_skip(skips, "edge_below_threshold")
            continue
        if outcome.expected_value_per_unit < min_ev:
            _add_skip(skips, "ev_below_threshold")
            continue

        max_bet = min(float(config.get("max_bet", equity * 0.02)), equity)
        unit_size = float(config.get("unit_size", 1.0))
        bankroll_policy = BankrollPolicy(
            bankroll=equity,
            max_bet_fraction=max_bet / equity,
            min_stake=min(unit_size, max_bet),
        )
        proposed = bankroll_policy.stake_for(outcome.decimal_odds, outcome.model_prob, outcome.expected_value_per_unit)
        if proposed <= 0:
            _add_skip(skips, "stake_filter_zero")
            continue
        max_daily = float(config.get("max_daily_exposure", equity * 0.05))
        risk_policy = RiskPolicy(
            daily_exposure_cap_fraction=max_daily / equity,
            per_sport_cap_fraction=max_daily / equity,
            per_event_cap_fraction=max_bet / equity,
        )
        risk_policy.validate()
        available = min(
            proposed,
            equity,
            equity * risk_policy.daily_exposure_cap_fraction - daily_used,
            equity * risk_policy.per_sport_cap_fraction - sport_used.get(outcome.sport, 0.0),
            equity * risk_policy.per_event_cap_fraction - event_used.get(outcome.event_id, 0.0),
        )
        stake = round(max(0.0, available), 2)
        if stake <= 0:
            _add_skip(skips, "exposure_cap_full")
            continue

        profit = settle_profit(stake, outcome.decimal_odds, pick.result)
        equity = round(equity + profit, 2)
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
        daily_used += stake
        sport_used[outcome.sport] = sport_used.get(outcome.sport, 0.0) + stake
        event_used[outcome.event_id] = event_used.get(outcome.event_id, 0.0) + stake
        total_staked += stake
        net_profit += profit
        max_stake = max(max_stake, stake)
        if pick.result == "won":
            wins += 1
        elif pick.result == "lost":
            losses += 1
        elif pick.result == "push":
            pushes += 1
        elif pick.result == "void":
            voids += 1
        clv = calculate_clv_prob(pick.american_odds, pick.closing_american_odds) if pick.closing_american_odds is not None else None
        bets.append(WalkForwardBet(
            date=pick.date,
            event_id=pick.event_id,
            sport=pick.sport,
            market=pick.market,
            selection=pick.selection,
            american_odds=pick.american_odds,
            model_prob=round(outcome.model_prob, 6),
            implied_prob=round(outcome.implied_prob, 6),
            edge_vs_implied=round(outcome.edge_vs_implied, 6),
            ev_per_unit=round(outcome.expected_value_per_unit, 6),
            stake=stake,
            result=pick.result,
            profit=profit,
            bankroll_after=equity,
            clv_prob=clv,
        ))

    clv_values = [bet.clv_prob for bet in bets if bet.clv_prob is not None]
    decided = wins + losses
    return WalkForwardResult(
        rows_read=rows_read,
        valid_rows=len(picks),
        bets=bets,
        skips=skips,
        starting_bankroll=round(bankroll, 2),
        ending_bankroll=round(equity, 2),
        wins=wins,
        losses=losses,
        pushes=pushes,
        voids=voids,
        total_staked=round(total_staked, 2),
        net_profit=round(net_profit, 2),
        roi=round(net_profit / total_staked, 6) if total_staked else 0.0,
        win_rate=round(wins / decided, 6) if decided else 0.0,
        max_drawdown=round(max_drawdown, 2),
        max_drawdown_pct=round(max_drawdown / peak, 6) if peak else 0.0,
        max_stake=round(max_stake, 2),
        avg_clv_prob=round(sum(clv_values) / len(clv_values), 6) if clv_values else 0.0,
        positive_clv=sum(1 for value in clv_values if value > 0),
        negative_or_flat_clv=sum(1 for value in clv_values if value <= 0),
    )


def render_backtest(result: BacktestResult, bankroll: float) -> str:
    return "\n".join([
        "Backtest Summary",
        "================",
        f"Starting bankroll: ${bankroll:.2f}",
        f"Ending bankroll: ${result.ending_bankroll:.2f}",
        f"Bets placed: {result.total_bets}",
        f"Record: {result.wins}-{result.losses}-{result.pushes} pushes / {result.voids} voids",
        f"Win rate: {result.win_rate:.2%}",
        f"Total staked: ${result.total_staked:.2f}",
        f"Net profit: ${result.net_profit:.2f}",
        f"ROI on staked: {result.roi:.2%}",
        f"Max drawdown: ${result.max_drawdown:.2f}",
        f"Max stake: ${result.max_stake:.2f}",
        "Analysis only. Backtests can overfit and do not guarantee future profit.",
    ])


def render_walk_forward(result: WalkForwardResult, *, max_rows: int = 20) -> str:
    lines = [
        "Walk-Forward Test Summary",
        "=========================",
        f"Rows read: {result.rows_read} | valid settled rows: {result.valid_rows}",
        f"Starting bankroll: ${result.starting_bankroll:.2f}",
        f"Ending bankroll: ${result.ending_bankroll:.2f}",
        f"Bets placed: {len(result.bets)}",
        f"Record: {result.wins}-{result.losses}-{result.pushes} pushes / {result.voids} voids",
        f"Win rate: {result.win_rate:.2%}",
        f"Total staked: ${result.total_staked:.2f}",
        f"Net profit: ${result.net_profit:.2f}",
        f"ROI on staked: {result.roi:.2%}",
        f"Max drawdown: ${result.max_drawdown:.2f} ({result.max_drawdown_pct:.2%})",
        f"Max stake: ${result.max_stake:.2f}",
        f"Average CLV (implied-prob movement): {result.avg_clv_prob:.2%}",
        f"Positive CLV: {result.positive_clv} | Negative/flat CLV: {result.negative_or_flat_clv}",
        "",
        "Skips:",
    ]
    if result.rows_read > result.valid_rows:
        lines.append(f"- invalid_or_unsettled_rows: {result.rows_read - result.valid_rows}")
    if result.skips:
        lines.extend(f"- {reason}: {count}" for reason, count in sorted(result.skips.items()))
    elif result.rows_read == result.valid_rows:
        lines.append("- none")
    if result.bets:
        lines.extend(["", "Chronological bets:"])
        header = f"{'Date':<20} {'Event':<12} {'Pick':<18} {'Odds':>6} {'EV/u':>8} {'Stake':>8} {'Res':>5} {'P/L':>8} {'Bankroll':>10}"
        lines.append(header)
        lines.append("-" * len(header))
        for bet in result.bets[:max_rows]:
            lines.append(
                f"{bet.date[:20]:<20} {bet.event_id:<12} {bet.selection[:18]:<18} "
                f"{bet.american_odds:>6} {bet.ev_per_unit:>7.2%} ${bet.stake:>7.2f} "
                f"{bet.result[:5]:>5} ${bet.profit:>7.2f} ${bet.bankroll_after:>9.2f}"
            )
        if len(result.bets) > max_rows:
            lines.append(f"... {len(result.bets) - max_rows} more bets omitted")
    lines.append("Analysis only. Walk-forward tests can overfit and do not guarantee future profit.")
    return "\n".join(lines)
