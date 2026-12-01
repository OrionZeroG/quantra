from __future__ import annotations

from .storage import BetRecord

DISCLAIMER = (
    "ANALYSIS ONLY: this report is not financial advice, does not execute wagers, "
    "and does not guarantee profit. Bet sizing is capped and model risk remains."
)


def money(value: float) -> str:
    return f"${value:,.2f}"


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def render_report(records: list[BetRecord], bankroll: float) -> str:
    lines = [DISCLAIMER, "", f"Bankroll: {money(bankroll)}", ""]
    if not records:
        lines.append("No positive-edge recommendations after safety filters.")
        return "\n".join(lines)
    header = f"{'Sport':<8} {'Event':<14} {'Market':<14} {'Pick':<20} {'Odds':>6} {'Model':>8} {'Impl':>8} {'EV/u':>8} {'Stake':>10}"
    lines.append(header)
    lines.append("-" * len(header))
    for r in records:
        lines.append(
            f"{r.sport:<8} {r.event_id:<14} {r.market:<14} {r.selection:<20} "
            f"{r.american_odds:>6} {pct(r.model_prob):>8} {pct(r.implied_prob):>8} "
            f"{pct(r.ev_per_unit):>8} {money(r.stake):>10}"
        )
    total_stake = sum(r.stake for r in records)
    total_weighted_ev = sum(r.ev_per_unit * r.stake for r in records)
    lines.extend([
        "",
        f"Total exposure: {money(total_stake)} ({pct(total_stake / bankroll) if bankroll else 'n/a'} of bankroll)",
        f"Estimated expected value: {money(total_weighted_ev)} before limits, variance, and market movement.",
        "Safety: no parlays/chasing, no wager execution, cap exposure, record all outcomes.",
    ])
    return "\n".join(lines)
