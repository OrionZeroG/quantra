from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .storage import BetRecord

SETTLED_STATUSES = {"won", "lost", "push", "void"}


@dataclass(frozen=True)
class LearningBucketSummary:
    name: str
    count: int
    settled_count: int
    wins: int
    losses: int
    pushes: int
    voids: int
    total_staked: float
    profit: float
    roi: float
    avg_clv_prob: float | None
    avg_ev_per_unit: float
    warning: str


def _norm(value: str | None, fallback: str = "Unknown") -> str:
    text = (value or "").strip()
    return text if text else fallback


def odds_range(record: BetRecord) -> str:
    odds = record.american_odds
    if odds < -120:
        return "Favorite (< -120)"
    if odds <= 120:
        return "Near pick'em (-120 to +120)"
    if odds < 250:
        return "Small dog (+121 to +249)"
    if odds < 500:
        return "Big dog (+250 to +499)"
    return "Long shot (+500 or longer)"


def ev_range(record: BetRecord) -> str:
    ev = record.ev_per_unit
    if ev <= 0:
        return "EV <= 0%"
    if ev < 0.02:
        return "EV 0% to 2%"
    if ev < 0.05:
        return "EV 2% to 5%"
    if ev < 0.10:
        return "EV 5% to 10%"
    return "EV 10%+"


def model_prob_range(record: BetRecord) -> str:
    prob = record.model_prob
    if prob < 0.40:
        return "Model prob < 40%"
    if prob < 0.50:
        return "Model prob 40% to 50%"
    if prob < 0.60:
        return "Model prob 50% to 60%"
    return "Model prob 60%+"


def clv_bucket(record: BetRecord) -> str:
    if record.clv_prob is None:
        return "CLV not captured"
    if record.clv_prob > 0:
        return "Positive CLV"
    return "Negative/flat CLV"


def soccer_selection_type(record: BetRecord) -> str:
    sport = record.sport.lower()
    if "soccer" not in sport and "world cup" not in sport and "football" not in sport:
        return "Non-soccer"
    market = record.market.lower().replace("_", " ")
    selection = record.selection.strip().lower()
    if "btts" in market or "both teams" in market:
        return "BTTS"
    if "total" in market or selection.startswith("over ") or selection.startswith("under "):
        return "Total"
    if selection == "draw" or selection.endswith(" draw") or " draw" in selection:
        return "Draw"
    if market in {"h2h", "1x2", "moneyline"} or "moneyline" in market:
        return "Team ML"
    return "Other soccer"


def _summarize_bucket(name: str, records: list[BetRecord], small_sample: int) -> LearningBucketSummary:
    settled = [r for r in records if r.status in SETTLED_STATUSES]
    clv_values = [r.clv_prob for r in records if r.clv_prob is not None]
    total_staked = sum(r.stake for r in settled)
    profit = sum(r.profit if r.profit or r.status != "open" else r.result_profit for r in settled)
    avg_ev = sum(r.ev_per_unit for r in records) / len(records) if records else 0.0
    warning = ""
    if len(settled) == 0:
        warning = "no settled picks yet"
    elif len(settled) < small_sample:
        warning = f"small sample (<{small_sample})"
    return LearningBucketSummary(
        name=name,
        count=len(records),
        settled_count=len(settled),
        wins=sum(1 for r in settled if r.status == "won"),
        losses=sum(1 for r in settled if r.status == "lost"),
        pushes=sum(1 for r in settled if r.status == "push"),
        voids=sum(1 for r in settled if r.status == "void"),
        total_staked=round(total_staked, 2),
        profit=round(profit, 2),
        roi=round(profit / total_staked, 6) if total_staked else 0.0,
        avg_clv_prob=round(sum(clv_values) / len(clv_values), 6) if clv_values else None,
        avg_ev_per_unit=round(avg_ev, 6),
        warning=warning,
    )


def summarize_learning_buckets(
    records: list[BetRecord],
    bucket_fn: Callable[[BetRecord], str],
    *,
    small_sample: int = 10,
    skip_bucket_names: set[str] | None = None,
) -> list[LearningBucketSummary]:
    grouped: dict[str, list[BetRecord]] = {}
    skips = skip_bucket_names or set()
    for record in records:
        name = bucket_fn(record)
        if name in skips:
            continue
        grouped.setdefault(name, []).append(record)
    summaries = [_summarize_bucket(name, rows, small_sample) for name, rows in grouped.items()]
    return sorted(summaries, key=lambda s: (-s.count, s.name.lower()))


def _format_bucket_line(summary: LearningBucketSummary) -> str:
    clv = "n/a" if summary.avg_clv_prob is None else f"{summary.avg_clv_prob:.2%}"
    warning = f" ⚠ {summary.warning}" if summary.warning else ""
    return (
        f"- {summary.name}: {summary.count} picks, {summary.settled_count} settled, "
        f"record {summary.wins}-{summary.losses}-{summary.pushes}/{summary.voids}v, "
        f"profit ${summary.profit:.2f}, ROI {summary.roi:.2%}, "
        f"avg CLV {clv}, avg EV {summary.avg_ev_per_unit:.2%}{warning}"
    )


def render_paper_learning_report(records: list[BetRecord], *, small_sample: int = 10) -> str:
    total = len(records)
    settled = sum(1 for r in records if r.status in SETTLED_STATUSES)
    lines = [
        "Bucketed Paper Learning Report",
        "==============================",
        "Local paper tracker only. Analysis only. No bets placed.",
        f"Picks: {total} total, {settled} settled, {total - settled} open",
        f"Small-sample warning threshold: fewer than {small_sample} settled picks in a bucket.",
        "",
        "How to read: buckets show count, settled count, W-L-P/voids, profit, ROI, average CLV, and average expected value.",
    ]
    sections: list[tuple[str, Callable[[BetRecord], str], set[str] | None]] = [
        ("By sport", lambda r: _norm(r.sport), None),
        ("By market", lambda r: _norm(r.market), None),
        ("By label", lambda r: _norm(r.label), None),
        ("By confidence", lambda r: _norm(r.confidence, "Unspecified"), None),
        ("By odds range", odds_range, None),
        ("By EV range", ev_range, None),
        ("By model probability range", model_prob_range, None),
        ("By CLV result", clv_bucket, None),
        ("By soccer selection type", soccer_selection_type, {"Non-soccer"}),
        ("By bookmaker", lambda r: _norm(r.bookmaker, "Unspecified"), None),
    ]
    for title, bucket_fn, skips in sections:
        summaries = summarize_learning_buckets(records, bucket_fn, small_sample=small_sample, skip_bucket_names=skips)
        if not summaries:
            continue
        lines.extend(["", title, "-" * len(title)])
        lines.extend(_format_bucket_line(summary) for summary in summaries)
    lines.extend([
        "",
        "Beginner notes:",
        "- Do not overreact to buckets marked small sample; use them as watchlist clues, not rules.",
        "- Positive CLV means the closing market moved toward our pick; negative/flat CLV means it did not.",
        "- Compare odds ranges and soccer selection types to spot issues with long shots, draws, BTTS, or totals.",
    ])
    return "\n".join(lines)
