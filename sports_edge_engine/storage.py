from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .odds import american_to_decimal, american_to_implied_prob


class StorageError(ValueError):
    """Raised when persisted data is invalid."""


@dataclass(frozen=True)
class BetRecord:
    id: str
    created_at: str
    event_id: str
    sport: str
    market: str
    selection: str
    american_odds: int
    decimal_odds: float
    model_prob: float
    implied_prob: float
    edge_vs_implied: float
    ev_per_unit: float
    stake: float
    label: str = "paper pick"
    source: str = "manual"
    confidence: str = ""
    bookmaker: str = ""
    point: float | None = None
    opening_american_odds: int | None = None
    closing_american_odds: int | None = None
    closing_implied_prob: float | None = None
    clv_prob: float | None = None
    clv_notes: str = ""
    status: str = "open"  # open|won|lost|push|void
    result: str = ""
    result_profit: float = 0.0
    profit: float = 0.0
    settled_at: str = ""
    notes: str = "analysis_only_no_real_money_execution"

    def validate(self) -> None:
        if self.status not in {"open", "won", "lost", "push", "void"}:
            raise StorageError("Invalid bet status")
        if self.stake < 0:
            raise StorageError("Stake cannot be negative")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class JsonStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise StorageError("JSON store must contain a list")
        return data

    def save(self, rows: list[dict[str, Any]]) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, sort_keys=True)
            f.write("\n")
        tmp.replace(self.path)

    def append_bet(self, record: BetRecord) -> None:
        record.validate()
        rows = self.load()
        rows.append(asdict(record))
        self.save(rows)


class CsvStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def export_bets(self, records: list[BetRecord]) -> None:
        fields = list(BetRecord.__dataclass_fields__.keys())
        with self.path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for record in records:
                record.validate()
                writer.writerow(asdict(record))


PAPER_PICK_FIELDS = list(BetRecord.__dataclass_fields__.keys())


def _float_or_default(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    return float(value)


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(float(value))


def _row_to_bet_record(row: dict[str, Any]) -> BetRecord:
    """Parse current or legacy paper-pick CSV rows into a full BetRecord."""
    event_id = str(row.get("event_id") or "").strip()
    market = str(row.get("market") or "").strip()
    selection = str(row.get("selection") or "").strip()
    american = int(float(row.get("american_odds") or row.get("opening_american_odds") or 0))
    model_prob = _float_or_default(row.get("model_prob"), 0.0)
    implied = _float_or_default(row.get("implied_prob"), round(american_to_implied_prob(american), 6))
    decimal = _float_or_default(row.get("decimal_odds"), round(american_to_decimal(american), 6))
    edge = _float_or_default(row.get("edge_vs_implied"), round(model_prob - implied, 6) if model_prob else 0.0)
    ev = _float_or_default(row.get("ev_per_unit"), round(model_prob * (decimal - 1.0) - (1.0 - model_prob), 6) if model_prob else 0.0)
    status = str(row.get("status") or "open").strip().lower()
    profit = _float_or_default(row.get("profit"), _float_or_default(row.get("result_profit"), 0.0))
    if profit == 0.0 and status in {"won", "lost", "push", "void"}:
        profit = settle_profit(_float_or_default(row.get("stake"), 0.0), decimal, status)
    result = str(row.get("result") or (status if status != "open" else "")).strip().lower()
    return BetRecord(
        id=str(row.get("id") or f"{event_id}:{market}:{selection}"),
        created_at=str(row.get("created_at") or utc_now_iso()),
        event_id=event_id,
        sport=str(row.get("sport") or "").strip(),
        market=market,
        selection=selection,
        american_odds=american,
        decimal_odds=round(decimal, 6),
        model_prob=round(model_prob, 6),
        implied_prob=round(implied, 6),
        edge_vs_implied=round(edge, 6),
        ev_per_unit=round(ev, 6),
        stake=round(_float_or_default(row.get("stake"), 0.0), 2),
        label=str(row.get("label") or "paper pick"),
        source=str(row.get("source") or "manual"),
        confidence=str(row.get("confidence") or ""),
        bookmaker=str(row.get("bookmaker") or ""),
        point=_optional_float(row.get("point")),
        opening_american_odds=_optional_int(row.get("opening_american_odds")) or american,
        closing_american_odds=_optional_int(row.get("closing_american_odds")),
        closing_implied_prob=_optional_float(row.get("closing_implied_prob")),
        clv_prob=_optional_float(row.get("clv_prob")),
        clv_notes=str(row.get("clv_notes") or ""),
        status=status,
        result=result,
        result_profit=round(profit, 2),
        profit=round(profit, 2),
        settled_at=str(row.get("settled_at") or ""),
        notes=str(row.get("notes") or "analysis_only_no_real_money_execution"),
    )


def settle_profit(stake: float, decimal_odds: float, status: str) -> float:
    if status == "won":
        return round(stake * (decimal_odds - 1.0), 2)
    if status == "lost":
        return round(-stake, 2)
    if status in {"push", "void", "open"}:
        return 0.0
    raise StorageError("Invalid settlement status")


def calculate_clv_prob(opening_american_odds: int, closing_american_odds: int, bet_side: str = "for") -> float:
    """Return closing-line value as implied-probability movement.

    Positive CLV means the closing market moved toward the side we recommended.
    For a normal bet *for* the selection, if implied probability rises from open to close,
    we beat the close. For fade/against records, invert via bet_side='against'.
    """
    opening = american_to_implied_prob(opening_american_odds)
    closing = american_to_implied_prob(closing_american_odds)
    movement = closing - opening
    if bet_side == "against":
        movement *= -1
    if bet_side != "for" and bet_side != "against":
        raise StorageError("bet_side must be 'for' or 'against'")
    return round(movement, 6)


def with_closing_line(record: BetRecord, closing_american_odds: int) -> BetRecord:
    closing_implied = american_to_implied_prob(closing_american_odds)
    clv = calculate_clv_prob(record.american_odds, closing_american_odds)
    return BetRecord(
        **{**asdict(record),
           "closing_american_odds": closing_american_odds,
           "closing_implied_prob": round(closing_implied, 6),
           "clv_prob": clv,
           "clv_notes": "positive_clv" if clv > 0 else "negative_or_flat_clv"}
    )


class PaperPickStore:
    """CSV-backed local paper/model pick tracker with legacy CSV compatibility."""

    def __init__(self, path: str | Path = "data/paper_picks.csv"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> list[BetRecord]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8", newline="") as f:
            return [_row_to_bet_record(row) for row in csv.DictReader(f)]

    def save(self, records: list[BetRecord]) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=PAPER_PICK_FIELDS)
            writer.writeheader()
            for record in records:
                record.validate()
                writer.writerow(asdict(record))
        tmp.replace(self.path)

    def append(self, record: BetRecord) -> None:
        records = self.load()
        if any(existing.id == record.id for existing in records):
            raise StorageError(f"Paper pick id already exists: {record.id}")
        record.validate()
        records.append(record)
        self.save(records)

    def settle(self, pick_id: str, *, result: str, closing_american_odds: int | None = None) -> BetRecord:
        result = result.strip().lower()
        if result not in {"won", "lost", "push", "void"}:
            raise StorageError("Settlement result must be won, lost, push, or void")
        records = self.load()
        settled: BetRecord | None = None
        for idx, record in enumerate(records):
            if record.id != pick_id:
                continue
            data = asdict(record)
            if closing_american_odds is not None:
                closing_implied = american_to_implied_prob(closing_american_odds)
                clv = calculate_clv_prob(record.american_odds, closing_american_odds)
                data.update({
                    "closing_american_odds": closing_american_odds,
                    "closing_implied_prob": round(closing_implied, 6),
                    "clv_prob": clv,
                    "clv_notes": "positive_clv" if clv > 0 else "negative_or_flat_clv",
                })
            profit = settle_profit(record.stake, record.decimal_odds, result)
            data.update({"status": result, "result": result, "profit": profit, "result_profit": profit, "settled_at": utc_now_iso()})
            settled = BetRecord(**data)
            records[idx] = settled
            break
        if settled is None:
            raise StorageError(f"Paper pick id not found: {pick_id}")
        self.save(records)
        return settled


@dataclass(frozen=True)
class PaperPickSummary:
    total_picks: int
    open_picks: int
    settled_picks: int
    wins: int
    losses: int
    pushes: int
    voids: int
    total_staked: float
    profit: float
    roi: float
    avg_clv_prob: float
    positive_clv: int
    negative_or_flat_clv: int


def summarize_paper_picks(records: list[BetRecord]) -> PaperPickSummary:
    settled = [r for r in records if r.status in {"won", "lost", "push", "void"}]
    clv_values = [r.clv_prob for r in records if r.clv_prob is not None]
    total_staked = sum(r.stake for r in settled)
    profit = sum(r.profit if r.profit or r.status != "open" else r.result_profit for r in settled)
    return PaperPickSummary(
        total_picks=len(records),
        open_picks=sum(1 for r in records if r.status == "open"),
        settled_picks=len(settled),
        wins=sum(1 for r in settled if r.status == "won"),
        losses=sum(1 for r in settled if r.status == "lost"),
        pushes=sum(1 for r in settled if r.status == "push"),
        voids=sum(1 for r in settled if r.status == "void"),
        total_staked=round(total_staked, 2),
        profit=round(profit, 2),
        roi=round(profit / total_staked, 6) if total_staked else 0.0,
        avg_clv_prob=round(sum(clv_values) / len(clv_values), 6) if clv_values else 0.0,
        positive_clv=sum(1 for v in clv_values if v > 0),
        negative_or_flat_clv=sum(1 for v in clv_values if v <= 0),
    )


def render_paper_pick_report(records: list[BetRecord]) -> str:
    summary = summarize_paper_picks(records)
    by_label: dict[str, list[BetRecord]] = {}
    for record in records:
        by_label.setdefault(record.label, []).append(record)
    lines = [
        "Paper Pick CLV Summary",
        "======================",
        f"Total picks: {summary.total_picks} ({summary.open_picks} open, {summary.settled_picks} settled)",
        f"Record: {summary.wins}-{summary.losses}-{summary.pushes} pushes / {summary.voids} voids",
        f"Total staked: ${summary.total_staked:.2f}",
        f"Profit: ${summary.profit:.2f}",
        f"ROI: {summary.roi:.2%}",
        f"Average CLV (implied-prob movement): {summary.avg_clv_prob:.2%}",
        f"Positive CLV: {summary.positive_clv} | Negative/flat CLV: {summary.negative_or_flat_clv}",
        "",
        "By label:",
    ]
    for label in sorted(by_label):
        rows = by_label[label]
        label_summary = summarize_paper_picks(rows)
        lines.append(f"- {label}: {len(rows)} picks, profit ${label_summary.profit:.2f}, avg CLV {label_summary.avg_clv_prob:.2%}")
    lines.append("Analysis only. No bets placed.")
    return "\n".join(lines)
