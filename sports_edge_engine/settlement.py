from __future__ import annotations

import csv
import re
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from .adapters.mlb_statsapi import MlbGame
from .adapters.the_odds_api import OddsApiMarketOutcome
from .odds import american_to_implied_prob
from .storage import BetRecord, StorageError, calculate_clv_prob, settle_profit, utc_now_iso

ResultKey = tuple[str, str, str]


def _norm_team(value: str) -> str:
    return " ".join(value.lower().replace("&", "and").split())


def _is_final_mlb_game(game: MlbGame) -> bool:
    status = (game.status or "").lower()
    return status in {"final", "game over"} and game.away_winner is not None and game.home_winner is not None


def mlb_results_from_final_games(records: list[BetRecord], games: Iterable[MlbGame]) -> dict[ResultKey, str]:
    """Build settlement results for open MLB moneyline records from final games.

    Odds-provider event IDs often do not match MLB Stats API gamePk values. This
    mapper is intentionally conservative: it settles only open MLB moneyline
    records whose selected team appears in exactly one final game in the supplied
    schedule. Doubleheaders or ambiguous names are skipped rather than guessed.
    """

    final_games = [game for game in games if _is_final_mlb_game(game)]
    by_team: dict[str, list[MlbGame]] = {}
    for game in final_games:
        by_team.setdefault(_norm_team(game.away_team), []).append(game)
        by_team.setdefault(_norm_team(game.home_team), []).append(game)

    results: dict[ResultKey, str] = {}
    for record in records:
        if record.status != "open" or record.sport.upper() != "MLB" or record.market != "moneyline":
            continue
        direct_game_pk = ""
        if record.event_id.startswith("mlb-"):
            direct_game_pk = record.event_id.removeprefix("mlb-")
        candidates = final_games if direct_game_pk else by_team.get(_norm_team(record.selection), [])
        if direct_game_pk:
            candidates = [game for game in candidates if str(game.game_pk) == direct_game_pk]
        if len(candidates) != 1:
            continue
        game = candidates[0]
        selection = _norm_team(record.selection)
        if selection == _norm_team(game.away_team):
            results[_record_key(record)] = "won" if game.away_winner else "lost"
        elif selection == _norm_team(game.home_team):
            results[_record_key(record)] = "won" if game.home_winner else "lost"
    return results


def _score_map(score_row: dict[str, object]) -> dict[str, int] | None:
    scores = score_row.get("scores")
    if not isinstance(scores, list):
        return None
    parsed: dict[str, int] = {}
    for item in scores:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        raw_score = item.get("score")
        if not name or raw_score is None:
            continue
        try:
            parsed[name] = int(raw_score)
        except (TypeError, ValueError):
            return None
    return parsed if len(parsed) >= 2 else None


def _line_from_selection(selection: str) -> float | None:
    match = re.search(r"\b(?:over|under)\s+([0-9]+(?:\.[0-9]+)?)", selection, re.IGNORECASE)
    if not match:
        return None
    return float(match.group(1))


def soccer_results_from_scores(records: list[BetRecord], score_rows: Iterable[dict[str, object]]) -> dict[ResultKey, str]:
    """Build settlement results for open soccer records from Odds API scores.

    Uses exact Odds API event IDs. Supports 1X2 moneyline/Draw, BTTS, and
    full-match totals. Team/player props are skipped until explicit result logic
    exists for those markets.
    """

    completed_by_id = {
        str(row.get("id") or ""): row
        for row in score_rows
        if isinstance(row, dict) and row.get("completed") is True and row.get("id")
    }
    results: dict[ResultKey, str] = {}
    for record in records:
        if record.status != "open" or record.sport.lower() != "soccer":
            continue
        row = completed_by_id.get(record.event_id)
        if not row:
            continue
        scores = _score_map(row)
        if not scores:
            continue
        home = str(row.get("home_team") or "").strip()
        away = str(row.get("away_team") or "").strip()
        if home not in scores or away not in scores:
            continue
        home_score = scores[home]
        away_score = scores[away]
        result: str | None = None
        if record.market == "moneyline":
            if record.selection.lower() == "draw":
                result = "won" if home_score == away_score else "lost"
            elif _norm_team(record.selection) == _norm_team(home):
                result = "won" if home_score > away_score else "lost"
            elif _norm_team(record.selection) == _norm_team(away):
                result = "won" if away_score > home_score else "lost"
        elif record.market == "both_teams_to_score":
            yes_won = home_score > 0 and away_score > 0
            if record.selection.lower() == "yes":
                result = "won" if yes_won else "lost"
            elif record.selection.lower() == "no":
                result = "lost" if yes_won else "won"
        elif record.market == "totals":
            line = record.point if record.point is not None else _line_from_selection(record.selection)
            if line is None:
                continue
            total = home_score + away_score
            if abs(total - line) < 1e-9:
                result = "push"
            elif record.selection.lower().startswith("over"):
                result = "won" if total > line else "lost"
            elif record.selection.lower().startswith("under"):
                result = "won" if total < line else "lost"
        if result:
            results[_record_key(record)] = result
    return results


def _record_key(record: BetRecord) -> ResultKey:
    return (record.event_id, record.market, record.selection)


def _row_key(row: OddsApiMarketOutcome) -> ResultKey:
    return (row.outcome.event_id, row.outcome.market, row.outcome.selection)


def _point_matches(record: BetRecord, row: OddsApiMarketOutcome) -> bool:
    if record.point is None:
        return True
    if row.point is None:
        return False
    return abs(float(record.point) - float(row.point)) < 1e-9


def _book_matches(record: BetRecord, row: OddsApiMarketOutcome) -> bool:
    if not record.bookmaker:
        return True
    return record.bookmaker.lower() in {row.bookmaker_key.lower(), row.bookmaker_title.lower()}


def apply_closing_line_snapshot(
    records: list[BetRecord],
    live_rows: Iterable[OddsApiMarketOutcome],
) -> tuple[list[BetRecord], int]:
    """Attach current live odds as closing-line snapshots for matching open picks.

    Matching is by `(event_id, market, selection)` plus optional point/bookmaker.
    This does not settle results; it only records CLV fields while keeping picks open.
    """

    live_by_key: dict[ResultKey, list[OddsApiMarketOutcome]] = {}
    for row in live_rows:
        live_by_key.setdefault(_row_key(row), []).append(row)

    changed = 0
    updated: list[BetRecord] = []
    for record in records:
        if record.status != "open":
            updated.append(record)
            continue
        candidates = [
            row for row in live_by_key.get(_record_key(record), [])
            if _point_matches(record, row) and _book_matches(record, row)
        ]
        if not candidates:
            updated.append(record)
            continue
        # Prefer the best available line for the recommended side.
        best = max(candidates, key=lambda row: row.outcome.decimal_odds)
        closing_odds = best.outcome.american_odds
        closing_implied = american_to_implied_prob(closing_odds)
        clv = calculate_clv_prob(record.opening_american_odds or record.american_odds, closing_odds)
        data = asdict(record)
        data.update({
            "closing_american_odds": closing_odds,
            "closing_implied_prob": round(closing_implied, 6),
            "clv_prob": clv,
            "clv_notes": "positive_clv" if clv > 0 else "negative_or_flat_clv",
            "notes": (record.notes or "") + f" | closing snapshot from {best.bookmaker_title}",
        })
        updated.append(BetRecord(**data))
        changed += 1
    return updated, changed


def load_results_csv(path: str | Path) -> dict[ResultKey, str]:
    csv_path = Path(path)
    if not csv_path.exists():
        return {}
    results: dict[ResultKey, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            event_id = str(row.get("event_id") or "").strip()
            market = str(row.get("market") or "").strip()
            selection = str(row.get("selection") or "").strip()
            result = str(row.get("result") or "").strip().lower()
            if not event_id or not market or not selection:
                continue
            if result not in {"won", "lost", "push", "void"}:
                raise StorageError(f"Invalid result for {event_id}/{market}/{selection}: {result}")
            results[(event_id, market, selection)] = result
    return results


def apply_results(records: list[BetRecord], results: dict[ResultKey, str]) -> tuple[list[BetRecord], int]:
    """Settle open picks from a normalized results mapping."""

    updated: list[BetRecord] = []
    settled = 0
    for record in records:
        if record.status != "open":
            updated.append(record)
            continue
        result = results.get(_record_key(record))
        if result is None:
            updated.append(record)
            continue
        profit = settle_profit(record.stake, record.decimal_odds, result)
        data = asdict(record)
        data.update({
            "status": result,
            "result": result,
            "profit": profit,
            "result_profit": profit,
            "settled_at": utc_now_iso(),
        })
        updated.append(BetRecord(**data))
        settled += 1
    return updated, settled
