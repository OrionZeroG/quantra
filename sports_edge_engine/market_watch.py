from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Iterable

from .adapters.the_odds_api import OddsApiMarketOutcome
from .odds import american_to_decimal, american_to_implied_prob


SPORT_LABELS = {
    "americanfootball_nfl": "NFL",
    "americanfootball_ncaaf": "NCAAF",
    "basketball_nba": "NBA",
    "basketball_ncaab": "NCAAB",
    "icehockey_nhl": "NHL",
}


@dataclass(frozen=True)
class MarketWatchCallout:
    sport_key: str
    sport: str
    event_id: str
    matchup: str
    market: str
    selection: str
    american_odds: int
    bookmaker: str
    commence_time: str | None
    consensus_probability: float
    implied_probability: float
    edge: float
    ev_per_unit: float
    peer_book_count: int
    label: str = "market-consensus watch"


def _parse_start(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def build_market_consensus_callouts(
    rows: Iterable[OddsApiMarketOutcome],
    *,
    sport_key: str,
    now: datetime | None = None,
    min_books: int = 3,
    min_edge: float = 0.01,
    min_ev: float = 0.04,
    min_american_odds: int = -250,
    max_american_odds: int = 400,
    lockout_minutes: int = 10,
    limit: int = 5,
) -> list[MarketWatchCallout]:
    """Find best-line discrepancies against other books' no-vig consensus.

    Each normalized row carries that bookmaker's no-vig probability. For a
    candidate best price, the fair-probability estimate is the median no-vig
    probability from *other* bookmakers. This is explicitly market-derived and
    must never be labeled as an independent predictive-model pick.
    """

    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    grouped: dict[tuple[str, str, str], dict[str, OddsApiMarketOutcome]] = {}
    for row in rows:
        outcome = row.outcome
        if row.provider_market_key != "h2h" and outcome.market != "moneyline":
            continue
        key = (outcome.event_id, outcome.market, outcome.selection)
        per_book = grouped.setdefault(key, {})
        existing = per_book.get(row.bookmaker_key)
        if existing is None or outcome.decimal_odds > existing.outcome.decimal_odds:
            per_book[row.bookmaker_key] = row

    callouts: list[MarketWatchCallout] = []
    for (event_id, market, selection), per_book in grouped.items():
        if len(per_book) < min_books:
            continue
        book_rows = list(per_book.values())
        best = max(book_rows, key=lambda item: item.outcome.decimal_odds)
        price = best.outcome.american_odds
        if price < min_american_odds or price > max_american_odds:
            continue

        start = _parse_start(best.commence_time)
        if start is None or start <= current + timedelta(minutes=lockout_minutes):
            continue

        peer_probabilities = [
            item.outcome.model_prob
            for item in book_rows
            if item.bookmaker_key != best.bookmaker_key
        ]
        if len(peer_probabilities) < max(2, min_books - 1):
            continue
        consensus = float(median(peer_probabilities))
        implied = american_to_implied_prob(price)
        decimal_odds = american_to_decimal(price)
        edge = consensus - implied
        ev = consensus * decimal_odds - 1.0
        if edge < min_edge or ev < min_ev:
            continue

        matchup = " @ ".join(part for part in (best.away_team, best.home_team) if part) or event_id
        callouts.append(
            MarketWatchCallout(
                sport_key=sport_key,
                sport=SPORT_LABELS.get(sport_key, best.outcome.sport),
                event_id=event_id,
                matchup=matchup,
                market=market,
                selection=selection,
                american_odds=price,
                bookmaker=best.bookmaker_title,
                commence_time=best.commence_time,
                consensus_probability=consensus,
                implied_probability=implied,
                edge=edge,
                ev_per_unit=ev,
                peer_book_count=len(peer_probabilities),
            )
        )

    return sorted(callouts, key=lambda item: (item.ev_per_unit, item.edge), reverse=True)[:limit]


def _american(value: int) -> str:
    return f"+{value}" if value > 0 else str(value)


def render_market_watch_discord(
    callouts: Iterable[MarketWatchCallout],
    *,
    report_date: str,
    max_chars: int = 2000,
) -> str:
    rows = list(callouts)
    lines = [
        f"**🔎 Quantra Market-Consensus Watch — {report_date}**",
        "Market-derived line gaps only — not an independent predictive model or guaranteed edge.",
    ]
    if not rows:
        lines.extend(["", "No qualifying pregame line discrepancies right now."])
    else:
        for row in rows:
            lines.extend(
                [
                    "",
                    f"**{row.sport} • {row.matchup}**",
                    f"• `{row.label}` **{row.selection} {_american(row.american_odds)}** at {row.bookmaker}",
                    f"• Other-book no-vig consensus: {row.consensus_probability:.1%} ({row.peer_book_count} books)",
                    f"• Price-implied: {row.implied_probability:.1%} • gap: {row.edge:+.1%} • market-derived EV: {row.ev_per_unit:+.1%}",
                ]
            )
    lines.extend(["", "Analysis only. Line-shop and verify availability before acting.", "- Atlas ⚡"])
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    suffix = "\n… additional watches omitted.\n\nAnalysis only.\n- Atlas ⚡"
    return text[: max_chars - len(suffix)].rstrip() + suffix
