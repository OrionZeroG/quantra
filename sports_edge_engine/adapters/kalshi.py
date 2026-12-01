from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .http import HttpJsonClient


@dataclass(frozen=True)
class KalshiMarketQuote:
    ticker: str
    title: str | None
    yes_bid: float | None
    yes_ask: float | None
    last_price: float | None
    implied_probability_mid: float | None
    status: str | None


class KalshiMarketData:
    """Read-only Kalshi public market data adapter.

    Kalshi prices trade from $0.00-$1.00 and map naturally to implied probabilities.
    Public endpoints can expose series/events/markets/orderbooks. Trading/account APIs require auth and are intentionally not implemented here.
    """

    def __init__(self, base_url: str = "https://api.elections.kalshi.com/trade-api/v2") -> None:
        self.client = HttpJsonClient(base_url)

    def events(self, series_ticker: str | None = None, limit: int = 100) -> dict[str, Any]:
        return self.client.get_json("events", {"series_ticker": series_ticker, "limit": limit})

    def event(self, event_ticker: str) -> dict[str, Any]:
        return self.client.get_json(f"events/{event_ticker}")

    def markets(self, event_ticker: str | None = None, series_ticker: str | None = None, limit: int = 100) -> dict[str, Any]:
        return self.client.get_json("markets", {"event_ticker": event_ticker, "series_ticker": series_ticker, "limit": limit})

    def market(self, ticker: str) -> dict[str, Any]:
        return self.client.get_json(f"markets/{ticker}")

    def orderbook(self, ticker: str) -> dict[str, Any]:
        return self.client.get_json(f"markets/{ticker}/orderbook")

    def quote_from_market(self, market: dict[str, Any]) -> KalshiMarketQuote:
        yes_bid = _cent_to_prob(market.get("yes_bid"))
        yes_ask = _cent_to_prob(market.get("yes_ask"))
        last = _cent_to_prob(market.get("last_price"))
        mid = None
        if yes_bid is not None and yes_ask is not None:
            mid = (yes_bid + yes_ask) / 2.0
        elif last is not None:
            mid = last
        return KalshiMarketQuote(
            ticker=str(market.get("ticker") or ""),
            title=str(market.get("title") or market.get("subtitle") or "") or None,
            yes_bid=yes_bid,
            yes_ask=yes_ask,
            last_price=last,
            implied_probability_mid=mid,
            status=str(market.get("status") or "") or None,
        )


def _cent_to_prob(value: Any) -> float | None:
    if value is None or value == "":
        return None
    number = float(value)
    # Kalshi fields are commonly in cents/integer ticks; protect if API returns decimal already.
    return number / 100.0 if number > 1 else number
