from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from ..odds import MarketOutcome, no_vig_probabilities
from .http import AdapterError, HttpJsonClient


MLB_SPORT_KEY = "baseball_mlb"
MLB_MONEYLINE_MARKETS = ["h2h"]
MLB_PITCHER_K_MARKETS = ["pitcher_strikeouts"]
MLB_PROP_MARKETS = ["pitcher_strikeouts", "batter_home_runs", "batter_hits", "batter_total_bases"]
SOCCER_SPORT_KEYS = [
    "soccer_epl",
    "soccer_usa_mls",
    "soccer_uefa_champs_league",
    "soccer_spain_la_liga",
    "soccer_italy_serie_a",
    "soccer_germany_bundesliga",
    "soccer_france_ligue_one",
    "soccer_fifa_world_cup",
]
SOCCER_WORLD_CUP_KEYS = ["soccer_fifa_world_cup", "soccer_fifa_world_cup_winner"]
SOCCER_CORE_MARKETS = ["h2h", "totals", "spreads"]
SOCCER_GOAL_MARKETS = ["h2h", "totals", "spreads", "btts", "team_totals"]
# Event/player markets vary by soccer competition, bookmaker, and API plan. Keep
# these opt-in so live slate generation does not imply a local player model.
SOCCER_PLAYER_PROP_MARKETS = [
    "player_shots",
    "player_shots_on_target",
    "player_assists",
    "player_goalscorer_anytime",
]
SOCCER_ODDS_MARKETS = SOCCER_CORE_MARKETS


@dataclass(frozen=True)
class OddsApiConfig:
    """Runtime config for The Odds API.

    `api_key` is optional so the adapter can be constructed in local/test
    environments without handling secrets. Network methods raise a clear
    AdapterError if no key is configured.
    """

    api_key: str | None = None
    base_url: str = "https://api.the-odds-api.com/v4"
    regions: str = "us"
    odds_format: str = "american"


@dataclass(frozen=True)
class OddsApiMarketOutcome:
    """Provider-enriched outcome plus the engine's normalized MarketOutcome."""

    outcome: MarketOutcome
    bookmaker_key: str
    bookmaker_title: str
    commence_time: str | None = None
    home_team: str | None = None
    away_team: str | None = None
    point: float | None = None
    player: str | None = None
    provider_market_key: str | None = None


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _events_from_payload(payload: Any) -> list[Mapping[str, Any]]:
    """Accept current odds arrays or historical wrappers and return events."""
    if isinstance(payload, list):
        return [_as_mapping(item) for item in payload if isinstance(item, Mapping)]
    if isinstance(payload, Mapping):
        data = payload.get("data")
        if isinstance(data, list):
            return [_as_mapping(item) for item in data if isinstance(item, Mapping)]
        # Event odds endpoint may return a single event object.
        if payload.get("bookmakers") is not None:
            return [payload]
    return []


def _canonical_market(provider_market_key: str) -> str:
    if provider_market_key == "h2h":
        return "moneyline"
    if provider_market_key == "pitcher_strikeouts":
        return "pitcher_ks"
    if provider_market_key == "btts":
        return "both_teams_to_score"
    return provider_market_key


def _sport_label(sport_key: str) -> str:
    if sport_key == MLB_SPORT_KEY:
        return "MLB"
    if sport_key.startswith("soccer_"):
        return "Soccer"
    return sport_key


def _selection_name(raw: Mapping[str, Any], market_key: str) -> str:
    name = str(raw.get("name") or "").strip()
    description = str(raw.get("description") or "").strip()
    point = raw.get("point")
    if market_key == "pitcher_strikeouts" and description:
        if point is not None and name.lower() in {"over", "under"}:
            return f"{description} {name.title()} {point} Ks"
        return f"{description} {name}".strip()
    if description and point is not None and name.lower() in {"over", "under"}:
        suffix = " team goals" if market_key == "team_totals" else ""
        return f"{description} {name.title()} {point}{suffix}".strip()
    if description and market_key.startswith("player_"):
        return f"{description} {name}".strip()
    if point is not None and name.lower() in {"over", "under"}:
        return f"{name.title()} {point}"
    return name


def normalize_odds_api_payload(
    payload: Any,
    sport_key: str,
    *,
    model_probabilities: Mapping[tuple[str, str, str], float] | None = None,
) -> list[OddsApiMarketOutcome]:
    """Normalize The Odds API odds JSON to provider-enriched MarketOutcome rows.

    The Odds API groups prices by event -> bookmaker -> market -> outcomes.
    `MarketOutcome` requires a model probability, but raw odds feeds do not have
    one. If a caller supplies `model_probabilities`, keys are
    `(event_id, canonical_market, selection)`. Otherwise this function uses the
    no-vig probability from sibling outcomes in the same bookmaker/market as a
    neutral baseline so rows can still be validated and inspected without
    creating a false edge.
    """

    normalized: list[OddsApiMarketOutcome] = []
    probs = model_probabilities or {}
    for event in _events_from_payload(payload):
        event_id = str(event.get("id") or "").strip()
        if not event_id:
            continue
        home_team = str(event.get("home_team") or "").strip() or None
        away_team = str(event.get("away_team") or "").strip() or None
        commence_time = str(event.get("commence_time") or "").strip() or None
        for bookmaker in event.get("bookmakers") or []:
            book = _as_mapping(bookmaker)
            bookmaker_key = str(book.get("key") or "").strip()
            bookmaker_title = str(book.get("title") or bookmaker_key).strip()
            for market in book.get("markets") or []:
                market_map = _as_mapping(market)
                provider_market_key = str(market_map.get("key") or "").strip()
                canonical_market = _canonical_market(provider_market_key)
                raw_outcomes = [_as_mapping(item) for item in market_map.get("outcomes") or []]
                price_rows: list[tuple[Mapping[str, Any], str, int]] = []
                for raw in raw_outcomes:
                    try:
                        price = int(raw["price"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    selection = _selection_name(raw, provider_market_key)
                    if not selection:
                        continue
                    price_rows.append((raw, selection, price))
                if not price_rows:
                    continue
                fair_probs = no_vig_probabilities(price for _, _, price in price_rows)
                for idx, (raw, selection, price) in enumerate(price_rows):
                    model_prob = probs.get((event_id, canonical_market, selection), fair_probs[idx])
                    point_raw = raw.get("point")
                    try:
                        point = float(point_raw) if point_raw is not None else None
                    except (TypeError, ValueError):
                        point = None
                    player = str(raw.get("description") or "").strip() or None
                    outcome = MarketOutcome(
                        event_id=event_id,
                        sport=_sport_label(sport_key),
                        market=canonical_market,
                        selection=selection,
                        american_odds=price,
                        model_prob=float(model_prob),
                    )
                    normalized.append(
                        OddsApiMarketOutcome(
                            outcome=outcome,
                            bookmaker_key=bookmaker_key,
                            bookmaker_title=bookmaker_title,
                            commence_time=commence_time,
                            home_team=home_team,
                            away_team=away_team,
                            point=point,
                            player=player,
                            provider_market_key=provider_market_key,
                        )
                    )
    return normalized


class TheOddsApi:
    """The Odds API adapter for read-only odds ingestion.

    Supports MLB moneylines (`h2h`), MLB pitcher strikeout props
    (`pitcher_strikeouts` via event odds), and soccer odds (`h2h`, totals,
    spreads, BTTS, team totals) when the configured API plan exposes those
    markets. Soccer player props can be fetched per event with explicit market
    keys, but are normalized as unmodeled rows until a player model is supplied.
    """

    def __init__(self, config: OddsApiConfig | None = None) -> None:
        env_key = os.environ.get("THE_ODDS_API_KEY")
        api_key = config.api_key if config else env_key
        self.config = config or OddsApiConfig(api_key=api_key)
        self.client = HttpJsonClient(self.config.base_url)

    @property
    def available(self) -> bool:
        return bool(self.config.api_key)

    def _require_key(self) -> str:
        if not self.config.api_key:
            raise AdapterError("THE_ODDS_API_KEY is not configured; live The Odds API ingestion is disabled")
        return self.config.api_key

    def sports(self) -> list[Any]:
        return self.client.get_json_list("sports", {"apiKey": self._require_key()})

    def odds(self, sport_key: str, markets: Iterable[str] | None = None, bookmakers: str | None = None) -> list[Any]:
        params = {
            "apiKey": self._require_key(),
            "regions": self.config.regions,
            "markets": ",".join(markets or ["h2h", "spreads", "totals"]),
            "oddsFormat": self.config.odds_format,
            "bookmakers": bookmakers,
        }
        return self.client.get_json_list(f"sports/{sport_key}/odds", params)

    def event_odds(self, sport_key: str, event_id: str, markets: Iterable[str], bookmakers: str | None = None) -> dict[str, Any]:
        params = {
            "apiKey": self._require_key(),
            "regions": self.config.regions,
            "markets": ",".join(markets),
            "oddsFormat": self.config.odds_format,
            "bookmakers": bookmakers,
        }
        return self.client.get_json(f"sports/{sport_key}/events/{event_id}/odds", params)

    def scores(self, sport_key: str, days_from: int = 3) -> list[Any]:
        params = {
            "apiKey": self._require_key(),
            "daysFrom": days_from,
        }
        return self.client.get_json_list(f"sports/{sport_key}/scores", params)

    def historical_odds(self, sport_key: str, date_iso: str, markets: Iterable[str] | None = None) -> dict[str, Any]:
        params = {
            "apiKey": self._require_key(),
            "regions": self.config.regions,
            "markets": ",".join(markets or ["h2h"]),
            "date": date_iso,
            "oddsFormat": self.config.odds_format,
        }
        return self.client.get_json(f"historical/sports/{sport_key}/odds", params)

    def mlb_moneylines(self, bookmakers: str | None = None) -> list[OddsApiMarketOutcome]:
        return normalize_odds_api_payload(self.odds(MLB_SPORT_KEY, MLB_MONEYLINE_MARKETS, bookmakers), MLB_SPORT_KEY)

    def mlb_pitcher_strikeout_props(self, event_id: str, bookmakers: str | None = None) -> list[OddsApiMarketOutcome]:
        payload = self.event_odds(MLB_SPORT_KEY, event_id, MLB_PITCHER_K_MARKETS, bookmakers)
        return normalize_odds_api_payload(payload, MLB_SPORT_KEY)

    def soccer_odds(self, sport_key: str = "soccer_epl", bookmakers: str | None = None) -> list[OddsApiMarketOutcome]:
        if not sport_key.startswith("soccer_"):
            raise AdapterError(f"Expected a soccer sport key, got {sport_key!r}")
        return normalize_odds_api_payload(self.odds(sport_key, SOCCER_ODDS_MARKETS, bookmakers), sport_key)

    def soccer_event_odds(
        self,
        sport_key: str,
        event_id: str,
        markets: Iterable[str],
        bookmakers: str | None = None,
    ) -> list[OddsApiMarketOutcome]:
        if not sport_key.startswith("soccer_"):
            raise AdapterError(f"Expected a soccer sport key, got {sport_key!r}")
        return normalize_odds_api_payload(self.event_odds(sport_key, event_id, markets, bookmakers), sport_key)
