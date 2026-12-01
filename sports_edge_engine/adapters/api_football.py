from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .http import AdapterError, HttpJsonClient


@dataclass(frozen=True)
class ApiFootballConfig:
    api_key: str
    base_url: str = "https://v3.football.api-sports.io"


class ApiFootball:
    """API-Football/API-Sports adapter for soccer fixtures, lineups, injuries, odds."""

    def __init__(self, config: ApiFootballConfig | None = None) -> None:
        key = config.api_key if config else os.environ.get("API_FOOTBALL_KEY")
        if not key:
            raise AdapterError("API_FOOTBALL_KEY is required for API-Football")
        self.config = config or ApiFootballConfig(api_key=key)
        self.client = HttpJsonClient(self.config.base_url)

    def fixtures(self, date: str | None = None, league: int | None = None, season: int | None = None) -> dict[str, Any]:
        return self.client.get_json("fixtures", {"date": date, "league": league, "season": season}, self._headers())

    def injuries(self, fixture: int | None = None, league: int | None = None, season: int | None = None) -> dict[str, Any]:
        return self.client.get_json("injuries", {"fixture": fixture, "league": league, "season": season}, self._headers())

    def odds(self, fixture: int | None = None, league: int | None = None, season: int | None = None) -> dict[str, Any]:
        return self.client.get_json("odds", {"fixture": fixture, "league": league, "season": season}, self._headers())

    def _headers(self) -> dict[str, str]:
        return {"x-apisports-key": self.config.api_key}
