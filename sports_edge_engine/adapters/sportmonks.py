from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .http import AdapterError, HttpJsonClient


@dataclass(frozen=True)
class SportmonksConfig:
    api_token: str
    base_url: str = "https://api.sportmonks.com/v3/football"


class SportmonksFootball:
    """Sportmonks soccer adapter for fixtures, teams, lineups, injuries, odds plans."""

    def __init__(self, config: SportmonksConfig | None = None) -> None:
        token = config.api_token if config else os.environ.get("SPORTMONKS_API_TOKEN")
        if not token:
            raise AdapterError("SPORTMONKS_API_TOKEN is required for Sportmonks")
        self.config = config or SportmonksConfig(api_token=token)
        self.client = HttpJsonClient(self.config.base_url)

    def fixtures_by_date(self, date: str, include: str | None = "participants;league;state") -> dict[str, Any]:
        return self.client.get_json(f"fixtures/date/{date}", {"api_token": self.config.api_token, "include": include})

    def fixture(self, fixture_id: int, include: str | None = "participants;lineups;events;odds") -> dict[str, Any]:
        return self.client.get_json(f"fixtures/{fixture_id}", {"api_token": self.config.api_token, "include": include})

    def world_cup_fixtures(self, season_id: int, include: str | None = "participants;league;state") -> dict[str, Any]:
        return self.client.get_json("fixtures", {"api_token": self.config.api_token, "seasons": season_id, "include": include})
