from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .http import HttpJsonClient


@dataclass(frozen=True)
class MlbGame:
    game_pk: int
    date: str
    away_team: str
    home_team: str
    away_probable_pitcher: str | None
    home_probable_pitcher: str | None
    venue: str | None
    status: str | None
    away_score: int | None = None
    home_score: int | None = None
    away_winner: bool | None = None
    home_winner: bool | None = None


class MlbStatsApi:
    """No-key MLB Stats API client for schedules, scores, probable pitchers, feeds."""

    def __init__(self, base_url: str = "https://statsapi.mlb.com/api/v1") -> None:
        self.client = HttpJsonClient(base_url)

    def schedule(self, date: str, hydrate: str = "probablePitcher,team,venue") -> list[MlbGame]:
        data = self.client.get_json("schedule", {"sportId": 1, "date": date, "hydrate": hydrate})
        games: list[MlbGame] = []
        for day in data.get("dates", []):
            for game in day.get("games", []):
                teams = game.get("teams", {})
                away = teams.get("away", {})
                home = teams.get("home", {})
                games.append(MlbGame(
                    game_pk=int(game.get("gamePk")),
                    date=str(game.get("gameDate") or date),
                    away_team=str(away.get("team", {}).get("name") or ""),
                    home_team=str(home.get("team", {}).get("name") or ""),
                    away_probable_pitcher=_name_or_none(away.get("probablePitcher")),
                    home_probable_pitcher=_name_or_none(home.get("probablePitcher")),
                    venue=_name_or_none(game.get("venue")),
                    status=str(game.get("status", {}).get("detailedState") or ""),
                    away_score=_int_or_none(away.get("score")),
                    home_score=_int_or_none(home.get("score")),
                    away_winner=_bool_or_none(away.get("isWinner")),
                    home_winner=_bool_or_none(home.get("isWinner")),
                ))
        return games

    def game_feed(self, game_pk: int) -> dict[str, Any]:
        return self.client.get_json(f"game/{game_pk}/feed/live")

    def player_stats(self, player_id: int, season: int, group: str = "pitching") -> dict[str, Any]:
        return self.client.get_json(
            f"people/{player_id}/stats",
            {"stats": "season", "group": group, "season": season},
        )

    def standings(self, season: int | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"leagueId": "103,104", "standingsTypes": "regularSeason"}
        if season is not None:
            params["season"] = season
        return self.client.get_json("standings", params)


def _name_or_none(value: Any) -> str | None:
    if not isinstance(value, dict):
        return None
    name = value.get("fullName") or value.get("name")
    return str(name) if name else None


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _bool_or_none(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None
