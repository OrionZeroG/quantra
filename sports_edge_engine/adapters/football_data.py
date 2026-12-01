from __future__ import annotations

import csv
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FootballDataMatch:
    date: str
    home_team: str
    away_team: str
    home_goals: int | None
    away_goals: int | None
    home_odds: float | None
    draw_odds: float | None
    away_odds: float | None


def load_football_data_csv(path: str | Path) -> list[FootballDataMatch]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [_row_to_match(row) for row in csv.DictReader(f)]


def download_csv(url: str, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "sports-edge-engine/0.1"})
    with urllib.request.urlopen(req, timeout=30) as response:
        path.write_bytes(response.read())
    return path


def _row_to_match(row: dict[str, str]) -> FootballDataMatch:
    return FootballDataMatch(
        date=row.get("Date") or row.get("date") or "",
        home_team=row.get("HomeTeam") or row.get("home_team") or "",
        away_team=row.get("AwayTeam") or row.get("away_team") or "",
        home_goals=_int_or_none(row.get("FTHG")),
        away_goals=_int_or_none(row.get("FTAG")),
        home_odds=_float_or_none(row.get("B365H") or row.get("AvgH")),
        draw_odds=_float_or_none(row.get("B365D") or row.get("AvgD")),
        away_odds=_float_or_none(row.get("B365A") or row.get("AvgA")),
    )


def _int_or_none(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(float(value))


def _float_or_none(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)
