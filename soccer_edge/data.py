"""CSV loaders for offline/no-key soccer betting engine data."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .ratings import TeamRating

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORLD_CUP_RATINGS = ROOT / "data" / "world_cup_team_ratings.csv"


class RatingDataError(ValueError):
    """Raised when a ratings CSV is missing required data or has unsafe values."""


@dataclass(frozen=True)
class FixtureOdds:
    home_team: str
    away_team: str
    neutral_site: bool
    odds_home: int
    odds_draw: int
    odds_away: int
    odds_dnb_home: int | None = None
    odds_dnb_away: int | None = None
    odds_over25: int | None = None
    odds_under25: int | None = None
    odds_btts_yes: int | None = None
    odds_btts_no: int | None = None


def _required(row: dict[str, str], field: str, row_num: int) -> str:
    value = row.get(field)
    if value is None or value.strip() == "":
        raise RatingDataError(f"ratings row {row_num} missing required field {field!r}")
    return value.strip()


def _float_field(row: dict[str, str], field: str, row_num: int, default: float | None = None) -> float:
    value = row.get(field)
    if value is None or value.strip() == "":
        if default is None:
            raise RatingDataError(f"ratings row {row_num} missing required field {field!r}")
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise RatingDataError(f"ratings row {row_num} has non-numeric {field!r}: {value!r}") from exc


def _validate_rating(rating: TeamRating, row_num: int) -> None:
    if not (1000.0 <= rating.elo <= 2400.0):
        raise RatingDataError(f"ratings row {row_num} has out-of-range Elo {rating.elo}")
    for field in ("attack", "defense", "tempo"):
        value = float(getattr(rating, field))
        if not (0.70 <= value <= 1.30):
            raise RatingDataError(f"ratings row {row_num} has out-of-range {field} {value}")


def load_ratings(path: str | Path) -> dict[str, TeamRating]:
    ratings: dict[str, TeamRating] = {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames is None or "team" not in rows.fieldnames or "elo" not in rows.fieldnames:
            raise RatingDataError("ratings CSV must include at least team and elo columns")
        for row_num, row in enumerate(rows, start=2):
            team = _required(row, "team", row_num)
            if team in ratings:
                raise RatingDataError(f"duplicate ratings row for team {team!r}")
            rating = TeamRating(
                team=team,
                elo=_float_field(row, "elo", row_num),
                attack=_float_field(row, "attack", row_num, 1.0),
                defense=_float_field(row, "defense", row_num, 1.0),
                tempo=_float_field(row, "tempo", row_num, 1.0),
            )
            _validate_rating(rating, row_num)
            ratings[team] = rating
    if not ratings:
        raise RatingDataError("ratings CSV contained no teams")
    return ratings


def load_world_cup_ratings(path: str | Path = DEFAULT_WORLD_CUP_RATINGS) -> dict[str, TeamRating]:
    """Load broader international ratings for World Cup/national-team fixtures."""
    return load_ratings(path)


def _int_or_none(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def load_fixtures(path: str | Path) -> list[FixtureOdds]:
    fixtures: list[FixtureOdds] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fixtures.append(FixtureOdds(
                home_team=row["home_team"],
                away_team=row["away_team"],
                neutral_site=(row.get("neutral_site", "true").lower() == "true"),
                odds_home=int(row["odds_home"]),
                odds_draw=int(row["odds_draw"]),
                odds_away=int(row["odds_away"]),
                odds_dnb_home=_int_or_none(row.get("odds_dnb_home")),
                odds_dnb_away=_int_or_none(row.get("odds_dnb_away")),
                odds_over25=_int_or_none(row.get("odds_over25")),
                odds_under25=_int_or_none(row.get("odds_under25")),
                odds_btts_yes=_int_or_none(row.get("odds_btts_yes")),
                odds_btts_no=_int_or_none(row.get("odds_btts_no")),
            ))
    return fixtures
