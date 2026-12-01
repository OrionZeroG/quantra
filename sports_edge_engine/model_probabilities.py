from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .adapters.mlb_statsapi import MlbGame
from .adapters.the_odds_api import OddsApiMarketOutcome
from soccer_edge.poisson import market_probs, poisson_pmf
from soccer_edge.ratings import ProjectionConfig, TeamRating, project_lambdas


MODEL_PROBABILITY_SCHEMA_VERSION = 1
MLB_LEGACY_MONEYLINE_METHOD = "mlb_standings_logit_v1"
MLB_MONEYLINE_METHOD = "mlb_standings_probables_adjustable_v2"
SOCCER_POISSON_METHOD = "soccer_poisson_ratings_v1"
SOCCER_MODELED_MARKETS = {"moneyline", "totals", "both_teams_to_score", "team_totals"}
SOCCER_UNMODELED_READY_MARKETS = {"spreads"}

@dataclass(frozen=True)
class MlbTeamRating:
    team: str
    wins: int
    losses: int
    win_pct: float
    runs_scored: int | None = None
    runs_allowed: int | None = None
    source: str = "mlb_statsapi_standings"

    @property
    def games(self) -> int:
        return self.wins + self.losses


@dataclass(frozen=True)
class MlbGameContext:
    """Public, market-independent game context used by the MLB probability builder.

    Probable pitcher fields are informational unless a caller supplies a separate,
    explicit adjustment hook. A pitcher name alone is not converted into a model
    edge because that would imply unavailable performance data.
    """

    event_id: str | None = None
    game_pk: int | None = None
    away_team: str = ""
    home_team: str = ""
    away_probable_pitcher: str | None = None
    home_probable_pitcher: str | None = None
    venue: str | None = None
    status: str | None = None
    source: str = "mlb_statsapi_schedule_public"


@dataclass(frozen=True)
class MlbContextAdjustment:
    """Optional caller-supplied home-team logit adjustments for public context.

    Values are deliberately small and capped by the projection builder. Positive
    deltas help the home team; negative deltas help the away team. The engine does
    not fetch paid lineup/weather/bullpen feeds. Callers may pass verified local
    inputs via JSON and the rationale is preserved in output metadata.
    """

    category: str
    home_logit_delta: float
    rationale: str
    source: str = "caller_supplied_adjustment"


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _logit(probability: float) -> float:
    p = _clamp(probability, 0.01, 0.99)
    return math.log(p / (1.0 - p))


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


MLB_TEAM_ALIASES = {
    "arizona diamondbacks": "d-backs",
    "atlanta braves": "braves",
    "baltimore orioles": "orioles",
    "boston red sox": "red sox",
    "chicago cubs": "cubs",
    "chicago white sox": "white sox",
    "cincinnati reds": "reds",
    "cleveland guardians": "guardians",
    "colorado rockies": "rockies",
    "detroit tigers": "tigers",
    "houston astros": "astros",
    "kansas city royals": "royals",
    "los angeles angels": "angels",
    "los angeles dodgers": "dodgers",
    "miami marlins": "marlins",
    "milwaukee brewers": "brewers",
    "minnesota twins": "twins",
    "new york mets": "mets",
    "new york yankees": "yankees",
    "athletics": "athletics",
    "oakland athletics": "athletics",
    "philadelphia phillies": "phillies",
    "pittsburgh pirates": "pirates",
    "san diego padres": "padres",
    "san francisco giants": "giants",
    "seattle mariners": "mariners",
    "st louis cardinals": "cardinals",
    "tampa bay rays": "rays",
    "texas rangers": "rangers",
    "toronto blue jays": "blue jays",
    "washington nationals": "nationals",
}


def _team_key(value: str | None) -> str:
    key = " ".join(str(value or "").lower().replace(".", "").split())
    return MLB_TEAM_ALIASES.get(key, key)


def _soccer_team_key(value: str | None) -> str:
    return " ".join(str(value or "").lower().replace(".", "").split())


def normalize_soccer_ratings(ratings: Mapping[str, TeamRating]) -> dict[str, TeamRating]:
    """Key soccer ratings by normalized team name for live feed matching."""

    normalized: dict[str, TeamRating] = {}
    for key, rating in ratings.items():
        normalized[_soccer_team_key(key)] = rating
        normalized[_soccer_team_key(rating.team)] = rating
    return normalized


def _poisson_team_total_probs(lam: float, line: float, max_goals: int = 20) -> dict[str, float]:
    """Return over/under probabilities for a single-team goals line.

    Half-goal lines naturally sum to 1. For integer lines, push probability is
    excluded and over/under are normalized to the non-push decision space because
    the current engine stores a binary win probability, not a separate push rate.
    """

    over = under = push = 0.0
    for goals in range(max_goals + 1):
        p = poisson_pmf(goals, lam)
        if goals > line:
            over += p
        elif goals < line:
            under += p
        else:
            push += p
    tail = max(0.0, 1.0 - over - under - push)
    if max_goals > line:
        over += tail
    else:
        under += tail
    decision_sum = over + under
    if decision_sum > 0:
        over, under = over / decision_sum, under / decision_sum
    return {"over": over, "under": under}


def _team_total_side(selection: str) -> str | None:
    tokens = str(selection or "").lower().split()
    if "over" in tokens:
        return "over"
    if "under" in tokens:
        return "under"
    return None


def parse_mlb_standings_ratings(payload: Mapping[str, Any]) -> dict[str, MlbTeamRating]:
    """Parse MLB Stats API standings payload into team ratings.

    The parser intentionally keeps only public, market-independent fields: team
    record and optional runs scored/allowed. It ignores sportsbook prices.
    """

    ratings: dict[str, MlbTeamRating] = {}
    for record_group in payload.get("records", []) or []:
        if not isinstance(record_group, Mapping):
            continue
        for row in record_group.get("teamRecords", []) or []:
            if not isinstance(row, Mapping):
                continue
            raw_team = row.get("team")
            team_map: Mapping[str, Any] = raw_team if isinstance(raw_team, Mapping) else {}
            team = str(team_map.get("name") or "").strip()
            if not team:
                continue
            try:
                wins = int(row.get("wins", 0))
                losses = int(row.get("losses", 0))
            except (TypeError, ValueError):
                continue
            games = wins + losses
            if games <= 0:
                continue
            try:
                win_pct = float(row.get("winningPercentage") or wins / games)
            except (TypeError, ValueError):
                win_pct = wins / games

            def optional_int(name: str) -> int | None:
                try:
                    value = row.get(name)
                    return int(value) if value is not None else None
                except (TypeError, ValueError):
                    return None

            ratings[_team_key(team)] = MlbTeamRating(
                team=team,
                wins=wins,
                losses=losses,
                win_pct=_clamp(win_pct, 0.0, 1.0),
                runs_scored=optional_int("runsScored"),
                runs_allowed=optional_int("runsAllowed"),
            )
    return ratings


def mlb_team_strength(rating: MlbTeamRating) -> float:
    """Small transparent team-strength score from public standings data.

    Win percentage is shrunk toward league average so early-season records do not
    dominate. If MLB standings include run totals, a capped run-differential term
    is added; otherwise the model remains record-only and marked approximate by
    the calling metadata.
    """

    games = max(rating.games, 1)
    shrink = games / (games + 60.0)
    record_component = _logit(rating.win_pct) * shrink
    run_component = 0.0
    if rating.runs_scored is not None and rating.runs_allowed is not None:
        run_diff_per_game = (rating.runs_scored - rating.runs_allowed) / games
        # Rough logit scale: one run/game of differential is very strong; cap it.
        run_component = _clamp(run_diff_per_game * 0.18, -0.35, 0.35)
    return record_component + run_component


def project_mlb_moneyline_probability(
    home: MlbTeamRating,
    away: MlbTeamRating,
    *,
    adjustments: Iterable[MlbContextAdjustment] | None = None,
) -> float:
    """Project home win probability from public ratings and explicit safe hooks.

    The default model is standings/run-differential + home field. Probable
    pitcher names are not scored by themselves. Optional adjustment hooks may add
    caller-supplied home-team logit deltas for verified bullpen/park/weather/
    lineup information, capped in aggregate so unavailable APIs cannot create
    overconfident projections.
    """

    home_field_logit = 0.14
    strength_delta = mlb_team_strength(home) - mlb_team_strength(away)
    adjustment_delta = sum(adj.home_logit_delta for adj in adjustments or [])
    adjustment_delta = _clamp(adjustment_delta, -0.18, 0.18)
    probability = _sigmoid(home_field_logit + 0.90 * strength_delta + adjustment_delta)
    return _clamp(probability, 0.35, 0.65)


def mlb_contexts_from_schedule(games: Iterable[MlbGame]) -> list[MlbGameContext]:
    """Convert public MLB Stats API schedule rows into model context objects."""

    return [
        MlbGameContext(
            game_pk=game.game_pk,
            away_team=game.away_team,
            home_team=game.home_team,
            away_probable_pitcher=game.away_probable_pitcher,
            home_probable_pitcher=game.home_probable_pitcher,
            venue=game.venue,
            status=game.status,
        )
        for game in games
    ]


def _context_key(home_team: str, away_team: str) -> tuple[str, str]:
    return (_team_key(home_team), _team_key(away_team))


def _index_mlb_contexts(contexts: Iterable[MlbGameContext] | None) -> tuple[dict[str, MlbGameContext], dict[tuple[str, str], MlbGameContext]]:
    by_event: dict[str, MlbGameContext] = {}
    by_teams: dict[tuple[str, str], MlbGameContext] = {}
    duplicates: set[tuple[str, str]] = set()
    for context in contexts or []:
        if context.event_id:
            by_event[context.event_id] = context
        key = _context_key(context.home_team, context.away_team)
        if key == ("", ""):
            continue
        if key in by_teams:
            duplicates.add(key)
        else:
            by_teams[key] = context
    for key in duplicates:
        by_teams.pop(key, None)
    return by_event, by_teams


def _context_for_event(row: OddsApiMarketOutcome, by_event: Mapping[str, MlbGameContext], by_teams: Mapping[tuple[str, str], MlbGameContext]) -> MlbGameContext | None:
    return by_event.get(row.outcome.event_id) or by_teams.get(_context_key(row.home_team or "", row.away_team or ""))


def parse_mlb_context_adjustments(payload: Mapping[str, Any] | None) -> dict[str, list[MlbContextAdjustment]]:
    """Parse optional local adjustment hooks keyed by event id.

    Supported JSON shape:
    `{ "events": { "event_id": { "bullpen_logit_delta": 0.02,
       "park_logit_delta": -0.01, "weather_logit_delta": 0.0,
       "lineup_logit_delta": 0.03, "rationale": "verified local note" } } }`.
    Unknown fields are ignored; each category is capped to +/-0.08 logit.
    """

    if not isinstance(payload, Mapping):
        return {}
    events = payload.get("events")
    if not isinstance(events, Mapping):
        return {}
    parsed: dict[str, list[MlbContextAdjustment]] = {}
    for event_id, raw in events.items():
        if not isinstance(raw, Mapping):
            continue
        adjustments: list[MlbContextAdjustment] = []
        rationale = str(raw.get("rationale") or "caller supplied verified local adjustment").strip()
        source = str(raw.get("source") or "caller_supplied_adjustment").strip()
        for category in ("bullpen", "park", "weather", "lineup"):
            value = raw.get(f"{category}_logit_delta")
            if value is None:
                continue
            try:
                delta = _clamp(float(value), -0.08, 0.08)
            except (TypeError, ValueError):
                continue
            if delta == 0:
                continue
            adjustments.append(MlbContextAdjustment(category, delta, rationale, source))
        if adjustments:
            parsed[str(event_id)] = adjustments
    return parsed


def _pitcher_metadata(context: MlbGameContext | None) -> dict[str, Any]:
    if context is None:
        return {
            "available": False,
            "source": "mlb_statsapi_schedule_public",
            "note": "No unique public probable-pitcher schedule match for this odds event; no pitcher adjustment applied.",
        }
    return {
        "available": bool(context.home_probable_pitcher or context.away_probable_pitcher),
        "source": context.source,
        "game_pk": context.game_pk,
        "home_probable_pitcher": context.home_probable_pitcher,
        "away_probable_pitcher": context.away_probable_pitcher,
        "venue": context.venue,
        "status": context.status,
        "note": "Probable pitchers are included as public context only; no pitcher performance adjustment applied without verified stats.",
    }


def _adjustment_metadata(adjustments: list[MlbContextAdjustment]) -> list[dict[str, Any]]:
    return [
        {
            "category": adj.category,
            "home_logit_delta": round(_clamp(adj.home_logit_delta, -0.08, 0.08), 6),
            "source": adj.source,
            "rationale": adj.rationale,
        }
        for adj in adjustments
    ]


def build_mlb_moneyline_model_probability_records(
    rows: Iterable[OddsApiMarketOutcome],
    ratings: Mapping[str, MlbTeamRating],
    *,
    min_games: int = 20,
    game_contexts: Iterable[MlbGameContext] | None = None,
    context_adjustments: Mapping[str, list[MlbContextAdjustment]] | None = None,
) -> list[dict[str, Any]]:
    """Build `(event_id, market, selection) -> model_prob` records for MLB h2h rows.

    Uses live slate identity fields, public MLB standings ratings, optional public
    probable-pitcher schedule context, and optional caller-supplied adjustment
    hooks. American odds/no-vig probabilities are not read or copied into the
    model probability.
    """

    events: dict[str, OddsApiMarketOutcome] = {}
    selections_by_event: dict[str, set[str]] = {}
    for row in rows:
        outcome = row.outcome
        if outcome.sport != "MLB" or outcome.market != "moneyline":
            continue
        if not row.home_team or not row.away_team:
            continue
        events.setdefault(outcome.event_id, row)
        selections_by_event.setdefault(outcome.event_id, set()).add(outcome.selection)

    context_by_event, context_by_teams = _index_mlb_contexts(game_contexts)
    records: list[dict[str, Any]] = []
    for event_id in sorted(events):
        row = events[event_id]
        home_name = row.home_team or ""
        away_name = row.away_team or ""
        home_rating = ratings.get(_team_key(home_name))
        away_rating = ratings.get(_team_key(away_name))
        if home_rating is None or away_rating is None:
            continue
        if home_rating.games < min_games or away_rating.games < min_games:
            continue
        context = _context_for_event(row, context_by_event, context_by_teams)
        adjustments = list((context_adjustments or {}).get(event_id, []))
        home_prob = project_mlb_moneyline_probability(home_rating, away_rating, adjustments=adjustments)
        probs = {home_name: home_prob, away_name: 1.0 - home_prob}
        available_selections = selections_by_event.get(event_id, set())
        pitcher_meta = _pitcher_metadata(context)
        adjustment_meta = _adjustment_metadata(adjustments)
        adjustment_note = ""
        if adjustment_meta:
            adjustment_note = "; applied caller-supplied hooks: " + ", ".join(
                f"{item['category']} {item['home_logit_delta']:+.3f}" for item in adjustment_meta
            )
        for selection in (away_name, home_name):
            if selection not in available_selections:
                continue
            model_prob = probs[selection]
            rating = home_rating if selection == home_name else away_rating
            opponent = away_rating if selection == home_name else home_rating
            pitcher_note = "probable pitchers unavailable"
            if context is not None and (context.home_probable_pitcher or context.away_probable_pitcher):
                pitcher_note = f"probables: {away_name} {context.away_probable_pitcher or 'TBD'} @ {home_name} {context.home_probable_pitcher or 'TBD'}"
            records.append({
                "event_id": event_id,
                "sport": "MLB",
                "market": "moneyline",
                "selection": selection,
                "model_prob": round(model_prob, 6),
                "method": MLB_MONEYLINE_METHOD,
                "confidence": "low_approximate",
                "source": "mlb_statsapi_standings_schedule_public_no_odds",
                "metadata": {
                    "legacy_method": MLB_LEGACY_MONEYLINE_METHOD,
                    "probable_pitchers": pitcher_meta,
                    "adjustments": adjustment_meta,
                    "adjustment_policy": "optional caller-supplied home-team logit deltas; categories capped at +/-0.08 and aggregate capped at +/-0.18",
                },
                "rationale": (
                    f"{selection} standings baseline: {rating.wins}-{rating.losses} "
                    f"vs {opponent.team} {opponent.wins}-{opponent.losses}; "
                    f"home-field applied; {pitcher_note}; pitcher names not scored without verified stats"
                    f"{adjustment_note}; odds/no-vig not used"
                ),
            })
    return records


def build_soccer_model_probability_records(
    rows: Iterable[OddsApiMarketOutcome],
    ratings: Mapping[str, TeamRating],
    *,
    neutral_site: bool = False,
    cfg: ProjectionConfig = ProjectionConfig(home_field_goals=0.18),
    include_totals: bool = True,
) -> list[dict[str, Any]]:
    """Build soccer model probability records from ratings + Poisson projections.

    The live odds rows are used only to identify event IDs, teams, markets,
    selections, and total lines. Prices/no-vig probabilities are not copied into
    the generated model probabilities. Current soccer model coverage is limited
    to ``SOCCER_MODELED_MARKETS`` (`moneyline`/1X2, full-match `totals`,
    BTTS, and team totals). Spreads and player props remain model-unavailable;
    player markets are intentionally skipped until a player-level model is
    supplied.
    """

    soccer_ratings = normalize_soccer_ratings(ratings)
    events: dict[str, OddsApiMarketOutcome] = {}
    selections_by_event_market: dict[tuple[str, str], set[str]] = {}
    total_points_by_event: dict[str, set[float]] = {}
    total_selections_by_event_point: dict[tuple[str, float], set[str]] = {}
    team_total_points_by_event_team: dict[tuple[str, str], set[float]] = {}
    team_total_selections_by_event_team_point: dict[tuple[str, str, float], set[str]] = {}
    for row in rows:
        outcome = row.outcome
        if outcome.sport != "Soccer":
            continue
        if outcome.market not in SOCCER_MODELED_MARKETS:
            continue
        if not row.home_team or not row.away_team:
            continue
        events.setdefault(outcome.event_id, row)
        selections_by_event_market.setdefault((outcome.event_id, outcome.market), set()).add(outcome.selection)
        if outcome.market == "totals" and row.point is not None:
            point = float(row.point)
            total_points_by_event.setdefault(outcome.event_id, set()).add(point)
            total_selections_by_event_point.setdefault((outcome.event_id, point), set()).add(outcome.selection)
        elif outcome.market == "team_totals" and row.point is not None:
            team_name = (row.player or outcome.selection.rsplit(" Over ", 1)[0].rsplit(" Under ", 1)[0]).strip()
            if team_name:
                point = float(row.point)
                team_total_points_by_event_team.setdefault((outcome.event_id, team_name), set()).add(point)
                team_total_selections_by_event_team_point.setdefault((outcome.event_id, team_name, point), set()).add(outcome.selection)

    records: list[dict[str, Any]] = []
    for event_id in sorted(events):
        row = events[event_id]
        home_name = row.home_team or ""
        away_name = row.away_team or ""
        home_rating = soccer_ratings.get(_soccer_team_key(home_name))
        away_rating = soccer_ratings.get(_soccer_team_key(away_name))
        if home_rating is None or away_rating is None:
            continue

        lambda_home, lambda_away = project_lambdas(home_rating, away_rating, neutral_site=neutral_site, cfg=cfg)
        probs = market_probs(lambda_home, lambda_away)
        available_moneyline = selections_by_event_market.get((event_id, "moneyline"), set())
        moneyline_probs = {home_name: probs["home"], "Draw": probs["draw"], away_name: probs["away"]}
        for selection in (home_name, "Draw", away_name):
            if selection not in available_moneyline:
                continue
            records.append({
                "event_id": event_id,
                "sport": "Soccer",
                "market": "moneyline",
                "selection": selection,
                "model_prob": round(moneyline_probs[selection], 6),
                "method": SOCCER_POISSON_METHOD,
                "confidence": "low_approximate",
                "source": "soccer_ratings_poisson_public_no_odds",
                "rationale": (
                    f"{home_name} vs {away_name} Poisson projection: "
                    f"{home_name} {lambda_home:.2f} xG, {away_name} {lambda_away:.2f} xG; "
                    "ratings only; odds/no-vig not used"
                ),
            })

        if not include_totals:
            continue
        for point in sorted(total_points_by_event.get(event_id, set())):
            total_probs = market_probs(lambda_home, lambda_away, total_line=point)
            for selection in sorted(total_selections_by_event_point.get((event_id, point), set())):
                side = selection.split(maxsplit=1)[0].lower()
                if side == "over":
                    model_prob = total_probs["over"]
                elif side == "under":
                    model_prob = total_probs["under"]
                else:
                    continue
                records.append({
                    "event_id": event_id,
                    "sport": "Soccer",
                    "market": "totals",
                    "selection": selection,
                    "model_prob": round(model_prob, 6),
                    "method": SOCCER_POISSON_METHOD,
                    "confidence": "low_approximate",
                    "source": "soccer_ratings_poisson_public_no_odds",
                    "point": point,
                    "rationale": (
                        f"{home_name} vs {away_name} total {point:g} from Poisson projection: "
                        f"{home_name} {lambda_home:.2f} xG, {away_name} {lambda_away:.2f} xG; "
                        "ratings only; odds/no-vig not used"
                    ),
                })

        available_btts = selections_by_event_market.get((event_id, "both_teams_to_score"), set())
        if available_btts:
            btts_yes = (1.0 - math.exp(-lambda_home)) * (1.0 - math.exp(-lambda_away))
            btts_probs = {"Yes": btts_yes, "No": 1.0 - btts_yes}
            for selection in ("Yes", "No"):
                if selection not in available_btts:
                    continue
                records.append({
                    "event_id": event_id,
                    "sport": "Soccer",
                    "market": "both_teams_to_score",
                    "selection": selection,
                    "model_prob": round(btts_probs[selection], 6),
                    "method": SOCCER_POISSON_METHOD,
                    "confidence": "low_approximate",
                    "source": "soccer_ratings_poisson_public_no_odds",
                    "rationale": (
                        f"{home_name} vs {away_name} BTTS from independent Poisson projection: "
                        f"{home_name} {lambda_home:.2f} xG, {away_name} {lambda_away:.2f} xG; "
                        "ratings only; odds/no-vig not used"
                    ),
                })

        for team_name in sorted(
            team for event, team in team_total_points_by_event_team if event == event_id
        ):
            team_key = _soccer_team_key(team_name)
            if team_key == _soccer_team_key(home_name):
                lam = lambda_home
            elif team_key == _soccer_team_key(away_name):
                lam = lambda_away
            else:
                continue
            for point in sorted(team_total_points_by_event_team.get((event_id, team_name), set())):
                team_probs = _poisson_team_total_probs(lam, point)
                for selection in sorted(team_total_selections_by_event_team_point.get((event_id, team_name, point), set())):
                    side = _team_total_side(selection)
                    if side is None:
                        continue
                    records.append({
                        "event_id": event_id,
                        "sport": "Soccer",
                        "market": "team_totals",
                        "selection": selection,
                        "model_prob": round(team_probs[side], 6),
                        "method": SOCCER_POISSON_METHOD,
                        "confidence": "low_approximate",
                        "source": "soccer_ratings_poisson_public_no_odds",
                        "point": point,
                        "rationale": (
                            f"{team_name} team total {point:g} from Poisson projection: "
                            f"{team_name} {lam:.2f} xG in {home_name} vs {away_name}; "
                            "ratings only; odds/no-vig not used"
                        ),
                    })
    return records


def write_model_probabilities(records: list[dict[str, Any]], path: str | Path, *, generated_at: str) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": MODEL_PROBABILITY_SCHEMA_VERSION,
        "generated_at": generated_at,
        "description": "Model probabilities generated from market-independent public heuristics. Analysis only; no bets placed.",
        "probabilities": records,
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output_path
