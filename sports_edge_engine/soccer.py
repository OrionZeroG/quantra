from __future__ import annotations

from pathlib import Path

from soccer_edge.data import load_fixtures, load_world_cup_ratings
from soccer_edge.engine import analyze_fixture, explain_pick

from .odds import MarketOutcome

ROOT = Path(__file__).resolve().parents[1]

def sample_soccer_card(data_dir: Path | None = None) -> tuple[list[MarketOutcome], list[str]]:
    """Run the real soccer Poisson model and adapt positive-EV edges to shared reports."""
    base = data_dir or (ROOT / "data")
    ratings = load_world_cup_ratings(base / "world_cup_team_ratings.csv")
    fixtures = load_fixtures(base / "sample_soccer_fixtures.csv")
    outcomes: list[MarketOutcome] = []
    explanations: list[str] = []
    for fixture in fixtures:
        result = analyze_fixture(fixture, ratings)
        match = str(result["match"])
        expected_goals = result["expected_goals"]
        eg_text = ", ".join(f"{team} {lam:.2f} xG" for team, lam in expected_goals.items())
        explanations.append(f"{match}: model projection {eg_text}")
        for edge in result["edges"]:
            if not edge.get("bet"):
                continue
            market = str(edge["market"])
            selection = str(edge["selection"])
            odds = int(float(edge["odds"]))
            model_prob = float(edge["model_prob"])
            event_id = "SOCCER-" + match.upper().replace(" ", "-").replace("/", "-")[:40]
            outcomes.append(MarketOutcome(event_id, "Soccer", market, selection, odds, model_prob))
        actionable = [edge for edge in result["edges"] if edge.get("bet")]
        if actionable:
            explanations.append("Top soccer edge: " + explain_pick(actionable[0]))
    return outcomes, explanations
