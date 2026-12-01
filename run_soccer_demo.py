"""Run offline sample calculations for the soccer edge engine."""
from __future__ import annotations

from pathlib import Path

from soccer_edge.data import load_fixtures, load_world_cup_ratings
from soccer_edge.engine import analyze_fixture, explain_pick

ROOT = Path(__file__).resolve().parent


def pct(x: float) -> str:
    return f"{100*x:.1f}%"


def main() -> None:
    ratings = load_world_cup_ratings(ROOT / "data" / "world_cup_team_ratings.csv")
    fixtures = load_fixtures(ROOT / "data" / "sample_soccer_fixtures.csv")
    for fixture in fixtures:
        result = analyze_fixture(fixture, ratings)
        print("=" * 80)
        print(result["match"])
        print("Expected goals:", ", ".join(f"{team} {lam:.2f}" for team, lam in result["expected_goals"].items()))
        probs = result["model_probs"]
        print(
            "1X2 model:",
            f"home {pct(probs['home'])}, draw {pct(probs['draw'])}, away {pct(probs['away'])}",
        )
        print(
            "Totals/BTTS:",
            f"over2.5 {pct(probs['over'])}, under2.5 {pct(probs['under'])}, "
            f"BTTS yes {pct(probs['btts_yes'])}"
        )
        print("Top edges:")
        for edge in result["edges"][:4]:
            print("  -", explain_pick(edge))
        bets = [e for e in result["edges"] if e["bet"]]
        if bets:
            print("Actionable (EV >= +2%):")
            for edge in bets:
                print("  *", explain_pick(edge))
        else:
            print("Actionable (EV >= +2%): none")


if __name__ == "__main__":
    main()
