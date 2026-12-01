from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .adapters.the_odds_api import OddsApiMarketOutcome
from .odds import MarketOutcome

ModelProbabilityKey = tuple[str, str, str]


def _iter_probability_records(data: Any) -> list[Mapping[str, Any]]:
    if isinstance(data, list):
        return [row for row in data if isinstance(row, Mapping)]
    if isinstance(data, Mapping):
        records = data.get("probabilities") or data.get("model_probabilities") or data.get("rows")
        if isinstance(records, list):
            return [row for row in records if isinstance(row, Mapping)]
    return []


def load_model_probabilities(path: str | Path) -> dict[ModelProbabilityKey, float]:
    """Load model probabilities from JSON records.

    Expected row shape:
    `{event_id, market, selection, model_prob}`.
    """

    file_path = Path(path)
    if not file_path.exists():
        return {}
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    probs: dict[ModelProbabilityKey, float] = {}
    for row in _iter_probability_records(payload):
        event_id = str(row.get("event_id") or "").strip()
        market = str(row.get("market") or "").strip()
        selection = str(row.get("selection") or "").strip()
        if not event_id or not market or not selection:
            continue
        try:
            model_prob = float(row["model_prob"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0.0 <= model_prob <= 1.0:
            probs[(event_id, market, selection)] = model_prob
    return probs


def join_model_probabilities(
    rows: Iterable[OddsApiMarketOutcome],
    model_probabilities: Mapping[ModelProbabilityKey, float],
) -> list[OddsApiMarketOutcome]:
    """Replace neutral no-vig probabilities with model probabilities when available.

    Keys are `(event_id, market, selection)`. Rows without a supplied model
    probability are omitted so downstream edge reports do not mistake no-vig
    baselines for genuine +EV model picks.
    """

    joined: list[OddsApiMarketOutcome] = []
    for row in rows:
        outcome = row.outcome
        key = (outcome.event_id, outcome.market, outcome.selection)
        if key not in model_probabilities:
            continue
        model_prob = float(model_probabilities[key])
        if not 0.0 <= model_prob <= 1.0:
            continue
        joined.append(replace(row, outcome=replace(outcome, model_prob=model_prob)))
    return joined


def best_price_per_selection(rows: Iterable[OddsApiMarketOutcome]) -> list[OddsApiMarketOutcome]:
    """Keep the most favorable book price for each event/market/selection."""

    best: dict[ModelProbabilityKey, OddsApiMarketOutcome] = {}
    for row in rows:
        outcome = row.outcome
        key = (outcome.event_id, outcome.market, outcome.selection)
        current = best.get(key)
        if current is None or outcome.decimal_odds > current.outcome.decimal_odds:
            best[key] = row
    return list(best.values())


def filter_positive_edges(
    rows: Iterable[OddsApiMarketOutcome],
    *,
    min_edge: float = 0.03,
    min_ev: float = 0.02,
    min_american_odds: int = -500,
    max_american_odds: int = 2000,
) -> list[OddsApiMarketOutcome]:
    """Return ranked model-backed edges after basic price/EV guards.

    The price guard avoids unusable extreme favorites/longshots while the EV and
    probability-edge guards keep the output focused on model-backed candidates.
    """

    candidates: list[OddsApiMarketOutcome] = []
    for row in rows:
        outcome: MarketOutcome = row.outcome
        if outcome.american_odds < min_american_odds or outcome.american_odds > max_american_odds:
            continue
        if outcome.edge_vs_implied < min_edge:
            continue
        if outcome.expected_value_per_unit < min_ev:
            continue
        candidates.append(row)
    return sorted(
        candidates,
        key=lambda row: (row.outcome.expected_value_per_unit, row.outcome.edge_vs_implied),
        reverse=True,
    )
