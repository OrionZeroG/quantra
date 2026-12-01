from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .http import AdapterError


@dataclass(frozen=True)
class PybaseballAvailability:
    installed: bool
    message: str


class PybaseballAdapter:
    """Optional pybaseball adapter for free Statcast/FanGraphs/Baseball Savant features.

    pybaseball is intentionally optional because the core engine should run without third-party installs.
    Install later in a venv with `uv pip install pybaseball pandas` if we want full Statcast pulls.
    """

    def __init__(self) -> None:
        try:
            import pybaseball  # type: ignore[import-not-found]
        except Exception as exc:
            raise AdapterError("pybaseball is not installed; install optional deps with `uv pip install pybaseball pandas`") from exc
        self.pybaseball = pybaseball

    @staticmethod
    def availability() -> PybaseballAvailability:
        try:
            import pybaseball  # noqa: F401  # type: ignore[import-not-found]
        except Exception:
            return PybaseballAvailability(False, "pybaseball not installed; optional free MLB advanced-stats adapter")
        return PybaseballAvailability(True, "pybaseball installed")

    def statcast_pitcher(self, start_dt: str, end_dt: str, player_id: int) -> Any:
        return self.pybaseball.statcast_pitcher(start_dt, end_dt, player_id)

    def pitching_stats(self, season: int) -> Any:
        return self.pybaseball.pitching_stats(season)

    def batting_stats(self, season: int) -> Any:
        return self.pybaseball.batting_stats(season)
