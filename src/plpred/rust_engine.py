"""Run the Rust engine in ``rust/`` on validation seasons.

The engine computes the same forecasts as ``plpred.forecast.walk_forward``. The file format is
documented in ``rust/src/input.rs`` and the output and exit codes in ``rust/src/main.rs``.
"""

import math
import os
import subprocess
import tempfile
from collections.abc import Collection, Sequence
from pathlib import Path

from plpred.data import VALIDATION_SEASONS, Match
from plpred.forecast import Forecast
from plpred.model import InfeasibleSettingsError, Settings

BUILD_COMMAND = "cargo build --release --manifest-path rust/Cargo.toml"
ENGINE_PATH = (
    Path(__file__).resolve().parents[2]
    / "rust/target/release"
    / ("plpred-engine.exe" if os.name == "nt" else "plpred-engine")
)

_INFEASIBLE_EXIT_CODE = 5


class EngineError(RuntimeError):
    """The engine is missing, failed or returned something unexpected."""


def _season_id(season: str) -> int:
    return int(season[:4])


def encode_input(matches: Sequence[Match], seasons: Collection[str], settings: Settings) -> str:
    """Write the engine's input. Only validation seasons may be forecast.

    Team ids follow alphabetical order, so that sorting by id is sorting by name. Matches of
    seasons after the last one forecast are left out: they could never be used, and this keeps
    test results away from the engine.
    """
    if not seasons or not set(seasons) <= set(VALIDATION_SEASONS):
        raise ValueError(f"the Rust engine only forecasts {VALIDATION_SEASONS}, not {seasons}")
    kept = [match for match in matches if match.season <= max(seasons)]
    ids = _team_ids(kept)
    lines = [
        "plpred-engine 1",
        f"half_life_days {float(settings.half_life_days)!r}",
        f"ridge {float(settings.ridge)!r}",
        f"promoted_shift {float(settings.promoted_shift)!r}",
        f"teams {len(ids)}",
        "forecast " + " ".join(str(_season_id(season)) for season in sorted(set(seasons))),
        f"matches {len(kept)}",
    ]
    lines += [
        f"{match.date.toordinal()} {_season_id(match.season)} {ids[match.home]} {ids[match.away]} "
        f"{match.home_goals} {match.away_goals}"
        for match in kept
    ]
    return "\n".join([*lines, "end"]) + "\n"


def _team_ids(matches: Sequence[Match]) -> dict[str, int]:
    names = sorted({team for match in matches for team in (match.home, match.away)})
    return {team: number for number, team in enumerate(names)}


def _run(text: str, *arguments: str) -> list[str]:
    """Run the engine on ``text`` and return its output lines."""
    if not ENGINE_PATH.is_file():
        raise EngineError(f"{ENGINE_PATH} does not exist. Build it with: {BUILD_COMMAND}")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "input.txt"
        path.write_text(text, encoding="utf-8", newline="\n")
        done = subprocess.run(
            [str(ENGINE_PATH), str(path), *arguments],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    if done.returncode == _INFEASIBLE_EXIT_CODE:
        raise InfeasibleSettingsError(done.stderr.strip())
    if done.returncode != 0:
        raise EngineError(f"engine exit code {done.returncode}: {done.stderr.strip()}")
    return done.stdout.splitlines()


def rust_walk_forward(
    matches: Sequence[Match], seasons: Collection[str], settings: Settings
) -> list[Forecast]:
    """Forecast validation seasons with the engine, in the order of ``walk_forward``."""
    lines = _run(encode_input(matches, seasons, settings))
    targets = sorted(
        (match for match in matches if match.season in seasons),
        key=lambda match: (match.date, match.home),
    )
    ids = _team_ids([match for match in matches if match.season <= max(seasons)])
    if len(lines) != len(targets):
        raise EngineError(f"engine returned {len(lines)} forecasts for {len(targets)} matches")
    forecasts = []
    for match, line in zip(targets, lines, strict=True):
        day, home, away, *values = line.split(" ")
        expected = (match.date.toordinal(), ids[match.home], ids[match.away])
        if (int(day), int(home), int(away)) != expected or len(values) != 3:
            raise EngineError(f"engine returned {line!r} for {match}")
        p_home, p_draw, p_away = map(float, values)
        forecasts.append(Forecast(match, p_home, p_draw, p_away))
    return forecasts


def time_walk_forward(
    matches: Sequence[Match], seasons: Collection[str], settings: Settings, repeats: int
) -> list[float]:
    """Seconds taken by each repeated computation inside the engine, excluding all I/O."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    lines = _run(encode_input(matches, seasons, settings), "--repeat", str(repeats))
    seconds = [float(line.removeprefix("seconds ")) for line in lines]
    if len(seconds) != repeats or not all(0 < value < math.inf for value in seconds):
        raise EngineError(f"engine returned unexpected timings: {lines}")
    return seconds
