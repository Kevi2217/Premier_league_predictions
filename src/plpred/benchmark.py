"""Time the reference Python, optimised Python and Rust versions on the validation seasons."""

import platform
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np

from plpred.data import BURN_IN_SEASONS, VALIDATION_SEASONS, Match
from plpred.evaluate import parallel_map
from plpred.fast import fast_walk_forward
from plpred.forecast import Forecast, walk_forward
from plpred.model import Settings
from plpred.rust_engine import rust_walk_forward, time_walk_forward

RUNS = 15
TIMED = {
    "reference": "plpred.forecast.walk_forward, from Match objects to Forecast objects",
    "fast": "plpred.fast.fast_walk_forward, from Match objects to Forecast objects",
    "rust": "the engine's walk-forward from parsed records to probabilities, without process "
    "start, file reading, parsing or printing; each run follows an unrecorded one in the same "
    "process",
}


@dataclass(frozen=True, slots=True)
class Measurements:
    """Seconds of every run, and the largest probability difference from the reference."""

    seconds: dict[str, list[float]]
    differences: dict[str, float]


def _seconds(run: Callable[[], object]) -> float:
    start = time.perf_counter()
    run()
    return time.perf_counter() - start


def _largest_difference(expected: Sequence[Forecast], actual: Sequence[Forecast]) -> float:
    if [f.match for f in expected] != [f.match for f in actual]:
        raise ValueError("the versions forecast different matches")
    first, second = (
        np.array([(f.p_home, f.p_draw, f.p_away) for f in forecasts])
        for forecasts in (expected, actual)
    )
    return float(np.abs(first - second).max())


def measure(matches: Sequence[Match], settings: Settings, runs: int) -> Measurements:
    """Compare the forecasts once, which also warms up, then time the versions in turn.

    Taking turns spreads any background load over all three.
    """
    arguments = (matches, VALIDATION_SEASONS, settings)
    rust = rust_walk_forward(*arguments)  # first, so that a missing engine fails at once
    fast = fast_walk_forward(*arguments)
    reference = walk_forward(*arguments)

    seconds: dict[str, list[float]] = {name: [] for name in TIMED}
    for _ in range(runs):
        seconds["reference"].append(_seconds(lambda: walk_forward(*arguments)))
        seconds["fast"].append(_seconds(lambda: fast_walk_forward(*arguments)))
        # Each call starts a new process, whose first run is its warm-up.
        seconds["rust"].append(time_walk_forward(*arguments, repeats=2)[-1])
    return Measurements(
        seconds,
        {
            "fast": _largest_difference(reference, fast),
            "rust": _largest_difference(reference, rust),
        },
    )


def cpu_model() -> str:
    """Return the processor's marketing name where the system provides it."""
    if sys.platform == "win32":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def rustc_version() -> str | None:
    """Return the installed compiler's version, or None if there is none."""
    rustc = shutil.which("rustc")
    if rustc is None:
        return None
    done = subprocess.run([rustc, "--version"], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def benchmark(matches: Sequence[Match], settings: Settings) -> dict[str, object]:
    """Time all versions in a process with one BLAS thread. Test matches are dropped first."""
    early = [match for match in matches if match.season in BURN_IN_SEASONS + VALIDATION_SEASONS]
    [result] = parallel_map(partial(measure, early, settings), [RUNS])
    medians = {name: statistics.median(seconds) for name, seconds in result.seconds.items()}
    return {
        "seasons": list(VALIDATION_SEASONS),
        "matches": sum(match.season in VALIDATION_SEASONS for match in early),
        "settings": asdict(settings),
        "runs_per_version": RUNS,
        "seconds": {
            name: {
                "timed": TIMED[name],
                "median": medians[name],
                "min": min(seconds),
                "max": max(seconds),
                "runs": seconds,
            }
            for name, seconds in result.seconds.items()
        },
        "speed_up_by_median": {
            "fast_over_reference": medians["reference"] / medians["fast"],
            "rust_over_reference": medians["reference"] / medians["rust"],
            "rust_over_fast": medians["fast"] / medians["rust"],
        },
        "largest_probability_difference_from_reference": result.differences,
        "environment": {
            "cpu": cpu_model(),
            "system": platform.system(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "rustc": rustc_version(),
            "threads": 1,
        },
    }
