"""Profile the reference walk-forward and time it against ``plpred.fast``.

Run from the repository root with ``python scripts/profile_model.py``. Uses the validation
seasons only, and writes results/profile.json. Timings differ from run to run.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # must be set before NumPy is imported

import argparse
import cProfile
import json
import platform
import pstats
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from plpred.data import BURN_IN_SEASONS, DEFAULT_RAW_DIR, VALIDATION_SEASONS
from plpred.fast import fast_walk_forward
from plpred.forecast import Forecast, walk_forward
from plpred.model import Settings
from plpred.validate import load_matches

SETTINGS = Settings(half_life_days=240, ridge=10, promoted_shift=0.3)
OUTLIER_RATIO = 1.5


def profile(run: Callable[[], object], rows: int = 10) -> dict[str, object]:
    """List the functions with the largest own time. Profiling itself slows small functions."""
    profiler = cProfile.Profile()
    profiler.runcall(run)
    stats = pstats.Stats(profiler)
    total: float = stats.total_tt  # type: ignore[attr-defined]
    entries = [
        {
            "function": f"{Path(file).name}:{name}" if file != "~" else name,
            "calls": calls,
            "own_seconds": round(own, 4),
            "own_share": round(own / total, 3),
            "cumulative_seconds": round(cumulative, 4),
        }
        for (file, _, name), (_, calls, own, cumulative, _) in stats.stats.items()  # type: ignore[attr-defined]
    ]
    entries.sort(key=lambda entry: -entry["own_seconds"])
    return {"seconds_under_profiler": round(total, 4), "functions": entries[:rows]}


def summarise(seconds: list[float]) -> dict[str, object]:
    """Give the median and mark runs far above it, for example after a standby."""
    median = statistics.median(seconds)
    return {
        "median_seconds": round(median, 5),
        "runs": [round(value, 5) for value in seconds],
        "outliers": [round(value, 5) for value in seconds if value > OUTLIER_RATIO * median],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--output", type=Path, default=Path("results/profile.json"))
    args = parser.parse_args()

    allowed = BURN_IN_SEASONS + VALIDATION_SEASONS
    matches = [match for match in load_matches(DEFAULT_RAW_DIR) if match.season in allowed]

    def reference() -> list[Forecast]:
        return walk_forward(matches, VALIDATION_SEASONS, SETTINGS)

    def optimised() -> list[Forecast]:
        return fast_walk_forward(matches, VALIDATION_SEASONS, SETTINGS)

    first, second = (  # also warms up both versions
        np.array([(f.p_home, f.p_draw, f.p_away) for f in run()]) for run in (reference, optimised)
    )
    timings: dict[str, list[float]] = {"reference": [], "optimised": []}
    for _ in range(args.repeats):  # alternate, so that background load affects both
        for name, run in (("reference", reference), ("optimised", optimised)):
            start = time.perf_counter()
            run()
            timings[name].append(time.perf_counter() - start)

    medians = {name: statistics.median(seconds) for name, seconds in timings.items()}
    report = {
        "seasons": list(VALIDATION_SEASONS),
        "matches": len(first),
        "dates": len({f.match.date for f in optimised()}),
        "settings": {
            "half_life_days": SETTINGS.half_life_days,
            "ridge": SETTINGS.ridge,
            "promoted_shift": SETTINGS.promoted_shift,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "processor": platform.processor(),
            "blas_threads": 1,
        },
        "timings": {name: summarise(seconds) for name, seconds in timings.items()},
        "speedup": round(medians["reference"] / medians["optimised"], 2),
        "largest_probability_difference": float(np.abs(first - second).max()),
        "profiles": {"reference": profile(reference), "optimised": profile(optimised)},
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{medians}, {report['speedup']}x; wrote {args.output}")


if __name__ == "__main__":
    main()
