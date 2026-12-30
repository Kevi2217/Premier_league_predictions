"""Tuning on the validation seasons, and evaluation of a fixed configuration.

Walk-forward runs go to worker processes whose BLAS uses one thread. That is faster for many
small fits, and keeps floating-point results the same from run to run.
"""

import multiprocessing
import os
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from plpred.betting import POOLED, simulate
from plpred.config import Config, require_unlocked
from plpred.data import BURN_IN_SEASONS, VALIDATION_SEASONS, Match
from plpred.fast import fast_walk_forward
from plpred.forecast import Forecast, walk_forward
from plpred.metrics import (
    AWAY,
    DRAW,
    HOME,
    DateArray,
    FloatArray,
    IntArray,
    calibration,
    compare_losses,
    frequency_baseline,
    log_loss,
    market_probabilities,
    mean_scores,
)
from plpred.model import InfeasibleSettingsError, Settings

HALF_LIVES = (120.0, 240.0, 365.0, 730.0)
RIDGES = (1.0, 3.0, 10.0)
PROMOTED_SHIFTS = (0.0, 0.15, 0.3)
HALF_LIFE_FACTOR = 2.0
RIDGE_FACTOR = 3.0
MAX_EXTENSIONS = 2

WORKERS = max(1, (os.cpu_count() or 1) // 2)
_THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")

ODDS_NOTE = "Average closing odds may not have been obtainable, so these returns are indicative."


@dataclass(frozen=True, slots=True)
class TuningResult:
    """Every setting tried with its log loss (None if infeasible), and the chosen one."""

    scores: dict[Settings, float | None]
    winner: Settings
    half_life_extensions: tuple[float, ...]
    ridge_extensions: tuple[float, ...]


@contextmanager
def _single_threaded_blas() -> Iterator[None]:
    """Make processes started inside this block use one BLAS thread."""
    before = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(_THREAD_VARIABLES, "1"))
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value


def parallel_map[T, R](function: Callable[[T], R], items: Sequence[T]) -> list[R]:
    """Apply a picklable function in single-threaded worker processes, keeping the order."""
    # A forked worker would inherit a BLAS that has already read its thread count.
    context = multiprocessing.get_context("spawn")
    workers = min(WORKERS, len(items))
    with _single_threaded_blas(), ProcessPoolExecutor(workers, mp_context=context) as pool:
        return list(pool.map(function, items))


def outcomes_of(matches: Sequence[Match]) -> IntArray:
    """Code each result as home win, draw or away win."""
    return np.array(
        [
            HOME if m.home_goals > m.away_goals else AWAY if m.home_goals < m.away_goals else DRAW
            for m in matches
        ],
        dtype=np.int64,
    )


def _dates_of(matches: Sequence[Match]) -> DateArray:
    return np.array([match.date for match in matches], dtype="datetime64[D]")


def _probabilities_of(forecasts: Sequence[Forecast]) -> FloatArray:
    return np.array([(f.p_home, f.p_draw, f.p_away) for f in forecasts], dtype=np.float64)


def score_setting(matches: Sequence[Match], settings: Settings) -> float | None:
    """Return the pooled validation log loss, or None if the settings are infeasible.

    Only tuning uses the optimised model. ``evaluate`` keeps the reference.
    """
    try:
        forecasts = fast_walk_forward(matches, VALIDATION_SEASONS, settings)
    except InfeasibleSettingsError:
        return None
    outcomes = outcomes_of([forecast.match for forecast in forecasts])
    return float(log_loss(_probabilities_of(forecasts), outcomes).mean())


def _best(scores: dict[Settings, float | None]) -> Settings:
    """Lowest log loss; exact ties go to larger ridge, longer half-life, then smaller shift."""
    feasible = [
        (loss, -setting.ridge, -setting.half_life_days, setting.promoted_shift, setting)
        for setting, loss in scores.items()
        if loss is not None
    ]
    if not feasible:
        raise ValueError("no setting in the tuning grid is feasible")
    return min(feasible, key=lambda entry: entry[:4])[4]


def _beyond_edge(value: float, axis: Sequence[float], factor: float) -> float | None:
    """Return the value one step beyond the axis if ``value`` lies on its edge."""
    if value == max(axis):
        return value * factor
    if value == min(axis):
        return value / factor
    return None


def search(score: Callable[[Sequence[Settings]], Sequence[float | None]]) -> TuningResult:
    """Score the grid, extending an axis while the winner is on its edge, at most twice each."""
    half_lives, ridges = list(HALF_LIVES), list(RIDGES)
    scores: dict[Settings, float | None] = {}
    while True:
        grid = [Settings(*cell) for cell in product(half_lives, ridges, PROMOTED_SHIFTS)]
        new = [setting for setting in grid if setting not in scores]
        scores.update(zip(new, score(new), strict=True))
        winner = _best(scores)

        extended = False
        for axis, original, value, factor in (
            (half_lives, HALF_LIVES, winner.half_life_days, HALF_LIFE_FACTOR),
            (ridges, RIDGES, winner.ridge, RIDGE_FACTOR),
        ):
            step = _beyond_edge(value, axis, factor)
            if step is not None and len(axis) < len(original) + MAX_EXTENSIONS:
                axis.append(step)
                extended = True
        if not extended:
            return TuningResult(
                scores,
                winner,
                tuple(half_lives[len(HALF_LIVES) :]),
                tuple(ridges[len(RIDGES) :]),
            )


def tune(matches: Sequence[Match]) -> TuningResult:
    """Choose the model settings on the validation seasons. Test matches are dropped first."""
    early = [match for match in matches if match.season in BURN_IN_SEASONS + VALIDATION_SEASONS]
    return search(lambda settings: parallel_map(partial(score_setting, early), settings))


def describe_tuning(result: TuningResult) -> dict[str, object]:
    """Summarise a tuning run. ``winner_on_edge`` lists axes whose optimum may lie further out."""
    winner = asdict(result.winner)
    tried = [asdict(setting) for setting in result.scores]
    axes = {name: [setting[name] for setting in tried] for name in winner}
    return {
        "winner": winner,
        "log_loss": result.scores[result.winner],
        "seasons": list(VALIDATION_SEASONS),
        "settings_tried": len(tried),
        "settings_infeasible": sum(loss is None for loss in result.scores.values()),
        "extensions": {
            "half_life_days": list(result.half_life_extensions),
            "ridge": list(result.ridge_extensions),
        },
        "winner_on_edge": [
            name for name, axis in axes.items() if winner[name] in (min(axis), max(axis))
        ],
    }


def _forecast_season(matches: Sequence[Match], settings: Settings, season: str) -> list[Forecast]:
    return walk_forward(matches, [season], settings)


def evaluate(
    matches: Sequence[Match], seasons: Sequence[str], config: Config, frozen_path: Path
) -> tuple[dict[str, object], list[Forecast]]:
    """Forecast, score and bet on ``seasons``, returning a report and the forecasts.

    Raises LockError before computing anything if a test season is requested without a
    matching lock. Matches from seasons after the last requested one are dropped.
    """
    require_unlocked(seasons, config, frozen_path)
    known = [match for match in matches if match.season <= max(seasons)]
    settings = Settings(config.half_life_days, config.ridge, config.promoted_shift)
    by_season = parallel_map(partial(_forecast_season, known, settings), sorted(seasons))
    forecasts = [forecast for group in by_season for forecast in group]

    played = [forecast.match for forecast in forecasts]
    outcomes, dates = outcomes_of(played), _dates_of(played)
    odds = np.array([(m.odds_home, m.odds_draw, m.odds_away) for m in played], dtype=np.float64)
    probabilities = {
        "model": _probabilities_of(forecasts),
        "frequency": frequency_baseline(_dates_of(known), outcomes_of(known), dates),
        "market": market_probabilities(odds),
    }
    losses = {name: log_loss(values, outcomes) for name, values in probabilities.items()}

    labels = [match.season for match in played]
    periods = {season: np.array(labels) == season for season in sorted(seasons)}
    periods[POOLED] = np.ones(len(played), dtype=np.bool_)
    resamples, seed = config.bootstrap_resamples, config.seed

    scores = {
        period: {
            name: mean_scores(values[rows], outcomes[rows])
            for name, values in probabilities.items()
        }
        for period, rows in periods.items()
    }
    differences = {
        period: {
            f"model_minus_{name}": asdict(
                compare_losses(
                    losses["model"][rows], losses[name][rows], dates[rows], resamples, seed
                )
            )
            for name in ("frequency", "market")
        }
        for period, rows in periods.items()
    }
    model = probabilities["model"]
    strategies = simulate(
        model, odds, outcomes, dates, labels, config.bet_threshold, resamples, seed
    )
    report: dict[str, object] = {
        "config_sha256": config.sha256(),
        "settings": asdict(config),
        "matches": {period: int(rows.sum()) for period, rows in periods.items()},
        "scores": scores,
        "log_loss_differences": differences,
        "calibration": [asdict(b) for b in calibration(model, outcomes)],
        "betting": {
            "note": ODDS_NOTE,
            "strategies": {
                strategy: {period: asdict(summary) for period, summary in summaries.items()}
                for strategy, summaries in strategies.items()
            },
        },
    }
    return report, forecasts
