"""Forecast scores, baselines, bootstrap intervals and calibration.

Outcomes are coded 0, 1, 2 for home win, draw and away win, and probability and odds arrays
have one row per match with columns in that order. Invalid input raises ValueError; nothing
is clipped or renormalised.

These functions cannot tell which season a match belongs to. Callers must first pass the
seasons to ``plpred.config.require_unlocked``.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
DateArray = NDArray[np.datetime64]

HOME, DRAW, AWAY = 0, 1, 2
CALIBRATION_BINS = 10
SUM_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class Estimate:
    """A ratio with its 95% bootstrap interval.

    Resamples with a zero denominator have no ratio. They are left out of the interval and
    counted in ``undefined_resamples``.
    """

    value: float
    low: float
    high: float
    undefined_resamples: int


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    """Forecasts in [low, high), or [low, high] for the last bin."""

    low: float
    high: float
    count: int
    mean_forecast: float | None
    observed_frequency: float | None


def check_probabilities(probabilities: FloatArray) -> None:
    """Require shape (n, 3), values in [0, 1] and rows that sum to 1."""
    if probabilities.ndim != 2 or probabilities.shape[1] != 3:
        raise ValueError(f"probabilities have shape {probabilities.shape}, expected (n, 3)")
    if not np.all((probabilities >= 0) & (probabilities <= 1)):  # also false for NaN
        raise ValueError("probabilities must lie in [0, 1]")
    if np.any(np.abs(probabilities.sum(axis=1) - 1) > SUM_TOLERANCE):
        raise ValueError("probabilities must sum to 1 for each match")


def check_odds(odds: FloatArray) -> None:
    """Require shape (n, 3) and finite decimal odds above 1."""
    if odds.ndim != 2 or odds.shape[1] != 3:
        raise ValueError(f"odds have shape {odds.shape}, expected (n, 3)")
    if not np.all((odds > 1) & np.isfinite(odds)):
        raise ValueError("odds must be finite and above 1")


def check_outcomes(outcomes: IntArray, count: int) -> None:
    """Require ``count`` integer outcomes, each 0, 1 or 2."""
    if outcomes.shape != (count,):
        raise ValueError(f"outcomes have shape {outcomes.shape}, expected ({count},)")
    if not np.issubdtype(outcomes.dtype, np.integer):
        raise ValueError(f"outcomes have type {outcomes.dtype}, expected integers")
    if not np.all((outcomes >= HOME) & (outcomes <= AWAY)):
        raise ValueError("outcomes must be 0, 1 or 2")


def check_dates(dates: DateArray, count: int) -> None:
    """Require ``count`` valid datetime64 values."""
    if dates.shape != (count,):
        raise ValueError(f"dates have shape {dates.shape}, expected ({count},)")
    if not np.issubdtype(dates.dtype, np.datetime64) or np.any(np.isnat(dates)):
        raise ValueError("dates must be valid datetime64 values")


def _one_hot(outcomes: IntArray) -> FloatArray:
    return np.eye(3, dtype=np.float64)[outcomes]


def log_loss(probabilities: FloatArray, outcomes: IntArray) -> FloatArray:
    """Negative log probability of each result. A result forecast as impossible is an error."""
    check_probabilities(probabilities)
    check_outcomes(outcomes, len(probabilities))
    realised = probabilities[np.arange(len(outcomes)), outcomes]
    if np.any(realised == 0):
        raise ValueError("log loss is infinite: a result had forecast probability 0")
    return -np.log(realised)


def brier(probabilities: FloatArray, outcomes: IntArray) -> FloatArray:
    """Squared error of each match, summed over the three outcomes."""
    check_probabilities(probabilities)
    check_outcomes(outcomes, len(probabilities))
    squared: FloatArray = (probabilities - _one_hot(outcomes)) ** 2
    return np.asarray(squared.sum(axis=1), dtype=np.float64)


def ranked_probability_score(probabilities: FloatArray, outcomes: IntArray) -> FloatArray:
    """Squared cumulative error of each match over the order H, D, A, divided by 2."""
    check_probabilities(probabilities)
    check_outcomes(outcomes, len(probabilities))
    errors = np.cumsum(probabilities - _one_hot(outcomes), axis=1)[:, :2]
    return np.asarray((errors**2).sum(axis=1) / 2, dtype=np.float64)


def mean_scores(probabilities: FloatArray, outcomes: IntArray) -> dict[str, float]:
    """Mean of each score over at least one match."""
    if len(probabilities) == 0:
        raise ValueError("cannot average scores over no matches")
    return {
        "log_loss": float(log_loss(probabilities, outcomes).mean()),
        "brier": float(brier(probabilities, outcomes).mean()),
        "rps": float(ranked_probability_score(probabilities, outcomes).mean()),
    }


def market_probabilities(odds: FloatArray) -> FloatArray:
    """Inverse odds divided by their sum."""
    check_odds(odds)
    inverse = 1 / odds
    return np.asarray(inverse / inverse.sum(axis=1, keepdims=True), dtype=np.float64)


def frequency_baseline(
    history_dates: DateArray, history_outcomes: IntArray, forecast_dates: DateArray
) -> FloatArray:
    """Outcome frequencies over all history strictly before each forecast date.

    The history may include the forecast matches: a match never informs its own date.
    """
    check_dates(history_dates, len(history_dates))
    check_outcomes(history_outcomes, len(history_dates))
    check_dates(forecast_dates, len(forecast_dates))
    order = np.argsort(history_dates, kind="stable")
    counts = np.cumsum(_one_hot(history_outcomes[order]), axis=0)
    earlier = np.searchsorted(history_dates[order], forecast_dates, side="left")
    if np.any(earlier == 0):
        raise ValueError("a forecast date has no earlier match")
    return np.asarray(counts[earlier - 1] / earlier[:, None], dtype=np.float64)


def bootstrap_ratio(
    numerator: FloatArray, denominator: FloatArray, dates: DateArray, resamples: int, seed: int
) -> Estimate:
    """Estimate sum(numerator) / sum(denominator), resampling whole dates with replacement."""
    if len(dates) == 0 or resamples < 1:
        raise ValueError("a bootstrap needs at least one match and one resample")
    check_dates(dates, len(dates))
    for values in (numerator, denominator):
        if values.shape != dates.shape or not np.all(np.isfinite(values)):
            raise ValueError("a bootstrap needs one finite value per match")
    if np.any(denominator < 0) or denominator.sum() == 0:
        raise ValueError("the denominator must be non-negative with a positive sum")

    unique_dates, group = np.unique(dates, return_inverse=True)
    size = len(unique_dates)
    tops = np.bincount(group, weights=numerator, minlength=size)
    bottoms = np.bincount(group, weights=denominator, minlength=size)
    draws = np.random.default_rng(seed).integers(0, size, size=(resamples, size))
    top, bottom = tops[draws].sum(axis=1), bottoms[draws].sum(axis=1)
    defined = bottom > 0
    if not np.any(defined):
        raise ValueError("every resample had a zero denominator")
    low, high = np.percentile(top[defined] / bottom[defined], [2.5, 97.5])
    return Estimate(
        value=float(numerator.sum() / denominator.sum()),
        low=float(low),
        high=float(high),
        undefined_resamples=int(resamples - defined.sum()),
    )


def compare_losses(
    model: FloatArray, baseline: FloatArray, dates: DateArray, resamples: int, seed: int
) -> Estimate:
    """Mean of model minus baseline loss per match. Negative values favour the model."""
    if model.shape != baseline.shape:
        raise ValueError(f"losses have shapes {model.shape} and {baseline.shape}")
    return bootstrap_ratio(model - baseline, np.ones(len(model)), dates, resamples, seed)


def calibration(probabilities: FloatArray, outcomes: IntArray) -> list[CalibrationBin]:
    """Compare forecasts with frequencies in ten equal bins, pooling all three outcomes."""
    check_probabilities(probabilities)
    check_outcomes(outcomes, len(probabilities))
    forecast = probabilities.ravel()
    happened = _one_hot(outcomes).ravel()
    edges = np.arange(CALIBRATION_BINS + 1) / CALIBRATION_BINS
    index = np.digitize(forecast, edges[1:-1])
    bins = []
    for number in range(CALIBRATION_BINS):
        inside = index == number
        count = int(inside.sum())
        bins.append(
            CalibrationBin(
                low=float(edges[number]),
                high=float(edges[number + 1]),
                count=count,
                mean_forecast=float(forecast[inside].mean()) if count else None,
                observed_frequency=float(happened[inside].mean()) if count else None,
            )
        )
    return bins
