"""Flat-stake betting simulation at the supplied decimal odds.

Outcome coding and array shapes follow ``plpred.metrics``. A selection array holds the outcome
backed in each match, or ``NO_BET``. Callers must first pass the seasons to
``plpred.config.require_unlocked``.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from plpred.metrics import (
    AWAY,
    DRAW,
    HOME,
    DateArray,
    FloatArray,
    IntArray,
    bootstrap_ratio,
    check_dates,
    check_odds,
    check_outcomes,
    check_probabilities,
)

NO_BET = -1
POOLED = "pooled"
EV_TOLERANCE = 1e-12
"""Stops rounding error from turning an expected value equal to the threshold into a bet."""


@dataclass(frozen=True, slots=True)
class BetSummary:
    """Results of one strategy, in units of one stake. Ratios are None when no bet was placed."""

    matches: int
    bets: int
    staked: float
    profit: float
    roi: float | None
    roi_low: float | None
    roi_high: float | None
    roi_undefined_resamples: int | None
    hit_rate: float | None
    mean_odds: float | None
    max_drawdown: float


def select_bets(probabilities: FloatArray, odds: FloatArray, threshold: float) -> IntArray:
    """Back the outcome with the largest expected value if it is strictly above ``threshold``.

    Equal expected values are resolved in the order home, draw, away.
    """
    check_probabilities(probabilities)
    check_odds(odds)
    if probabilities.shape != odds.shape:
        raise ValueError(f"{len(probabilities)} forecasts but {len(odds)} sets of odds")
    if not np.isfinite(threshold):
        raise ValueError("the threshold must be finite")
    expected = probabilities * odds - 1
    best = expected.argmax(axis=1)
    worthwhile = expected.max(axis=1) > threshold + EV_TOLERANCE
    return np.where(worthwhile, best, NO_BET).astype(np.int64)


def bet_profits(selection: IntArray, odds: FloatArray, outcomes: IntArray) -> FloatArray:
    """Profit of each match: odds - 1 for a win, -1 for a loss, 0 without a bet."""
    check_odds(odds)
    check_outcomes(outcomes, len(odds))
    if selection.shape != outcomes.shape or not np.all(np.isin(selection, (NO_BET, 0, 1, 2))):
        raise ValueError("selections must be -1, 0, 1 or 2, one per match")
    backed_odds = odds[np.arange(len(odds)), selection]  # meaningless, and unused, for NO_BET
    profits = np.where(selection == outcomes, backed_odds - 1, -1.0)
    return np.where(selection == NO_BET, 0.0, profits)


def max_drawdown(profits: FloatArray, dates: DateArray) -> float:
    """Largest fall below the running peak, which starts at 0, settling each date at once."""
    check_dates(dates, len(profits))
    unique_dates, group = np.unique(dates, return_inverse=True)
    daily = np.bincount(group, weights=profits, minlength=len(unique_dates))
    balance = np.concatenate(([0.0], np.cumsum(daily)))
    return float((np.maximum.accumulate(balance) - balance).max())


def summarise_bets(
    selection: IntArray,
    odds: FloatArray,
    outcomes: IntArray,
    dates: DateArray,
    resamples: int,
    seed: int,
) -> BetSummary:
    """Compute every statistic for one strategy.

    The arrays must cover all matches of the period, not just those with a bet, because the
    bootstrap resamples every match date.
    """
    profits = bet_profits(selection, odds, outcomes)
    drawdown = max_drawdown(profits, dates)
    placed = selection != NO_BET
    bets = int(placed.sum())
    if bets == 0:
        return BetSummary(len(odds), 0, 0.0, 0.0, None, None, None, None, None, None, drawdown)
    roi = bootstrap_ratio(profits, placed.astype(np.float64), dates, resamples, seed)
    return BetSummary(
        matches=len(odds),
        bets=bets,
        staked=float(bets),
        profit=float(profits.sum()),
        roi=roi.value,
        roi_low=roi.low,
        roi_high=roi.high,
        roi_undefined_resamples=roi.undefined_resamples,
        hit_rate=float((selection[placed] == outcomes[placed]).mean()),
        mean_odds=float(odds[placed, selection[placed]].mean()),
        max_drawdown=drawdown,
    )


def simulate(
    probabilities: FloatArray,
    odds: FloatArray,
    outcomes: IntArray,
    dates: DateArray,
    seasons: Sequence[str],
    threshold: float,
    resamples: int,
    seed: int,
) -> dict[str, dict[str, BetSummary]]:
    """Summarise the model and the always-home, draw and away strategies.

    The result maps strategy, then season or ``pooled``, to its summary.
    """
    if len(seasons) != len(odds):
        raise ValueError(f"{len(seasons)} seasons but {len(odds)} matches")
    labels = np.array(seasons, dtype=np.str_)
    periods = {str(season): labels == season for season in np.unique(labels)}
    periods[POOLED] = np.ones(len(odds), dtype=np.bool_)
    strategies = {
        "model": select_bets(probabilities, odds, threshold),
        "always_home": np.full(len(odds), HOME, dtype=np.int64),
        "always_draw": np.full(len(odds), DRAW, dtype=np.int64),
        "always_away": np.full(len(odds), AWAY, dtype=np.int64),
    }
    return {
        name: {
            period: summarise_bets(
                selection[rows], odds[rows], outcomes[rows], dates[rows], resamples, seed
            )
            for period, rows in periods.items()
        }
        for name, selection in strategies.items()
    }
