from math import log

import numpy as np
import pytest
from numpy.testing import assert_allclose

from plpred.metrics import (
    DateArray,
    FloatArray,
    bootstrap_ratio,
    brier,
    calibration,
    compare_losses,
    frequency_baseline,
    log_loss,
    market_probabilities,
    mean_scores,
    ranked_probability_score,
)

FORECASTS = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5], [0.25, 0.5, 0.25]])
RESULTS = np.array([0, 0, 1])


def days(*numbers: int) -> DateArray:
    start = np.datetime64("2022-08-01")
    return np.array([start + np.timedelta64(number, "D") for number in numbers])


def test_log_loss_by_hand() -> None:
    assert_allclose(log_loss(FORECASTS, RESULTS), [log(2), log(5), log(2)], rtol=1e-15)


def test_brier_by_hand() -> None:
    # 0.25 + 0.09 + 0.04; 0.64 + 0.09 + 0.25; 0.0625 + 0.25 + 0.0625
    assert_allclose(brier(FORECASTS, RESULTS), [0.38, 0.98, 0.375], rtol=1e-14)


def test_rps_by_hand() -> None:
    # Cumulative errors: (-0.5, -0.2), (-0.8, -0.5), (0.25, -0.25)
    assert_allclose(ranked_probability_score(FORECASTS, RESULTS), [0.145, 0.445, 0.0625])


def test_rps_penalises_distance_between_outcomes() -> None:
    certain_home = np.array([[1.0, 0.0, 0.0]] * 3)
    assert_allclose(ranked_probability_score(certain_home, np.array([0, 1, 2])), [0, 0.5, 1])


def test_mean_scores_by_hand() -> None:
    scores = mean_scores(FORECASTS, RESULTS)
    assert scores == pytest.approx(
        {"log_loss": log(20) / 3, "brier": 1.735 / 3, "rps": 0.6525 / 3}, rel=1e-14
    )


@pytest.mark.parametrize("score", [log_loss, brier, ranked_probability_score, calibration])
@pytest.mark.parametrize(
    ("forecast", "message"),
    [
        ([[0.5, 0.3, 0.3]], "sum to 1"),
        ([[0.5, 0.3, 0.19]], "sum to 1"),
        ([[1.1, -0.1, 0.0]], "lie in"),
        ([[np.nan, 0.5, 0.5]], "lie in"),
        ([[0.5, 0.5]], "shape"),
        ([0.5, 0.3, 0.2], "shape"),
    ],
)
def test_scores_reject_invalid_probabilities(score, forecast, message: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match=message):
        score(np.array(forecast), np.array([0]))


@pytest.mark.parametrize("outcomes", [[3], [-1], [0, 1], [0.0]])
def test_scores_reject_invalid_outcomes(outcomes: list[int]) -> None:
    with pytest.raises(ValueError, match="outcomes"):
        brier(FORECASTS[:1], np.array(outcomes))


def test_log_loss_refuses_to_hide_an_impossible_result() -> None:
    with pytest.raises(ValueError, match="infinite"):
        log_loss(np.array([[0.0, 0.5, 0.5]]), np.array([0]))


def test_mean_scores_need_a_match() -> None:
    with pytest.raises(ValueError, match="no matches"):
        mean_scores(np.empty((0, 3)), np.empty(0, dtype=np.int64))


def test_market_probabilities_by_hand() -> None:
    # Inverse odds 0.5, 0.25, 0.5 sum to 1.25; 0.5, 0.25, 0.25 sum to 1.
    odds = np.array([[2.0, 4.0, 2.0], [2.0, 4.0, 4.0]])
    assert_allclose(market_probabilities(odds), [[0.4, 0.2, 0.4], [0.5, 0.25, 0.25]])


@pytest.mark.parametrize("bad", [1.0, 0.0, np.nan, np.inf])
def test_market_probabilities_reject_bad_odds(bad: float) -> None:
    with pytest.raises(ValueError, match="odds"):
        market_probabilities(np.array([[2.0, 4.0, bad]]))


def test_frequency_baseline_uses_strictly_earlier_dates() -> None:
    # Day 0: H, H, D. Day 1: A. The history is deliberately out of order.
    history = days(1, 0, 0, 0)
    result = frequency_baseline(history, np.array([2, 0, 0, 1]), days(2, 1, 1))
    assert_allclose(result, [[0.5, 0.25, 0.25], [2 / 3, 1 / 3, 0], [2 / 3, 1 / 3, 0]])


def test_frequency_baseline_ignores_same_day_and_future_results() -> None:
    dates = days(0, 0, 1, 1, 2)
    first = frequency_baseline(dates, np.array([0, 1, 0, 0, 0]), days(1))
    second = frequency_baseline(dates, np.array([0, 1, 2, 1, 2]), days(1))
    assert_allclose(first, second, rtol=0)


def test_frequency_baseline_needs_history() -> None:
    with pytest.raises(ValueError, match="no earlier match"):
        frequency_baseline(days(0, 1), np.array([0, 1]), days(0))


def test_bootstrap_resamples_dates_and_weights_by_matches() -> None:
    # One match with difference 1 on day 0; three with 0 on day 1. The resampled ratio is
    # 1, 1/4 or 0 with probabilities 1/4, 1/2 and 1/4. Resampling matches would rarely give 1.
    result = compare_losses(np.array([2.0, 1, 1, 1]), np.ones(4), days(0, 1, 1, 1), 10_000, 1)
    assert (result.value, result.low, result.high) == (0.25, 0.0, 1.0)
    assert result.undefined_resamples == 0


def test_bootstrap_interval_covers_95_percent() -> None:
    rng = np.random.default_rng(5)
    difference = rng.normal(0.1, 1.0, 400)
    result = compare_losses(difference, np.zeros(400), days(*range(400)), 10_000, 1)
    margin = 1.96 * difference.std() / 20
    assert result.value == pytest.approx(difference.mean())
    assert result.low == pytest.approx(difference.mean() - margin, abs=0.05 * margin)
    assert result.high == pytest.approx(difference.mean() + margin, abs=0.05 * margin)


def test_bootstrap_is_reproducible_and_depends_on_seed() -> None:
    values = np.random.default_rng(0).normal(size=30)

    def run(seed: int) -> tuple[float, float]:
        result = compare_losses(values, np.zeros(30), days(*range(30)), 500, seed)
        return result.low, result.high

    assert run(1) == run(1)
    assert run(1) != run(2)


def test_bootstrap_counts_resamples_with_zero_denominator() -> None:
    # Only day 0 has a denominator, so a quarter of resamples draw day 1 twice.
    result = bootstrap_ratio(np.array([0.5, 0]), np.array([1.0, 0]), days(0, 1), 10_000, 1)
    assert (result.value, result.low, result.high) == (0.5, 0.5, 0.5)
    assert 2300 < result.undefined_resamples < 2700


@pytest.mark.parametrize(
    ("top", "bottom", "resamples"),
    [
        ([1.0, np.nan], [1.0, 1.0], 10),
        ([1.0, np.inf], [1.0, 1.0], 10),
        ([1.0, 1.0], [0.0, 0.0], 10),
        ([1.0, 1.0], [2.0, -1.0], 10),
        ([1.0], [1.0], 10),
        ([1.0, 1.0], [1.0, 1.0], 0),
    ],
)
def test_bootstrap_rejects_bad_input(top: list[float], bottom: list[float], resamples: int) -> None:
    with pytest.raises(ValueError, match=r"bootstrap|denominator"):
        bootstrap_ratio(np.array(top), np.array(bottom), days(0, 1), resamples, 1)


def test_comparison_rejects_unpaired_losses() -> None:
    with pytest.raises(ValueError, match="shapes"):
        compare_losses(np.ones(2), np.ones(1), days(0, 1), 10, 1)


def test_calibration_by_hand() -> None:
    forecasts: FloatArray = np.array([[0.5, 0.3, 0.2], [0.55, 0.25, 0.2], [1.0, 0.0, 0.0]])
    bins = calibration(forecasts, np.array([0, 2, 0]))
    assert [b.count for b in bins] == [2, 0, 3, 1, 0, 2, 0, 0, 0, 1]
    assert bins[1].mean_forecast is None
    assert bins[1].observed_frequency is None
    assert (bins[2].low, bins[2].high) == (0.2, 0.3)
    assert bins[2].mean_forecast == pytest.approx(0.65 / 3)
    assert bins[2].observed_frequency == pytest.approx(1 / 3)
    assert bins[5].mean_forecast == pytest.approx(0.525)
    assert bins[5].observed_frequency == 0.5
    assert (bins[9].mean_forecast, bins[9].observed_frequency) == (1.0, 1.0)


def test_calibration_puts_bin_edges_in_the_upper_bin() -> None:
    bins = calibration(np.array([[0.7, 0.3, 0.0], [0.6, 0.4, 0.0]]), np.array([0, 0]))
    assert [b.count for b in bins] == [2, 0, 0, 1, 1, 0, 1, 1, 0, 0]
