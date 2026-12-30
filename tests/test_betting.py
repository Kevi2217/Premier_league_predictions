import json
from dataclasses import asdict

import numpy as np
import pytest
from numpy.testing import assert_allclose

from plpred.betting import (
    NO_BET,
    bet_profits,
    max_drawdown,
    select_bets,
    simulate,
    summarise_bets,
)
from plpred.metrics import DateArray


def days(*numbers: int) -> DateArray:
    start = np.datetime64("2022-08-01")
    return np.array([start + np.timedelta64(number, "D") for number in numbers])


# Expected values by row: (0.2, -0.1, -0.6); (-0.2, 0.2, 0.05); all -0.1 or less; (0.25, 0, 0).
PROBABILITIES = np.array([[0.6, 0.3, 0.1], [0.4, 0.3, 0.3], [0.5, 0.3, 0.2], [0.5, 0.25, 0.25]])
ODDS = np.array([[2.0, 3.0, 4.0], [2.0, 4.0, 3.5], [1.8, 3.0, 4.0], [2.5, 4.0, 4.0]])


def test_backs_only_the_largest_expected_value() -> None:
    assert select_bets(PROBABILITIES, ODDS, 0.05).tolist() == [0, 1, NO_BET, 0]


def test_largest_expected_value_need_not_be_the_likeliest_outcome() -> None:
    selection = select_bets(np.array([[0.7, 0.2, 0.1]]), np.array([[1.4, 4.0, 13.0]]), 0.05)
    assert selection.tolist() == [2]


@pytest.mark.parametrize(
    ("probability", "price", "threshold", "backed"),
    [
        (0.5, 2.1, 0.05, False),  # exactly 5%, although floating point gives slightly more
        (0.5, 2.1001, 0.05, True),
        (0.5, 2.0999, 0.05, False),
        (0.5, 2.0, 0.0, False),
    ],
)
def test_threshold_is_strict(
    probability: float, price: float, threshold: float, backed: bool
) -> None:
    rest = (1 - probability) / 2
    selection = select_bets(
        np.array([[probability, rest, rest]]), np.array([[price, 2.0, 2.0]]), threshold
    )
    assert selection.tolist() == [0 if backed else NO_BET]


def test_profits_by_hand() -> None:
    selection = np.array([0, 1, NO_BET, 0])
    assert_allclose(bet_profits(selection, ODDS, np.array([0, 0, 0, 2])), [1.0, -1, 0, -1])
    assert_allclose(bet_profits(selection, ODDS, np.array([1, 1, 2, 0])), [-1.0, 3, 0, 1.5])


def test_drawdown_counts_from_starting_zero() -> None:
    # Balance 0, -1, -2, 1.
    assert max_drawdown(np.array([-1.0, -1, 3]), days(0, 1, 2)) == 2


def test_drawdown_is_measured_from_the_running_peak() -> None:
    # Balance 0, 3, 2, 1, 5, 4: the largest fall is 3 to 1.
    assert max_drawdown(np.array([3.0, -1, -1, 4, -1]), days(0, 1, 2, 3, 4)) == 2


def test_drawdown_settles_a_date_at_once_and_sorts_dates() -> None:
    assert max_drawdown(np.array([-1.0, -1, 3]), days(0, 0, 0)) == 0
    # In date order the balance is 0, 2, 1, 0.
    assert max_drawdown(np.array([-1.0, -1, 2]), days(2, 1, 0)) == 2


def test_summary_by_hand() -> None:
    result = summarise_bets(
        np.array([0, 1, NO_BET, 0]), ODDS, np.array([0, 0, 0, 0]), days(0, 1, 2, 3), 10_000, 1
    )
    # Profits 1, -1, 0, 1.5 at odds 2, 4, none, 2.5.
    assert (result.matches, result.bets, result.staked, result.profit) == (4, 3, 3.0, 1.5)
    assert result.roi == 0.5
    assert result.hit_rate == pytest.approx(2 / 3)
    assert result.mean_odds == pytest.approx(8.5 / 3)
    assert result.max_drawdown == 1
    assert result.roi_low is not None
    assert result.roi_high is not None
    assert result.roi_low < 0.5 < result.roi_high


def test_roi_bootstrap_includes_dates_without_bets() -> None:
    # The bet falls on one of two dates, so (1/2)^2 of resamples contain none.
    odds = np.array([[2.0, 3.0, 4.0]] * 2)
    result = summarise_bets(np.array([0, NO_BET]), odds, np.array([0, 0]), days(0, 1), 10_000, 1)
    assert (result.roi, result.roi_low, result.roi_high) == (1.0, 1.0, 1.0)
    assert result.roi_undefined_resamples is not None
    assert 2300 < result.roi_undefined_resamples < 2700


def test_no_bets_gives_null_ratios() -> None:
    result = summarise_bets(np.full(4, NO_BET), ODDS, np.zeros(4, np.int64), days(0, 1, 2, 3), 9, 1)
    assert (result.matches, result.bets, result.staked, result.profit) == (4, 0, 0, 0)
    assert result.max_drawdown == 0
    ratios = (result.roi, result.roi_low, result.roi_high, result.hit_rate, result.mean_odds)
    assert ratios == (None,) * 5
    assert json.loads(json.dumps(asdict(result)))["roi"] is None


def test_simulation_covers_strategies_seasons_and_pooled() -> None:
    result = simulate(
        PROBABILITIES,
        ODDS,
        outcomes=np.array([0, 1, 2, 2]),
        dates=days(0, 1, 400, 401),
        seasons=["2022/23", "2022/23", "2023/24", "2023/24"],
        threshold=0.05,
        resamples=100,
        seed=1,
    )
    profits = {
        name: [summary[period].profit for period in ("2022/23", "2023/24", "pooled")]
        for name, summary in result.items()
    }
    assert profits == {
        "model": [4.0, -1.0, 3.0],
        "always_home": [0.0, -2.0, -2.0],
        "always_draw": [2.0, -2.0, 0.0],
        "always_away": [-2.0, 6.0, 4.0],
    }
    assert [result["model"][p].bets for p in ("2022/23", "2023/24", "pooled")] == [2, 1, 3]
    assert result["always_home"]["pooled"].bets == 4


def test_simulation_passes_bootstrap_settings_through() -> None:
    outcomes, dates = np.array([0, 1, 2, 2]), days(0, 1, 2, 3)
    result = simulate(PROBABILITIES, ODDS, outcomes, dates, list("aabb"), 0.05, 200, 3)
    home = np.zeros(4, np.int64)
    assert result["always_home"]["pooled"] == summarise_bets(home, ODDS, outcomes, dates, 200, 3)
    assert result["always_home"]["b"] == summarise_bets(
        home[2:], ODDS[2:], outcomes[2:], dates[2:], 200, 3
    )


def test_simulation_survives_a_season_without_bets() -> None:
    result = simulate(
        PROBABILITIES,
        ODDS,
        np.zeros(4, np.int64),
        days(0, 1, 2, 3),
        ["a", "a", "b", "a"],
        0.05,
        9,
        1,
    )
    assert result["model"]["b"].roi is None


def test_rejects_invalid_input() -> None:
    outcomes = np.zeros(4, np.int64)
    with pytest.raises(ValueError, match="sum to 1"):
        select_bets(PROBABILITIES * 0.9, ODDS, 0.05)
    with pytest.raises(ValueError, match="odds"):
        select_bets(PROBABILITIES, ODDS - 1, 0.05)
    with pytest.raises(ValueError, match="sets of odds"):
        select_bets(PROBABILITIES, ODDS[:3], 0.05)
    with pytest.raises(ValueError, match="threshold"):
        select_bets(PROBABILITIES, ODDS, float("nan"))
    with pytest.raises(ValueError, match="selections"):
        bet_profits(np.array([0, 1, 2, 3]), ODDS, outcomes)
    with pytest.raises(ValueError, match="selections"):
        bet_profits(np.array([0]), ODDS, outcomes)
    with pytest.raises(ValueError, match="seasons"):
        simulate(PROBABILITIES, ODDS, outcomes, days(0, 1, 2, 3), ["a"], 0.05, 9, 1)
