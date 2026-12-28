from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from conftest import RAW_DIR
from plpred import fast
from plpred.data import BURN_IN_SEASONS, VALIDATION_SEASONS, Match
from plpred.fast import (
    PairSums,
    evaluate_point,
    fast_walk_forward,
    hessian,
    outcome_probabilities,
    solve_rho,
)
from plpred.forecast import Forecast, walk_forward
from plpred.model import (
    ConvergenceError,
    FloatArray,
    InfeasibleSettingsError,
    Settings,
    build_rate_problem,
    match_weights,
    score_matrix,
)
from plpred.model import outcome_probabilities as reference_outcomes
from plpred.model import solve_rho as reference_rho
from plpred.validate import load_matches

SETTINGS = Settings(240, 10, 0.3)
SEASONS = ["2021/22", "2022/23"]


def make_league(
    seed: int, goals: tuple[float, float] = (1.6, 1.2), repeats: int = 1
) -> list[Match]:
    """Three seasons of six clubs in random order, with one club replaced each year."""
    rng = np.random.default_rng(seed)
    matches = []
    for year in (2020, 2021, 2022):
        clubs = [f"C{number}" for number in range(year - 2020, year - 2014)]
        pairs = [(home, away) for home in clubs for away in clubs if home != away] * repeats
        days = np.sort(rng.integers(0, 200, len(pairs)))
        for (home, away), offset in zip(
            rng.permutation(pairs).tolist(), days.tolist(), strict=True
        ):
            day = date(year, 8, 1) + timedelta(days=offset)
            score = int(rng.poisson(goals[0])), int(rng.poisson(goals[1]))
            matches.append(Match(f"{year}/{year - 1999}", day, home, away, *score, 2.0, 3.0, 4.0))
    return [matches[index] for index in rng.permutation(len(matches))]


def values(forecasts: Sequence[Forecast]) -> FloatArray:
    return np.array([(f.p_home, f.p_draw, f.p_away) for f in forecasts], dtype=np.float64)


def assert_agreement(matches: Sequence[Match], seasons: Sequence[str], settings: Settings) -> None:
    expected = walk_forward(matches, seasons, settings)
    actual = fast_walk_forward(matches, seasons, settings)
    assert [f.match for f in actual] == [f.match for f in expected]
    assert np.abs(values(actual) - values(expected)).max() <= 1e-7


@pytest.fixture(scope="module")
def early_matches() -> list[Match]:
    return [m for m in load_matches(RAW_DIR) if m.season in BURN_IN_SEASONS + VALIDATION_SEASONS]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(
    "settings", [Settings(60, 5, 0.3), Settings(365, 3, 0), Settings(2000, 1, -0.2)]
)
def test_agrees_on_synthetic_leagues(seed: int, settings: Settings) -> None:
    assert_agreement(make_league(seed, (1.2, 0.9)), SEASONS, settings)


@pytest.mark.parametrize(
    "settings", [SETTINGS, Settings(120, 1, 0), Settings(730, 3, 0.15), Settings(60, 1, 0.3)]
)
def test_agrees_on_every_validation_match(early_matches: list[Match], settings: Settings) -> None:
    assert_agreement(early_matches, VALIDATION_SEASONS, settings)


def test_same_day_and_later_scores_and_odds_change_no_forecast() -> None:
    league = make_league(1)
    cutoff = sorted({m.date for m in league if m.season == "2022/23"})[8]
    changed = [
        replace(m, home_goals=m.home_goals + 2, odds_home=9.0) if m.date >= cutoff else m
        for m in league
    ]
    before = fast_walk_forward(league, SEASONS, SETTINGS)
    after = fast_walk_forward(changed, SEASONS, SETTINGS)
    known = [f.match.date <= cutoff for f in before]
    assert before[sum(known) - 1].match.date == cutoff
    assert np.array_equal(values(before)[known], values(after)[known])
    assert not np.any(np.all(values(before) == values(after), axis=1)[np.logical_not(known)])


def test_infeasible_settings_raise_like_the_reference(early_matches: list[Match]) -> None:
    settings = Settings(30, 0.1, 0.3)
    for forecast in (walk_forward, fast_walk_forward):
        with pytest.raises(InfeasibleSettingsError):
            forecast(early_matches, VALIDATION_SEASONS, settings)


@pytest.mark.parametrize(
    ("matches", "season", "message"),
    [
        (make_league(1), "2020/21", "no matches from 2019/20"),
        (make_league(1), "2023/24", "no matches from 2023/24"),
        ([replace(m, away_goals=0) for m in make_league(1)], "2021/22", "at least one home goal"),
    ],
)
def test_other_errors_match_the_reference(matches: list[Match], season: str, message: str) -> None:
    for forecast in (walk_forward, fast_walk_forward):
        with pytest.raises(ValueError, match=message) as caught:
            forecast(matches, [season], SETTINGS)
        assert not isinstance(caught.value, InfeasibleSettingsError)


def test_no_seasons_gives_no_forecasts() -> None:
    assert fast_walk_forward(make_league(1), [], SETTINGS) == []


def test_every_fit_meets_the_reference_gradient_criterion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    league = make_league(2)
    solutions: list[FloatArray] = []
    solve = fast.solve_rates

    def spy(*arguments: FloatArray) -> FloatArray:
        solutions.append(solve(*arguments))  # type: ignore[arg-type]
        return solutions[-1]

    monkeypatch.setattr(fast, "solve_rates", spy)
    fast_walk_forward(league, ["2022/23"], SETTINGS)
    days = sorted({m.date for m in league if m.season == "2022/23"})
    assert len(solutions) == len(days)
    clubs = sorted({m.home for m in league})
    for day, theta in zip(days, solutions, strict=True):
        history = [m for m in league if m.date < day]
        problem = build_rate_problem(history, day, clubs, ["C7"], SETTINGS)
        assert np.abs(problem.gradient(theta)).max() <= 1.001e-8  # allows for rounding


@pytest.mark.parametrize(
    ("limit", "message"),
    [("MAX_NEWTON_STEPS", "no convergence"), ("MAX_RHO_STEPS", "rho did not converge")],
)
def test_raises_when_not_converged(
    monkeypatch: pytest.MonkeyPatch, limit: str, message: str
) -> None:
    monkeypatch.setattr(fast, limit, 1)
    with pytest.raises(ConvergenceError, match=message):
        fast_walk_forward(make_league(1), SEASONS, SETTINGS)


def test_backtracking_recovers_from_a_poor_start(monkeypatch: pytest.MonkeyPatch) -> None:
    sums = PairSums(np.array([[0.0, 3], [3, 0]]), np.array([[0.0, 5], [2, 0]]), np.eye(2)[::-1])
    prior, penalty = np.zeros(6), np.array([0, 0, 1.0, 1, 1, 1])
    start = np.full(6, -8.0)
    theta = fast.solve_rates(start, sums, prior, penalty)
    assert np.abs(evaluate_point(theta, sums, prior, penalty).gradient).max() <= 1e-8
    monkeypatch.setattr(fast, "MAX_HALVINGS", 1)
    with pytest.raises(ConvergenceError, match="line search"):
        fast.solve_rates(start, sums, prior, penalty)


@pytest.mark.parametrize(("seed", "ridge"), [(7, 1), (9, 10), (17, 10)])
def test_converges_when_large_terms_cancel_in_the_loss(seed: int, ridge: float) -> None:
    """Rates near e make ``rate - goals * log(rate)`` sum to almost 0, from large terms.

    A line search that allows for rounding in proportion to the sum then rejects good steps.
    """
    assert_agreement(make_league(seed, (2.72, 2.72), 15), ["2022/23"], Settings(365, ridge, 0))


@pytest.mark.parametrize("weight", [10.0, 1000.0, 10000.0])
def test_solver_converges_whatever_the_size_of_the_terms(weight: float) -> None:
    weights = weight * (1 - np.eye(20))
    prior, penalty = np.zeros(42), np.repeat([0.0, 1.0], [2, 40])
    for seed in range(50):
        rng = np.random.default_rng(seed)
        goals = rng.poisson(np.e * weights, (2, 20, 20)).astype(np.float64)
        sums = PairSums(weights, goals[0], goals[1])
        theta = fast.solve_rates(prior, sums, prior, penalty)
        assert np.abs(evaluate_point(theta, sums, prior, penalty).gradient).max() <= 1e-8


def test_objective_and_derivatives_match_the_design_matrix() -> None:
    league = make_league(3)
    today = date(2023, 6, 1)
    clubs = sorted({m.home for m in league})
    problem = build_rate_problem(league, today, clubs, ["C7"], SETTINGS)
    theta = np.random.default_rng(5).normal(0, 0.3, 2 + 2 * len(clubs))

    history = fast.History(league[::-1])
    weights = history.weights(len(league), today.toordinal(), 240)
    assert sorted(weights) == pytest.approx(sorted(match_weights(league, today, 240)))
    point = evaluate_point(theta, history.pair_sums(weights), problem.prior, problem.penalty)
    assert point.value == pytest.approx(problem.value(theta), rel=1e-12)
    assert point.gradient == pytest.approx(problem.gradient(theta), abs=1e-10)
    assert hessian(point, problem.penalty) == pytest.approx(problem.hessian(theta), abs=1e-10)


@pytest.mark.parametrize("start", [0.0, -0.2, -0.15, 0.15, 5.0])
@pytest.mark.parametrize(
    "coefficients",
    [[-1.0, 2.0], [-10.0, 1.0], [10.0, -1.0], [-1.0], [1.0], [5.0, -5.0], [-2.0, 1.5, 1.1, -1]],
)
def test_rho_matches_bisection(coefficients: list[float], start: float) -> None:
    """Covers interior optima, both limits, and brackets narrowed on either side."""
    c, w = np.array(coefficients), np.arange(1.0, 1 + len(coefficients))
    assert solve_rho(c, w, start) == pytest.approx(reference_rho(c, w), abs=5e-12)


def test_rho_is_zero_without_low_scores() -> None:
    assert solve_rho(np.empty(0), np.empty(0), 0.1) == 0


def test_outcomes_match_the_score_matrix() -> None:
    lam, nu, rho = np.array([1.5, 0.2, 9.0]), np.array([1.1, 3.0, 0.5]), np.array([-0.1, 0.2, 0.05])
    expected = [reference_outcomes(score_matrix(*row)) for row in zip(lam, nu, rho, strict=True)]
    assert outcome_probabilities(lam, nu, rho) == pytest.approx(np.array(expected), abs=1e-14)


@pytest.mark.parametrize("rates", [(3.0, 2.0, 0.2), (6.0, 1.0, -0.2), (1.0, 6.0, -0.2)])
def test_outcomes_refuse_non_positive_tau(rates: tuple[float, float, float]) -> None:
    function: Callable[..., FloatArray] = outcome_probabilities
    with pytest.raises(InfeasibleSettingsError, match="tau is"):
        function(*(np.array([1.0, value]) for value in rates))
