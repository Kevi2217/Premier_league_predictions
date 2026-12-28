import math
from collections.abc import Sequence
from datetime import date, timedelta

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import skellam

from plpred import model
from plpred.data import Match
from plpred.model import (
    ConvergenceError,
    FittedModel,
    InfeasibleSettingsError,
    Settings,
    build_rate_problem,
    fit,
    match_weights,
    outcome_probabilities,
    score_matrix,
    solve_rates,
    solve_rho,
    tau_coefficient,
)

TODAY = date(2023, 1, 1)
SETTINGS = Settings(half_life_days=200, ridge=2, promoted_shift=0.3)


def played(home: str, away: str, home_goals: int, away_goals: int, days_ago: int = 1) -> Match:
    day = TODAY - timedelta(days=days_ago)
    return Match("2022/23", day, home, away, home_goals, away_goals, 2.0, 3.0, 4.0)


def random_matches() -> list[Match]:
    rng = np.random.default_rng(1)
    teams = "ABCDE"
    pairs = [(home, away) for home in teams for away in teams if home != away]
    return [
        played(home, away, int(rng.poisson(1.5)), int(rng.poisson(1.1)), 1 + 13 * index)
        for index, (home, away) in enumerate(pairs * 2)
    ]


def penalised_loss(theta: Sequence[float], matches: Sequence[Match], promoted: str) -> float:
    """R2.2 written out match by match, independently of the package."""
    mu, gamma, *strengths = theta
    attack = dict(zip("ABCDE", strengths[:5], strict=True))
    defence = dict(zip("ABCDE", strengths[5:], strict=True))
    total = 0.0
    for m in matches:
        weight = 0.5 ** ((TODAY - m.date).days / 200)
        log_lam = mu + gamma + attack[m.home] - defence[m.away]
        log_nu = mu + attack[m.away] - defence[m.home]
        total += weight * (math.exp(log_lam) - m.home_goals * log_lam)
        total += weight * (math.exp(log_nu) - m.away_goals * log_nu)
    for team in "ABCDE":
        centre = -0.3 if team in promoted else 0.0
        total += 2 / 2 * ((attack[team] - centre) ** 2 + (defence[team] - centre) ** 2)
    return total


# lam = 1.5, nu = 1.2, rho = -0.1
@pytest.mark.parametrize(
    ("home_goals", "away_goals", "tau"),
    [(0, 0, 1.18), (0, 1, 0.85), (1, 0, 0.88), (1, 1, 1.1), (2, 0, 1), (0, 2, 1), (2, 1, 1)],
)
def test_tau(home_goals: int, away_goals: int, tau: float) -> None:
    assert 1 + tau_coefficient(home_goals, away_goals, 1.5, 1.2) * -0.1 == pytest.approx(tau)


def test_rates() -> None:
    fitted = FittedModel(0.1, 0.2, {"A": 0.3, "B": -0.1}, {"A": 0.05, "B": 0.4}, 0.0)
    assert fitted.rates("A", "B") == pytest.approx((math.exp(0.2), math.exp(-0.05)))
    assert fitted.rates("B", "A") == pytest.approx((math.exp(0.15), math.exp(0.0)))


def test_score_matrix_cells() -> None:
    matrix = score_matrix(1.5, 1.2, -0.1)
    base = math.exp(-2.7)
    assert matrix.shape == (16, 16)
    assert matrix.sum() == pytest.approx(1, abs=1e-15)
    assert matrix[0, 0] == pytest.approx(base * 1.18, rel=1e-9)
    assert matrix[0, 1] == pytest.approx(base * 1.2 * 0.85, rel=1e-9)
    assert matrix[1, 0] == pytest.approx(base * 1.5 * 0.88, rel=1e-9)
    assert matrix[3, 2] == pytest.approx(base * 1.5**3 / 6 * 1.2**2 / 2, rel=1e-9)


def test_score_matrix_is_renormalised() -> None:
    assert score_matrix(12.0, 1.0, 0.0).sum() == pytest.approx(1, abs=1e-14)


def test_score_matrix_rejects_non_positive_tau() -> None:
    with pytest.raises(InfeasibleSettingsError, match=r"tau\(0, 0\)"):
        score_matrix(3.0, 2.0, 0.2)


def test_outcomes_with_equal_unit_rates() -> None:
    # P(draw) = exp(-2) * I0(2) = 0.1353352832 * 2.2795853023
    home, draw, away = outcome_probabilities(score_matrix(1.0, 1.0, 0.0))
    assert draw == pytest.approx(0.3085083225, abs=1e-10)
    assert home == pytest.approx(away) == pytest.approx((1 - 0.3085083225) / 2, abs=1e-10)


@pytest.mark.parametrize("rho", [-0.15, 0.0, 0.1])
def test_outcomes_match_skellam_plus_adjustment(rho: float) -> None:
    lam, nu = 1.7, 0.9
    # Cells 0-0 and 1-1 each lose lam * nu * rho * exp(-lam - nu); 1-0 and 0-1 each gain it.
    moved = lam * nu * rho * math.exp(-lam - nu)
    expected = (
        skellam.sf(0, lam, nu) + moved,
        skellam.pmf(0, lam, nu) - 2 * moved,
        skellam.cdf(-1, lam, nu) + moved,
    )
    assert outcome_probabilities(score_matrix(lam, nu, rho)) == pytest.approx(expected, abs=1e-9)


def test_weight_halves_every_half_life() -> None:
    matches = [played("A", "B", 0, 0, days) for days in (30, 60, 90)]
    assert match_weights(matches, TODAY, 30) == pytest.approx([0.5, 0.25, 0.125])


def test_weighted_means_when_strengths_are_fixed_at_zero() -> None:
    # The second match is one half-life older, so the means are (3 + 0) / 1.5 and (1 + 1) / 1.5.
    matches = [played("A", "B", 3, 1, 10), played("B", "A", 0, 2, 40)]
    fitted = fit(matches, TODAY, "AB", "", Settings(30, 1e9, 0.0))
    assert fitted.rates("A", "B") == pytest.approx((2, 4 / 3), abs=1e-6)


def test_objective_matches_written_out_formula() -> None:
    matches = random_matches()
    theta = np.random.default_rng(2).normal(0, 0.3, 12)
    problem = build_rate_problem(matches, TODAY, "ABCDE", "BD", SETTINGS)
    assert problem.value(theta) == pytest.approx(penalised_loss(theta.tolist(), matches, "BD"))


def test_gradient_and_hessian_match_finite_differences() -> None:
    problem = build_rate_problem(random_matches(), TODAY, "ABCDE", "B", SETTINGS)
    theta = np.random.default_rng(3).normal(0, 0.3, 12)
    step = 1e-5
    for index, unit in enumerate(np.eye(12) * step):
        slope = (problem.value(theta + unit) - problem.value(theta - unit)) / (2 * step)
        assert problem.gradient(theta)[index] == pytest.approx(slope, abs=1e-6)
        column = (problem.gradient(theta + unit) - problem.gradient(theta - unit)) / (2 * step)
        assert problem.hessian(theta)[index] == pytest.approx(column, abs=1e-6)


def test_solver_converges_and_agrees_with_scipy() -> None:
    matches = random_matches()
    problem = build_rate_problem(matches, TODAY, "ABCDE", "B", SETTINGS)
    theta = solve_rates(problem)
    assert np.abs(problem.gradient(theta)).max() <= 1e-8
    other = minimize(penalised_loss, np.zeros(12), (matches, "B"), method="BFGS", tol=1e-6)
    assert theta == pytest.approx(other.x, abs=1e-5)


def test_solver_does_not_stop_above_the_required_gradient() -> None:
    """Newton's method passes through 8.8e-8 here, so a looser tolerance would stop there."""
    settings = Settings(half_life_days=60, ridge=0.01, promoted_shift=0.3)
    problem = build_rate_problem(random_matches(), TODAY, "ABCDE", "B", settings)
    assert np.abs(problem.gradient(solve_rates(problem))).max() <= 1e-8


def test_backtracking_handles_a_poor_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """From a far prior, full Newton steps overshoot, yet the solver still converges."""
    settings = Settings(200, 0.001, 8.0)
    problem = build_rate_problem(random_matches(), TODAY, "ABCDE", "B", settings)
    assert np.abs(problem.gradient(solve_rates(problem))).max() <= 1e-8
    monkeypatch.setattr(model, "MAX_HALVINGS", 1)
    with pytest.raises(ConvergenceError, match="line search"):
        solve_rates(problem)


def test_raises_when_not_converged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model, "MAX_NEWTON_STEPS", 1)
    with pytest.raises(ConvergenceError, match="no convergence"):
        fit(random_matches(), TODAY, "ABCDE", "", SETTINGS)


def test_rho_closed_form() -> None:
    # 3 log(1 - rho) + 2 log(1 + 2 rho) has derivative zero at rho = 0.1.
    rho = solve_rho(np.array([-1.0, 2.0, 0.0]), np.array([3.0, 2.0, 9.0]))
    assert rho == pytest.approx(0.1, abs=1e-12)


@pytest.mark.parametrize(
    ("coefficients", "expected"),
    [([-1.0], -0.2), ([1.0], 0.2), ([], 0.0), ([0.0, 0.0], 0.0)],
)
def test_rho_at_limits_and_without_low_scores(coefficients: list[float], expected: float) -> None:
    assert solve_rho(np.array(coefficients), np.ones(len(coefficients))) == expected


@pytest.mark.parametrize("sign", [1, -1])
def test_rho_interval_narrows_to_keep_tau_positive(sign: int) -> None:
    # Here tau of the first term reaches zero at rho = 0.1, or at -0.1 when mirrored.
    # Setting 10 / (1 - 10 rho) = 20 / (1 + rho) gives rho = 10 / 210.
    c, w = sign * np.array([-10.0, 1.0]), np.array([1.0, 20.0])
    rho = solve_rho(c, w)
    assert rho == pytest.approx(sign * 10 / 210, abs=1e-12)


def test_fit_rho_agrees_with_scipy() -> None:
    matches = [*random_matches(), played("A", "B", 0, 0), played("C", "D", 1, 1)]
    fitted = fit(matches, TODAY, "ABCDE", "", SETTINGS)

    def loss(rho: float) -> float:
        total = 0.0
        for m in matches:
            lam, nu = fitted.rates(m.home, m.away)
            tau = {
                (0, 0): 1 - lam * nu * rho,
                (0, 1): 1 + lam * rho,
                (1, 0): 1 + nu * rho,
                (1, 1): 1 - rho,
            }.get((m.home_goals, m.away_goals), 1.0)
            total -= 0.5 ** ((TODAY - m.date).days / 200) * math.log(tau)
        return total

    other = minimize_scalar(loss, bounds=(-0.2, 0.2), method="bounded", options={"xatol": 1e-9})
    assert abs(fitted.rho) < 0.199
    assert fitted.rho == pytest.approx(other.x, abs=1e-6)


def test_team_without_matches_gets_its_prior() -> None:
    fitted = fit(random_matches(), TODAY, ["A", "New", "Back"], ["New"], SETTINGS)
    assert (fitted.attack["New"], fitted.defence["New"]) == pytest.approx((-0.3, -0.3))
    assert (fitted.attack["Back"], fitted.defence["Back"]) == pytest.approx((0, 0))


def test_recovers_known_parameters() -> None:
    rng = np.random.default_rng(4)
    teams = [f"T{index}" for index in range(12)]

    def centred() -> dict[str, float]:
        values = rng.normal(0, 0.3, len(teams))
        return dict(zip(teams, (values - values.mean()).tolist(), strict=True))

    attack, defence = centred(), centred()
    truth = FittedModel(0.1, 0.25, attack, defence, rho=-0.12)
    matches = []
    for home in teams:
        for away in teams:
            if home != away:
                matrix = score_matrix(*truth.rates(home, away), truth.rho)
                for score in rng.choice(matrix.size, size=80, p=matrix.ravel()):
                    matches.append(played(home, away, *divmod(int(score), 16)))
    fitted = fit(matches, TODAY, teams, [], Settings(1e6, 0.01, 0.0))
    assert fitted.mu == pytest.approx(truth.mu, abs=0.05)
    assert fitted.gamma == pytest.approx(truth.gamma, abs=0.05)
    assert fitted.rho == pytest.approx(truth.rho, abs=0.03)
    assert fitted.attack == pytest.approx(attack, abs=0.1)
    assert fitted.defence == pytest.approx(defence, abs=0.1)


def test_fit_rejects_unusable_input() -> None:
    with pytest.raises(ValueError, match="earlier than 2023-01-01"):
        fit([played("A", "B", 1, 1, days_ago=0)], TODAY, "AB", "", SETTINGS)
    with pytest.raises(ValueError, match="promoted teams"):
        fit(random_matches(), TODAY, "AB", "C", SETTINGS)
    for matches in ([], [played("A", "B", 1, 0)], [played("A", "B", 0, 1)]):
        with pytest.raises(ValueError, match="at least one home goal") as caught:
            fit(matches, TODAY, "AB", "", SETTINGS)
        assert not isinstance(caught.value, InfeasibleSettingsError)


@pytest.mark.parametrize("values", [(0, 1, 0), (100, 0, 0), (math.nan, 1, 0), (100, 1, math.inf)])
def test_settings_reject_invalid_values(values: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError, match="must be"):
        Settings(*values)
