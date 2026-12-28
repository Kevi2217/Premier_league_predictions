"""Time-weighted Dixon-Coles model, fitted in two convex stages.

This is the plain reference implementation. Parameters are ordered ``mu, gamma, attack, defence``;
a larger defence value means a stronger defence.
"""

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from plpred.data import Match

FloatArray = NDArray[np.float64]

MAX_GOALS = 15
RHO_LIMIT = 0.2
RHO_TOLERANCE = 1e-12
GRADIENT_TOLERANCE = 1e-8
MAX_NEWTON_STEPS = 50
MAX_HALVINGS = 50

_FACTORIALS = np.array([math.factorial(k) for k in range(MAX_GOALS + 1)], dtype=np.float64)


class ConvergenceError(RuntimeError):
    """The optimiser stopped before reaching the required gradient tolerance."""


class InfeasibleSettingsError(ValueError):
    """The fitted rho makes the Dixon-Coles adjustment non-positive for a forecast match."""


@dataclass(frozen=True, slots=True)
class Settings:
    """Model hyperparameters."""

    half_life_days: float
    ridge: float
    promoted_shift: float

    def __post_init__(self) -> None:
        if not (0 < self.half_life_days < math.inf and 0 < self.ridge < math.inf):
            raise ValueError("half_life_days and ridge must be positive and finite")
        if not math.isfinite(self.promoted_shift):
            raise ValueError("promoted_shift must be finite")


@dataclass(frozen=True, slots=True)
class RateProblem:
    """Stage 1: a weighted Poisson regression with a ridge penalty centred on ``prior``.

    Row m of ``design`` gives the home log rate of match m, and row m + (number of matches) its
    away log rate. ``penalty`` holds the ridge per parameter, zero for mu and gamma.
    """

    design: FloatArray
    goals: FloatArray
    weights: FloatArray
    prior: FloatArray
    penalty: FloatArray

    def value(self, theta: FloatArray) -> float:
        log_rates = self.design @ theta
        with np.errstate(over="ignore"):  # an oversized step gives inf, which is then rejected
            losses = np.exp(log_rates) - self.goals * log_rates
        shift = theta - self.prior
        return float(self.weights @ losses + 0.5 * self.penalty @ shift**2)

    def gradient(self, theta: FloatArray) -> FloatArray:
        residuals = np.exp(self.design @ theta) - self.goals
        return self.design.T @ (self.weights * residuals) + self.penalty * (theta - self.prior)

    def hessian(self, theta: FloatArray) -> FloatArray:
        curvature = self.weights * np.exp(self.design @ theta)
        return self.design.T @ (curvature[:, None] * self.design) + np.diag(self.penalty)


@dataclass(frozen=True, slots=True)
class FittedModel:
    """Fitted parameters, able to forecast any pair of its teams."""

    mu: float
    gamma: float
    attack: Mapping[str, float]
    defence: Mapping[str, float]
    rho: float

    def rates(self, home: str, away: str) -> tuple[float, float]:
        """Return the expected home and away goals before the low-score adjustment."""
        log_home = self.mu + self.gamma + self.attack[home] - self.defence[away]
        log_away = self.mu + self.attack[away] - self.defence[home]
        return math.exp(log_home), math.exp(log_away)

    def probabilities(self, home: str, away: str) -> tuple[float, float, float]:
        """Return the probabilities of a home win, draw and away win."""
        return outcome_probabilities(score_matrix(*self.rates(home, away), self.rho))


def match_weights(
    matches: Sequence[Match], forecast_date: date, half_life_days: float
) -> FloatArray:
    """Halve a match's weight for every ``half_life_days`` before the forecast date."""
    ages = np.array([(forecast_date - match.date).days for match in matches], dtype=np.float64)
    return np.asarray(0.5 ** (ages / half_life_days), dtype=np.float64)


def build_rate_problem(
    matches: Sequence[Match],
    forecast_date: date,
    teams: Sequence[str],
    promoted: Collection[str],
    settings: Settings,
) -> RateProblem:
    """Set up stage 1. ``teams`` fixes the parameter order."""
    count = len(matches)
    attack = {team: 2 + i for i, team in enumerate(teams)}
    defence = {team: 2 + len(teams) + i for i, team in enumerate(teams)}
    size = 2 + 2 * len(teams)

    design = np.zeros((2 * count, size))
    for row, match in enumerate(matches):
        design[row, [0, 1, attack[match.home]]] = 1
        design[row, defence[match.away]] = -1
        design[count + row, [0, attack[match.away]]] = 1
        design[count + row, defence[match.home]] = -1

    prior = np.zeros(size)
    for team in promoted:
        prior[[attack[team], defence[team]]] = -settings.promoted_shift
    penalty = np.full(size, float(settings.ridge))
    penalty[:2] = 0

    goals = [match.home_goals for match in matches] + [match.away_goals for match in matches]
    weights = match_weights(matches, forecast_date, settings.half_life_days)
    return RateProblem(
        design, np.array(goals, dtype=np.float64), np.tile(weights, 2), prior, penalty
    )


def solve_rates(problem: RateProblem) -> FloatArray:
    """Minimise stage 1 by Newton's method with backtracking, or raise ConvergenceError."""
    count = len(problem.goals) // 2
    home_goals = float(problem.weights[:count] @ problem.goals[:count])
    away_goals = float(problem.weights[count:] @ problem.goals[count:])
    if home_goals <= 0 or away_goals <= 0:
        raise ValueError("training matches need at least one home goal and one away goal")

    theta = problem.prior.copy()
    theta[0] = math.log(away_goals / problem.weights[count:].sum())
    theta[1] = math.log(home_goals / away_goals)

    for _ in range(MAX_NEWTON_STEPS):
        gradient = problem.gradient(theta)
        if np.abs(gradient).max() <= GRADIENT_TOLERANCE:
            return theta
        direction = -np.linalg.solve(problem.hessian(theta), gradient)
        theta = _backtrack(problem, theta, direction, float(gradient @ direction))
    raise ConvergenceError(f"no convergence after {MAX_NEWTON_STEPS} Newton steps")


def _backtrack(
    problem: RateProblem, theta: FloatArray, direction: FloatArray, slope: float
) -> FloatArray:
    """Halve a Newton step until it decreases the objective sufficiently."""
    start = problem.value(theta)
    rounding = 1e-13 * (1 + abs(start))  # near the optimum the decrease is below float precision
    step = 1.0
    for _ in range(MAX_HALVINGS):
        candidate = theta + step * direction
        if problem.value(candidate) <= start + 1e-4 * step * slope + rounding:
            return candidate
        step /= 2
    raise ConvergenceError("line search found no decrease")


def tau_coefficient(home_goals: int, away_goals: int, lam: float, nu: float) -> float:
    """Return c such that the Dixon-Coles adjustment is ``tau = 1 + c * rho``."""
    match home_goals, away_goals:
        case 0, 0:
            return -lam * nu
        case 0, 1:
            return lam
        case 1, 0:
            return nu
        case 1, 1:
            return -1.0
        case _:
            return 0.0


def solve_rho(coefficients: FloatArray, weights: FloatArray) -> float:
    """Maximise ``sum(weights * log(1 + coefficients * rho))`` over [-RHO_LIMIT, RHO_LIMIT].

    The sum is concave, so its decreasing derivative is bisected. Where a term would become
    non-positive inside the limits, the interval is narrowed to that open end, at which the
    derivative is infinite and points back inside. Without low scores, rho is 0.
    """
    used = (coefficients != 0) & (weights > 0)
    c, w = coefficients[used], weights[used]
    if not len(c):
        return 0.0

    def derivative(rho: float) -> float:
        return float(np.sum(w * c / (1 + c * rho)))

    # 1 + c * rho > 0 needs rho > -1 / max(c) and rho < -1 / min(c).
    low, high = -RHO_LIMIT, RHO_LIMIT
    if c.max() * RHO_LIMIT >= 1:
        low = -1 / float(c.max())
    elif derivative(low) <= 0:
        return low
    if -c.min() * RHO_LIMIT >= 1:
        high = -1 / float(c.min())
    elif derivative(high) >= 0:
        return high

    while high - low > RHO_TOLERANCE:
        middle = (low + high) / 2
        if derivative(middle) > 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def fit(
    matches: Sequence[Match],
    forecast_date: date,
    teams: Collection[str],
    promoted: Collection[str],
    settings: Settings,
) -> FittedModel:
    """Fit on ``matches``, which must all be earlier than ``forecast_date``.

    ``teams`` are the clubs to be forecast and ``promoted`` those new to the division this season.
    A club without matches gets its prior mean.
    """
    if any(match.date >= forecast_date for match in matches):
        raise ValueError(f"training matches must be earlier than {forecast_date}")
    if not set(promoted) <= set(teams):
        raise ValueError("promoted teams must be among the teams to be forecast")

    everyone = sorted({*teams, *(team for match in matches for team in (match.home, match.away))})
    problem = build_rate_problem(matches, forecast_date, everyone, promoted, settings)
    theta = solve_rates(problem)

    rates = np.exp(problem.design @ theta)
    count = len(matches)
    coefficients = [
        tau_coefficient(match.home_goals, match.away_goals, float(lam), float(nu))
        for match, lam, nu in zip(matches, rates[:count], rates[count:], strict=True)
    ]
    rho = solve_rho(np.array(coefficients), problem.weights[:count])

    strengths = theta[2:].tolist()
    return FittedModel(
        mu=float(theta[0]),
        gamma=float(theta[1]),
        attack=dict(zip(everyone, strengths[: len(everyone)], strict=True)),
        defence=dict(zip(everyone, strengths[len(everyone) :], strict=True)),
        rho=rho,
    )


def score_matrix(lam: float, nu: float, rho: float) -> FloatArray:
    """Return probabilities of home goals (rows) by away goals (columns), 0 to MAX_GOALS each."""
    goals = np.arange(MAX_GOALS + 1)
    home = math.exp(-lam) * lam**goals / _FACTORIALS
    away = math.exp(-nu) * nu**goals / _FACTORIALS
    matrix = np.outer(home, away)
    for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)):
        tau = 1 + tau_coefficient(x, y, lam, nu) * rho
        if tau <= 0:
            raise InfeasibleSettingsError(
                f"tau({x}, {y}) is {tau} for lam={lam}, nu={nu}, rho={rho}"
            )
        matrix[x, y] *= tau
    return np.asarray(matrix / matrix.sum(), dtype=np.float64)


def outcome_probabilities(matrix: FloatArray) -> tuple[float, float, float]:
    """Sum a score matrix into home win, draw and away win probabilities."""
    return (
        float(np.tril(matrix, -1).sum()),
        float(np.trace(matrix)),
        float(np.triu(matrix, 1).sum()),
    )
