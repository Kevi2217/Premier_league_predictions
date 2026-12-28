"""Optimised walk-forward forecasts, equal to ``plpred.forecast`` within solver tolerance.

Profiling showed the reference spending most of its time building one design row per training
match and multiplying those rows into a Hessian. Three changes remove that work:

* Every match between the same home and away club has the same rates, so stage 1 needs only
  club-by-club matrices of summed weights and weighted goals. Its cost no longer grows with the
  number of matches.
* Each fit starts from the previous date's solution, which saves Newton steps. The objective is
  strictly convex, so the start does not change where the solver is heading. With half-lives of
  about 10 days or less, though, the total weight can be so small that the start already meets the
  absolute gradient tolerance, and results can then differ from the reference.
* Rho is found by Newton's method instead of bisection, and all outcome probabilities are
  computed together at the end.
"""

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from plpred.data import Match
from plpred.forecast import Forecast, previous_season
from plpred.metrics import IntArray
from plpred.model import (
    GRADIENT_TOLERANCE,
    MAX_GOALS,
    MAX_HALVINGS,
    MAX_NEWTON_STEPS,
    RHO_LIMIT,
    RHO_TOLERANCE,
    ConvergenceError,
    FloatArray,
    InfeasibleSettingsError,
    Settings,
)

MAX_RHO_STEPS = 200


@dataclass(frozen=True, slots=True)
class PairSums:
    """Training data of one fit, summed over matches. Rows are home clubs, columns away clubs."""

    weights: FloatArray
    home_goals: FloatArray
    away_goals: FloatArray


@dataclass(frozen=True, slots=True)
class Point:
    """The stage 1 objective at ``theta``, with the weighted expected goals of each pair.

    ``value`` is a difference of large terms, so its rounding error grows with ``magnitude``, the
    sum of their absolute values, and not with ``value`` itself.
    """

    theta: FloatArray
    value: float
    magnitude: float
    gradient: FloatArray
    home_expected: FloatArray
    away_expected: FloatArray


def log_rates(theta: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return home and away log rates for every pair. Theta is mu, gamma, attack, defence."""
    clubs = (len(theta) - 2) // 2
    attack, defence = theta[2 : 2 + clubs], theta[2 + clubs :]
    home = theta[0] + theta[1] + attack[:, None] - defence
    away = theta[0] + attack - defence[:, None]
    return home, away


def evaluate_point(
    theta: FloatArray, sums: PairSums, prior: FloatArray, penalty: FloatArray
) -> Point:
    """Evaluate the objective and its gradient."""
    log_home, log_away = log_rates(theta)
    home_expected = sums.weights * np.exp(log_home)
    away_expected = sums.weights * np.exp(log_away)
    shift = theta - prior
    added = home_expected.sum() + away_expected.sum() + 0.5 * np.dot(penalty, shift**2)
    home_terms, away_terms = sums.home_goals * log_home, sums.away_goals * log_away
    value = added - home_terms.sum() - away_terms.sum()
    magnitude = added + np.abs(home_terms).sum() + np.abs(away_terms).sum()

    home, away = home_expected - sums.home_goals, away_expected - sums.away_goals
    by_home_attack, by_away_attack = home.sum(axis=1), away.sum(axis=0)
    by_away_defence, by_home_defence = home.sum(axis=0), away.sum(axis=1)
    home_total = by_home_attack.sum()
    gradient = np.concatenate(
        (
            [home_total + by_away_attack.sum(), home_total],
            by_home_attack + by_away_attack,
            -(by_away_defence + by_home_defence),
        )
    )
    return Point(
        theta,
        float(value),
        float(magnitude),
        gradient + penalty * shift,
        home_expected,
        away_expected,
    )


def hessian(point: Point, penalty: FloatArray) -> FloatArray:
    """Assemble the Hessian from row and column sums of the weighted expected goals."""
    home, away = point.home_expected, point.away_expected
    clubs = len(home)
    attack, defence = slice(2, 2 + clubs), slice(2 + clubs, None)
    home_attack, home_defence = home.sum(axis=1), home.sum(axis=0)
    all_attack = home_attack + away.sum(axis=0)
    all_defence = home_defence + away.sum(axis=1)

    result = np.empty((len(penalty), len(penalty)))
    result[0, 0] = all_attack.sum()
    result[0, 1] = result[1, 0] = result[1, 1] = home_attack.sum()
    result[0, attack] = result[attack, 0] = all_attack
    result[1, attack] = result[attack, 1] = home_attack
    result[0, defence] = result[defence, 0] = -all_defence
    result[1, defence] = result[defence, 1] = -home_defence
    result[attack, attack] = np.diag(all_attack)
    result[defence, defence] = np.diag(all_defence)
    cross = -(home + away.T)
    result[attack, defence] = cross
    result[defence, attack] = cross.T
    result.flat[:: len(penalty) + 1] += penalty
    return result


def solve_rates(
    start: FloatArray, sums: PairSums, prior: FloatArray, penalty: FloatArray
) -> FloatArray:
    """Minimise stage 1 by Newton's method with backtracking, or raise ConvergenceError."""
    point = evaluate_point(start, sums, prior, penalty)
    for _ in range(MAX_NEWTON_STEPS):
        if np.abs(point.gradient).max() <= GRADIENT_TOLERANCE:
            return point.theta
        direction = -np.linalg.solve(hessian(point, penalty), point.gradient)
        slope = float(point.gradient @ direction)
        # Near the optimum the true decrease is smaller than the rounding error of the loss.
        rounding = 1e-13 * (1 + point.magnitude)
        step = 1.0
        for _ in range(MAX_HALVINGS):
            # An oversized step can overflow to inf or nan. Both fail the comparison below.
            with np.errstate(over="ignore", invalid="ignore"):
                candidate = evaluate_point(point.theta + step * direction, sums, prior, penalty)
            if candidate.value <= point.value + 1e-4 * step * slope + rounding:
                break
            step /= 2
        else:
            raise ConvergenceError("line search found no decrease")
        point = candidate
    raise ConvergenceError(f"no convergence after {MAX_NEWTON_STEPS} Newton steps")


def tau_coefficients(lam: FloatArray, nu: FloatArray) -> FloatArray:
    """Return c for scores 0-0, 0-1, 1-0 and 1-1 (columns), where tau is ``1 + c * rho``."""
    return np.column_stack((-lam * nu, lam, nu, -np.ones_like(lam)))


def solve_rho(coefficients: FloatArray, weights: FloatArray, start: float) -> float:
    """Maximise ``sum(weights * log(1 + coefficients * rho))`` within the limits on rho.

    Newton's method on the decreasing derivative, falling back to bisection whenever a step
    leaves the bracket. As in the reference, the bracket keeps every term positive.
    """
    if not len(coefficients):
        return 0.0
    low, high = -RHO_LIMIT, RHO_LIMIT
    if (largest := float(coefficients.max())) > 0:
        low = max(low, -1 / largest)
    if (smallest := float(coefficients.min())) < 0:
        high = min(high, -1 / smallest)

    rho = start if low < start < high else (low + high) / 2
    for _ in range(MAX_RHO_STEPS):
        ratios = coefficients / (1 + coefficients * rho)
        weighted = weights * ratios
        slope = float(weighted.sum())
        if slope > 0:
            low = rho
        else:
            high = rho
        following = rho + slope / float(weighted @ ratios)
        if not low < following < high:
            following = (low + high) / 2
        if abs(following - rho) <= RHO_TOLERANCE:
            return following
        rho = following
    raise ConvergenceError(f"rho did not converge in {MAX_RHO_STEPS} steps")


def outcome_probabilities(lam: FloatArray, nu: FloatArray, rho: FloatArray) -> FloatArray:
    """Return home, draw and away probabilities, one row per match.

    A home win sums P(home = k) * P(away < k), so no score matrix is needed. Only the scores
    0-0, 0-1, 1-0 and 1-1 are then adjusted, before renormalising.
    """
    extra = tau_coefficients(lam, nu) * rho[:, None]
    taus = 1 + extra
    if len(infeasible := np.flatnonzero((taus <= 0).any(axis=1))):
        row = infeasible[0]
        raise InfeasibleSettingsError(
            f"tau is {taus[row].min()} for lam={lam[row]}, nu={nu[row]}, rho={rho[row]}"
        )

    goals = np.arange(MAX_GOALS + 1)
    factorials = np.array([math.factorial(k) for k in goals], dtype=np.float64)
    home = np.exp(-lam)[:, None] * lam[:, None] ** goals / factorials
    away = np.exp(-nu)[:, None] * nu[:, None] ** goals / factorials
    home_below, away_below = np.cumsum(home, axis=1)[:, :-1], np.cumsum(away, axis=1)[:, :-1]
    outcomes = np.column_stack(
        (
            (home[:, 1:] * away_below).sum(axis=1) + extra[:, 2] * home[:, 1] * away[:, 0],
            (home * away).sum(axis=1)
            + extra[:, 0] * home[:, 0] * away[:, 0]
            + extra[:, 3] * home[:, 1] * away[:, 1],
            (away[:, 1:] * home_below).sum(axis=1) + extra[:, 1] * home[:, 0] * away[:, 1],
        )
    )
    return np.asarray(outcomes / outcomes.sum(axis=1, keepdims=True), dtype=np.float64)


class History:
    """All matches as arrays in date order, so that a training set is a leading slice."""

    def __init__(self, matches: Sequence[Match]) -> None:
        ordered = sorted(matches, key=lambda match: match.date)
        clubs = sorted({club for match in ordered for club in (match.home, match.away)})
        self.index = {club: number for number, club in enumerate(clubs)}
        self.days = self._integers([match.date.toordinal() for match in ordered])
        self.home = self._integers([self.index[match.home] for match in ordered])
        self.away = self._integers([self.index[match.away] for match in ordered])
        self.home_goals = self._integers([match.home_goals for match in ordered])
        self.away_goals = self._integers([match.away_goals for match in ordered])
        self.pair = self.home * len(clubs) + self.away
        self.low_scores = np.flatnonzero((self.home_goals <= 1) & (self.away_goals <= 1))

    @staticmethod
    def _integers(values: list[int]) -> IntArray:
        return np.array(values, dtype=np.int64)

    def before(self, day: int) -> int:
        """Count the matches dated strictly before ``day``. They come first in every array."""
        return int(np.searchsorted(self.days, day, side="left"))

    def weights(self, count: int, day: int, half_life_days: float) -> FloatArray:
        """Return the time weights of the first ``count`` matches."""
        return np.asarray(0.5 ** ((day - self.days[:count]) / half_life_days), dtype=np.float64)

    def pair_sums(self, weights: FloatArray) -> PairSums:
        """Sum the weights and weighted goals of the leading matches over each pair of clubs."""
        count, clubs = len(weights), len(self.index)

        def total(values: FloatArray) -> FloatArray:
            sums = np.bincount(self.pair[:count], weights=values, minlength=clubs * clubs)
            return np.asarray(sums, dtype=np.float64).reshape(clubs, clubs)

        return PairSums(
            total(weights),
            total(weights * self.home_goals[:count]),
            total(weights * self.away_goals[:count]),
        )

    def rho_terms(self, weights: FloatArray, theta: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return c and the weight of each low-score match, where tau is ``1 + c * rho``."""
        rows = self.low_scores[: np.searchsorted(self.low_scores, len(weights))]
        log_home, log_away = log_rates(theta)
        lam = np.exp(log_home[self.home[rows], self.away[rows]])
        nu = np.exp(log_away[self.home[rows], self.away[rows]])
        score = 2 * self.home_goals[rows] + self.away_goals[rows]
        coefficients = tau_coefficients(lam, nu)[np.arange(len(rows)), score]
        used = weights[rows] > 0
        return coefficients[used], weights[rows][used]


def _cold_start(sums: PairSums, prior: FloatArray) -> FloatArray:
    """Start from the prior strengths and the overall goal rates, as in the reference."""
    home, away = float(sums.home_goals.sum()), float(sums.away_goals.sum())
    if home <= 0 or away <= 0:
        raise ValueError("training matches need at least one home goal and one away goal")
    start = prior.copy()
    start[:2] = math.log(away / float(sums.weights.sum())), math.log(home / away)
    return start


def fast_walk_forward(
    matches: Sequence[Match], seasons: Collection[str], settings: Settings
) -> list[Forecast]:
    """Do the same as ``plpred.forecast.walk_forward``, only faster."""
    rosters: dict[str, set[str]] = {}
    for match in matches:
        rosters.setdefault(match.season, set()).update((match.home, match.away))
    for season in seasons:
        for needed in (season, previous_season(season)):
            if needed not in rosters:
                raise ValueError(f"cannot forecast {season}: no matches from {needed}")

    history = History(matches)
    clubs = len(history.index)
    penalty = np.full(2 + 2 * clubs, float(settings.ridge))
    penalty[:2] = 0
    targets = sorted(
        (match for match in matches if match.season in seasons),
        key=lambda match: (match.date, match.home),
    )

    rates: list[tuple[float, float, float]] = []
    theta: FloatArray | None = None
    rho = 0.0
    for (date, season), fixtures in groupby(targets, key=lambda match: (match.date, match.season)):
        prior = np.zeros(2 + 2 * clubs)
        for club in rosters[season] - rosters[previous_season(season)]:
            number = history.index[club]
            prior[[2 + number, 2 + clubs + number]] = -settings.promoted_shift

        day = date.toordinal()
        weights = history.weights(history.before(day), day, settings.half_life_days)
        sums = history.pair_sums(weights)
        theta = solve_rates(
            _cold_start(sums, prior) if theta is None else theta, sums, prior, penalty
        )
        rho = solve_rho(*history.rho_terms(weights, theta), rho)

        log_home, log_away = log_rates(theta)
        for match in fixtures:
            pair = history.index[match.home], history.index[match.away]
            rates.append((math.exp(log_home[pair]), math.exp(log_away[pair]), rho))

    if not rates:
        return []
    probabilities = outcome_probabilities(*np.array(rates, dtype=np.float64).T)
    return [
        Forecast(match, *row) for match, row in zip(targets, probabilities.tolist(), strict=True)
    ]
