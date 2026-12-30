//! Time-weighted Dixon-Coles model, fitted in two convex stages.
//!
//! log(lam) = mu + gamma + attack[home] - defence[away] and log(nu) = mu + attack[away] -
//! defence[home]. Parameters are stored as all attacks, all defences, mu, gamma. With that order
//! the attack block of the Hessian is diagonal, which the Cholesky factorisation exploits.

use crate::error::Error;
use crate::linalg::solve_positive_definite;

const MAX_GOALS: usize = 15;
const RHO_LIMIT: f64 = 0.2;
const RHO_TOLERANCE: f64 = 1e-12;
const GRADIENT_TOLERANCE: f64 = 1e-8;
const MAX_NEWTON_STEPS: usize = 50;
const MAX_HALVINGS: usize = 50;

#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub half_life_days: f64,
    pub ridge: f64,
    pub promoted_shift: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Match {
    pub day: i32,
    pub season: u16,
    pub home: usize,
    pub away: usize,
    pub home_goals: u32,
    pub away_goals: u32,
}

/// The penalised loss, and the summed size of the terms it is made of.
#[derive(Debug, Clone, Copy)]
struct Loss {
    value: f64,
    magnitude: f64,
}

/// Fits the model for one forecast day after another, reusing its buffers. Each fit starts from
/// the previous solution, which only affects speed because the optimum is unique.
pub struct Fitter {
    teams: usize,
    settings: Settings,
    fitted: bool,
    rho: f64,
    theta: Vec<f64>,
    trial: Vec<f64>,
    prior: Vec<f64>,
    weights: Vec<f64>,
    /// Weighted goals attached to each parameter: minus the gradient of the linear loss terms.
    observed: Vec<f64>,
    /// Gradient of the summed rates, that is, the same totals for expected goals.
    expected: Vec<f64>,
    /// Weighted home rates by attacking team, then by defending team: the gamma row of the
    /// Hessian.
    at_home: Vec<f64>,
    /// Weighted rates by attacking team (row) and defending team (column).
    pairs: Vec<f64>,
    gradient: Vec<f64>,
    hessian: Vec<f64>,
    direction: Vec<f64>,
    /// `exp(attack)` then `exp(-defence)` for the parameters last evaluated.
    factors: Vec<f64>,
    low_scores: Vec<(f64, f64)>,
}

impl Fitter {
    pub fn new(teams: usize, settings: Settings) -> Self {
        let size = 2 * teams + 2;
        Self {
            teams,
            settings,
            fitted: false,
            rho: 0.0,
            theta: vec![0.0; size],
            trial: vec![0.0; size],
            prior: vec![0.0; size],
            weights: Vec::new(),
            observed: vec![0.0; size],
            expected: vec![0.0; size],
            at_home: vec![0.0; 2 * teams],
            pairs: vec![0.0; teams * teams],
            gradient: vec![0.0; size],
            hessian: vec![0.0; size * size],
            direction: vec![0.0; size],
            factors: vec![0.0; 2 * teams],
            low_scores: Vec::new(),
        }
    }

    /// Fit on `history`, which must all be earlier than `day`. `promoted` has one flag per team.
    pub fn fit(&mut self, history: &[Match], day: i32, promoted: &[bool]) -> Result<(), Error> {
        if history.iter().any(|m| m.day >= day) {
            return Err(Error::Input(format!(
                "training matches must be earlier than day {day}"
            )));
        }
        for (team, &is_promoted) in promoted.iter().enumerate() {
            let centre = if is_promoted {
                -self.settings.promoted_shift
            } else {
                0.0
            };
            self.prior[team] = centre;
            self.prior[self.teams + team] = centre;
        }
        self.weights.clear();
        self.weights.extend(
            history
                .iter()
                .map(|m| weight(m.day, day, self.settings.half_life_days)),
        );

        self.count_goals(history, day)?;
        self.solve_rates(history, day)?;
        self.solve_rho(history);
        Ok(())
    }

    /// Total the weighted goals, and choose a starting point for the first fit.
    fn count_goals(&mut self, history: &[Match], day: i32) -> Result<(), Error> {
        let (n, mu, gamma) = (self.teams, 2 * self.teams, 2 * self.teams + 1);
        self.observed.fill(0.0);
        for (m, w) in history.iter().zip(&self.weights) {
            let home = w * f64::from(m.home_goals);
            let away = w * f64::from(m.away_goals);
            self.observed[m.home] += home;
            self.observed[m.away] += away;
            self.observed[n + m.away] -= home;
            self.observed[n + m.home] -= away;
            self.observed[mu] += home + away;
            self.observed[gamma] += home;
        }
        let home_goals = self.observed[gamma];
        let away_goals = self.observed[mu] - home_goals;
        if !(home_goals > 0.0 && away_goals > 0.0) {
            return Err(Error::Input(format!(
                "matches before day {day} need at least one home goal and one away goal"
            )));
        }
        if !self.fitted {
            self.theta.copy_from_slice(&self.prior);
            self.theta[mu] = (away_goals / self.weights.iter().sum::<f64>()).ln();
            self.theta[gamma] = (home_goals / away_goals).ln();
            self.fitted = true;
        }
        Ok(())
    }

    /// Minimise the penalised loss by Newton's method with backtracking.
    fn solve_rates(&mut self, history: &[Match], day: i32) -> Result<(), Error> {
        let mut loss = self.evaluate(history);
        for _ in 0..MAX_NEWTON_STEPS {
            self.update_gradient();
            if self.gradient.iter().all(|g| g.abs() <= GRADIENT_TOLERANCE) {
                return Ok(());
            }
            self.update_hessian();
            self.direction.copy_from_slice(&self.gradient);
            if !solve_positive_definite(&mut self.hessian, &mut self.direction) {
                return Err(Error::Convergence(format!(
                    "the Hessian for day {day} is not positive definite"
                )));
            }
            self.direction.iter_mut().for_each(|d| *d = -*d);
            loss = self
                .backtrack(history, loss)
                .ok_or_else(|| Error::Convergence(format!("no descent for day {day}")))?;
        }
        Err(Error::Convergence(format!(
            "no convergence for day {day} after {MAX_NEWTON_STEPS} Newton steps"
        )))
    }

    /// Halve the Newton step until the loss falls sufficiently. Returns the new loss, with
    /// `theta` and the rate totals updated to match.
    fn backtrack(&mut self, history: &[Match], start: Loss) -> Option<Loss> {
        let slope = dot(&self.gradient, &self.direction);
        // Near the optimum the true decrease is smaller than the rounding error of the loss. That
        // error depends on the size of the terms, which may cancel to a loss close to zero.
        let rounding = 1e-13 * (1.0 + start.magnitude);
        self.trial.copy_from_slice(&self.theta);
        let mut step = 1.0;
        for _ in 0..MAX_HALVINGS {
            for ((x, from), d) in self.theta.iter_mut().zip(&self.trial).zip(&self.direction) {
                *x = from + step * d;
            }
            let loss = self.evaluate(history);
            if loss.value <= start.value + 1e-4 * step * slope + rounding {
                return Some(loss);
            }
            step /= 2.0;
        }
        None
    }

    /// Compute the rate totals at `theta` in one pass over the matches, and return the loss.
    fn evaluate(&mut self, history: &[Match]) -> Loss {
        let (n, mu, gamma) = (self.teams, 2 * self.teams, 2 * self.teams + 1);
        for team in 0..n {
            self.factors[team] = self.theta[team].exp();
            self.factors[n + team] = (-self.theta[n + team]).exp();
        }
        let away_scale = self.theta[mu].exp();
        let home_scale = (self.theta[mu] + self.theta[gamma]).exp();
        self.expected.fill(0.0);
        self.at_home.fill(0.0);
        self.pairs.fill(0.0);
        for (m, w) in history.iter().zip(&self.weights) {
            let home = w * home_scale * self.factors[m.home] * self.factors[n + m.away];
            let away = w * away_scale * self.factors[m.away] * self.factors[n + m.home];
            self.expected[m.home] += home;
            self.expected[m.away] += away;
            self.expected[n + m.away] -= home;
            self.expected[n + m.home] -= away;
            self.expected[mu] += home + away;
            self.expected[gamma] += home;
            self.at_home[m.home] += home;
            self.at_home[n + m.away] -= home;
            self.pairs[m.home * n + m.away] += home;
            self.pairs[m.away * n + m.home] += away;
        }
        let shrinkage: f64 = self.theta[..mu]
            .iter()
            .zip(&self.prior)
            .map(|(x, centre)| (x - centre).powi(2))
            .sum();
        let penalty = 0.5 * self.settings.ridge * shrinkage;
        let (mut value, mut magnitude) = (self.expected[mu] + penalty, self.expected[mu] + penalty);
        for (goals, x) in self.observed.iter().zip(&self.theta) {
            value -= goals * x;
            magnitude += (goals * x).abs();
        }
        Loss { value, magnitude }
    }

    fn update_gradient(&mut self) {
        for i in 0..self.gradient.len() {
            self.gradient[i] = self.expected[i] - self.observed[i];
        }
        for i in 0..2 * self.teams {
            self.gradient[i] += self.settings.ridge * (self.theta[i] - self.prior[i]);
        }
    }

    /// Fill the upper triangle of the Hessian from the rate totals.
    fn update_hessian(&mut self) {
        let (n, mu, gamma, size) = (
            self.teams,
            2 * self.teams,
            2 * self.teams + 1,
            2 * self.teams + 2,
        );
        self.hessian.fill(0.0);
        for team in 0..n {
            let attack = &mut self.hessian[team * size..(team + 1) * size];
            attack[team] = self.expected[team] + self.settings.ridge;
            for (cell, pair) in attack[n..mu].iter_mut().zip(&self.pairs[team * n..]) {
                *cell = -pair;
            }
            // Defence totals are stored negated.
            self.hessian[(n + team) * (size + 1)] = self.settings.ridge - self.expected[n + team];
        }
        for i in 0..2 * n {
            self.hessian[i * size + mu] = self.expected[i];
            self.hessian[i * size + gamma] = self.at_home[i];
        }
        self.hessian[mu * size + mu] = self.expected[mu];
        self.hessian[mu * size + gamma] = self.expected[gamma];
        self.hessian[gamma * size + gamma] = self.expected[gamma];
    }

    fn solve_rho(&mut self, history: &[Match]) {
        self.low_scores.clear();
        for i in 0..history.len() {
            let m = &history[i];
            if m.home_goals <= 1 && m.away_goals <= 1 {
                let (lam, nu) = self.rates(m.home, m.away);
                let c = tau_coefficient(m.home_goals as usize, m.away_goals as usize, lam, nu);
                self.low_scores.push((c, self.weights[i]));
            }
        }
        self.rho = best_rho(&self.low_scores);
    }

    /// Expected home and away goals before the low-score adjustment.
    fn rates(&self, home: usize, away: usize) -> (f64, f64) {
        let n = self.teams;
        let (mu, gamma) = (self.theta[2 * n], self.theta[2 * n + 1]);
        let log_home = mu + gamma + self.theta[home] - self.theta[n + away];
        let log_away = mu + self.theta[away] - self.theta[n + home];
        (log_home.exp(), log_away.exp())
    }

    /// Probabilities of a home win, draw and away win under the last fit.
    pub fn probabilities(&self, home: usize, away: usize) -> Result<[f64; 3], Error> {
        let (lam, nu) = self.rates(home, away);
        outcome_probabilities(lam, nu, self.rho)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Halve a match's weight for every half-life before the forecast day.
fn weight(played: i32, forecast: i32, half_life_days: f64) -> f64 {
    let age = f64::from(forecast) - f64::from(played);
    0.5_f64.powf(age / half_life_days)
}

/// Return c such that the Dixon-Coles adjustment is `tau = 1 + c * rho`.
fn tau_coefficient(home_goals: usize, away_goals: usize, lam: f64, nu: f64) -> f64 {
    match (home_goals, away_goals) {
        (0, 0) => -lam * nu,
        (0, 1) => lam,
        (1, 0) => nu,
        (1, 1) => -1.0,
        _ => 0.0,
    }
}

/// Maximise the sum of `w * ln(1 + c * rho)` over pairs (c, w), within the limits on rho.
///
/// The sum is concave, so its decreasing derivative is bisected. Where a term would become
/// non-positive inside the limits, the interval is narrowed to that open end, at which the
/// derivative is infinite and points back inside. Without low scores, rho is 0.
fn best_rho(terms: &[(f64, f64)]) -> f64 {
    let used = || terms.iter().filter(|(c, w)| *c != 0.0 && *w > 0.0);
    if used().next().is_none() {
        return 0.0;
    }
    let derivative = |rho: f64| used().map(|(c, w)| w * c / (1.0 + c * rho)).sum::<f64>();
    let largest = used().map(|t| t.0).fold(f64::NEG_INFINITY, f64::max);
    let smallest = used().map(|t| t.0).fold(f64::INFINITY, f64::min);

    // 1 + c * rho > 0 needs rho > -1 / largest and rho < -1 / smallest.
    let (mut low, mut high) = (-RHO_LIMIT, RHO_LIMIT);
    if largest * RHO_LIMIT >= 1.0 {
        low = -1.0 / largest;
    } else if derivative(low) <= 0.0 {
        return low;
    }
    if -smallest * RHO_LIMIT >= 1.0 {
        high = -1.0 / smallest;
    } else if derivative(high) >= 0.0 {
        return high;
    }
    while high - low > RHO_TOLERANCE {
        let middle = (low + high) / 2.0;
        if derivative(middle) > 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    (low + high) / 2.0
}

/// Poisson probabilities of 0 to `MAX_GOALS` goals.
fn goal_probabilities(rate: f64) -> [f64; MAX_GOALS + 1] {
    let mut result = [0.0; MAX_GOALS + 1];
    let mut term = (-rate).exp();
    for (goals, cell) in result.iter_mut().enumerate() {
        if goals > 0 {
            term *= rate / goals as f64;
        }
        *cell = term;
    }
    result
}

/// Sum the adjusted and renormalised score matrix into home win, draw and away win.
fn outcome_probabilities(lam: f64, nu: f64, rho: f64) -> Result<[f64; 3], Error> {
    let home = goal_probabilities(lam);
    let away = goal_probabilities(nu);
    let mut sums = [0.0; 3];
    for (x, p) in home.iter().enumerate() {
        for (y, q) in away.iter().enumerate() {
            let tau = 1.0 + tau_coefficient(x, y, lam, nu) * rho;
            if tau <= 0.0 {
                return Err(Error::Infeasible(format!(
                    "tau({x}, {y}) is {tau} for lam={lam}, nu={nu}, rho={rho}"
                )));
            }
            sums[if x > y { 0 } else { usize::from(x < y) + 1 }] += p * q * tau;
        }
    }
    let total: f64 = sums.iter().sum();
    if !(total > 0.0 && total.is_finite()) {
        return Err(Error::Convergence(format!(
            "rates {lam} and {nu} are too extreme to forecast"
        )));
    }
    Ok(sums.map(|sum| sum / total))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} is not within {tolerance} of {expected}"
        );
    }

    fn played(day: i32, teams: (usize, usize), goals: (u32, u32)) -> Match {
        Match {
            day,
            season: 2022,
            home: teams.0,
            away: teams.1,
            home_goals: goals.0,
            away_goals: goals.1,
        }
    }

    fn sample() -> Vec<Match> {
        vec![
            played(0, (0, 1), (2, 1)),
            played(3, (1, 2), (0, 0)),
            played(9, (2, 0), (1, 3)),
            played(12, (1, 0), (1, 1)),
            played(20, (0, 2), (4, 0)),
            played(25, (2, 1), (0, 1)),
        ]
    }

    const SETTINGS: Settings = Settings {
        half_life_days: 15.0,
        ridge: 0.7,
        promoted_shift: 0.3,
    };

    #[test]
    fn weight_halves_every_half_life() {
        close(weight(70, 100, 30.0), 0.5, 1e-15);
        close(weight(10, 100, 30.0), 0.125, 1e-15);
        assert_eq!(weight(i32::MIN, i32::MAX, 1.0), 0.0);
    }

    #[test]
    fn tau_by_hand() {
        // lam = 1.5, nu = 1.2, rho = -0.1
        for (x, y, tau) in [
            (0, 0, 1.18),
            (0, 1, 0.85),
            (1, 0, 0.88),
            (1, 1, 1.1),
            (2, 0, 1.0),
            (0, 2, 1.0),
        ] {
            close(1.0 - 0.1 * tau_coefficient(x, y, 1.5, 1.2), tau, 1e-15);
        }
    }

    #[test]
    fn rho_by_hand() {
        // 3 ln(1 - rho) + 2 ln(1 + 2 rho) has derivative zero at rho = 0.1.
        close(best_rho(&[(-1.0, 3.0), (2.0, 2.0), (0.0, 9.0)]), 0.1, 1e-12);
        assert_eq!(best_rho(&[(-1.0, 1.0)]), -0.2);
        assert_eq!(best_rho(&[(1.0, 1.0)]), 0.2);
        assert_eq!(best_rho(&[]), 0.0);
        assert_eq!(best_rho(&[(-1.0, 0.0)]), 0.0);
    }

    #[test]
    fn rho_interval_narrows_to_keep_tau_positive() {
        // Setting 10 / (1 - 10 rho) = 20 / (1 + rho) gives rho = 10 / 210.
        close(best_rho(&[(-10.0, 1.0), (1.0, 20.0)]), 10.0 / 210.0, 1e-12);
        close(best_rho(&[(10.0, 1.0), (-1.0, 20.0)]), -10.0 / 210.0, 1e-12);
    }

    #[test]
    fn outcomes_by_hand() {
        // P(draw) = exp(-2) * I0(2) for unit rates. With rho = 0.1, cells 0-0 and 1-1 each lose
        // 0.1 * exp(-2), and 1-0 and 0-1 each gain it.
        let moved = 0.1 * (-2.0_f64).exp();
        for (rho, moved) in [(0.0, 0.0), (0.1, moved)] {
            let [home, draw, away] = outcome_probabilities(1.0, 1.0, rho).unwrap();
            close(draw, 0.3085083225 - 2.0 * moved, 1e-10);
            close(home, (1.0 - 0.3085083225) / 2.0 + moved, 1e-10);
            close(away, home, 1e-15);
        }
    }

    #[test]
    fn outcomes_reject_non_positive_tau_and_extreme_rates() {
        assert!(matches!(
            outcome_probabilities(3.0, 2.0, 0.2),
            Err(Error::Infeasible(_))
        ));
        assert!(matches!(
            outcome_probabilities(1e4, 1.0, 0.0),
            Err(Error::Convergence(_))
        ));
    }

    #[test]
    fn weighted_means_when_strengths_are_fixed_at_zero() {
        // The first match is one half-life older: means (3 + 0) / 1.5 and (1 + 1) / 1.5.
        let history = [played(0, (1, 0), (0, 2)), played(30, (0, 1), (3, 1))];
        let settings = Settings {
            half_life_days: 30.0,
            ridge: 1e9,
            promoted_shift: 0.0,
        };
        let mut fitter = Fitter::new(2, settings);
        fitter.fit(&history, 60, &[false, false]).unwrap();
        // Weights are 1/4 and 1/2, in the ratio 1 to 2.
        let (lam, nu) = fitter.rates(0, 1);
        close(lam, 2.0, 1e-6);
        close(nu, 4.0 / 3.0, 1e-6);
    }

    /// The loss written out match by match from its definition, for `sample` on day 30.
    fn loss(theta: &[f64], promoted: usize) -> f64 {
        let mut total = 0.0;
        for m in sample() {
            let w = 0.5_f64.powf(f64::from(30 - m.day) / 15.0);
            let log_lam = theta[6] + theta[7] + theta[m.home] - theta[3 + m.away];
            let log_nu = theta[6] + theta[m.away] - theta[3 + m.home];
            total += w * (log_lam.exp() - f64::from(m.home_goals) * log_lam);
            total += w * (log_nu.exp() - f64::from(m.away_goals) * log_nu);
        }
        for (i, x) in theta[..6].iter().enumerate() {
            let centre = if i % 3 == promoted { -0.3 } else { 0.0 };
            total += 0.7 / 2.0 * (x - centre).powi(2);
        }
        total
    }

    #[test]
    fn loss_gradient_and_hessian_match_the_definition() {
        let history = sample();
        let mut fitter = Fitter::new(3, SETTINGS);
        fitter.fit(&history, 30, &[false, false, true]).unwrap();
        let theta = [0.2, -0.1, 0.3, 0.05, -0.2, 0.1, 0.15, 0.25];
        let step = 1e-5;
        let mut evaluate = |theta: &[f64]| {
            fitter.theta.copy_from_slice(theta);
            let value = fitter.evaluate(&history).value;
            fitter.update_gradient();
            fitter.update_hessian();
            (value, fitter.gradient.clone(), fitter.hessian.clone())
        };
        let (value, gradient, hessian) = evaluate(&theta);
        close(value, loss(&theta, 2), 1e-12);
        for i in 0..8 {
            let (mut up, mut down) = (theta, theta);
            up[i] += step;
            down[i] -= step;
            let slope = (loss(&up, 2) - loss(&down, 2)) / (2.0 * step);
            close(gradient[i], slope, 1e-7);
            let (above, below) = (evaluate(&up).1, evaluate(&down).1);
            for j in i..8 {
                close(
                    hessian[i * 8 + j],
                    (above[j] - below[j]) / (2.0 * step),
                    1e-7,
                );
            }
        }
    }

    #[test]
    fn fitted_rho_balances_the_weighted_low_scores() {
        let mut history = sample();
        history.push(played(26, (0, 1), (1, 0)));
        history.push(played(27, (1, 2), (0, 1)));
        history.push(played(4, (0, 2), (1, 1)));
        history.push(played(28, (2, 0), (0, 0)));
        history.push(played(29, (2, 1), (1, 0)));
        let mut fitter = Fitter::new(3, SETTINGS);
        fitter.fit(&history, 30, &[false; 3]).unwrap();
        let rho = fitter.rho;
        assert!(rho.abs() < 0.199, "{rho} is at its limit");
        // The derivative of the weighted sum of ln(tau), written out from the definition of tau.
        let mut total = 0.0;
        for m in &history {
            let (lam, nu) = fitter.rates(m.home, m.away);
            total += weight(m.day, 30, 15.0)
                * match (m.home_goals, m.away_goals) {
                    (0, 0) => -lam * nu / (1.0 - lam * nu * rho),
                    (0, 1) => lam / (1.0 + lam * rho),
                    (1, 0) => nu / (1.0 + nu * rho),
                    (1, 1) => -1.0 / (1.0 - rho),
                    _ => 0.0,
                };
        }
        close(total, 0.0, 1e-9);
    }

    #[test]
    fn warm_and_cold_starts_agree() {
        let history = sample();
        let mut warm = Fitter::new(3, SETTINGS);
        warm.fit(&history[..4], 15, &[true, false, false]).unwrap();
        warm.fit(&history, 30, &[false, false, true]).unwrap();
        let mut cold = Fitter::new(3, SETTINGS);
        cold.fit(&history, 30, &[false, false, true]).unwrap();
        for (a, b) in warm.theta.iter().zip(&cold.theta) {
            close(*a, *b, 1e-8);
        }
        assert!(warm.gradient.iter().all(|g| g.abs() <= 1e-8));
    }

    #[test]
    fn backtracking_handles_a_poor_start() {
        let settings = Settings {
            half_life_days: 200.0,
            ridge: 0.001,
            promoted_shift: 8.0,
        };
        let mut fitter = Fitter::new(3, settings);
        fitter.fit(&sample(), 30, &[false, true, false]).unwrap();
        assert!(fitter.gradient.iter().all(|g| g.abs() <= 1e-8));
    }

    /// Matches on successive days with pseudo-random scores averaging about e goals a side.
    fn high_scoring(seed: u32, teams: usize, days: i32) -> Vec<Match> {
        let mut state = seed;
        let mut random = |limit: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) % limit
        };
        (0..days)
            .map(|day| {
                let home = random(teams as u32) as usize;
                let away = (home + 1 + random(teams as u32 - 1) as usize) % teams;
                let mut goals = || random(6) + u32::from(random(100) < 22);
                played(day, (home, away), (goals(), goals()))
            })
            .collect()
    }

    #[test]
    fn converges_when_large_terms_cancel_in_the_loss() {
        // Near e goals a side, the expected goals and the goals term cancel, so the loss is close
        // to zero and its rounding error is large in comparison.
        let settings = Settings {
            half_life_days: 1000.0,
            ridge: 10.0,
            promoted_shift: 0.3,
        };
        let history = high_scoring(0, 20, 1450);
        let mut fitter = Fitter::new(20, settings);
        for day in 1360..=1450 {
            let result = fitter.fit(&history[..day as usize], day, &[false; 20]);
            assert_eq!(result, Ok(()));
            assert!(fitter.gradient.iter().all(|g| g.abs() <= 1e-8));
        }
    }

    #[test]
    fn team_without_matches_gets_its_prior() {
        let mut fitter = Fitter::new(5, SETTINGS);
        let promoted = [false, false, false, false, true];
        fitter.fit(&sample(), 30, &promoted).unwrap();
        for (team, centre) in [(3, 0.0), (4, -0.3)] {
            close(fitter.theta[team], centre, 1e-8);
            close(fitter.theta[5 + team], centre, 1e-8);
        }
    }

    #[test]
    fn fit_rejects_unusable_history() {
        let mut fitter = Fitter::new(3, SETTINGS);
        for (history, message) in [
            (sample(), "earlier than day 25"),
            (vec![], "at least one home goal"),
            (vec![played(1, (0, 1), (0, 2))], "at least one home goal"),
            (vec![played(1, (0, 1), (2, 0))], "at least one home goal"),
        ] {
            let error = fitter.fit(&history, 25, &[false; 3]).unwrap_err();
            assert_eq!(error.exit_code(), 3);
            assert!(error.to_string().contains(message), "{error}");
        }
    }
}
