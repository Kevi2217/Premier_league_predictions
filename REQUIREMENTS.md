# Requirements

Drafted by the manager on 2026-12-28, because `spec.md` holds only the workflow.
The user gave full autonomy to proceed. `spec.md` wins wherever the two conflict.
Written before any model score or betting result was computed.

## R1 Data
- R1.1 `data/raw/` is read-only. Seasons are identified from match dates, not file names.
- R1.2 Use 2020/21 to 2025/26. The partial 2026/27 file is validated but never modelled.
- R1.3 Validation fails loudly on: a missing or duplicated season, not 380 matches or 20 teams,
  duplicate fixtures, not 19 home and 19 away games per team, FTR disagreeing with goals,
  missing/non-integer/negative goals, bad dates, or missing/<=1 `AvgCH/AvgCD/AvgCA`.
  The partial season gets the row-level checks only.
- R1.4 Roles: burn-in 2020/21-2021/22; validation 2022/23-2023/24; test 2024/25-2025/26.

## R2 Model
- R2.1 Time-weighted Dixon-Coles, fitted in two stages.
  log(lam) = mu + gamma + att[home] - def[away];  log(nu) = mu + att[away] - def[home].
- R2.2 Stage 1 minimises, over (mu, gamma, att, def),
  sum_m w_m [lam - x log(lam) + nu - y log(nu)] + (ridge/2) sum_t [(att_t - a0_t)^2 + (def_t - a0_t)^2],
  w_m = 0.5 ** (days before forecast date / half_life_days). mu and gamma are unpenalised.
  The objective is strictly convex; converge to max |gradient| <= 1e-8.
- R2.3 a0_t = -promoted_shift if team t plays in the forecast season but did not play in the
  immediately preceding season, else 0. The set of teams in a season is public before it starts.
- R2.4 Stage 2 maximises the weighted sum of log tau(x, y; lam, nu, rho) over rho in [-0.2, 0.2],
  with stage-1 rates fixed and every tau positive (narrow the interval if needed).
  tau: (0,0) 1-lam*nu*rho; (0,1) 1+lam*rho; (1,0) 1+nu*rho; (1,1) 1-rho; else 1.
- R2.5 Outcome probabilities come from the tau-adjusted score matrix for 0..15 goals, renormalised.
- R2.6 Walk-forward: for each match date, fit once on matches with date strictly earlier.
  Same-day matches are never used. Odds are never a model input.

## R3 Evaluation
- R3.1 Primary metric: mean log loss of H/D/A. Also multiclass Brier (sum over 3 outcomes) and RPS.
- R3.2 Baselines: outcome frequencies of all earlier matches; market probabilities from average
  closing odds, normalised by dividing by their sum.
- R3.3 Validation grid: half_life_days {120, 240, 365, 730} x ridge {1, 3, 10} x promoted_shift
  {0, 0.15, 0.3}. Choose the lowest log loss over both validation seasons pooled. If the winner is
  on the edge of half-life or ridge, extend that axis (at most twice), and record it.
- R3.4 Model minus baseline log loss: 95% interval from a paired bootstrap over match dates,
  10,000 resamples, fixed seed. Report calibration in ten probability bins.

## R4 Betting simulation
- R4.1 At most one bet per match: the outcome with the largest expected value p*odds - 1 at average
  closing odds, if above 0.05. One-unit flat stake. The rule is set here in advance, not tuned.
- R4.2 Report bets, staked, profit, ROI with bootstrap interval over dates, hit rate, mean odds,
  maximum drawdown; per season and pooled. Compare with betting on every home/draw/away.
- R4.3 State that average closing odds may not have been obtainable.

## R5 Lock
- R5.1 `config.toml` holds every setting. FROZEN.json holds the settings and the SHA-256 of a
  canonical JSON form of the config. Any code path that scores or bets on test matches must
  refuse to run unless FROZEN.json exists and matches.

## R6 Engineering
- R6.1 Package `plpred` in `src/`, Python >= 3.12, runtime dependencies numpy and scipy only.
  pytest, ruff check, ruff format, and mypy (strict) must pass.
- R6.2 CLI: `python -m plpred validate-data | tune | validation | freeze | test | benchmark | all`.
  Outputs go to `results/`. `all` reproduces everything without re-tuning the frozen config.
- R6.3 Tests cover formulas against hand-worked values, gradient against finite differences,
  parameter recovery on simulated data, leakage (altering same-day and future matches changes no
  forecast), the lock, and betting arithmetic.

## R7 Python optimisation
- R7.1 Profile first and record it. Report before/after timings on the validation walk-forward.
- R7.2 Keep a simple reference implementation for tests. Optimised probabilities agree within 1e-7.

## R8 Rust engine
- R8.1 `rust/`: a standard-library-only command-line program doing the same walk-forward forecast from a
  neutral input file written by Python. rustfmt and clippy (`-D warnings`) clean, with unit tests.
- R8.2 Agreement with Python on all validation matches: maximum absolute probability difference
  <= 1e-7. Validation data only, as `spec.md` requires.
- R8.3 Benchmark median of repeated runs, single-threaded both sides. No speed target; report as found.

## R10 Prediction command (requested by the user after the test run)
- R10.1 `predict HOME AWAY [--date]` forecasts one fixture with the frozen settings and reference model,
  from strictly earlier matches. This is the one exception to R1.2: it also trains on 2026/27.
- R10.2 It prints to the terminal only, and never scores or bets on 2026/27 matches.

## R9 README
- Purpose, data, method, how to reproduce, validation and test results against baselines, betting
  result, benchmark, limitations. Every number must match a file in `results/`.
