# Premier League match forecasts

This project forecasts home win, draw and away win probabilities for English Premier League
matches from the results of earlier matches. It then tests whether those forecasts are good enough
to beat bookmakers.

**They are not.** On two held-out seasons, 2024/25 and 2025/26 (760 matches):

- The model was clearly better than always forecasting the historical share of home wins, draws and
  away wins: log loss 1.003 against 1.083. Log loss measures how far the
  forecast probabilities were from what happened, and lower is better.
- It was worse than the probabilities implied by bookmakers' closing odds, at 0.989.
- Betting where the model saw value lost 54.8 units on 527 one-unit bets, a return of
  −10.4%. The 95% interval, −27.2% to +7.2%, is wide and includes zero, so the
  exact size of the loss is uncertain. Nothing here suggests a profitable strategy.

## Data

`data/raw/` holds one CSV file per season with dates, teams, goals and average closing odds. The
files use the football-data.co.uk column format.

| Season | Matches | First match | Last match | Role |
|---|--:|---|---|---|
| 2020/21 | 380 | 2020-09-12 | 2021-05-23 | First training data |
| 2021/22 | 380 | 2021-08-13 | 2022-05-22 | First training data |
| 2022/23 | 380 | 2022-08-05 | 2023-05-28 | Validation |
| 2023/24 | 380 | 2023-08-11 | 2024-05-19 | Validation |
| 2024/25 | 380 | 2024-08-16 | 2025-05-25 | Test |
| 2025/26 | 380 | 2025-08-15 | 2026-05-24 | Test |
| 2026/27 | 160 | 2026-08-21 | 2026-12-21 | In progress: used only by `predict`, never scored |

Seasons are identified from match dates, not file names. Before use, the files are checked for
missing or duplicate matches, scores that disagree with the recorded result, bad dates and
implausible odds.

## Method

The model is a time-weighted version of Dixon and Coles (1997).

- **Goals:** each club has an attack and a defence strength, and there is a common home advantage.
  Together these give the expected goals of each side. Actual goals are assumed to vary around that
  by a Poisson distribution, the usual model for counts.
- **Low scores:** a correction adjusts the probabilities of 0-0, 1-0, 0-1 and 1-1.
- **Recent matches count more:** a match loses half its weight every 240 days.
- **Caution:** strengths are pulled towards the average, and those of newly promoted clubs towards a
  below-average value. Which clubs were promoted is known from the season's fixture list.
- **Walk-forward:** the model is refitted for every match date using strictly earlier dates only.
  Matches on the same day are never used, and odds are never an input.

There are two baselines. *Outcome frequencies* are the shares of each result in all earlier matches.
*Bookmakers* are the average closing odds, converted to probabilities that sum to 1.

Forecasts are scored by log loss (the main measure), the Brier score and the ranked probability score
(RPS). Lower is better for all three. The 95% intervals come from resampling match dates
10,000 times.

## Results

### Test seasons

| Season | Forecast | Log loss | Brier | RPS |
|---|---|--:|--:|--:|
| 2024/25 | Model | 0.976 | 0.582 | 0.200 |
|  | Outcome frequencies | 1.080 | 0.655 | 0.235 |
|  | Bookmakers | 0.967 | 0.575 | 0.196 |
| 2025/26 | Model | 1.031 | 0.620 | 0.210 |
|  | Outcome frequencies | 1.085 | 0.657 | 0.228 |
|  | Bookmakers | 1.012 | 0.608 | 0.204 |
| Both | Model | 1.003 | 0.601 | 0.205 |
|  | Outcome frequencies | 1.083 | 0.656 | 0.231 |
|  | Bookmakers | 0.989 | 0.591 | 0.200 |

Differences in log loss, with 95% intervals. Negative values favour the model.

| Season | Model minus frequencies | Model minus bookmakers |
|---|--:|--:|
| 2024/25 | −0.104 (−0.137 to −0.070) | +0.009 (−0.007 to +0.027) |
| 2025/26 | −0.055 (−0.086 to −0.023) | +0.019 (+0.003 to +0.035) |
| Both | −0.079 (−0.103 to −0.056) | +0.014 (+0.002 to +0.026) |

The model beat outcome frequencies in both seasons. Over both seasons it was worse than the
bookmakers. In 2024/25 alone the gap to the bookmakers was small enough that its interval includes
zero.

When the model gave an outcome a certain probability, it happened about that often, apart from
differences small enough to be chance. This table pools all three outcomes of every match.

| Forecast probability | Forecasts | Mean forecast | Observed frequency |
|---|--:|--:|--:|
| 0.0 to 0.1 | 33 | 0.074 | 0.061 |
| 0.1 to 0.2 | 264 | 0.162 | 0.140 |
| 0.2 to 0.3 | 952 | 0.247 | 0.265 |
| 0.3 to 0.4 | 377 | 0.346 | 0.350 |
| 0.4 to 0.5 | 301 | 0.448 | 0.402 |
| 0.5 to 0.6 | 187 | 0.545 | 0.567 |
| 0.6 to 0.7 | 115 | 0.638 | 0.591 |
| 0.7 to 0.8 | 40 | 0.739 | 0.800 |
| 0.8 to 0.9 | 11 | 0.842 | 0.909 |
| 0.9 to 1.0 | 0 | – | – |

### Validation seasons

These seasons were used to choose the settings, so the model's scores here may be slightly flattering.

| Season | Forecast | Log loss | Brier | RPS |
|---|---|--:|--:|--:|
| 2022/23 | Model | 0.994 | 0.593 | 0.208 |
|  | Outcome frequencies | 1.060 | 0.641 | 0.232 |
|  | Bookmakers | 0.962 | 0.571 | 0.197 |
| 2023/24 | Model | 0.927 | 0.546 | 0.189 |
|  | Outcome frequencies | 1.055 | 0.638 | 0.234 |
|  | Bookmakers | 0.901 | 0.527 | 0.181 |
| Both | Model | 0.961 | 0.569 | 0.199 |
|  | Outcome frequencies | 1.058 | 0.639 | 0.233 |
|  | Bookmakers | 0.931 | 0.549 | 0.189 |

| Season | Model minus frequencies | Model minus bookmakers |
|---|--:|--:|
| 2022/23 | −0.066 (−0.106 to −0.028) | +0.032 (+0.017 to +0.046) |
| 2023/24 | −0.128 (−0.167 to −0.087) | +0.027 (+0.008 to +0.045) |
| Both | −0.097 (−0.126 to −0.069) | +0.029 (+0.017 to +0.041) |

## Betting simulation

For each match, the rule backs the outcome with the highest expected value at average closing odds,
if that value is above 5%. Every stake is one unit. The rule was fixed before any results were
computed. Brackets show 95% intervals. Drawdown is the largest fall from a previous high.

### Test seasons

| Strategy | Season | Bets | Profit (units) | Return per unit staked | Bets won | Mean odds | Largest drawdown (units) |
|---|---|--:|--:|--:|--:|--:|--:|
| Model, expected value above 5% | 2024/25 | 272 | +14.0 | +5.1% (−21.0% to +32.4%) | 28.3% | 4.99 | 26.4 |
| Model, expected value above 5% | 2025/26 | 255 | −68.8 | −27.0% (−46.9% to −5.3%) | 19.2% | 4.87 | 68.8 |
| Model, expected value above 5% | Both | 527 | −54.8 | −10.4% (−27.2% to +7.2%) | 23.9% | 4.93 | 85.0 |
| Always home | Both | 760 | −98.1 | −12.9% (−21.6% to −4.3%) | 41.7% | 2.75 | 101.6 |
| Always draw | Both | 760 | +21.0 | +2.8% (−9.6% to +15.1%) | 25.9% | 4.15 | 72.2 |
| Always away | Both | 760 | −30.3 | −4.0% (−16.5% to +9.1%) | 32.4% | 4.23 | 62.5 |

The model made a small profit in 2024/25 and a large loss in 2025/26. The only strategy with a
positive return over both seasons was backing every draw, and its interval includes zero.

### Validation seasons

| Strategy | Season | Bets | Profit (units) | Return per unit staked | Bets won | Mean odds | Largest drawdown (units) |
|---|---|--:|--:|--:|--:|--:|--:|
| Model, expected value above 5% | 2022/23 | 281 | −33.8 | −12.0% (−32.3% to +10.6%) | 25.3% | 4.84 | 34.7 |
| Model, expected value above 5% | 2023/24 | 301 | −49.1 | −16.3% (−38.6% to +9.1%) | 23.9% | 5.43 | 60.0 |
| Model, expected value above 5% | Both | 582 | −82.9 | −14.2% (−29.7% to +2.5%) | 24.6% | 5.15 | 83.8 |
| Always home | Both | 760 | +10.0 | +1.3% (−8.2% to +10.8%) | 47.2% | 2.93 | 33.0 |
| Always draw | Both | 760 | −69.5 | −9.1% (−22.5% to +4.4%) | 22.2% | 4.40 | 93.7 |
| Always away | Both | 760 | −104.2 | −13.7% (−26.5% to −0.1%) | 30.5% | 4.67 | 113.6 |

The rule had already lost 82.9 units on validation. It was kept unchanged because it had been fixed
in advance.

## How the test seasons were protected

1. The metrics, baselines, tuning grid and betting rule were written down in `REQUIREMENTS.md` first.
2. Settings were chosen on the validation seasons only, from 48 combinations.
3. The chosen settings were frozen in `FROZEN.json` with a hash, and committed. The code refuses to
   evaluate test seasons unless that file matches `config.toml`.
4. The test was then run once. A separate program that shares no code with this package recomputed
   the reported scores and betting results from the raw files, and they agreed. That program is not
   included in the repository.

One qualification: before the settings were frozen, the initial data check displayed the first and
last row of every file, including the test seasons, and the range of the bookmakers' margin in each
season. No test scores or returns were calculated then.

## Limitations

- **Odds:** average closing odds may not have been obtainable. Real returns could differ.
- **Few seasons:** two test seasons are not many, and the betting intervals are wide.
- **Tuning edge:** the adjustment for promoted clubs was best at 0.3, the highest value tried. The
  rules did not allow a wider search, so a larger value might work better.
- **Inputs:** the model knows only results. It ignores injuries, line-ups, transfers and expected
  goals.
- **Requirements:** this project was built by AI agents. The original brief, `spec.md`, described only
  how to work, so the managing agent wrote the detailed requirements itself. `DECISIONS.md` lists
  its assumptions and choices.

## Benchmark

Time to forecast all 760 validation matches, refitting for each match date. Every version ran 15
times on one thread of an AMD Ryzen 7 8845HS under Windows.

| Version | Median | Range | Speed-up over reference |
|---|--:|--:|--:|
| Reference Python | 1.692 s | 1.683 to 1.760 s | 1 |
| Optimised Python | 0.081 s | 0.078 to 0.084 s | 21 |
| Rust | 0.015 s | 0.014 to 0.016 s | 116 |

- **Same forecasts:** no probability from either faster version differs from the reference by more
  than 0.00000000005.
- **Not only a language comparison:** both faster versions start each fit from the previous one and
  avoid the reference's large matrices. The Rust speed-up therefore mixes a better algorithm with a
  faster language. Rust was 5.5 times faster than the optimised Python.
- **What is timed:** the forecasts themselves, not loading the CSV files. The Rust figure also leaves
  out starting the program and reading and writing its files.
- **Where each is used:** the reference produced the validation and test results. The optimised
  Python runs the tuning. Rust is used for comparison only.

The figures are in `results/benchmark.json`, and the profile that guided the optimisation is in
`results/profile.json`.

## Predicting a match

After the installation steps in the next section:

```
python -m plpred predict Arsenal "Man United" --date 2027-01-02
```

The home club comes first. The command prints the probability of each result, the odds that would be
fair at that probability, the expected goals and the most likely score. Without `--date` it uses
today. The two clubs need not have a real fixture on that date.

- **Club names** are those in the data, such as `Man City` and `Nott'm Forest`; upper and lower case
  do not matter. A name that is not found prints the list of clubs.
- **Newer results** come from the season's CSV file in `data/raw/`. Replace that file with a newer
  download to update the forecasts. The last line of the output shows the latest result used.
- **New seasons:** 2027/28 and later need a code change, because the list of seasons is fixed.
- **Accuracy:** these are the same frozen settings as in the test, so the same caution applies: the
  bookmakers' odds were better forecasts.

## Reproducing the results

You need Python 3.12 or later. The tests and the benchmark also need Rust 1.85 or later. Run everything from the
repository root:

```
python -m venv .venv
.venv/Scripts/activate            # PowerShell; on Linux or macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m plpred all
```

`all` checks the data, repeats the tuning, and evaluates the validation and test seasons with the
frozen settings. It writes to `results/`. This runs the test again, but the settings are locked, so
it reproduces the frozen result, apart from possible rounding differences on other systems. Each step can also be run on its own:

| Command | Purpose |
|---|---|
| `python -m plpred validate-data` | Check the raw files |
| `python -m plpred tune` | Search the settings on the validation seasons |
| `python -m plpred validation` | Evaluate the validation seasons |
| `python -m plpred freeze` | Lock the tuned settings |
| `python -m plpred test` | Evaluate the test seasons, if the lock matches |
| `python -m plpred predict HOME AWAY` | Forecast one match. Not part of `all` |
| `python -m plpred benchmark` | Time the three versions. Needs the Rust build; not part of `all` |

To run the checks, build the Rust program first, because the tests compare it with Python:

```
cargo build --release --manifest-path rust/Cargo.toml
cargo test --manifest-path rust/Cargo.toml
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m mypy
```

## Layout

| Path | Contents |
|---|---|
| `src/plpred/` | Python package: data checks, model, scoring, betting and commands |
| `rust/` | The same forecasts as a Rust program, used for validation seasons only |
| `tests/` | Python tests |
| `scripts/` | The profiling script behind `results/profile.json` |
| `results/` | Generated results. Every figure in the tables above comes from here |
| `config.toml`, `FROZEN.json` | The settings, and the lock on them |
| `spec.md`, `REQUIREMENTS.md`, `DECISIONS.md`, `PROGRESS.md` | What was required, decided and done |
