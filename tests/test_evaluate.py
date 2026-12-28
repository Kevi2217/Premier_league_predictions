import json
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from math import log
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from plpred import evaluate as module
from plpred.config import Config, LockError, write_frozen
from plpred.data import (
    BURN_IN_SEASONS,
    MODEL_SEASONS,
    TEST_SEASONS,
    VALIDATION_SEASONS,
    Match,
)
from plpred.evaluate import (
    describe_tuning,
    evaluate,
    outcomes_of,
    parallel_map,
    score_setting,
    search,
    tune,
)
from plpred.fast import fast_walk_forward
from plpred.forecast import walk_forward
from plpred.metrics import calibration, compare_losses, log_loss, market_probabilities
from plpred.model import InfeasibleSettingsError, Settings
from plpred.validate import load_matches

EARLY = BURN_IN_SEASONS + VALIDATION_SEASONS
CONFIG = Config(
    half_life_days=365,
    ridge=3,
    promoted_shift=0.15,
    bet_threshold=0.05,
    bootstrap_resamples=50,
    seed=7,
    burn_in_seasons=BURN_IN_SEASONS,
    validation_seasons=VALIDATION_SEASONS,
    test_seasons=TEST_SEASONS,
)


def serial_map(function: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
    return [function(item) for item in items]


@pytest.fixture
def matches(raw_dir: Path) -> list[Match]:
    """Six seasons with random scores and odds. Each year a new club replaces Team 00."""
    rng = np.random.default_rng(3)

    def club(name: str, season: str) -> str:
        return f"New in {season}" if name == "Team 00" else name

    return [
        replace(
            match,
            home=club(match.home, match.season),
            away=club(match.away, match.season),
            home_goals=int(rng.poisson(1.6)),
            away_goals=int(rng.poisson(1.2)),
            odds_home=round(rng.uniform(1.5, 4), 2),
            odds_away=round(rng.uniform(1.5, 4), 2),
        )
        for match in load_matches(raw_dir)
    ]


def bowl(half_life: float, ridge: float) -> Callable[[Sequence[Settings]], list[float]]:
    """A loss with its minimum at the given point and promoted shift 0.15."""

    def score(settings: Sequence[Settings]) -> list[float]:
        return [
            log(s.half_life_days / half_life) ** 2
            + log(s.ridge / ridge) ** 2
            + (s.promoted_shift - 0.15) ** 2
            for s in settings
        ]

    return score


def test_grid_is_the_required_one() -> None:
    assert module.HALF_LIVES == (120, 240, 365, 730)
    assert module.RIDGES == (1, 3, 10)
    assert module.PROMOTED_SHIFTS == (0, 0.15, 0.3)


def test_interior_winner_needs_no_extension() -> None:
    result = search(bowl(240, 3))
    assert result.winner == Settings(240, 3, 0.15)
    assert len(result.scores) == 36
    assert (result.half_life_extensions, result.ridge_extensions) == ((), ())
    assert describe_tuning(result)["winner_on_edge"] == []


@pytest.mark.parametrize(
    ("optimum", "half_lives", "ridges", "winner"),
    [
        ((1500, 3), (1460,), (), (1460, 3)),
        ((1e9, 3), (1460, 2920), (), (2920, 3)),
        ((1, 3), (60, 30), (), (30, 3)),
        ((240, 25), (), (30,), (240, 30)),
        ((240, 1e9), (), (30, 90), (240, 90)),
        ((240, 1e-9), (), (1 / 3, 1 / 9), (240, 1 / 9)),
        ((1e9, 1e9), (1460, 2920), (30, 90), (2920, 90)),
    ],
)
def test_edge_winner_extends_its_axis_at_most_twice(
    optimum: tuple[float, float],
    half_lives: tuple[float, ...],
    ridges: tuple[float, ...],
    winner: tuple[float, float],
) -> None:
    asked: list[Settings] = []

    def score(settings: Sequence[Settings]) -> list[float]:
        asked.extend(settings)
        return bowl(*optimum)(settings)

    result = search(score)
    # A last extension that did not win still counts, because it was needed to leave the edge.
    assert result.half_life_extensions[: len(half_lives)] == pytest.approx(half_lives)
    assert result.ridge_extensions[: len(ridges)] == pytest.approx(ridges)
    assert max(len(result.half_life_extensions), len(result.ridge_extensions)) <= 2
    assert (result.winner.half_life_days, result.winner.ridge) == pytest.approx(winner)
    assert len(asked) == len(set(asked)) == len(result.scores)
    size = (4 + len(result.half_life_extensions)) * (3 + len(result.ridge_extensions)) * 3
    assert len(asked) == size


def test_exact_ties_prefer_stronger_ridge_then_longer_half_life(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "MAX_EXTENSIONS", 0)
    assert search(lambda settings: [1.0] * len(settings)).winner == Settings(730, 10, 0)
    tied = {(730.0, 1.0): 1.0, (120.0, 3.0): 1.0}
    result = search(lambda s: [tied.get((x.half_life_days, x.ridge), 2.0) for x in s])
    assert result.winner == Settings(120, 3, 0)


def test_infeasible_settings_are_recorded_but_never_chosen() -> None:
    def score(settings: Sequence[Settings]) -> list[float | None]:
        losses = bowl(240, 3)(settings)
        return [
            None if s.half_life_days == 240 else loss
            for s, loss in zip(settings, losses, strict=True)
        ]

    result = search(score)
    assert result.winner == Settings(365, 3, 0.15)
    assert result.scores[Settings(240, 3, 0.15)] is None
    assert describe_tuning(result)["settings_infeasible"] == 9
    with pytest.raises(ValueError, match="no setting"):
        search(lambda settings: [None] * len(settings))


def test_only_infeasible_settings_errors_are_caught(
    monkeypatch: pytest.MonkeyPatch, matches: list[Match]
) -> None:
    def fail_with(error: Exception) -> None:
        def fail(*_: object) -> None:
            raise error

        monkeypatch.setattr(module, "fast_walk_forward", fail)

    fail_with(InfeasibleSettingsError("tau"))
    assert score_setting(matches, Settings(240, 3, 0)) is None
    fail_with(ValueError("tau"))
    with pytest.raises(ValueError, match="tau"):
        score_setting(matches, Settings(240, 3, 0))


def test_score_setting_pools_both_validation_seasons(matches: list[Match]) -> None:
    settings = Settings(240, 3, 0.15)
    losses = []
    for f in fast_walk_forward(matches, VALIDATION_SEASONS, settings):
        goals = f.match.home_goals - f.match.away_goals
        losses.append(-log(f.p_home if goals > 0 else f.p_away if goals < 0 else f.p_draw))
    assert len(losses) == 760
    assert score_setting(matches, settings) == pytest.approx(sum(losses) / 760, rel=1e-13)


def test_tuning_uses_the_fast_model_and_evaluation_the_reference(
    monkeypatch: pytest.MonkeyPatch, matches: list[Match], tmp_path: Path
) -> None:
    """The frozen results come from the reference, so its forecasts must be kept bit for bit."""

    def refuse(*_: object) -> None:
        raise AssertionError("the wrong model was used")

    monkeypatch.setattr(module, "parallel_map", serial_map)
    with monkeypatch.context() as patch:
        patch.setattr(module, "walk_forward", refuse)
        assert score_setting(matches, Settings(365, 3, 0.15)) is not None
    monkeypatch.setattr(module, "fast_walk_forward", refuse)
    _, forecasts = evaluate(matches, ["2022/23"], CONFIG, tmp_path / "absent.json")
    assert forecasts == walk_forward(matches, ["2022/23"], Settings(365, 3, 0.15))


def test_tune_never_passes_on_a_test_match(
    monkeypatch: pytest.MonkeyPatch, matches: list[Match]
) -> None:
    seen: list[set[str]] = []

    def spy(history: Sequence[Match], settings: Settings) -> float:
        seen.append({match.season for match in history})
        return bowl(240, 3)([settings])[0]

    monkeypatch.setattr(module, "score_setting", spy)
    monkeypatch.setattr(module, "parallel_map", serial_map)
    assert tune(matches).winner == Settings(240, 3, 0.15)
    assert seen == [set(EARLY)] * 36


def test_outcomes() -> None:
    base = Match("2022/23", np.datetime64("2022-08-06").item(), "A", "B", 1, 0, 2.0, 3.0, 4.0)
    drawn, lost = replace(base, away_goals=1), replace(base, away_goals=2)
    assert outcomes_of([base, drawn, lost]).tolist() == [0, 1, 2]


def test_parallel_map_keeps_order_and_limits_blas_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "5")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    names = ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NOT_SET_ANYWHERE"]
    assert parallel_map(os.getenv, names) == ["1", "1", None]
    assert os.environ["OMP_NUM_THREADS"] == "5"
    assert "OPENBLAS_NUM_THREADS" not in os.environ


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch, matches: list[Match], tmp_path: Path) -> dict[str, Any]:
    monkeypatch.setattr(module, "parallel_map", serial_map)
    result, forecasts = evaluate(matches, VALIDATION_SEASONS, CONFIG, tmp_path / "absent.json")
    keys = [(f.match.date, f.match.home) for f in forecasts]
    assert keys == sorted(keys)
    assert len(keys) == 760
    loaded = json.loads(json.dumps(result, allow_nan=False))
    assert isinstance(loaded, dict)
    return loaded


def test_report_is_complete_and_consistent(report: dict[str, Any], matches: list[Match]) -> None:
    periods = [*VALIDATION_SEASONS, "pooled"]
    assert report["matches"] == {"2022/23": 380, "2023/24": 380, "pooled": 760}
    assert report["config_sha256"] == CONFIG.sha256()
    for period in periods:
        scores = report["scores"][period]
        assert list(scores) == ["model", "frequency", "market"]
        for name in ("frequency", "market"):
            difference = report["log_loss_differences"][period][f"model_minus_{name}"]
            assert difference["low"] < difference["value"] < difference["high"]
            assert difference["value"] == pytest.approx(
                scores["model"]["log_loss"] - scores[name]["log_loss"]
            )
    assert report["scores"]["pooled"]["model"]["log_loss"] == pytest.approx(
        score_setting(matches, Settings(365, 3, 0.15))
    )
    assert sum(b["count"] for b in report["calibration"]) == 3 * 760
    strategies = report["betting"]["strategies"]
    assert list(strategies) == ["model", "always_home", "always_draw", "always_away"]
    assert all(sorted(summary) == sorted(periods) for summary in strategies.values())
    assert "may not have been obtainable" in report["betting"]["note"]


def test_report_uses_model_forecasts_true_dates_and_configured_seed(
    monkeypatch: pytest.MonkeyPatch, matches: list[Match], tmp_path: Path
) -> None:
    monkeypatch.setattr(module, "parallel_map", serial_map)
    report: Any
    report, forecasts = evaluate(matches, VALIDATION_SEASONS, CONFIG, tmp_path / "absent.json")
    played = [f.match for f in forecasts]
    outcomes = outcomes_of(played)
    model = np.array([(f.p_home, f.p_draw, f.p_away) for f in forecasts])
    odds = np.array([(m.odds_home, m.odds_draw, m.odds_away) for m in played])
    assert report["calibration"] == [asdict(b) for b in calibration(model, outcomes)]
    expected = compare_losses(
        log_loss(model, outcomes),
        log_loss(market_probabilities(odds), outcomes),
        np.array([m.date for m in played], dtype="datetime64[D]"),
        resamples=50,
        seed=7,
    )
    assert report["log_loss_differences"]["pooled"]["model_minus_market"] == asdict(expected)


def test_baselines_in_report(report: dict[str, Any], matches: list[Match]) -> None:
    played = [m for m in matches if m.season == "2022/23"]
    market, frequency = [], []
    for m in played:
        side = 0 if m.home_goals > m.away_goals else 2 if m.home_goals < m.away_goals else 1
        inverse = [1 / m.odds_home, 1 / m.odds_draw, 1 / m.odds_away]
        market.append(-log(inverse[side] / sum(inverse)))
        earlier = outcomes_of([other for other in matches if other.date < m.date]).tolist()
        frequency.append(-log(earlier.count(side) / len(earlier)))
    scores = report["scores"]["2022/23"]
    assert scores["market"]["log_loss"] == pytest.approx(sum(market) / 380)
    assert scores["frequency"]["log_loss"] == pytest.approx(sum(frequency) / 380)


def test_validation_ignores_test_matches(
    monkeypatch: pytest.MonkeyPatch, matches: list[Match], tmp_path: Path
) -> None:
    received: set[str] = set()

    def spy(history: Sequence[Match], seasons: Sequence[str], settings: Settings) -> Any:
        received.update(match.season for match in history)
        return walk_forward(history, seasons, settings)

    monkeypatch.setattr(module, "parallel_map", serial_map)
    monkeypatch.setattr(module, "walk_forward", spy)
    everything = evaluate(matches, VALIDATION_SEASONS, CONFIG, tmp_path / "absent.json")
    early = [match for match in matches if match.season in EARLY]
    assert evaluate(early, VALIDATION_SEASONS, CONFIG, tmp_path / "absent.json") == everything
    assert received == set(EARLY)


def test_evaluate_itself_checks_the_lock(
    monkeypatch: pytest.MonkeyPatch, matches: list[Match], tmp_path: Path
) -> None:
    lock = tmp_path / "FROZEN.json"
    calls: list[str] = []

    def spy(function: Callable[[Any], Any], items: Sequence[str]) -> list[Any]:
        calls.extend(items)
        return serial_map(function, items)

    monkeypatch.setattr(module, "parallel_map", spy)
    with pytest.raises(LockError):
        evaluate(matches, ["2023/24", "2024/25"], CONFIG, lock)
    write_frozen(replace(CONFIG, ridge=1), lock)
    with pytest.raises(LockError):
        evaluate(matches, TEST_SEASONS, CONFIG, lock)
    assert calls == []
    lock.unlink()
    write_frozen(CONFIG, lock)
    report, _ = evaluate(matches, TEST_SEASONS, CONFIG, lock)
    assert report["matches"] == {"2024/25": 380, "2025/26": 380, "pooled": 760}
    assert set(MODEL_SEASONS) == {match.season for match in matches}


def test_configured_threshold_decides_the_bets(
    monkeypatch: pytest.MonkeyPatch, matches: list[Match], tmp_path: Path
) -> None:
    monkeypatch.setattr(module, "parallel_map", serial_map)
    config = replace(CONFIG, bet_threshold=0.4)
    report: Any
    report, forecasts = evaluate(matches, ["2022/23"], config, tmp_path / "absent.json")
    best = [
        max(
            f.p_home * f.match.odds_home,
            f.p_draw * f.match.odds_draw,
            f.p_away * f.match.odds_away,
        )
        for f in forecasts
    ]
    expected = sum(value > 1.4 for value in best)
    assert 0 < expected < sum(value > 1 for value in best)
    assert report["betting"]["strategies"]["model"]["pooled"]["bets"] == expected
