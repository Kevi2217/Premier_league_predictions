import math
import subprocess
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from conftest import RAW_DIR
from plpred import rust_engine
from plpred.data import BURN_IN_SEASONS, TEST_SEASONS, VALIDATION_SEASONS, Match
from plpred.forecast import Forecast, walk_forward
from plpred.model import InfeasibleSettingsError, Settings
from plpred.rust_engine import (
    ENGINE_PATH,
    EngineError,
    encode_input,
    rust_walk_forward,
    time_walk_forward,
)
from plpred.validate import load_matches

TOLERANCE = 1e-7
SETTINGS = Settings(half_life_days=200, ridge=2, promoted_shift=0.3)


def make_league(seed: int) -> list[Match]:
    """A double round robin of six clubs a season, one round a week, with clubs coming and going."""
    rng = np.random.default_rng(seed)
    seasons = {2020: "ABCDEF", 2021: "ABCDGH", 2022: "ABCGEI", 2023: "ABCGHF"}
    matches = []
    for year, clubs in seasons.items():
        rounds = []
        for turn in range(5):
            order = [clubs[0], *np.roll(list(clubs[1:]), turn).tolist()]
            rounds.append([(order[i], order[5 - i]) for i in range(3)])
        rounds += [[(away, home) for home, away in pairs] for pairs in rounds]
        for week, pairs in enumerate(rounds):
            day = date(year, 8, 6) + timedelta(weeks=week)
            for home, away in pairs:
                goals = int(rng.poisson(1.6)), int(rng.poisson(1.2))
                label = f"{year}/{year - 1999}"
                matches.append(Match(label, day, home, away, *goals, 2.0, 3.5, 4.0))
    return matches


def largest_difference(first: Sequence[Forecast], second: Sequence[Forecast]) -> float:
    assert [f.match for f in first] == [f.match for f in second]
    return max(
        abs(a - b)
        for f, g in zip(first, second, strict=True)
        for a, b in zip((f.p_home, f.p_draw, f.p_away), (g.p_home, g.p_draw, g.p_away), strict=True)
    )


@pytest.mark.parametrize("seed", [0, 1, 3])  # some of these settings are infeasible for 2
@pytest.mark.parametrize(
    "settings", [SETTINGS, Settings(60, 3, 0.0), Settings(1000, 10, 0.5)], ids=str
)
def test_agrees_on_synthetic_leagues(seed: int, settings: Settings) -> None:
    matches = make_league(seed)
    rust = rust_walk_forward(matches[::-1], VALIDATION_SEASONS, settings)
    assert len(rust) == 60
    python = walk_forward(matches, VALIDATION_SEASONS, settings)
    assert largest_difference(python, rust) <= TOLERANCE


@pytest.mark.parametrize(
    "settings", [Settings(120, 1, 0.3), Settings(365, 3, 0.15), Settings(730, 10, 0.0)], ids=str
)
def test_agrees_on_every_validation_match(settings: Settings) -> None:
    matches = [match for match in load_matches(RAW_DIR) if match.season not in TEST_SEASONS]
    rust = rust_walk_forward(matches, VALIDATION_SEASONS, settings)
    assert len(rust) == 760
    difference = largest_difference(walk_forward(matches, VALIDATION_SEASONS, settings), rust)
    print(f"largest probability difference: {difference:.2e}")
    assert difference <= TOLERANCE


def test_same_day_and_later_scores_change_no_forecast() -> None:
    matches = make_league(0)
    cutoff = matches[-15].date
    changed = [replace(m, home_goals=m.home_goals + 2) if m.date >= cutoff else m for m in matches]
    before = rust_walk_forward(matches, ["2023/24"], SETTINGS)
    after = rust_walk_forward(changed, ["2023/24"], SETTINGS)
    for f, g in zip(before, after, strict=True):
        same = (f.p_home, f.p_draw, f.p_away) == (g.p_home, g.p_draw, g.p_away)
        assert same == (f.match.date <= cutoff)


def test_input_file_content() -> None:
    day = date(2021, 8, 14)
    matches = [
        Match("2021/22", day, "Leeds", "Everton", 2, 1, 2.5, 3.5, 4.5),
        Match("2022/23", day + timedelta(days=365), "Arsenal", "Leeds", 0, 3, 2.5, 3.5, 4.5),
        Match("2023/24", day + timedelta(days=730), "Chelsea", "Leeds", 1, 1, 2.5, 3.5, 4.5),
    ]
    assert encode_input(matches, ["2022/23"], Settings(365, 3, 0.15)) == (
        "plpred-engine 1\nhalf_life_days 365.0\nridge 3.0\npromoted_shift 0.15\n"
        "teams 3\nforecast 2022\nmatches 2\n"
        f"{day.toordinal()} 2021 2 1 2 1\n{day.toordinal() + 365} 2022 0 2 0 3\nend\n"
    )


@pytest.mark.parametrize(
    "seasons",
    [[], ["2022/23", TEST_SEASONS[0]], [TEST_SEASONS[1]], [BURN_IN_SEASONS[1]], ["2026/27"]],
)
def test_refuses_other_seasons(seasons: list[str]) -> None:
    for call in (
        lambda: rust_walk_forward(make_league(0), seasons, SETTINGS),
        lambda: time_walk_forward(make_league(0), seasons, SETTINGS, 1),
    ):
        with pytest.raises(ValueError, match="only forecasts"):
            call()


def test_reports_one_time_per_repeat() -> None:
    seconds = time_walk_forward(make_league(0), VALIDATION_SEASONS, SETTINGS, 4)
    assert len(seconds) == 4
    assert all(0 < value < 60 for value in seconds)
    with pytest.raises(ValueError, match="at least 1"):
        time_walk_forward(make_league(0), VALIDATION_SEASONS, SETTINGS, 0)


def test_infeasible_settings_raise_the_same_error_as_python() -> None:
    """Rho goes to 0.2 on 0-1 and 1-0 results, while A is expected to score far more later."""
    day = date(2021, 8, 1)
    scores = [("A", "B", 1, 0), ("B", "A", 0, 1)] * 6 + [("A", "C", 9, 2), ("C", "A", 2, 9)] * 6
    matches = [
        Match("2021/22", day + timedelta(days=i), *score, 2.0, 3.5, 4.0)
        for i, score in enumerate(scores)
    ]
    matches.append(Match("2022/23", date(2022, 8, 1), "A", "C", 1, 1, 2.0, 3.5, 4.0))
    for run in (walk_forward, rust_walk_forward):
        with pytest.raises(InfeasibleSettingsError, match=r"tau\(0, 0\)"):
            run(matches, ["2022/23"], Settings(400, 0.1, 0.0))


def test_engine_failure_is_reported() -> None:
    with pytest.raises(EngineError, match="exit code 3: error: cannot forecast season 2022"):
        rust_walk_forward(make_league(0)[60:], ["2022/23"], SETTINGS)


def test_missing_engine_names_the_build_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(rust_engine, "ENGINE_PATH", tmp_path / "absent")
    with pytest.raises(EngineError, match="cargo build --release"):
        rust_walk_forward(make_league(0), ["2022/23"], SETTINGS)


@pytest.mark.parametrize(
    ("arguments", "code"),
    [([], 2), (["x", "--repeat"], 2), (["x", "--repeat", "0"], 2), (["x", "y"], 2), (["x"], 3)],
)
def test_command_line_errors(tmp_path: Path, arguments: list[str], code: int) -> None:
    done = subprocess.run(
        [str(ENGINE_PATH), *arguments], capture_output=True, text=True, cwd=tmp_path, check=False
    )
    assert done.returncode == code
    assert done.stderr.startswith("error: ")
    assert done.stdout == ""


def test_truncated_input_is_refused(tmp_path: Path) -> None:
    text = encode_input(make_league(0), ["2022/23"], SETTINGS)
    for kept in (text[: text.rindex("end")], text[: len(text) // 2], text[:-10], ""):
        path = tmp_path / "input.txt"
        path.write_text(kept, encoding="utf-8", newline="\n")
        done = subprocess.run(
            [str(ENGINE_PATH), str(path)], capture_output=True, text=True, check=False
        )
        assert (done.returncode, done.stdout) == (3, "")


def test_converges_when_large_terms_cancel_in_the_loss() -> None:
    """Scores averaging about e goals a side gave a false "no convergence" in some fits."""
    rng = np.random.default_rng(3)
    matches = [
        replace(m, home_goals=int(rng.integers(8)), away_goals=int(rng.integers(8)))
        if m.date >= date(2023, 5, 3)
        else m
        for m in load_matches(RAW_DIR)
        if m.season not in TEST_SEASONS
    ]
    settings = Settings(240, 10, 0.3)
    rust = rust_walk_forward(matches, VALIDATION_SEASONS, settings)
    assert (
        largest_difference(walk_forward(matches, VALIDATION_SEASONS, settings), rust) <= TOLERANCE
    )


def test_probabilities_are_valid() -> None:
    for f in rust_walk_forward(make_league(1), VALIDATION_SEASONS, SETTINGS):
        assert min(f.p_home, f.p_draw, f.p_away) > 0
        assert math.isclose(f.p_home + f.p_draw + f.p_away, 1, abs_tol=1e-12)
