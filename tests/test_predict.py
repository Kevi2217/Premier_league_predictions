from datetime import date
from pathlib import Path

import pytest

from conftest import RAW_DIR
from plpred.cli import main
from plpred.config import load_config, write_frozen
from plpred.forecast import walk_forward
from plpred.model import Settings
from plpred.predict import PredictionError, describe, load_all_matches, predict

SETTINGS = Settings(240, 10, 0.3)
CONFIG = RAW_DIR.parents[1] / "config.toml"


def test_agrees_with_the_walk_forward_including_promoted_clubs() -> None:
    matches = load_all_matches(RAW_DIR)
    forecasts = walk_forward(matches, ["2022/23"], SETTINGS)
    for forecast in (forecasts[0], forecasts[5], forecasts[200], forecasts[-1]):
        match = forecast.match
        result = predict(matches, match.home, match.away, match.date, SETTINGS)
        assert (result.p_home, result.p_draw, result.p_away) == pytest.approx(
            (forecast.p_home, forecast.p_draw, forecast.p_away), abs=1e-12
        )
        assert result.last_result < match.date


def test_uses_the_season_in_progress(raw_dir: Path) -> None:
    matches = load_all_matches(raw_dir)
    result = predict(matches, "Team 19", "Team 00", date(2026, 8, 20), SETTINGS)
    assert result.last_result == date(2026, 8, 1)
    # Results from the forecast date itself must not be used.
    same_day = predict(matches, "Team 19", "Team 00", date(2026, 8, 1), SETTINGS)
    assert same_day.last_result < date(2026, 7, 1)


def test_names_ignore_case_and_the_order_of_clubs_matters(raw_dir: Path) -> None:
    matches = load_all_matches(raw_dir)
    day = date(2026, 8, 20)
    result = predict(matches, " team 19", "TEAM 00", day, SETTINGS)
    assert (result.home, result.away) == ("Team 19", "Team 00")
    assert result.p_home + result.p_draw + result.p_away == pytest.approx(1)
    assert result != predict(matches, "Team 00", "Team 19", day, SETTINGS)
    text = describe(result)
    assert f"{result.p_home:.1%}" in text
    assert f"fair odds {1 / result.p_away:.2f}" in text
    assert "Based on results up to 2026-08-01" in text


@pytest.mark.parametrize(
    ("home", "away", "day", "message"),
    [
        ("Nowhere", "Team 00", date(2026, 8, 20), "no club called 'Nowhere'.*Team 00"),
        ("Team 00", "team 00", date(2026, 8, 20), "cannot play itself"),
        ("Team 00", "Team 19", date(2027, 8, 20), "no matches from 2027/28"),
        ("Team 00", "Team 19", date(2020, 9, 20), "no matches from 2019/20"),
    ],
)
def test_impossible_requests(raw_dir: Path, home: str, away: str, day: date, message: str) -> None:
    with pytest.raises(PredictionError, match=message):
        predict(load_all_matches(raw_dir), home, away, day, SETTINGS)


def test_command(raw_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lock = tmp_path / "FROZEN.json"
    options = ["--raw-dir", str(raw_dir), "--config", str(CONFIG), "--frozen", str(lock)]
    command = ["predict", "team 19", "team 00", "--date", "2026-08-20", *options]
    assert main(command) == 1
    assert "FROZEN.json" in capsys.readouterr().err

    write_frozen(load_config(CONFIG), lock)
    assert main(command) == 0
    expected = predict(load_all_matches(raw_dir), "Team 19", "Team 00", date(2026, 8, 20), SETTINGS)
    assert capsys.readouterr().out == describe(expected) + "\n"

    assert main(["predict", "Nowhere", "Team 00", "--date", "2026-08-20", *options]) == 1
    assert "no club called" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["predict", "Team 19", "Team 00", "--date", "20/08/2026", *options])
    assert "YYYY-MM-DD" in capsys.readouterr().err
