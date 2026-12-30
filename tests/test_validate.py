import hashlib
import json
from pathlib import Path

import pytest

from conftest import RAW_DIR, Row, make_season, season_path, write_csv
from plpred.cli import main
from plpred.data import MODEL_SEASONS, PARTIAL_SEASON, DataError
from plpred.validate import summarise, validate_raw

SEASON = "2022/23"


def problems_in(raw_dir: Path) -> str:
    with pytest.raises(DataError) as caught:
        validate_raw(raw_dir)
    return "\n".join(caught.value.problems)


def replace_season(raw_dir: Path, rows: list[Row]) -> None:
    write_csv(season_path(raw_dir, SEASON), rows)


def test_accepts_valid_data_in_season_order(raw_dir: Path) -> None:
    seasons = [parsed.matches[0].season for parsed in validate_raw(raw_dir)]
    assert seasons == [*MODEL_SEASONS, PARTIAL_SEASON]


def test_season_comes_from_dates_not_file_names(raw_dir: Path) -> None:
    season_path(raw_dir, "2020/21").rename(raw_dir / "zzz.csv")
    assert validate_raw(raw_dir)[0].name == "zzz.csv"


@pytest.mark.parametrize("season", MODEL_SEASONS)
def test_missing_season(raw_dir: Path, season: str) -> None:
    season_path(raw_dir, season).unlink()
    assert problems_in(raw_dir).endswith(f"season {season} is missing")


def test_empty_directory(tmp_path: Path) -> None:
    assert problems_in(tmp_path).count("is missing") == 6


def test_partial_season_may_be_absent(raw_dir: Path) -> None:
    season_path(raw_dir, PARTIAL_SEASON).unlink()
    assert len(validate_raw(raw_dir)) == 6


def test_duplicated_season(raw_dir: Path) -> None:
    write_csv(raw_dir / "copy.csv", make_season(SEASON))
    assert f"season {SEASON} is duplicated in 2022.csv, copy.csv" in problems_in(raw_dir)


def test_unexpected_season(raw_dir: Path) -> None:
    write_csv(raw_dir / "old.csv", make_season("2019/20"))
    assert "old.csv: unexpected season 2019/20" in problems_in(raw_dir)


def test_file_with_several_seasons(raw_dir: Path) -> None:
    rows = make_season(SEASON)
    rows[-1]["Date"] = "01/08/2023"
    replace_season(raw_dir, rows)
    assert "2022.csv: contains several seasons: 2022/23, 2023/24" in problems_in(raw_dir)


def test_extra_file_without_matches(raw_dir: Path) -> None:
    write_csv(raw_dir / "header_only.csv", [])
    assert problems_in(raw_dir) == "header_only.csv: no valid matches"


def test_directory_named_like_a_csv_file(raw_dir: Path) -> None:
    (raw_dir / "x.csv").mkdir()
    assert "x.csv: cannot read" in problems_in(raw_dir)


def test_wrong_match_count_and_uneven_games(raw_dir: Path) -> None:
    replace_season(raw_dir, make_season(SEASON)[1:])  # drops Team 00 v Team 19
    problems = problems_in(raw_dir)
    assert "379 valid matches, expected 380" in problems
    assert "Team 00 has 18 home and 19 away games" in problems
    assert "Team 19 has 19 home and 18 away games" in problems


def test_wrong_team_count(raw_dir: Path) -> None:
    rows = make_season(SEASON)
    rows[0]["HomeTeam"] = "Team 0O"
    replace_season(raw_dir, rows)
    assert "21 teams, expected 20" in problems_in(raw_dir)


def test_duplicate_fixture(raw_dir: Path) -> None:
    rows = make_season(SEASON)
    rows[190] |= {"HomeTeam": rows[0]["HomeTeam"], "AwayTeam": rows[0]["AwayTeam"]}
    replace_season(raw_dir, rows)
    assert "duplicate fixture Team 00 v Team 19 (2 times)" in problems_in(raw_dir)


def test_swapped_venue_with_correct_totals(raw_dir: Path) -> None:
    """380 matches and 20 teams, but one fixture is played at the wrong ground."""
    rows = make_season(SEASON)
    rows[0] |= {"HomeTeam": rows[0]["AwayTeam"], "AwayTeam": rows[0]["HomeTeam"]}
    replace_season(raw_dir, rows)
    problems = problems_in(raw_dir)
    assert "Team 00 has 18 home and 20 away games" in problems
    assert "Team 19 has 20 home and 18 away games" in problems


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"FTR": "X"}, "FTR is 'X'"),
        ({"FTHG": ""}, "FTHG is ''"),
        ({"FTAG": "-1"}, "FTAG is '-1'"),
        ({"FTAG": "1.5"}, "FTAG is '1.5'"),
        ({"Date": "99/99/2022"}, "bad Date"),
        ({"AvgCH": ""}, "AvgCH is ''"),
        ({"AvgCD": "1.00"}, "AvgCD is '1.00'"),
        ({"AvgCA": ""}, "AvgCA is ''"),
        ({"AvgCA": "50"}, "overround is"),
        ({"HomeTeam": "Team 00"}, "Team 00 already played"),
    ],
)
@pytest.mark.parametrize("season", [SEASON, PARTIAL_SEASON])
def test_row_faults_fail_full_and_partial_seasons(
    raw_dir: Path, season: str, changes: dict[str, str], message: str
) -> None:
    rows = make_season(season)
    rows[1] |= changes
    write_csv(season_path(raw_dir, season), rows)
    assert f"{season[:4]}.csv:3: {message}" in problems_in(raw_dir)


@pytest.mark.parametrize("season", [SEASON, PARTIAL_SEASON])
def test_date_out_of_order_fails_full_and_partial_seasons(raw_dir: Path, season: str) -> None:
    rows = make_season(season)
    rows[1]["Date"] = f"31/07/{season[:4]}"
    write_csv(season_path(raw_dir, season), rows)
    assert f"{season[:4]}.csv:3: Date {season[:4]}-07-31 is before" in problems_in(raw_dir)


def test_collects_problems_across_files(raw_dir: Path) -> None:
    season_path(raw_dir, "2020/21").unlink()
    rows = make_season(SEASON)
    rows[0]["FTR"] = "X"
    rows[5]["AvgCD"] = "0"
    replace_season(raw_dir, rows)
    problems = problems_in(raw_dir)
    for expected in ("2022.csv:2: FTR", "2022.csv:7: AvgCD", "378 valid", "2020/21 is missing"):
        assert expected in problems


def test_cli_writes_summary_without_results_or_odds(raw_dir: Path, tmp_path: Path) -> None:
    results = tmp_path / "results"
    args = ["validate-data", "--raw-dir", str(raw_dir), "--results-dir", str(results)]
    assert main(args) == 0
    summary = json.loads((results / "data_validation.json").read_text(encoding="utf-8"))
    assert list(summary["seasons"]) == [*MODEL_SEASONS, PARTIAL_SEASON]
    assert summary["seasons"]["2020/21"] == {
        "file": "2020.csv",
        "matches": 380,
        "teams": 20,
        "first_date": "2020-08-01",
        "last_date": "2021-04-17",
        "sha256": hashlib.sha256((raw_dir / "2020.csv").read_bytes()).hexdigest(),
    }


def test_cli_fails_without_writing(
    raw_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    season_path(raw_dir, SEASON).unlink()
    results = tmp_path / "results"
    args = ["validate-data", "--raw-dir", str(raw_dir), "--results-dir", str(results)]
    assert main(args) == 1
    assert "2022/23 is missing" in capsys.readouterr().err
    assert not results.exists()


def test_cli_deletes_stale_summary_on_failure(raw_dir: Path, tmp_path: Path) -> None:
    args = ["validate-data", "--raw-dir", str(raw_dir), "--results-dir", str(tmp_path)]
    assert main(args) == 0
    season_path(raw_dir, SEASON).unlink()
    assert main(args) == 1
    assert not (tmp_path / "data_validation.json").exists()


def test_real_data_is_valid() -> None:
    summary = summarise(validate_raw(RAW_DIR))
    assert list(summary) == [*MODEL_SEASONS, PARTIAL_SEASON]
    for season in MODEL_SEASONS:
        assert (summary[season]["matches"], summary[season]["teams"]) == (380, 20)
