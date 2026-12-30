from collections import Counter
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from datetime import date
from itertools import pairwise
from pathlib import Path

import pytest

from conftest import RAW_DIR, make_row, make_season, season_path, write_csv
from plpred.data import (
    BURN_IN_SEASONS,
    MODEL_SEASONS,
    TEST_SEASONS,
    VALIDATION_SEASONS,
    DataError,
    Match,
    parse_file,
    season_of,
)
from plpred.validate import load_matches

DAY = date(2022, 8, 6)


@pytest.mark.parametrize(
    ("day", "season"),
    [
        (date(2022, 7, 1), "2022/23"),
        (date(2022, 12, 31), "2022/23"),
        (date(2023, 1, 1), "2022/23"),
        (date(2023, 6, 30), "2022/23"),
        (date(2023, 7, 1), "2023/24"),
        (date(1999, 8, 1), "1999/00"),
    ],
)
def test_season_runs_from_july_to_june(day: date, season: str) -> None:
    assert season_of(day) == season


def test_season_roles() -> None:
    assert BURN_IN_SEASONS == ("2020/21", "2021/22")
    assert VALIDATION_SEASONS == ("2022/23", "2023/24")
    assert TEST_SEASONS == ("2024/25", "2025/26")
    assert MODEL_SEASONS == BURN_IN_SEASONS + VALIDATION_SEASONS + TEST_SEASONS


def test_parses_every_field_and_reads_dates_day_first(tmp_path: Path) -> None:
    row = make_row(date(2023, 4, 3), "Leeds", "Everton", (0, 2))
    parsed = parse_file(write_csv(tmp_path / "a.csv", [row]))
    expected = Match("2022/23", date(2023, 4, 3), "Leeds", "Everton", 0, 2, 2.1, 3.4, 3.6)
    assert parsed.matches == (expected,)
    assert parsed.problems == ()


def test_match_is_frozen_and_slotted() -> None:
    match = Match("2022/23", DAY, "Leeds", "Everton", 1, 0, 2.0, 3.0, 4.0)
    assert not hasattr(match, "__dict__")
    with pytest.raises(FrozenInstanceError):
        match.home_goals = 5  # type: ignore[misc]


def test_accepts_bom_crlf_and_blank_trailing_rows(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "a.csv", [make_row(DAY, "Leeds", "Everton")])
    text = path.read_text(encoding="utf-8") + ",,,,,,,,,\n\n"
    path.write_bytes(b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode())
    parsed = parse_file(path)
    assert parsed.problems == ()
    assert len(parsed.matches) == 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"Div": "E1"}, "Div is 'E1'"),
        ({"Date": ""}, "bad Date ''"),
        ({"Date": "31/02/2023"}, "bad Date"),
        ({"Date": "2022-08-06"}, "bad Date"),
        ({"Date": "06/08/22"}, "bad Date"),
        ({"HomeTeam": ""}, "missing HomeTeam or AwayTeam"),
        ({"AwayTeam": " "}, "missing HomeTeam or AwayTeam"),
        ({"AwayTeam": "Leeds"}, "both home and away"),
        ({"FTHG": ""}, "FTHG is ''"),
        ({"FTAG": "1.0"}, "FTAG is '1.0'"),
        ({"FTHG": "-1"}, "FTHG is '-1'"),
        ({"FTR": "D"}, "FTR is 'D' but the goals give 'H'"),
        ({"FTR": ""}, "FTR is '' but the goals give 'H'"),
        ({"FTHG": "1"}, "FTR is 'H' but the goals give 'D'"),
        ({"FTHG": "0"}, "FTR is 'H' but the goals give 'A'"),
        ({"AvgCH": ""}, "AvgCH is ''"),
        ({"AvgCD": "1"}, "AvgCD is '1'"),
        ({"AvgCD": "0.5"}, "AvgCD is '0.5'"),
        ({"AvgCA": "nan"}, "AvgCA is 'nan'"),
        ({"AvgCA": "inf"}, "AvgCA is 'inf'"),
        ({"AvgCA": "9" * 400}, "AvgCA is '999"),
        ({"AvgCA": "3.6x"}, "AvgCA is '3.6x'"),
        ({"Date": "06/08/20222"}, "bad Date '06/08/20222'"),
        # With 2.10 and 3.40, these give overrounds of 0 or less, and of 0.2 or more.
        ({"AvgCA": "4.40"}, "overround is -0.002"),
        ({"AvgCA": "2.32"}, "overround is 0.201"),
    ],
)
def test_rejects_bad_row_with_file_and_line(
    tmp_path: Path, changes: dict[str, str], message: str
) -> None:
    good = make_row(DAY, "Leeds", "Everton")
    parsed = parse_file(write_csv(tmp_path / "a.csv", [good, good | changes]))
    assert len(parsed.matches) == 1
    assert len(parsed.problems) == 1
    assert parsed.problems[0].startswith("a.csv:3: ")
    assert message in parsed.problems[0]


def test_reports_every_fault_in_a_file(tmp_path: Path) -> None:
    good = make_row(DAY, "Leeds", "Everton")
    rows = [good | {"Date": "x", "AvgCH": "0"}, good, good | {"FTAG": "?"}]
    problems = parse_file(write_csv(tmp_path / "a.csv", rows)).problems
    assert [problem.split(": ")[0] for problem in problems] == ["a.csv:2", "a.csv:2", "a.csv:4"]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda text: text[:0], "a.csv:1: empty file"),
        (lambda text: text.replace("AvgCH", "Other"), "a.csv:1: missing or repeated columns"),
        (lambda text: text.replace("AvgCH", "AvgCD"), "a.csv:1: missing or repeated columns"),
        (
            lambda text: text.replace("AvgCA\n", "AvgCA,AvgCH\n").replace("3.60\n", "3.60,2.10\n"),
            "a.csv:1: missing or repeated columns: AvgCH",
        ),
        (lambda text: text.replace("3.60", "3.60,9"), "a.csv:2: 11 fields"),
        (lambda text: text.replace(",3.60", ""), "a.csv:2: 9 fields"),
        (lambda text: text.replace("\nE0", "\n\nE0"), "a.csv:2: blank row"),
        (lambda text: text + 'E0,"open', "a.csv:3: malformed CSV"),
        (lambda text: text.replace("Leeds", "Le\udcffeds"), "a.csv:2: not valid UTF-8"),
    ],
)
def test_rejects_malformed_file(tmp_path: Path, edit: Callable[[str], str], message: str) -> None:
    path = write_csv(tmp_path / "a.csv", [make_row(DAY, "Leeds", "Everton")])
    text = edit(path.read_text(encoding="utf-8"))
    path.write_bytes(text.encode("utf-8", "surrogateescape"))
    problems = parse_file(path).problems
    assert len(problems) == 1
    assert problems[0].startswith(message)


def test_unreadable_path_is_a_reported_problem(tmp_path: Path) -> None:
    (tmp_path / "x.csv").mkdir()
    problems = parse_file(tmp_path / "x.csv").problems
    assert len(problems) == 1
    assert problems[0].startswith("x.csv: cannot read")


def test_rejects_dates_that_go_backwards(tmp_path: Path) -> None:
    rows = [
        make_row(date(2022, 8, 6), "Leeds", "Everton"),
        make_row(date(2022, 8, 6), "Arsenal", "Fulham"),
        make_row(date(2022, 8, 5), "Chelsea", "Wolves"),
        make_row(date(2022, 8, 7), "Burnley", "Watford"),
    ]
    problems = parse_file(write_csv(tmp_path / "a.csv", rows)).problems
    assert problems == ("a.csv:4: Date 2022-08-05 is before the previous match, 2022-08-06",)


@pytest.mark.parametrize(
    ("home", "away", "team"), [("Leeds", "Fulham", "Leeds"), ("Fulham", "Leeds", "Leeds")]
)
def test_rejects_team_playing_twice_on_one_date(
    tmp_path: Path, home: str, away: str, team: str
) -> None:
    rows = [make_row(DAY, "Leeds", "Everton"), make_row(DAY, home, away)]
    problems = parse_file(write_csv(tmp_path / "a.csv", rows)).problems
    assert problems == (f"a.csv:3: {team} already played on 2022-08-06",)


def test_load_matches_sorts_and_excludes_partial_season(raw_dir: Path) -> None:
    rows = make_season("2022/23")
    rows[:10] = rows[9::-1]
    write_csv(season_path(raw_dir, "2022/23"), rows)
    matches = load_matches(raw_dir)
    keys = [(match.date, match.home) for match in matches]
    assert keys == sorted(keys)
    assert Counter(match.season for match in matches) == dict.fromkeys(MODEL_SEASONS, 380)


def test_load_matches_refuses_invalid_data(raw_dir: Path) -> None:
    season_path(raw_dir, "2020/21").unlink()
    with pytest.raises(DataError, match="2020/21 is missing"):
        load_matches(raw_dir)


def test_real_data_loads_with_consistent_team_names() -> None:
    matches = load_matches(RAW_DIR)
    assert Counter(match.season for match in matches) == dict.fromkeys(MODEL_SEASONS, 380)
    teams = [{match.home for match in matches if match.season == s} for s in MODEL_SEASONS]
    # Three clubs are promoted each year, so a renamed club would lower the overlap.
    assert [len(a & b) for a, b in pairwise(teams)] == [17] * 5
