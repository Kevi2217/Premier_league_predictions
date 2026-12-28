"""Synthetic raw data shared by the tests."""

from datetime import date, timedelta
from pathlib import Path

import pytest

from plpred.data import MODEL_SEASONS, PARTIAL_SEASON

Row = dict[str, str]

# Written out rather than imported, so that a wrong column name or order in the parser is caught.
HEADER = ("Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "AvgCH", "AvgCD", "AvgCA")

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def make_row(day: date, home: str, away: str, goals: tuple[int, int] = (2, 1)) -> Row:
    result = "H" if goals[0] > goals[1] else "A" if goals[0] < goals[1] else "D"
    values = ("E0", f"{day:%d/%m/%Y}", home, away, str(goals[0]), str(goals[1]), result)
    return dict(zip(HEADER, (*values, "2.10", "3.40", "3.60"), strict=True))


def make_season(season: str) -> list[Row]:
    """A full double round robin in weekly rounds of ten matches, starting on 1 August.

    Row 0 is Team 00 v Team 19, and row 190 is the reverse fixture.
    """
    teams = [f"Team {number:02d}" for number in range(20)]
    first_half = [
        (teams[day], teams[19]) if i == 0 else (teams[(day + i) % 19], teams[(day - i) % 19])
        for day in range(19)
        for i in range(10)
    ]
    fixtures = first_half + [(away, home) for home, away in first_half]
    start = date(int(season[:4]), 8, 1)
    return [
        make_row(start + timedelta(days=7 * (index // 10)), home, away, (index % 4, index % 3))
        for index, (home, away) in enumerate(fixtures)
    ]


def write_csv(path: Path, rows: list[Row]) -> Path:
    lines = [",".join(HEADER), *(",".join(row.values()) for row in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def season_path(raw_dir: Path, season: str) -> Path:
    return raw_dir / f"{season[:4]}.csv"


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """A valid directory: six complete seasons and a two-match partial season."""
    directory = tmp_path / "raw"
    directory.mkdir()
    for season in MODEL_SEASONS:
        write_csv(season_path(directory, season), make_season(season))
    write_csv(season_path(directory, PARTIAL_SEASON), make_season(PARTIAL_SEASON)[:2])
    return directory
