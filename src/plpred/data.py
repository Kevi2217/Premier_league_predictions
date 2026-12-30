"""Match records and strict parsing of football-data.co.uk CSV files."""

import csv
import hashlib
import io
import math
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

BURN_IN_SEASONS = ("2020/21", "2021/22")
VALIDATION_SEASONS = ("2022/23", "2023/24")
TEST_SEASONS = ("2024/25", "2025/26")
MODEL_SEASONS = BURN_IN_SEASONS + VALIDATION_SEASONS + TEST_SEASONS
PARTIAL_SEASON = "2026/27"
"""In progress: checked row by row, and used only by ``predict``."""

DEFAULT_RAW_DIR = Path("data/raw")

ODDS_COLUMNS = ("AvgCH", "AvgCD", "AvgCA")
REQUIRED_COLUMNS = ("Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", *ODDS_COLUMNS)
DIVISION = "E0"
MAX_OVERROUND = 0.2
"""Implied probabilities must sum to more than 1 and less than 1 plus this."""

_DATE = re.compile(r"([0-9]{2})/([0-9]{2})/([0-9]{4})")
_GOALS = re.compile(r"[0-9]{1,2}")
_ODDS = re.compile(r"[0-9]+(\.[0-9]+)?")


class DataError(ValueError):
    """Raw data is malformed or incomplete. ``problems`` lists every fault found."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = tuple(problems)
        super().__init__(f"{len(problems)} data problem(s):\n" + "\n".join(problems))


@dataclass(frozen=True, slots=True)
class Match:
    """One played match, with average closing odds in decimal form."""

    season: str
    date: date
    home: str
    away: str
    home_goals: int
    away_goals: int
    odds_home: float
    odds_draw: float
    odds_away: float


@dataclass(frozen=True, slots=True)
class ParsedFile:
    """The valid matches of one CSV file, and a message for every fault in it."""

    name: str
    sha256: str
    matches: tuple[Match, ...]
    problems: tuple[str, ...]


def season_of(day: date) -> str:
    """Label the July-to-June season containing ``day``, for example ``2022/23``."""
    start = day.year if day.month >= 7 else day.year - 1
    return f"{start}/{(start + 1) % 100:02d}"


def _parse_date(text: str) -> date | None:
    found = _DATE.fullmatch(text)
    if found is None:
        return None
    day, month, year = map(int, found.groups())
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _parse_row(row: dict[str, str]) -> tuple[Match | None, list[str]]:
    """Convert one row, returning a match or the reasons it is invalid."""
    problems: list[str] = []

    if row["Div"] != DIVISION:
        problems.append(f"Div is {row['Div']!r}, expected {DIVISION!r}")

    day = _parse_date(row["Date"])
    if day is None:
        problems.append(f"bad Date {row['Date']!r}, expected dd/mm/yyyy")

    home, away = row["HomeTeam"], row["AwayTeam"]
    if not home or not away:
        problems.append("missing HomeTeam or AwayTeam")
    elif home == away:
        problems.append(f"{home!r} is both home and away")

    goals: list[int] = []
    for column in ("FTHG", "FTAG"):
        if _GOALS.fullmatch(row[column]):
            goals.append(int(row[column]))
        else:
            problems.append(f"{column} is {row[column]!r}, expected a non-negative integer")
    if len(goals) == 2:
        expected = "H" if goals[0] > goals[1] else "A" if goals[0] < goals[1] else "D"
        if row["FTR"] != expected:
            problems.append(f"FTR is {row['FTR']!r} but the goals give {expected!r}")

    odds: list[float] = []
    for column in ODDS_COLUMNS:
        if _ODDS.fullmatch(row[column]) and 1 < float(row[column]) < math.inf:
            odds.append(float(row[column]))
        else:
            problems.append(f"{column} is {row[column]!r}, expected decimal odds above 1")
    if len(odds) == len(ODDS_COLUMNS):
        overround = sum(1 / price for price in odds) - 1
        if not 0 < overround < MAX_OVERROUND:
            problems.append(f"overround is {overround:.3f}, expected 0 to {MAX_OVERROUND}")

    if problems or day is None:
        return None, problems
    return Match(season_of(day), day, home, away, goals[0], goals[1], *odds), []


def parse_file(path: Path) -> ParsedFile:
    """Parse one CSV file, collecting faults as ``file:line: message``.

    A UTF-8 byte-order mark and blank rows at the end of the file are accepted. Dates must not
    go backwards and no team may play twice on one date, because a wrong date could otherwise
    put a result into training too early.
    """
    raw = b""
    matches: list[Match] = []
    problems: list[str] = []
    played: set[tuple[date, str]] = set()

    def result() -> ParsedFile:
        digest = hashlib.sha256(raw).hexdigest()
        return ParsedFile(path.name, digest, tuple(matches), tuple(problems))

    try:
        raw = path.read_bytes()
    except OSError as error:
        problems.append(f"{path.name}: cannot read: {error.strerror}")
        return result()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        line = raw.count(b"\n", 0, error.start) + 1
        problems.append(f"{path.name}:{line}: not valid UTF-8")
        return result()

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    header: list[str] | None = None
    blank_line: int | None = None
    try:
        for fields in reader:
            where = f"{path.name}:{reader.line_num}"
            cells = [cell.strip() for cell in fields]
            if header is None:
                header = cells
                bad = [name for name in REQUIRED_COLUMNS if header.count(name) != 1]
                if bad:
                    problems.append(f"{where}: missing or repeated columns: {', '.join(bad)}")
                    return result()
                continue
            if not any(cells):
                blank_line = blank_line or reader.line_num
                continue
            if blank_line is not None:
                problems.append(f"{path.name}:{blank_line}: blank row before the end of the data")
                blank_line = None
            if len(cells) != len(header):
                problems.append(f"{where}: {len(cells)} fields, but the header has {len(header)}")
                continue
            match, faults = _parse_row(dict(zip(header, cells, strict=True)))
            problems.extend(f"{where}: {fault}" for fault in faults)
            if match is None:
                continue
            if matches and match.date < matches[-1].date:
                problems.append(
                    f"{where}: Date {match.date} is before the previous match, {matches[-1].date}"
                )
            for team in (match.home, match.away):
                if (match.date, team) in played:
                    problems.append(f"{where}: {team} already played on {match.date}")
                played.add((match.date, team))
            matches.append(match)
    except csv.Error as error:
        problems.append(f"{path.name}:{reader.line_num}: malformed CSV: {error}")
    if header is None and not problems:
        problems.append(f"{path.name}:1: empty file")
    return result()
