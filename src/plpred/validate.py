"""Completeness and consistency checks on the raw data."""

from collections import Counter
from pathlib import Path

from plpred.data import (
    DEFAULT_RAW_DIR,
    MODEL_SEASONS,
    PARTIAL_SEASON,
    DataError,
    Match,
    ParsedFile,
    parse_file,
)

TEAMS_PER_SEASON = 20
MATCHES_PER_SEASON = TEAMS_PER_SEASON * (TEAMS_PER_SEASON - 1)
GAMES_PER_VENUE = TEAMS_PER_SEASON - 1


def check_complete_season(name: str, matches: tuple[Match, ...]) -> list[str]:
    """Check that matches form one full double round robin; ``name`` prefixes each message."""
    problems: list[str] = []
    if len(matches) != MATCHES_PER_SEASON:
        problems.append(f"{name}: {len(matches)} valid matches, expected {MATCHES_PER_SEASON}")

    home_games = Counter(match.home for match in matches)
    away_games = Counter(match.away for match in matches)
    teams = sorted(home_games.keys() | away_games.keys())
    if len(teams) != TEAMS_PER_SEASON:
        problems.append(f"{name}: {len(teams)} teams, expected {TEAMS_PER_SEASON}")

    fixtures = Counter((match.home, match.away) for match in matches)
    problems.extend(
        f"{name}: duplicate fixture {home} v {away} ({count} times)"
        for (home, away), count in fixtures.items()
        if count > 1
    )
    problems.extend(
        f"{name}: {team} has {home_games[team]} home and {away_games[team]} away games, "
        f"expected {GAMES_PER_VENUE} of each"
        for team in teams
        if (home_games[team], away_games[team]) != (GAMES_PER_VENUE, GAMES_PER_VENUE)
    )
    return problems


def validate_raw(raw_dir: Path) -> list[ParsedFile]:
    """Parse and check every CSV file in ``raw_dir``, returned in season order.

    Every problem is collected before DataError is raised. The partial season may be absent
    and gets row-level checks only.
    """
    problems: list[str] = []
    parsed_files = [parse_file(path) for path in sorted(raw_dir.glob("*.csv"))]
    files_by_season: dict[str, list[str]] = {}

    for parsed in parsed_files:
        problems.extend(parsed.problems)
        seasons = sorted({match.season for match in parsed.matches})
        for season in seasons:
            files_by_season.setdefault(season, []).append(parsed.name)
            if season not in (*MODEL_SEASONS, PARTIAL_SEASON):
                problems.append(f"{parsed.name}: unexpected season {season}")
        if len(seasons) > 1:
            problems.append(f"{parsed.name}: contains several seasons: {', '.join(seasons)}")
        elif not seasons:
            problems.append(f"{parsed.name}: no valid matches")
        elif seasons[0] in MODEL_SEASONS:
            problems.extend(check_complete_season(f"{parsed.name} ({seasons[0]})", parsed.matches))

    problems.extend(
        f"{raw_dir}: season {season} is missing"
        for season in MODEL_SEASONS
        if season not in files_by_season
    )
    problems.extend(
        f"{raw_dir}: season {season} is duplicated in {', '.join(names)}"
        for season, names in sorted(files_by_season.items())
        if len(names) > 1
    )
    if problems:
        raise DataError(problems)
    return sorted(parsed_files, key=lambda parsed: parsed.matches[0].season)


def load_matches(raw_dir: Path = DEFAULT_RAW_DIR) -> list[Match]:
    """Return validated matches of the six modelling seasons, sorted by date then home team.

    Raises DataError if anything in ``raw_dir`` fails validation.
    """
    matches = [
        match
        for parsed in validate_raw(raw_dir)
        for match in parsed.matches
        if match.season in MODEL_SEASONS
    ]
    return sorted(matches, key=lambda match: (match.date, match.home))


def summarise(parsed_files: list[ParsedFile]) -> dict[str, dict[str, str | int]]:
    """Describe each validated season without revealing any result or odds."""
    summary: dict[str, dict[str, str | int]] = {}
    for parsed in parsed_files:
        dates = [match.date for match in parsed.matches]
        teams = {team for match in parsed.matches for team in (match.home, match.away)}
        summary[parsed.matches[0].season] = {
            "file": parsed.name,
            "matches": len(parsed.matches),
            "teams": len(teams),
            "first_date": min(dates).isoformat(),
            "last_date": max(dates).isoformat(),
            "sha256": parsed.sha256,
        }
    return summary
