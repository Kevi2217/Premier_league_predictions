"""Walk-forward forecasts: each match date is forecast from strictly earlier matches."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from itertools import groupby

from plpred.data import Match
from plpred.model import Settings, fit


@dataclass(frozen=True, slots=True)
class Forecast:
    """Outcome probabilities for one match."""

    match: Match
    p_home: float
    p_draw: float
    p_away: float


def previous_season(season: str) -> str:
    """Return the label of the season before, for example ``2021/22`` for ``2022/23``."""
    start = int(season[:4]) - 1
    return f"{start}/{(start + 1) % 100:02d}"


def walk_forward(
    matches: Sequence[Match], seasons: Collection[str], settings: Settings
) -> list[Forecast]:
    """Forecast every match of ``seasons``, sorted by date then home team.

    The model is refitted for each match date, on all of ``matches`` with an earlier date. Goals
    from that date or later, and all odds, are never used. Which clubs play in a season is public
    before it starts, so promoted clubs are found from the season's full fixture list.
    """
    clubs: dict[str, set[str]] = {}
    for match in matches:
        clubs.setdefault(match.season, set()).update((match.home, match.away))
    for season in seasons:
        for needed in (season, previous_season(season)):
            if needed not in clubs:
                raise ValueError(f"cannot forecast {season}: no matches from {needed}")

    targets = sorted(
        (match for match in matches if match.season in seasons),
        key=lambda match: (match.date, match.home),
    )
    forecasts: list[Forecast] = []
    for (day, season), fixtures in groupby(targets, key=lambda match: (match.date, match.season)):
        history = [match for match in matches if match.date < day]
        promoted = clubs[season] - clubs[previous_season(season)]
        model = fit(history, day, clubs[season], promoted, settings)
        forecasts.extend(
            Forecast(match, *model.probabilities(match.home, match.away)) for match in fixtures
        )
    return forecasts
