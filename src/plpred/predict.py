"""Forecasts for a single fixture, including ones that have not been played."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from plpred.data import Match, season_of
from plpred.forecast import previous_season
from plpred.model import Settings, fit, outcome_probabilities, score_matrix
from plpred.validate import validate_raw


class PredictionError(ValueError):
    """The requested fixture cannot be forecast from the available results."""


@dataclass(frozen=True, slots=True)
class Prediction:
    """The forecast of one fixture. ``last_result`` is the latest match date it is based on."""

    home: str
    away: str
    day: date
    p_home: float
    p_draw: float
    p_away: float
    home_goals: float
    away_goals: float
    likeliest_score: tuple[int, int]
    last_result: date


def load_all_matches(raw_dir: Path) -> list[Match]:
    """Return every validated match, including those of the season in progress."""
    return [match for parsed in validate_raw(raw_dir) for match in parsed.matches]


def _find_club(name: str, clubs: Collection[str], season: str) -> str:
    for club in clubs:
        if club.casefold() == name.strip().casefold():
            return club
    raise PredictionError(
        f"no club called {name!r} in the {season} data; choose from: {', '.join(sorted(clubs))}"
    )


def predict(
    matches: Sequence[Match], home: str, away: str, day: date, settings: Settings
) -> Prediction:
    """Forecast ``home`` v ``away`` on ``day`` from strictly earlier matches.

    Club names ignore case. As in ``walk_forward``, only the lists of clubs in the season and the
    one before may come from later matches.
    """
    season = season_of(day)
    clubs: dict[str, set[str]] = {}
    for match in matches:
        clubs.setdefault(match.season, set()).update((match.home, match.away))
    for needed in (season, previous_season(season)):
        if needed not in clubs:
            raise PredictionError(f"cannot forecast {day}: no matches from {needed} in the data")

    home, away = (_find_club(name, clubs[season], season) for name in (home, away))
    if home == away:
        raise PredictionError(f"{home} cannot play itself")

    history = [match for match in matches if match.date < day]
    promoted = clubs[season] - clubs[previous_season(season)]
    model = fit(history, day, clubs[season], promoted, settings)
    home_goals, away_goals = model.rates(home, away)
    scores = score_matrix(home_goals, away_goals, model.rho)
    best_home, best_away = np.unravel_index(int(scores.argmax()), scores.shape)
    return Prediction(
        home,
        away,
        day,
        *outcome_probabilities(scores),
        home_goals=home_goals,
        away_goals=away_goals,
        likeliest_score=(int(best_home), int(best_away)),
        last_result=max(match.date for match in history),
    )


def describe(prediction: Prediction) -> str:
    """Format a prediction for the terminal. Fair odds are 1 / probability, with no margin."""
    outcomes = (
        (f"{prediction.home} win", prediction.p_home),
        ("Draw", prediction.p_draw),
        (f"{prediction.away} win", prediction.p_away),
    )
    width = max(len(name) for name, _ in outcomes)
    return "\n".join(
        [
            f"{prediction.home} v {prediction.away}, {prediction.day}",
            *(f"  {name:<{width}}  {p:6.1%}   fair odds {1 / p:.2f}" for name, p in outcomes),
            f"Expected goals: {prediction.home_goals:.2f} - {prediction.away_goals:.2f}",
            "Most likely score: {}-{}".format(*prediction.likeliest_score),
            f"Based on results up to {prediction.last_result}",
        ]
    )
