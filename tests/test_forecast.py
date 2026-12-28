import math
from collections.abc import Callable
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from plpred import forecast
from plpred.data import Match
from plpred.forecast import Forecast, previous_season, walk_forward
from plpred.model import FittedModel, Settings, fit

SETTINGS = Settings(half_life_days=200, ridge=5, promoted_shift=0.3)
SEASON = "2022/23"


def make_league() -> list[Match]:
    """Two matches a week in each of three seasons.

    E is absent only from the middle season, so in the last one it is promoted despite having
    played before.
    """
    rng = np.random.default_rng(7)
    matches = []
    for year, clubs in ((2020, [*"ABCE"]), (2021, [*"ABCD"]), (2022, [*"ABCE"])):
        first, second, third, fourth = clubs
        rounds = [
            ((first, second), (third, fourth)),
            ((first, third), (fourth, second)),
            ((first, fourth), (second, third)),
        ]
        rounds += [tuple((away, home) for home, away in pairs) for pairs in rounds]  # type: ignore[misc]
        for week, pairs in enumerate(rounds):
            day = date(year, 8, 6) + timedelta(weeks=week)
            for home, away in pairs:
                goals = int(rng.poisson(1.6)), int(rng.poisson(1.2))
                label = f"{year}/{year - 1999}"
                matches.append(Match(label, day, home, away, *goals, 2.0, 3.5, 4.0))
    return matches


LEAGUE = make_league()
DAYS = sorted({match.date for match in LEAGUE if match.season == SEASON})
CUTOFF = DAYS[2]


def probabilities(matches: list[Match]) -> dict[tuple[date, str], tuple[float, float, float]]:
    return {
        (f.match.date, f.match.home): (f.p_home, f.p_draw, f.p_away)
        for f in walk_forward(matches, [SEASON], SETTINGS)
    }


def rescore(changed: Callable[[Match], bool]) -> list[Match]:
    return [replace(m, home_goals=m.home_goals + 2) if changed(m) else m for m in LEAGUE]


def test_forecasts_each_match_once_in_order() -> None:
    forecasts = walk_forward(LEAGUE[::-1], ["2022/23", "2021/22"], SETTINGS)
    expected = sorted((m for m in LEAGUE if m.season != "2020/21"), key=lambda m: (m.date, m.home))
    assert [f.match for f in forecasts] == expected
    for f in forecasts:
        assert min(f.p_home, f.p_draw, f.p_away) > 0
        assert f.p_home + f.p_draw + f.p_away == pytest.approx(1, abs=1e-12)


def test_matches_a_direct_fit_on_earlier_matches() -> None:
    history = [m for m in LEAGUE if m.date < CUTOFF]
    fitted = fit(history, CUTOFF, "ABCE", "E", SETTINGS)
    expected = [
        Forecast(m, *fitted.probabilities(m.home, m.away))
        for m in sorted(LEAGUE, key=lambda m: m.home)
        if m.date == CUTOFF
    ]
    forecasts = walk_forward(LEAGUE, [SEASON], SETTINGS)
    assert [f for f in forecasts if f.match.date == CUTOFF] == expected


def test_same_day_and_later_scores_change_no_forecast() -> None:
    before, after = probabilities(LEAGUE), probabilities(rescore(lambda m: m.date >= CUTOFF))
    known = [key for key in before if key[0] <= CUTOFF]
    assert len(known) == 6
    assert {key: before[key] for key in known} == {key: after[key] for key in known}
    assert all(before[key] != after[key] for key in before if key[0] > CUTOFF)


def test_an_earlier_score_changes_later_forecasts() -> None:
    before, after = probabilities(LEAGUE), probabilities(rescore(lambda m: m.date == DAYS[1]))
    assert all((before[key] == after[key]) == (key[0] <= DAYS[1]) for key in before)


def test_odds_change_no_forecast() -> None:
    blind = [replace(m, odds_home=math.nan, odds_draw=math.nan, odds_away=math.nan) for m in LEAGUE]
    assert probabilities(blind) == probabilities(LEAGUE)


def test_fits_once_per_date_with_clubs_absent_last_season_as_promoted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[date, set[str], set[str], date]] = []

    def spy(
        matches: list[Match], day: date, teams: set[str], promoted: set[str], settings: Settings
    ) -> FittedModel:
        calls.append((day, teams, promoted, max(m.date for m in matches)))
        return fit(matches, day, teams, promoted, settings)

    monkeypatch.setattr(forecast, "fit", spy)
    walk_forward(LEAGUE, [SEASON], SETTINGS)
    assert [call[0] for call in calls] == DAYS
    assert all(teams == set("ABCE") and new == {"E"} for _, teams, new, _ in calls)
    assert all(latest < day for day, _, _, latest in calls)


@pytest.mark.parametrize(
    ("season", "missing"), [("2020/21", "2019/20"), ("2023/24", "2023/24"), ("2024/25", "2024/25")]
)
def test_refuses_season_without_data(season: str, missing: str) -> None:
    with pytest.raises(ValueError, match=f"cannot forecast {season}: no matches from {missing}"):
        walk_forward(LEAGUE, [season], SETTINGS)


def test_previous_season() -> None:
    assert previous_season("2022/23") == "2021/22"
    assert previous_season("2000/01") == "1999/00"
