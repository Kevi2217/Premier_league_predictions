use crate::error::Error;
use crate::input::Input;
use crate::model::{Fitter, Match};

#[derive(Debug, Clone, PartialEq)]
pub struct Forecast {
    pub day: i32,
    pub home: usize,
    pub away: usize,
    /// Home win, draw and away win.
    pub probabilities: [f64; 3],
}

/// Forecast every match of the requested seasons, ordered by day and then home team.
///
/// The model is refitted for each match day on strictly earlier days only. Which clubs play in a
/// season is public before it starts, so promoted clubs come from the season's whole fixture list.
pub fn walk_forward(input: &Input) -> Result<Vec<Forecast>, Error> {
    let mut matches = input.matches.clone();
    matches.sort_by_key(|m| (m.day, m.home));
    let mut targets: Vec<(Match, usize)> = Vec::new();
    let mut promoted = Vec::new();
    for (index, &season) in input.seasons.iter().enumerate() {
        promoted.push(promoted_clubs(&matches, season, input.teams)?);
        let fixtures = matches.iter().filter(|m| m.season == season);
        targets.extend(fixtures.map(|m| (*m, index)));
    }
    targets.sort_by_key(|(m, _)| (m.day, m.home));

    let mut fitter = Fitter::new(input.teams, input.settings);
    let mut forecasts = Vec::with_capacity(targets.len());
    for fixtures in targets.chunk_by(|(a, i), (b, j)| a.day == b.day && i == j) {
        let (Match { day, .. }, season) = fixtures[0];
        let history = &matches[..matches.partition_point(|m| m.day < day)];
        fitter.fit(history, day, &promoted[season])?;
        for (m, _) in fixtures {
            forecasts.push(Forecast {
                day,
                home: m.home,
                away: m.away,
                probabilities: fitter.probabilities(m.home, m.away)?,
            });
        }
    }
    Ok(forecasts)
}

/// Flag the clubs that play in `season` but did not play in the season immediately before it.
fn promoted_clubs(matches: &[Match], season: u16, teams: usize) -> Result<Vec<bool>, Error> {
    let clubs = |wanted: Option<u16>| {
        let mut present = vec![false; teams];
        for m in matches.iter().filter(|m| Some(m.season) == wanted) {
            present[m.home] = true;
            present[m.away] = true;
        }
        if present.contains(&true) {
            Ok(present)
        } else {
            let name = wanted.map_or("the season before 0".to_string(), |s| format!("season {s}"));
            Err(Error::Input(format!(
                "cannot forecast season {season}: no matches from {name}"
            )))
        }
    };
    let now = clubs(Some(season))?;
    let before = clubs(season.checked_sub(1))?;
    Ok(now
        .iter()
        .zip(before)
        .map(|(now, before)| *now && !before)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Settings;

    fn played(day: i32, season: u16, teams: (usize, usize), goals: (u32, u32)) -> Match {
        Match {
            day,
            season,
            home: teams.0,
            away: teams.1,
            home_goals: goals.0,
            away_goals: goals.1,
        }
    }

    /// Club 3 plays in 2020, misses 2021 and returns in 2022 in place of club 2.
    fn league() -> Input {
        Input {
            settings: Settings {
                half_life_days: 100.0,
                ridge: 1.0,
                promoted_shift: 0.3,
            },
            teams: 4,
            seasons: vec![2022],
            matches: vec![
                played(10, 2020, (0, 3), (1, 1)),
                played(10, 2020, (1, 2), (2, 0)),
                played(110, 2021, (2, 1), (0, 2)),
                played(117, 2021, (0, 1), (3, 1)),
                played(210, 2022, (3, 1), (1, 0)),
                played(217, 2022, (1, 0), (1, 1)),
                played(217, 2022, (0, 3), (2, 2)),
                played(224, 2022, (0, 1), (0, 1)),
            ],
        }
    }

    #[test]
    fn promoted_means_absent_from_the_season_immediately_before() {
        let matches = league().matches;
        assert_eq!(
            promoted_clubs(&matches, 2022, 4).unwrap(),
            [false, false, false, true]
        );
        assert_eq!(
            promoted_clubs(&matches, 2021, 4).unwrap(),
            [false, false, false, false]
        );
        for season in [0, 2020, 2023] {
            assert!(promoted_clubs(&matches, season, 4).is_err());
        }
    }

    #[test]
    fn forecasts_once_each_in_order() {
        let mut input = league();
        input.matches.reverse();
        input.seasons = vec![2022, 2021];
        let result = walk_forward(&input).unwrap();
        let order: Vec<_> = result.iter().map(|f| (f.day, f.home)).collect();
        assert_eq!(
            order,
            [(110, 2), (117, 0), (210, 3), (217, 0), (217, 1), (224, 0)]
        );
        for f in result {
            assert!((f.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-14);
            assert!(f.probabilities.iter().all(|&p| p > 0.0));
        }
    }

    #[test]
    fn same_day_and_later_scores_change_no_forecast() {
        let before = walk_forward(&league()).unwrap();
        let mut input = league();
        for m in input.matches.iter_mut().filter(|m| m.day >= 217) {
            m.home_goals += 2;
        }
        let after = walk_forward(&input).unwrap();
        assert_eq!(before[..3], after[..3]);
        assert_ne!(before[3], after[3]);
    }
}
