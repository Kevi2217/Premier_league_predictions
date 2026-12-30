//! The input format: UTF-8 text, one record per line, fields separated by single spaces.
//!
//! ```text
//! plpred-engine 1                      format name and version
//! half_life_days 365.0
//! ridge 3.0
//! promoted_shift 0.15
//! teams 25                             team ids are 0 to 24
//! forecast 2022 2023                   seasons to forecast
//! matches 1140                         number of lines that follow
//! 737680 2020 7 0 0 3                  day season home away home_goals away_goals
//! end                                  last line, which shows that the file is complete
//! ```
//!
//! A season is the year it starts in, so season S - 1 is the one immediately before S. A day is a
//! count of days from any fixed origin. Matches may come in any order.

use crate::error::Error;
use crate::model::{Match, Settings};
use std::str::FromStr;

const HEADER: &str = "plpred-engine 1";
const MAX_TEAMS: usize = 1000;

#[derive(Debug)]
pub struct Input {
    pub settings: Settings,
    pub teams: usize,
    pub seasons: Vec<u16>,
    pub matches: Vec<Match>,
}

/// Reads lines while tracking the line number for error messages.
struct Reader<'a> {
    lines: std::str::Lines<'a>,
    number: usize,
}

impl<'a> Reader<'a> {
    fn next(&mut self) -> Result<&'a str, Error> {
        self.number += 1;
        self.lines
            .next()
            .ok_or_else(|| self.error("unexpected end of file"))
    }

    fn error(&self, message: &str) -> Error {
        Error::Input(format!("line {}: {message}", self.number))
    }

    /// Read a line that starts with `key` and return the rest.
    fn value(&mut self, key: &str) -> Result<&'a str, Error> {
        self.next()?
            .strip_prefix(key)
            .and_then(|rest| rest.strip_prefix(' '))
            .ok_or_else(|| self.error(&format!("expected '{key} ...'")))
    }

    fn number<T: FromStr>(&self, text: &str, name: &str) -> Result<T, Error> {
        text.parse()
            .map_err(|_| self.error(&format!("{name} is '{text}', which is not valid")))
    }

    fn setting(&mut self, key: &str, valid: fn(f64) -> bool) -> Result<f64, Error> {
        let text = self.value(key)?;
        let value: f64 = self.number(text, key)?;
        if value.is_finite() && valid(value) {
            Ok(value)
        } else {
            Err(self.error(&format!("{key} is {value}, which is out of range")))
        }
    }

    fn match_record(&self, line: &str, teams: usize) -> Result<Match, Error> {
        let fields: Vec<&str> = line.split(' ').collect();
        let [day, season, home, away, home_goals, away_goals] = fields[..] else {
            return Err(self.error(&format!("{} fields, expected 6", fields.len())));
        };
        let team = |text, name| match self.number::<usize>(text, name)? {
            id if id < teams => Ok(id),
            id => Err(self.error(&format!("{name} is {id}, but there are {teams} teams"))),
        };
        let result = Match {
            day: self.number(day, "day")?,
            season: self.number(season, "season")?,
            home: team(home, "home")?,
            away: team(away, "away")?,
            home_goals: self.number(home_goals, "home_goals")?,
            away_goals: self.number(away_goals, "away_goals")?,
        };
        if result.home == result.away {
            return Err(self.error("a team cannot play itself"));
        }
        Ok(result)
    }
}

pub fn parse(text: &str) -> Result<Input, Error> {
    let mut reader = Reader {
        lines: text.lines(),
        number: 0,
    };
    if reader.next()? != HEADER {
        return Err(reader.error(&format!("expected '{HEADER}'")));
    }
    let settings = Settings {
        half_life_days: reader.setting("half_life_days", |x| x > 0.0)?,
        ridge: reader.setting("ridge", |x| x > 0.0)?,
        promoted_shift: reader.setting("promoted_shift", |_| true)?,
    };

    let count = reader.value("teams")?;
    let teams: usize = reader.number(count, "teams")?;
    if teams > MAX_TEAMS {
        return Err(reader.error(&format!("more than {MAX_TEAMS} teams")));
    }

    let mut seasons: Vec<u16> = Vec::new();
    for text in reader.value("forecast")?.split(' ') {
        let season = reader.number(text, "season")?;
        if seasons.contains(&season) {
            return Err(reader.error(&format!("season {season} is repeated")));
        }
        seasons.push(season);
    }

    let count = reader.value("matches")?;
    let count: usize = reader.number(count, "matches")?;
    let mut matches = Vec::new();
    for _ in 0..count {
        let line = reader.next()?;
        matches.push(reader.match_record(line, teams)?);
    }
    if reader.next()? != "end" {
        return Err(reader.error(&format!("expected 'end' after {count} matches")));
    }
    if reader.lines.next().is_some() {
        return Err(Error::Input("text after 'end'".to_string()));
    }
    Ok(Input {
        settings,
        teams,
        seasons,
        matches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = "plpred-engine 1\nhalf_life_days 365.5\nridge 3\npromoted_shift 0.15\n\
        teams 3\nforecast 2022 2023\nmatches 2\n10 2021 0 1 2 1\n17 2022 2 0 0 3\nend\n";

    #[test]
    fn reads_every_field() {
        let input = parse(GOOD).unwrap();
        assert_eq!(input.settings.half_life_days, 365.5);
        assert_eq!(input.settings.ridge, 3.0);
        assert_eq!(input.settings.promoted_shift, 0.15);
        assert_eq!((input.teams, input.seasons), (3, vec![2022, 2023]));
        assert_eq!(input.matches.len(), 2);
        let expected = Match {
            day: 17,
            season: 2022,
            home: 2,
            away: 0,
            home_goals: 0,
            away_goals: 3,
        };
        assert_eq!(input.matches[1], expected);
    }

    #[test]
    fn accepts_windows_line_endings() {
        assert_eq!(parse(&GOOD.replace('\n', "\r\n")).unwrap().matches.len(), 2);
    }

    #[test]
    fn rejects_malformed_input_with_a_clear_message() {
        for (old, new, message) in [
            ("engine 1", "engine 2", "line 1: expected 'plpred-engine 1'"),
            ("ridge 3", "rigde 3", "line 3: expected 'ridge ...'"),
            ("ridge 3", "ridge", "line 3: expected 'ridge ...'"),
            (
                "ridge 3",
                "ridge x",
                "line 3: ridge is 'x', which is not valid",
            ),
            (
                "ridge 3",
                "ridge 0",
                "line 3: ridge is 0, which is out of range",
            ),
            (
                "365.5",
                "inf",
                "line 2: half_life_days is inf, which is out of range",
            ),
            (
                "0.15",
                "NaN",
                "line 4: promoted_shift is NaN, which is out of range",
            ),
            (
                "teams 3",
                "teams -3",
                "line 5: teams is '-3', which is not valid",
            ),
            ("teams 3", "teams 1001", "line 5: more than 1000 teams"),
            (
                "teams 3",
                "teams 2",
                "line 9: home is 2, but there are 2 teams",
            ),
            ("2022 2023", "2022 2022", "line 6: season 2022 is repeated"),
            (
                "2022 2023",
                "2022  2023",
                "line 6: season is '', which is not valid",
            ),
            ("matches 2", "matches 3", "line 10: 1 fields, expected 6"),
            (
                "matches 2",
                "matches 1",
                "line 9: expected 'end' after 1 matches",
            ),
            ("0 1 2 1", "0 1 2", "line 8: 5 fields, expected 6"),
            ("0 1 2 1", "0 1 2 1 1", "line 8: 7 fields, expected 6"),
            ("0 1 2 1", "1 1 2 1", "line 8: a team cannot play itself"),
            (
                "0 1 2 1",
                "0 1 -2 1",
                "line 8: home_goals is '-2', which is not valid",
            ),
            (
                "0 1 2 1",
                "0 1 2 1.5",
                "line 8: away_goals is '1.5', which is not valid",
            ),
            (
                "10 2021",
                "9999999999 2021",
                "line 8: day is '9999999999', which is not valid",
            ),
            ("end\n", "", "line 10: unexpected end of file"),
            ("end\n", "en", "line 10: expected 'end' after 2 matches"),
            ("end\n", "end\n\n", "text after 'end'"),
        ] {
            assert!(GOOD.contains(old));
            let error = parse(&GOOD.replacen(old, new, 1)).unwrap_err();
            assert_eq!(error, Error::Input(message.to_string()), "{new}");
        }
    }

    #[test]
    fn rejects_every_truncation() {
        let complete = GOOD.trim_end().len();
        for length in 0..complete {
            assert!(parse(&GOOD[..length]).is_err(), "{length} bytes");
        }
        assert!(parse(&GOOD[..complete]).is_ok());
    }
}
