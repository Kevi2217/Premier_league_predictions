//! Command-line walk-forward forecasts with a time-weighted Dixon-Coles model.
//!
//! `plpred-engine INPUT` prints one line per forecast match, `day home away p_home p_draw p_away`,
//! ordered by day and then home team id. Probabilities have round-trip precision.
//!
//! `plpred-engine INPUT --repeat N` computes the forecasts N times and prints only the time taken
//! by each run, as `seconds S`. Reading, parsing and printing are not timed.
//!
//! The input format is described in `input.rs`. Exit codes: 0 success, 2 wrong usage, 3 unusable
//! input or a failed read or write, 4 no convergence, 5 settings that make tau non-positive.

mod error;
mod forecast;
mod input;
mod linalg;
mod model;

use std::hint::black_box;
use std::io::{self, BufWriter, Write};
use std::process::ExitCode;
use std::time::Instant;

use error::Error;
use forecast::walk_forward;

const USAGE: &str = "usage: plpred-engine INPUT [--repeat N], with N at least 1";

fn main() -> ExitCode {
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // Nothing useful can be done if standard error is closed.
            let _ = writeln!(io::stderr(), "error: {error}");
            ExitCode::from(error.exit_code())
        }
    }
}

fn run(arguments: &[std::ffi::OsString]) -> Result<(), Error> {
    let usage = || Error::Usage(USAGE.to_string());
    let (path, repeats) = match arguments {
        [path] => (path, None),
        [path, flag, count] if flag == "--repeat" => {
            let count = count.to_str().and_then(|text| text.parse::<u32>().ok());
            (path, Some(count.filter(|&n| n > 0).ok_or_else(usage)?))
        }
        _ => return Err(usage()),
    };
    let text = std::fs::read_to_string(path)
        .map_err(|error| Error::Input(format!("cannot read {}: {error}", path.display())))?;
    let input = input::parse(&text)?;

    let mut out = BufWriter::new(io::stdout().lock());
    if let Some(count) = repeats {
        for _ in 0..count {
            let start = Instant::now();
            black_box(walk_forward(black_box(&input))?);
            let seconds = start.elapsed().as_secs_f64();
            writeln!(out, "seconds {seconds}").map_err(write_error)?;
        }
    } else {
        for f in walk_forward(&input)? {
            let [home, draw, away] = f.probabilities;
            writeln!(out, "{} {} {} {home} {draw} {away}", f.day, f.home, f.away)
                .map_err(write_error)?;
        }
    }
    out.flush().map_err(write_error)
}

fn write_error(error: io::Error) -> Error {
    Error::Input(format!("cannot write the output: {error}"))
}
