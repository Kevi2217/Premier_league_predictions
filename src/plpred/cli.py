"""Command-line interface.

To add a subcommand, write a handler that takes the parsed arguments and returns an exit code,
then register it in ``build_parser``.
"""

import argparse
import csv
import json
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import astuple
from datetime import date
from pathlib import Path

from plpred.benchmark import benchmark
from plpred.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_FROZEN_PATH,
    Config,
    ConfigError,
    LockError,
    load_config,
    require_frozen,
    require_unlocked,
    write_frozen,
)
from plpred.data import DEFAULT_RAW_DIR, DataError
from plpred.evaluate import describe_tuning, evaluate, tune
from plpred.model import Settings
from plpred.predict import PredictionError, describe, load_all_matches, predict
from plpred.rust_engine import EngineError
from plpred.validate import load_matches, summarise, validate_raw

DEFAULT_RESULTS_DIR = Path("results")

Handler = Callable[[argparse.Namespace], int]


def write_json(path: Path, value: object) -> None:
    """Write indented JSON with LF line endings on every platform."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    """Write CSV with LF line endings. Floats keep every digit, and None becomes empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def run_validate_data(args: argparse.Namespace) -> int:
    """Check the raw data and record what was found, removing any earlier record first."""
    output = args.results_dir / "data_validation.json"
    output.unlink(missing_ok=True)
    summary = summarise(validate_raw(args.raw_dir))
    write_json(output, {"seasons": summary})
    print(f"{len(summary)} seasons valid; wrote {output}")
    return 0


def run_tune(args: argparse.Namespace) -> int:
    """Search the grid on the validation seasons. No configuration is read."""
    result = tune(load_matches(args.raw_dir))
    write_csv(
        args.results_dir / "tuning.csv",
        ("half_life_days", "ridge", "promoted_shift", "log_loss", "feasible"),
        [
            (*astuple(setting), loss, str(loss is not None).lower())
            for setting, loss in sorted(result.scores.items(), key=lambda item: astuple(item[0]))
        ],
    )
    output = args.results_dir / "tuning.json"
    write_json(output, describe_tuning(result))
    print(f"best of {len(result.scores)} settings: {result.winner}; wrote {output}")
    return 0


def require_tuned(config: Config, tuning_path: Path) -> None:
    """Raise ConfigError unless the configured model settings are the recorded winner."""
    try:
        winner = json.loads(tuning_path.read_text(encoding="utf-8"))["winner"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ConfigError(f"no usable tuning result at {tuning_path}: {error!r}") from error
    configured = {
        "half_life_days": config.half_life_days,
        "ridge": config.ridge,
        "promoted_shift": config.promoted_shift,
    }
    if winner != configured:
        raise ConfigError(f"configured settings {configured} are not the tuned winner {winner}")


def run_freeze(args: argparse.Namespace) -> int:
    """Lock the configuration, provided that it holds the tuned settings."""
    config = load_config(args.config)
    require_tuned(config, args.results_dir / "tuning.json")
    write_frozen(config, args.frozen)
    print(f"{args.frozen} locks configuration {config.sha256()}")
    return 0


def _evaluate_and_write(
    args: argparse.Namespace, config: Config, seasons: Sequence[str], name: str
) -> int:
    require_unlocked(seasons, config, args.frozen)
    report, forecasts = evaluate(load_matches(args.raw_dir), seasons, config, args.frozen)
    write_csv(
        args.results_dir / f"{name}_forecasts.csv",
        ("date", "home", "away", "p_home", "p_draw", "p_away"),
        [
            (f.match.date, f.match.home, f.match.away, f.p_home, f.p_draw, f.p_away)
            for f in forecasts
        ],
    )
    output = args.results_dir / f"{name}.json"
    write_json(output, report)
    print(f"evaluated {len(forecasts)} matches; wrote {output}")
    return 0


def run_validation(args: argparse.Namespace) -> int:
    """Evaluate the configuration on the validation seasons."""
    config = load_config(args.config)
    return _evaluate_and_write(args, config, config.validation_seasons, "validation")


def run_test(args: argparse.Namespace) -> int:
    """Evaluate the configuration on the test seasons, which needs a matching lock."""
    config = load_config(args.config)
    return _evaluate_and_write(args, config, config.test_seasons, "test")


def run_predict(args: argparse.Namespace) -> int:
    """Print the forecast of one fixture at the frozen settings. Nothing is written."""
    config = load_config(args.config)
    require_frozen(config, args.frozen)
    settings = Settings(config.half_life_days, config.ridge, config.promoted_shift)
    matches = load_all_matches(args.raw_dir)
    print(describe(predict(matches, args.home, args.away, args.date or date.today(), settings)))
    return 0


def run_benchmark(args: argparse.Namespace) -> int:
    """Time the Python and Rust versions at the frozen settings, on the validation seasons."""
    config = load_config(args.config)
    require_frozen(config, args.frozen)
    settings = Settings(config.half_life_days, config.ridge, config.promoted_shift)
    output = args.results_dir / "benchmark.json"
    write_json(output, benchmark(load_matches(args.raw_dir), settings))
    print(f"wrote {output}")
    return 0


def run_all(args: argparse.Namespace) -> int:
    """Reproduce every result except timings. The configuration must already be frozen."""
    config = load_config(args.config)
    require_unlocked(config.test_seasons, config, args.frozen)  # fail before the slow steps
    run_validate_data(args)
    run_tune(args)
    require_tuned(config, args.results_dir / "tuning.json")
    run_validation(args)
    return run_test(args)


def _iso_date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a YYYY-MM-DD date") from None


def build_parser() -> argparse.ArgumentParser:
    """Build the parser with every subcommand registered."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    common.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    common.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    common.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN_PATH)

    parser = argparse.ArgumentParser(prog="plpred", description="Premier League forecasts")
    commands = parser.add_subparsers(dest="command", required=True)

    def register(name: str, handler: Handler, description: str) -> argparse.ArgumentParser:
        command = commands.add_parser(
            name, parents=[common], help=description, description=description
        )
        command.set_defaults(handler=handler)
        return command

    register("validate-data", run_validate_data, "check the raw data files")
    register("tune", run_tune, "choose the model settings on the validation seasons")
    register("validation", run_validation, "evaluate the configuration on the validation seasons")
    register("freeze", run_freeze, "lock the tuned configuration")
    register("test", run_test, "evaluate the frozen configuration on the test seasons")
    register("benchmark", run_benchmark, "time the Python and Rust versions")
    register("all", run_all, "reproduce every result except timings")

    single = register("predict", run_predict, "forecast one fixture")
    single.add_argument("home", help="home club, for example Arsenal")
    single.add_argument("away", help='away club, for example "Man United"')
    single.add_argument("--date", type=_iso_date, help="match date, YYYY-MM-DD (default: today)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one subcommand. Bad input, or a missing lock or engine, returns 1."""
    args = build_parser().parse_args(argv)
    handler: Handler = args.handler
    try:
        return handler(args)
    except (DataError, ConfigError, LockError, EngineError, PredictionError) as error:
        print(error, file=sys.stderr)
        return 1
