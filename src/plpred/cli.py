"""Command-line interface.

To add a subcommand, write a handler that takes the parsed arguments and returns an exit code,
then register it in ``build_parser``.
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from plpred.data import DEFAULT_RAW_DIR, DataError
from plpred.validate import summarise, validate_raw

DEFAULT_RESULTS_DIR = Path("results")

Handler = Callable[[argparse.Namespace], int]


def write_json(path: Path, value: object) -> None:
    """Write indented JSON with LF line endings on every platform."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def run_validate_data(args: argparse.Namespace) -> int:
    """Check the raw data and record what was found, removing any earlier record first."""
    output = args.results_dir / "data_validation.json"
    output.unlink(missing_ok=True)
    summary = summarise(validate_raw(args.raw_dir))
    write_json(output, {"seasons": summary})
    print(f"{len(summary)} seasons valid; wrote {output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the parser with every subcommand registered."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    common.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)

    parser = argparse.ArgumentParser(prog="plpred", description="Premier League forecasts")
    commands = parser.add_subparsers(dest="command", required=True)

    def register(name: str, handler: Handler, description: str) -> None:
        command = commands.add_parser(
            name, parents=[common], help=description, description=description
        )
        command.set_defaults(handler=handler)

    register("validate-data", run_validate_data, "check the raw data files")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one subcommand; invalid data prints every problem and returns 1."""
    args = build_parser().parse_args(argv)
    handler: Handler = args.handler
    try:
        return handler(args)
    except DataError as error:
        print(error, file=sys.stderr)
        return 1
