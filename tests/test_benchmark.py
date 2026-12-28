import getpass
import json
import platform
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from plpred import benchmark as module
from plpred.benchmark import Measurements, benchmark, measure
from plpred.data import BURN_IN_SEASONS, VALIDATION_SEASONS, Match
from plpred.evaluate import parallel_map
from plpred.fast import fast_walk_forward
from plpred.model import Settings
from plpred.rust_engine import EngineError
from plpred.validate import load_matches

SETTINGS = Settings(240, 10, 0.3)
EARLY = BURN_IN_SEASONS + VALIDATION_SEASONS


@pytest.fixture
def matches(raw_dir: Path) -> list[Match]:
    return load_matches(raw_dir)


def test_measures_in_turn_after_one_unrecorded_run(
    monkeypatch: pytest.MonkeyPatch, matches: list[Match]
) -> None:
    order: list[str] = []

    def record(name: str) -> None:
        original = getattr(module, name)

        def spy(*arguments: Any, **options: Any) -> Any:
            order.append(name)
            if name == "time_walk_forward":
                assert options == {"repeats": 2}
                return [100.0, 0.5]
            return original(*arguments, **options)

        monkeypatch.setattr(module, name, spy)

    for name in ("walk_forward", "fast_walk_forward", "rust_walk_forward", "time_walk_forward"):
        record(name)
    result = measure([m for m in matches if m.season in EARLY], SETTINGS, 2)
    assert order[:3] == ["rust_walk_forward", "fast_walk_forward", "walk_forward"]
    assert order[3:] == ["walk_forward", "fast_walk_forward", "time_walk_forward"] * 2
    assert result.seconds["rust"] == [0.5, 0.5]  # the engine's own warm-up is left out
    assert [len(seconds) for seconds in result.seconds.values()] == [2, 2, 2]
    assert max(result.differences.values()) <= 1e-7


def test_reports_the_largest_difference(
    monkeypatch: pytest.MonkeyPatch, matches: list[Match]
) -> None:
    def shifted(*arguments: Any) -> Any:
        first, *rest = fast_walk_forward(*arguments)
        return [replace(first, p_draw=first.p_draw + 0.25), *rest]

    early = [m for m in matches if m.season in EARLY]
    monkeypatch.setattr(module, "fast_walk_forward", shifted)
    differences = measure(early, SETTINGS, 0).differences
    assert differences["fast"] == pytest.approx(0.25, abs=1e-6)
    assert differences["rust"] <= 1e-7  # compared with the reference, not with fast
    monkeypatch.setattr(module, "fast_walk_forward", lambda *_: fast_walk_forward(*_)[1:])
    with pytest.raises(ValueError, match="different matches"):
        measure(early, SETTINGS, 0)


def test_report(monkeypatch: pytest.MonkeyPatch, matches: list[Match]) -> None:
    received: list[set[str]] = []
    canned = Measurements(
        {"reference": [9.0, 8.0, 100.0], "fast": [1.0, 3.0, 2.0], "rust": [0.5, 0.25, 0.75]},
        {"fast": 1e-10, "rust": 2e-10},
    )

    def run(function: Callable[[int], Measurements], items: Sequence[int]) -> list[Measurements]:
        assert items == [module.RUNS]
        history = function.args[0]  # type: ignore[attr-defined]
        received.append({match.season for match in history})
        return [canned]

    monkeypatch.setattr(module, "parallel_map", run)
    report: Any = json.loads(json.dumps(benchmark(matches, SETTINGS)))
    assert received == [set(EARLY)]
    assert report["matches"] == 760
    summary = {k: v for k, v in report["seconds"]["reference"].items() if k != "timed"}
    assert summary == {"median": 9, "min": 8, "max": 100, "runs": [9, 8, 100]}
    assert report["speed_up_by_median"] == {
        "fast_over_reference": 4.5,
        "rust_over_reference": 18,
        "rust_over_fast": 4,
    }
    assert report["largest_probability_difference_from_reference"] == canned.differences


def test_enough_runs() -> None:
    assert module.RUNS >= 9


def test_environment_names_no_user_or_host(
    monkeypatch: pytest.MonkeyPatch, matches: list[Match]
) -> None:
    empty = Measurements({name: [1.0] for name in module.TIMED}, {})
    monkeypatch.setattr(module, "parallel_map", lambda *_: [empty])
    report: Any = benchmark(matches, SETTINGS)
    environment = report["environment"]
    assert re.fullmatch(r"\d+\.\d+\.\d+\S*", environment["python"])
    assert environment["cpu"]
    text = json.dumps(report).lower()
    for private in (getpass.getuser(), platform.node()):
        assert not re.search(rf"\b{re.escape(private.lower())}\b", text)


def test_runs_in_a_worker_process_and_reports_a_missing_engine(matches: list[Match]) -> None:
    """The real process pool: one run of every version, then an error raised in the worker."""
    early = [m for m in matches if m.season in EARLY]
    [result] = parallel_map(_measure_once, [early])
    assert all(len(seconds) == 1 and seconds[0] > 0 for seconds in result.seconds.values())
    with pytest.raises(EngineError, match="cargo build"):
        parallel_map(_measure_without_engine, [early])


def _measure_once(matches: list[Match]) -> Measurements:
    return measure(matches, SETTINGS, 1)


def _measure_without_engine(matches: list[Match]) -> Measurements:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("plpred.rust_engine.ENGINE_PATH", Path("absent"))
        return measure(matches, SETTINGS, 1)
