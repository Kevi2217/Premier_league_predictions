import csv
import json
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from plpred import benchmark as benchmark_module
from plpred import evaluate as evaluate_module
from plpred import rust_engine
from plpred.cli import main
from plpred.data import VALIDATION_SEASONS
from plpred.forecast import walk_forward
from plpred.model import Settings
from plpred.validate import load_matches

SETTINGS = {"half_life_days": 240.0, "ridge": 3.0, "promoted_shift": 0.15}
TOML = """\
half_life_days = 240
ridge = 3.0
promoted_shift = 0.15
bet_threshold = 0.05
bootstrap_resamples = 20
seed = 7
burn_in_seasons = ["2020/21", "2021/22"]
validation_seasons = ["2022/23", "2023/24"]
test_seasons = ["2024/25", "2025/26"]
"""
FORECAST_HEADER = ["date", "home", "away", "p_home", "p_draw", "p_away"]


class Project:
    """A project directory in which commands are run, counting the parallel jobs they start."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.jobs = 0
        self.reset_config()
        self.results.mkdir()
        self.record_winner(SETTINGS)

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def lock(self) -> Path:
        return self.root / "FROZEN.json"

    def record_winner(self, winner: dict[str, float]) -> None:
        content = json.dumps({"winner": winner})
        (self.results / "tuning.json").write_text(content, encoding="utf-8")

    def reset_config(self) -> None:
        (self.root / "config.toml").write_text(TOML, encoding="utf-8")

    def edit_config(self, old: str, new: str) -> None:
        assert old in TOML
        (self.root / "config.toml").write_text(TOML.replace(old, new), encoding="utf-8")

    def outputs(self) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in sorted(self.results.iterdir())}

    def run_map(self, function: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
        self.jobs += len(items)
        return [function(item) for item in items]


@pytest.fixture
def project(raw_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Project:
    """Default paths are used throughout, relative to a temporary working directory."""
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    shutil.move(raw_dir, root / "data" / "raw")
    monkeypatch.chdir(root)
    project = Project(root)
    monkeypatch.setattr(evaluate_module, "parallel_map", project.run_map)
    monkeypatch.setattr(benchmark_module, "parallel_map", project.run_map)
    monkeypatch.setattr(benchmark_module, "RUNS", 1)
    monkeypatch.setattr(evaluate_module, "HALF_LIVES", (240.0,))
    monkeypatch.setattr(evaluate_module, "RIDGES", (3.0,))
    monkeypatch.setattr(evaluate_module, "PROMOTED_SHIFTS", (0.0, 0.15))
    monkeypatch.setattr(evaluate_module, "MAX_EXTENSIONS", 0)
    return project


def freeze_tuned(project: Project) -> None:
    """Tune, copy the winner into the configuration, and freeze it."""
    assert main(["tune"]) == 0
    shift = json.loads((project.results / "tuning.json").read_bytes())["winner"]["promoted_shift"]
    project.edit_config("promoted_shift = 0.15", f"promoted_shift = {shift}")
    assert main(["freeze"]) == 0


def test_tune_writes_every_setting_without_a_config(project: Project) -> None:
    (project.root / "config.toml").unlink()
    (project.results / "tuning.json").unlink()
    assert main(["tune"]) == 0
    with (project.results / "tuning.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(r["half_life_days"], r["ridge"], r["promoted_shift"]) for r in rows] == [
        ("240.0", "3.0", "0.0"),
        ("240.0", "3.0", "0.15"),
    ]
    assert {row["feasible"] for row in rows} == {"true"}
    summary = json.loads((project.results / "tuning.json").read_bytes())
    assert summary["log_loss"] == min(float(row["log_loss"]) for row in rows)
    assert summary["seasons"] == ["2022/23", "2023/24"]


def test_tune_records_infeasible_settings(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        evaluate_module, "score_setting", lambda _, s: None if s.promoted_shift else 1.5
    )
    assert main(["tune"]) == 0
    lines = (project.results / "tuning.csv").read_text(encoding="utf-8").splitlines()
    assert lines[1:] == ["240.0,3.0,0.0,1.5,true", "240.0,3.0,0.15,,false"]


def test_tuning_is_unaffected_by_test_results(project: Project) -> None:
    assert main(["tune"]) == 0
    before = project.outputs()
    for year in ("2024", "2025"):
        path = project.root / "data" / "raw" / f"{year}.csv"
        lines = path.read_text(encoding="utf-8").splitlines()
        changed = [
            ",".join([*line.split(",")[:4], "9", "0", "H", "1.1", "9.0", "30.0"])
            for line in lines[1:]
        ]
        path.write_text("\n".join([lines[0], *changed]) + "\n", encoding="utf-8")
    assert main(["tune"]) == 0
    assert project.outputs() == before


def test_validation_writes_forecasts_at_full_precision(project: Project) -> None:
    assert main(["validation"]) == 0
    with (project.results / "validation_forecasts.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    assert rows[0] == FORECAST_HEADER
    assert len(rows) == 761
    assert (rows[1][0], rows[1][1]) == ("2022-08-01", "Team 00")
    expected = walk_forward(
        load_matches(Path("data/raw")), VALIDATION_SEASONS, Settings(240, 3, 0.15)
    )
    assert rows[1:] == [
        [str(f.match.date), f.match.home, f.match.away, *map(repr, (f.p_home, f.p_draw, f.p_away))]
        for f in expected
    ]
    assert (
        json.loads((project.results / "validation.json").read_bytes())["matches"]["pooled"] == 760
    )
    assert not project.lock.exists()


def test_freeze_needs_the_tuned_winner(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    project.record_winner(SETTINGS | {"ridge": 10.0})
    assert main(["freeze"]) == 1
    assert "not the tuned winner" in capsys.readouterr().err
    (project.results / "tuning.json").unlink()
    assert main(["freeze"]) == 1
    assert "no usable tuning result" in capsys.readouterr().err
    assert not project.lock.exists()
    project.record_winner(SETTINGS)
    assert main(["freeze"]) == 0
    assert json.loads(project.lock.read_bytes())["settings"]["ridge"] == 3.0


@pytest.mark.parametrize("command", ["test", "benchmark", "all"])
@pytest.mark.parametrize("state", ["missing", "malformed", "stale", "edited config"])
def test_locked_commands_refuse_and_compute_nothing(
    project: Project, capsys: pytest.CaptureFixture[str], command: str, state: str
) -> None:
    if state == "malformed":
        project.lock.write_text("{}", encoding="utf-8")
    elif state == "stale":  # frozen with another threshold, which has since been changed back
        project.edit_config("bet_threshold = 0.05", "bet_threshold = 0.1")
        assert main(["freeze"]) == 0
        project.reset_config()
    elif state == "edited config":
        assert main(["freeze"]) == 0
        project.edit_config("seed = 7", "seed = 8")
    before = project.outputs()
    assert main([command]) == 1
    assert "FROZEN.json" in capsys.readouterr().err
    assert project.jobs == 0
    assert project.outputs() == before


def test_test_command_covers_only_test_seasons(project: Project) -> None:
    assert main(["freeze"]) == 0
    assert main(["test"]) == 0
    report = json.loads((project.results / "test.json").read_bytes())
    assert report["matches"] == {"2024/25": 380, "2025/26": 380, "pooled": 760}
    lines = (project.results / "test_forecasts.csv").read_text(encoding="utf-8").splitlines()
    assert lines[1].startswith("2024-08-01,")
    assert len(lines) == 761


def test_all_is_reproducible_byte_for_byte(project: Project) -> None:
    freeze_tuned(project)
    locked = project.lock.read_bytes()
    assert main(["all"]) == 0
    first = project.outputs()
    assert sorted(first) == [
        "data_validation.json",
        "test.json",
        "test_forecasts.csv",
        "tuning.csv",
        "tuning.json",
        "validation.json",
        "validation_forecasts.csv",
    ]
    assert not any(b"\r" in content for content in first.values())
    assert main(["all"]) == 0
    assert project.outputs() == first
    assert project.lock.read_bytes() == locked


def test_all_stops_if_tuning_no_longer_agrees(
    project: Project, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["freeze"]) == 0
    monkeypatch.setattr(evaluate_module, "RIDGES", (10.0,))
    assert main(["all"]) == 1
    assert "not the tuned winner" in capsys.readouterr().err
    assert "test.json" not in project.outputs()
    assert "validation.json" not in project.outputs()


def test_missing_config_is_a_clean_error(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    (project.root / "config.toml").unlink()
    for command in ("validation", "freeze", "test", "benchmark", "all"):
        assert main([command]) == 1
        assert "cannot load config.toml" in capsys.readouterr().err
    assert project.jobs == 0


def test_benchmark_writes_timings(project: Project) -> None:
    assert main(["freeze"]) == 0
    assert main(["benchmark"]) == 0
    report = json.loads((project.results / "benchmark.json").read_bytes())
    assert report["settings"] == SETTINGS
    assert "benchmark.json" in project.outputs()


def test_benchmark_without_the_engine_is_a_clean_error(
    project: Project, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(rust_engine, "ENGINE_PATH", project.root / "absent")
    assert main(["freeze"]) == 0
    assert main(["benchmark"]) == 1
    assert "cargo build --release" in capsys.readouterr().err
    assert "benchmark.json" not in project.outputs()
