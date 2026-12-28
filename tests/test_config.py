import hashlib
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from plpred.config import (
    Config,
    ConfigError,
    LockError,
    load_config,
    require_frozen,
    require_unlocked,
    write_frozen,
)

TOML = """\
half_life_days = 365
ridge = 3.0
promoted_shift = 0.15
bet_threshold = 0.05
bootstrap_resamples = 10000
seed = 7
burn_in_seasons = ["2020/21", "2021/22"]
validation_seasons = ["2022/23", "2023/24"]
test_seasons = ["2024/25", "2025/26"]
"""
CANONICAL = (
    '{"bet_threshold":0.05,"bootstrap_resamples":10000,"burn_in_seasons":["2020/21","2021/22"],'
    '"half_life_days":365.0,"promoted_shift":0.15,"ridge":3.0,"seed":7,'
    '"test_seasons":["2024/25","2025/26"],"validation_seasons":["2022/23","2023/24"]}'
)


def load_text(tmp_path: Path, text: str) -> Config:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return load_text(tmp_path, TOML)


@pytest.fixture
def lock(tmp_path: Path) -> Path:
    return tmp_path / "FROZEN.json"


def test_loads_every_setting(config: Config) -> None:
    assert config == Config(
        half_life_days=365.0,
        ridge=3.0,
        promoted_shift=0.15,
        bet_threshold=0.05,
        bootstrap_resamples=10000,
        seed=7,
        burn_in_seasons=("2020/21", "2021/22"),
        validation_seasons=("2022/23", "2023/24"),
        test_seasons=("2024/25", "2025/26"),
    )
    with pytest.raises(FrozenInstanceError):
        config.seed = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("seed = 7\n", "", r"missing settings \['seed'\]"),
        ("seed = 7", "seed = 7\nextra = 1", r"unknown settings \['extra'\]"),
        ("seed = 7", "seed = ", "cannot load"),
        ("seed = 7", "seed = 7.0", "seed is 7.0"),
        ("seed = 7", "seed = true", "seed is True"),
        ("seed = 7", "seed = -1", "seed is -1"),
        ("= 10000", "= 0", "bootstrap_resamples is 0"),
        ("ridge = 3.0", 'ridge = "3"', "ridge is '3'"),
        ("ridge = 3.0", "ridge = true", "ridge is True"),
        ("ridge = 3.0", "ridge = nan", "ridge is nan"),
        ("ridge = 3.0", "ridge = 0", "ridge is 0"),
        ("= 365", "= 0", "half_life_days is 0"),
        ("= 365", "= inf", "half_life_days is inf"),
        ("= 0.15", "= -0.1", "promoted_shift is -0.1"),
        ("= 0.05", "= -0.1", "bet_threshold is -0.1"),
    ],
)
def test_rejects_bad_settings(tmp_path: Path, old: str, new: str, message: str) -> None:
    assert old in TOML
    with pytest.raises(ConfigError, match=message):
        load_text(tmp_path, TOML.replace(old, new))


def test_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot load"):
        load_config(tmp_path / "absent.toml")


def test_test_season_cannot_be_relabelled(tmp_path: Path) -> None:
    text = TOML.replace('"2023/24"]', '"2023/24", "2024/25"]').replace('["2024/25", ', "[")
    with pytest.raises(ConfigError, match="validation_seasons"):
        load_text(tmp_path, text)


def test_hash_is_of_canonical_json(config: Config, tmp_path: Path) -> None:
    assert config.sha256() == hashlib.sha256(CANONICAL.encode()).hexdigest()
    reordered = "# comment\n" + "\n".join(reversed(TOML.replace("365", "365.0").splitlines()))
    assert load_text(tmp_path, reordered).sha256() == config.sha256()


@pytest.mark.parametrize(
    "change",
    [
        {"half_life_days": 366},
        {"ridge": 3.1},
        {"promoted_shift": 0},
        {"bet_threshold": 0.06},
        {"bootstrap_resamples": 9999},
        {"seed": 8},
    ],
)
def test_any_changed_setting_breaks_the_lock(
    config: Config, lock: Path, change: dict[str, float]
) -> None:
    write_frozen(config, lock)
    require_frozen(config, lock)
    changed = replace(config, **change)  # type: ignore[arg-type]
    assert changed.sha256() != config.sha256()
    with pytest.raises(LockError, match="settings"):
        require_frozen(changed, lock)


def test_frozen_file_content(config: Config, lock: Path) -> None:
    write_frozen(config, lock)
    content = json.loads(lock.read_text(encoding="utf-8"))
    assert content == {"settings": json.loads(CANONICAL), "sha256": config.sha256()}


def test_freezing_again_never_replaces_a_lock(config: Config, lock: Path) -> None:
    write_frozen(config, lock)
    before = lock.read_bytes()
    write_frozen(config, lock)
    with pytest.raises(LockError, match="settings"):
        write_frozen(replace(config, seed=8), lock)
    assert lock.read_bytes() == before


def test_lock_with_only_one_part_matching_is_refused(config: Config, lock: Path) -> None:
    write_frozen(config, lock)
    content = json.loads(lock.read_text(encoding="utf-8"))
    lock.write_text(json.dumps(content | {"sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(LockError, match="hash"):
        require_frozen(config, lock)
    settings = content["settings"] | {"ridge": 10.0}
    lock.write_text(json.dumps(content | {"settings": settings}), encoding="utf-8")
    with pytest.raises(LockError, match="settings"):
        require_frozen(config, lock)


@pytest.mark.parametrize(
    "text", ["", "{", "[]", "null", "{}", '{"sha256": "x"}', '{"settings": NaN, "sha256": "x"}']
)
def test_malformed_lock_is_refused(config: Config, lock: Path, text: str) -> None:
    lock.write_text(text, encoding="utf-8")
    with pytest.raises(LockError, match="no usable lock"):
        require_frozen(config, lock)


def test_missing_or_unreadable_lock_is_refused(config: Config, lock: Path) -> None:
    with pytest.raises(LockError, match="no usable lock"):
        require_frozen(config, lock)
    lock.mkdir()
    with pytest.raises(LockError, match="no usable lock"):
        require_frozen(config, lock)


def test_early_seasons_need_no_lock(config: Config, lock: Path) -> None:
    require_unlocked(["2020/21", "2021/22", "2022/23", "2023/24"], config, lock)


@pytest.mark.parametrize("season", ["2024/25", "2025/26"])
def test_one_test_match_needs_a_matching_lock(config: Config, lock: Path, season: str) -> None:
    seasons = ["2022/23"] * 5 + [season]
    with pytest.raises(LockError, match="no usable lock"):
        require_unlocked(seasons, config, lock)
    write_frozen(config, lock)
    require_unlocked(iter(seasons), config, lock)
    with pytest.raises(LockError, match="differ"):
        require_unlocked(seasons, replace(config, ridge=1), lock)


@pytest.mark.parametrize("seasons", [["2026/27"], ["2024/2025"], "2024/25"])
def test_seasons_without_a_role_are_refused(
    config: Config, lock: Path, seasons: list[str] | str
) -> None:
    write_frozen(config, lock)
    with pytest.raises(LockError, match="without a role"):
        require_unlocked(seasons, config, lock)
