"""Settings, and the lock that protects the test seasons.

Any code that scores or bets on matches must call ``require_unlocked`` first.
"""

import hashlib
import json
import math
import tomllib
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from plpred.data import BURN_IN_SEASONS, TEST_SEASONS, VALIDATION_SEASONS

DEFAULT_CONFIG_PATH = Path("config.toml")
DEFAULT_FROZEN_PATH = Path("FROZEN.json")

_FIXED_ROLES = {
    "burn_in_seasons": BURN_IN_SEASONS,
    "validation_seasons": VALIDATION_SEASONS,
    "test_seasons": TEST_SEASONS,
}


class ConfigError(ValueError):
    """The configuration is missing, malformed or out of range."""


class LockError(RuntimeError):
    """Test seasons were requested without a lock that matches the configuration."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    """Every setting. Values are checked, and whole numbers become floats where needed.

    The season roles must equal those in ``plpred.data``, so that relabelling a test season
    cannot get round the lock.
    """

    half_life_days: float
    ridge: float
    promoted_shift: float
    bet_threshold: float
    bootstrap_resamples: int
    seed: int
    burn_in_seasons: tuple[str, ...]
    validation_seasons: tuple[str, ...]
    test_seasons: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("half_life_days", "ridge", "promoted_shift", "bet_threshold"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ConfigError(f"{name} is {value!r}, expected a finite number")
            if value < 0 or (value == 0 and name in ("half_life_days", "ridge")):
                raise ConfigError(f"{name} is {value!r}, which is too small")
            object.__setattr__(self, name, float(value))
        for name, minimum in (("bootstrap_resamples", 1), ("seed", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ConfigError(f"{name} is {value!r}, expected an integer >= {minimum}")
        for name, expected in _FIXED_ROLES.items():
            value = getattr(self, name)
            if not isinstance(value, (list, tuple)) or tuple(value) != expected:
                raise ConfigError(f"{name} is {value!r}, expected {list(expected)}")
            object.__setattr__(self, name, tuple(value))

    def sha256(self) -> str:
        """Hash of the canonical JSON form of the settings."""
        return hashlib.sha256(_canonical_json(asdict(self)).encode()).hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    """Read a TOML file that must contain exactly the fields of Config."""
    try:
        settings = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot load {path}: {error}") from error
    expected = {field.name for field in fields(Config)}
    if settings.keys() != expected:
        missing, unknown = sorted(expected - settings.keys()), sorted(settings.keys() - expected)
        raise ConfigError(f"{path}: missing settings {missing}, unknown settings {unknown}")
    return Config(**settings)


def write_frozen(config: Config, path: Path = DEFAULT_FROZEN_PATH) -> None:
    """Record the settings and their hash. An existing lock is never replaced."""
    if path.exists():
        require_frozen(config, path)
        return
    content = {"settings": asdict(config), "sha256": config.sha256()}
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")


def require_frozen(config: Config, path: Path = DEFAULT_FROZEN_PATH) -> None:
    """Raise LockError unless the lock holds exactly these settings and their hash."""
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(content, dict) or content.keys() != {"settings", "sha256"}:
            raise ValueError("expected an object with 'settings' and 'sha256'")
        frozen_settings = _canonical_json(content["settings"])
    except (OSError, ValueError) as error:
        raise LockError(f"no usable lock at {path}: {error}") from error
    if frozen_settings != _canonical_json(asdict(config)):
        raise LockError(f"the settings in {path} differ from the configuration")
    if content["sha256"] != config.sha256():
        raise LockError(f"the hash in {path} does not match the configuration")


def require_unlocked(
    seasons: Iterable[str], config: Config, frozen_path: Path = DEFAULT_FROZEN_PATH
) -> None:
    """Refuse to continue if any season may not be scored or bet on.

    Pass the season of every match about to be evaluated. Test seasons need a matching lock,
    and seasons without a role, such as the partial one, are always refused.
    """
    requested = set(seasons)
    known = {*config.burn_in_seasons, *config.validation_seasons, *config.test_seasons}
    if unknown := requested - known:
        raise LockError(f"seasons without a role cannot be evaluated: {sorted(unknown)}")
    if requested.intersection(config.test_seasons):
        require_frozen(config, frozen_path)
