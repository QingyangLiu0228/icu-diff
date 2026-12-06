"""Configuration and run-artifact I/O."""

import json
import os
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

SOURCE_CONFIG = Path(__file__).resolve().parents[3] / "configs"
CONFIG_ROOT = SOURCE_CONFIG if SOURCE_CONFIG.is_dir() else Path(sys.prefix) / "share" / "icu-diff" / "configs"
ENV_VALUE = re.compile(r"^\$\{([A-Z_]+)(?::-(.*))?\}$")


def read_yaml(path):
    with Path(path).open() as stream:
        return yaml.safe_load(stream)


def update_config(base, changes):
    for key, value in changes.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key {key}")
        if isinstance(base[key], dict) and isinstance(value, dict):
            update_config(base[key], value)
        else:
            base[key] = value


def load_config(root, overrides):
    root = Path(root)
    lookup = {"data": "data", "model": "icudiff", "experiment": "experiment", "xgb": "xgb"}
    cfg = {key: read_yaml(root / f"{file}.yaml") for key, file in lookup.items()}
    cfg["baselines"] = {name: read_yaml(root / "baselines" / f"{name}.yaml")
                        for name in ("smotenc", "ctgan", "tabddpm")}
    env_mode = os.environ.get("ICUDIFF_MODE", cfg["data"]["mode"])
    mode = next((arg.split("=", 1)[1] for arg in reversed(overrides) if arg.startswith("data=")), env_mode)
    if mode == "demo":
        update_config(cfg, read_yaml(root / "demo.yaml"))
    elif mode != "full":
        raise ValueError("data must be full or demo")
    for arg in overrides:
        key, sep, val = arg.partition("=")
        if not sep:
            raise ValueError(f"Override must use key=value, got {arg!r}")
        if key == "data":
            continue
        parts = key.split(".")
        current = cfg
        for name in parts[:-1]:
            if name not in current or not isinstance(current[name], dict):
                raise ValueError(f"Unknown configuration key {key}")
            current = current[name]
        if parts[-1] not in current:
            raise ValueError(f"Unknown configuration key {key}")
        current[parts[-1]] = yaml.safe_load(val)
    if not cfg["experiment"]["seeds"] or not cfg["experiment"]["retained_deaths"]:
        raise ValueError("The seed and retained-death lists must be nonempty")
    return cfg


def resolve_path(value, *, required=True):
    match = ENV_VALUE.fullmatch(value)
    path = os.environ.get(match[1], match[2]) if match else value
    if not path:
        if required:
            raise ValueError(f"Set {match[1] if match else value} before running this stage")
        return None
    return Path(path).expanduser().resolve()


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(text)
    Path(stream.name).replace(path)


def save_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def save_config(path, value):
    atomic_text(path, yaml.safe_dump(value, sort_keys=False))
