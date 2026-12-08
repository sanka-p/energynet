"""YAML-backed configuration package (`mcu-profiles/`, `node-models/`, `timing/`, `studies/`)."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import yaml

from .schema import NodeModel, PowerProfile, StudyConfig, TimingConfig, TwinQuirks

CONFIG_ROOT: Path = Path(__file__).resolve().parent
MCU_PROFILES_DIR: Path = CONFIG_ROOT / "mcu-profiles"
NODE_MODELS_DIR: Path = CONFIG_ROOT / "node-models"
TIMING_DIR: Path = CONFIG_ROOT / "timing"
STUDIES_DIR: Path = CONFIG_ROOT / "studies"


def _resolve_yaml_path(name_or_path: str | Path, subdir: Path) -> Path:
    """Resolve either an explicit YAML file path or a preset stem inside `subdir`."""
    p = Path(name_or_path)
    if p.suffix in {".yaml", ".yml"} or p.is_absolute() or len(p.parts) > 1:
        if not p.exists():
            raise FileNotFoundError(f"Config YAML not found: {p}")
        return p
    for ext in (".yaml", ".yml"):
        candidate = subdir / f"{name_or_path}{ext}"
        if candidate.exists():
            return candidate
    available = ", ".join(_list_stems(subdir)) or "(none)"
    raise FileNotFoundError(
        f"Config preset {name_or_path!r} not found in {subdir.name}/. Available: {available}"
    )


def _list_stems(subdir: Path) -> tuple[str, ...]:
    if not subdir.exists():
        return ()
    stems = sorted(
        {p.stem for p in subdir.iterdir() if p.is_file() and p.suffix in {".yaml", ".yml"}}
    )
    return tuple(stems)


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return raw


def _validate_keys(data: dict[str, Any], cls: type, source: str) -> None:
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) for {cls.__name__} in {source}: {', '.join(unknown)}")


def list_mcu_profiles() -> tuple[str, ...]:
    """Return available MCU profile preset names in `config/mcu-profiles/`."""
    return _list_stems(MCU_PROFILES_DIR)


def list_node_models() -> tuple[str, ...]:
    """Return available node hardware model preset names in `config/node-models/`."""
    return _list_stems(NODE_MODELS_DIR)


def list_timings() -> tuple[str, ...]:
    """Return available timing preset names in `config/timing/`."""
    return _list_stems(TIMING_DIR)


def list_studies() -> tuple[str, ...]:
    """Return available study preset names in `config/studies/`."""
    return _list_stems(STUDIES_DIR)


def load_mcu_profile(name_or_path: str | Path = "atmega328p") -> PowerProfile:
    """Load a `PowerProfile` from `config/mcu-profiles/<name>.yaml` or an explicit YAML path."""
    path = _resolve_yaml_path(name_or_path, MCU_PROFILES_DIR)
    data = _read_yaml_mapping(path)
    _validate_keys(data, PowerProfile, str(path))
    return PowerProfile(**data)


def load_node_model(name_or_path: str | Path = "leh3-aem10941-ga230f") -> NodeModel:
    """Load a `NodeModel` from `config/node-models/<name>.yaml` or an explicit YAML path."""
    path = _resolve_yaml_path(name_or_path, NODE_MODELS_DIR)
    data = _read_yaml_mapping(path)
    _validate_keys(data, NodeModel, str(path))
    return NodeModel(**data)


def load_timing(name_or_path: str | Path = "deliot-default") -> TimingConfig:
    """Load a `TimingConfig` from `config/timing/<name>.yaml` or an explicit YAML path."""
    path = _resolve_yaml_path(name_or_path, TIMING_DIR)
    data = _read_yaml_mapping(path)
    _validate_keys(data, TimingConfig, str(path))
    return TimingConfig(**data)


def load_study(name_or_path: str | Path = "atmega328p-single-hop") -> StudyConfig:
    """Load a `StudyConfig` from `config/studies/<name>.yaml` or an explicit YAML path.

    `profile` and `node_model` may be preset names/paths (strings) or inline YAML mappings.
    """
    path = _resolve_yaml_path(name_or_path, STUDIES_DIR)
    data = dict(_read_yaml_mapping(path))
    _validate_keys(data, StudyConfig, str(path))

    prof_raw = data.get("profile", "atmega328p")
    if isinstance(prof_raw, (str, Path)):
        data["profile"] = load_mcu_profile(prof_raw)
    elif isinstance(prof_raw, dict):
        _validate_keys(prof_raw, PowerProfile, f"{path}:profile")
        data["profile"] = PowerProfile(**prof_raw)

    model_raw = data.get("node_model", "leh3-aem10941-ga230f")
    if isinstance(model_raw, (str, Path)):
        data["node_model"] = load_node_model(model_raw)
    elif isinstance(model_raw, dict):
        _validate_keys(model_raw, NodeModel, f"{path}:node_model")
        data["node_model"] = NodeModel(**model_raw)

    quirks_raw = data.get("quirks")
    if isinstance(quirks_raw, dict):
        _validate_keys(quirks_raw, TwinQuirks, f"{path}:quirks")
        data["quirks"] = TwinQuirks(**quirks_raw)

    if "oap_angles_deg" in data and not isinstance(data["oap_angles_deg"], tuple):
        data["oap_angles_deg"] = tuple(int(x) for x in data["oap_angles_deg"])
    if "etx_beams_deg" in data and not isinstance(data["etx_beams_deg"], tuple):
        data["etx_beams_deg"] = tuple(int(x) for x in data["etx_beams_deg"])

    return StudyConfig(**data)


# Default presets loaded directly from YAML (single source of truth)
ATMEGA328P_PROFILE: PowerProfile = load_mcu_profile("atmega328p")
DEFAULT_NODE_MODEL: NodeModel = load_node_model("leh3-aem10941-ga230f")
DEFAULT_TIMING: TimingConfig = load_timing("deliot-default")
ATMEGA328P_STUDY: StudyConfig = load_study("atmega328p-single-hop")
POC_PROTOTYPE: StudyConfig = load_study("poc-prototype")

__all__ = [
    "ATMEGA328P_PROFILE",
    "ATMEGA328P_STUDY",
    "CONFIG_ROOT",
    "DEFAULT_NODE_MODEL",
    "DEFAULT_TIMING",
    "MCU_PROFILES_DIR",
    "NODE_MODELS_DIR",
    "NodeModel",
    "POC_PROTOTYPE",
    "PowerProfile",
    "STUDIES_DIR",
    "StudyConfig",
    "TIMING_DIR",
    "TimingConfig",
    "TwinQuirks",
    "list_mcu_profiles",
    "list_node_models",
    "list_studies",
    "list_timings",
    "load_mcu_profile",
    "load_node_model",
    "load_study",
    "load_timing",
]
