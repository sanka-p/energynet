"""Unit tests for YAML-backed configuration loading in `energynet.config`."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from energynet.config import (
    ATMEGA328P_PROFILE,
    ATMEGA328P_STUDY,
    DEFAULT_NODE_MODEL,
    DEFAULT_TIMING,
    POC_PROTOTYPE,
    NodeModel,
    PowerProfile,
    StudyConfig,
    TwinQuirks,
    list_mcu_profiles,
    list_node_models,
    list_studies,
    list_timings,
    load_mcu_profile,
    load_node_model,
    load_study,
    load_timing,
)


def test_preset_discovery() -> None:
    assert "atmega328p" in list_mcu_profiles()
    assert "leh3-aem10941-ga230f" in list_node_models()
    assert "deliot-default" in list_timings()
    assert set(list_studies()) >= {"atmega328p-single-hop", "poc-prototype"}


def test_load_builtin_presets_exact() -> None:
    prof = load_mcu_profile("atmega328p")
    assert prof == ATMEGA328P_PROFILE
    assert prof.standby_mw == 0.78
    assert prof.data_uplink_mw == 7.77
    assert prof.internode_mw == 7.56
    assert prof.deep_sleep_mw == 0.10

    model = load_node_model("leh3-aem10941-ga230f")
    assert model == DEFAULT_NODE_MODEL
    assert model.pv_low_light_k == 0.52605
    assert model.capacitance_f == 0.4

    timing = load_timing("deliot-default")
    assert timing == DEFAULT_TIMING
    assert timing.t_int_s == 3600.0
    assert timing.t_data_net_s == 9.53

    study = load_study("atmega328p-single-hop")
    assert study == ATMEGA328P_STUDY
    assert study.psn_lux == 800.0
    assert study.oap_flux_lm == 10500.0
    assert math.isinf(study.t_burst_max_s)
    assert study.quirks == TwinQuirks(burst_carryover=True, bill_locked_donor=True)

    poc = load_study("poc-prototype")
    assert poc == POC_PROTOTYPE
    assert poc.psn_lux == 1000.0
    assert poc.ssn_face == 0.394


def test_load_custom_yaml_from_path_and_inline_overrides(tmp_path: Path) -> None:
    mcu_yaml = tmp_path / "custom-mcu.yaml"
    mcu_yaml.write_text(
        "name: custom\n"
        "label: Custom MCU\n"
        "standby_mw: 0.5\n"
        "data_uplink_mw: 4.0\n"
        "internode_mw: 3.5\n"
        "deep_sleep_mw: 0.05\n",
        encoding="utf-8",
    )
    prof = load_mcu_profile(mcu_yaml)
    assert prof == PowerProfile("custom", "Custom MCU", 0.5, 4.0, 3.5, 0.05)

    study_yaml = tmp_path / "custom-study.yaml"
    study_yaml.write_text(
        f"profile: {mcu_yaml}\n"
        "node_model: leh3-aem10941-ga230f\n"
        "psn_lux: 600.0\n"
        "oap_angles_deg: [10, 30, 60]\n"
        "etx_beams_deg: [5, 15]\n"
        "quirks:\n"
        "  burst_carryover: false\n"
        "  bill_locked_donor: false\n",
        encoding="utf-8",
    )
    study = load_study(study_yaml)
    assert isinstance(study, StudyConfig)
    assert study.profile == prof
    assert study.node_model == NodeModel()
    assert study.psn_lux == 600.0
    assert study.oap_angles_deg == (10, 30, 60)
    assert study.etx_beams_deg == (5, 15)
    assert study.quirks == TwinQuirks(burst_carryover=False, bill_locked_donor=False)


def test_unknown_key_and_missing_preset_raise(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("name: bad\nunknown_field: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown key"):
        load_mcu_profile(bad_yaml)

    with pytest.raises(FileNotFoundError, match="Available"):
        load_mcu_profile("nonexistent-mcu")
