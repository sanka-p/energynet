"""Parameter dataclasses, constants, and presets backed by YAML files in `energynet.config`."""

from __future__ import annotations

from .config import (
    ATMEGA328P_PROFILE,
    ATMEGA328P_STUDY,
    DEFAULT_NODE_MODEL,
    DEFAULT_TIMING,
    NodeModel,
    POC_PROTOTYPE,
    PowerProfile,
    StudyConfig,
    TimingConfig,
    TwinQuirks,
)

# Global network timing constants (loaded from config/timing/deliot-default.yaml)
T_INT_S: float = DEFAULT_TIMING.t_int_s
T_DATA_NET_S: float = DEFAULT_TIMING.t_data_net_s
T_DATA_NET_REC_S: float = DEFAULT_TIMING.t_data_net_rec_s
T_ENERGY_NET_S: float = DEFAULT_TIMING.t_energy_net_s
T_ENERGY_NET_REC_S: float = DEFAULT_TIMING.t_energy_net_rec_s
T_BURST_MIN_S: float = DEFAULT_TIMING.t_burst_min_s
REC_MIN_S: float = DEFAULT_TIMING.rec_min_s
REC_MAX_S: float = DEFAULT_TIMING.rec_max_s
STEP_S: float = DEFAULT_TIMING.step_s
DEFAULT_N_ETX: int = DEFAULT_TIMING.default_n_etx

# Canonical geometry constants (loaded from config/timing/deliot-default.yaml)
OAP_Y_M: float = DEFAULT_TIMING.oap_y_m
NODE_Y_M: float = DEFAULT_TIMING.node_y_m
OAP_REF_FLUX_LM: float = DEFAULT_TIMING.oap_ref_flux_lm

# Single-hop sweep constants
DEFAULT_OAP_ANGLES_DEG: tuple[int, ...] = ATMEGA328P_STUDY.oap_angles_deg
DEFAULT_ETX_BEAMS_DEG: tuple[int, ...] = ATMEGA328P_STUDY.etx_beams_deg
GAIN_BASELINE_FLOOR_FRAC: float = 0.01
ETX_USED_FLOOR_J: float = 0.1

__all__ = [
    "ATMEGA328P_PROFILE",
    "ATMEGA328P_STUDY",
    "DEFAULT_ETX_BEAMS_DEG",
    "DEFAULT_N_ETX",
    "DEFAULT_NODE_MODEL",
    "DEFAULT_OAP_ANGLES_DEG",
    "DEFAULT_TIMING",
    "ETX_USED_FLOOR_J",
    "GAIN_BASELINE_FLOOR_FRAC",
    "NODE_Y_M",
    "NodeModel",
    "OAP_REF_FLUX_LM",
    "OAP_Y_M",
    "POC_PROTOTYPE",
    "PowerProfile",
    "REC_MAX_S",
    "REC_MIN_S",
    "STEP_S",
    "StudyConfig",
    "T_BURST_MIN_S",
    "T_DATA_NET_REC_S",
    "T_DATA_NET_S",
    "T_ENERGY_NET_REC_S",
    "T_ENERGY_NET_S",
    "T_INT_S",
    "TimingConfig",
    "TwinQuirks",
]
