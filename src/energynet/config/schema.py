"""Frozen configuration dataclasses for the DE-LIoT simulation library."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class TwinQuirks:
    """Flags for reproducing known JavaScript digital-twin implementation quirks.

    Defaults are True for exact CSV parity with the reference exports.
    Setting them to False enables the corrected physics behaviour.
    """

    burst_carryover: bool = True
    bill_locked_donor: bool = True


@dataclass(frozen=True)
class NodeModel:
    """Datasheet-calibrated hardware parameters (store.js NODE_MODEL_DS)."""

    pv_low_light_k: float = 0.52605
    pv_low_light_exp: float = 1.0744
    pv_modules: int = 3
    pv_face_factor: float = 1.0
    enclosure_trans: float = 0.9
    pv_area_cm2: float = 76.0

    eh_eta_inf: float = 0.863
    eh_half_uw: float = 20.0

    cap_leak_iref_a: float = 1.0e-6
    cap_leak_vref: float = 5.0
    cap_leak_exp: float = 2.0
    ic_quiescent_a: float = 0.96e-6
    cap_excess_leak_a: float = 12.0e-6
    cap_excess_hold_h: float = 60.0
    cap_excess_tau_h: float = 74.0

    v_restart_delta_v: float = 0.2
    v_cap_max: float = 4.5
    v_cap_min: float = 3.2
    capacitance_f: float = 0.4

    @property
    def pv_cell_area_cm2(self) -> float:
        return self.pv_area_cm2 / self.pv_modules


@dataclass(frozen=True)
class PowerProfile:
    """MCU and radio power consumption profile (mW)."""

    name: str
    label: str
    standby_mw: float
    data_uplink_mw: float
    internode_mw: float
    deep_sleep_mw: float


@dataclass(frozen=True)
class TimingConfig:
    """Global DE-LIoT timing and canonical vertical geometry parameters."""

    t_int_s: float = 3600.0
    t_data_net_s: float = 9.53
    t_data_net_rec_s: float = 40.0
    t_energy_net_s: float = 40.0
    t_energy_net_rec_s: float = 450.0
    t_burst_min_s: float = 5.0
    rec_min_s: float = 20.0
    rec_max_s: float = 6000.0
    step_s: float = 2.0
    default_n_etx: int = 6
    oap_y_m: float = 2.8
    node_y_m: float = 0.8
    oap_ref_flux_lm: float = 11185.0


@dataclass(frozen=True)
class StudyConfig:
    """Complete immutable configuration for a single-hop or PoC simulation study."""

    profile: PowerProfile
    node_model: NodeModel = field(default_factory=NodeModel)
    psn_lux: float = 800.0
    oap_flux_lm: float = 10500.0
    oap_y_m: float = 2.8
    node_y_m: float = 0.8
    psn_face: float = 1.0
    ssn_face: float = 1.0
    etx_lumen: float = 2.39
    p_etx_w: float = 17.48e-3
    step_s: float = 2.0
    hours: float = 48.0
    ss_hours: float = 168.0
    policy: str = "A"
    theta_res: float = 0.5
    theta_crit: float = 0.2
    timing_mode: str = "derived"
    n_etx: int = 6
    t_burst_max_s: float = math.inf
    oap_angles_deg: tuple[int, ...] = (10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)
    etx_beams_deg: tuple[int, ...] = (5, 10, 15, 20, 30)
    d_min_m: float = 0.05
    d_max_m: float = 5.0
    d_points: int = 200
    eps_d_m: float = 0.002
    settle_eps_v: float = 0.005
    quirks: TwinQuirks = field(default_factory=TwinQuirks)

    @property
    def p_etx_mw(self) -> float:
        return self.p_etx_w * 1000.0

    def config_hash(self, version: str = "0.1.0") -> str:
        """Deterministic short hash of configuration and package version for caching."""
        raw = asdict(self)
        raw["_version"] = version

        def _default(obj: object) -> object:
            if isinstance(obj, float) and math.isinf(obj):
                return "inf" if obj > 0 else "-inf"
            raise TypeError(f"Unserializable type: {type(obj)}")

        payload = json.dumps(raw, sort_keys=True, default=_default, allow_nan=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
