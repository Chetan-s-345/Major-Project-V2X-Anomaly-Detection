"""
V2X SENTINEL AI - Unified Causal Kinematic & Trajectory Feature Engineering Engine
Extracts 79 strictly causal physical, angular, communication-rate, and per-pseudonym
trajectory consistency features (present + past frames only; zero future leakage).
Guarantees numerical parity between bulk DataFrame computation and real-time inference.
"""

import math
from typing import Dict, Any, List, Optional, Deque
from collections import deque
import numpy as np
import pandas as pd

FEATURE_NAMES: List[str] = [
    # 1-25: Raw BSM signals & reported sensor noise
    "type",
    "posx", "posy", "posz",
    "posx_n", "posy_n", "posz_n",
    "spdx", "spdy", "spdz",
    "spdx_n", "spdy_n", "spdz_n",
    "aclx", "acly", "aclz",
    "aclx_n", "acly_n", "aclz_n",
    "hedx", "hedy", "hedz",
    "hedx_n", "hedy_n", "hedz_n",

    # 26-31: Physical vector magnitudes
    "speed_mag", "accel_mag",
    "pos_noise_mag", "spd_noise_mag", "acl_noise_mag", "hed_noise_mag",

    # 32-39: Angular alignment & dynamic decomposition
    "hed_spd_cos", "hed_spd_sin", "theta_hed", "theta_spd", "angle_diff",
    "vel_acc_cos", "accel_tangential", "accel_normal",

    # 40-50: Curvature, energy, spatial geometry & Sybil grid periodicity
    "curvature_proxy", "kinetic_energy", "power_proxy",
    "dist_center", "pos_ratio_xy",
    "grid_mod_25_x", "grid_mod_25_y",
    "grid_sin_25", "grid_sin_50",
    "pos_to_noise", "spd_to_noise",

    # 51-79: Strictly causal temporal trajectory consistency (lag >= 1 & trailing window)
    "dt", "has_prev",
    "dx", "dy", "dist_step",
    "dvx", "dvy", "dhed",
    "delta_theta_hed", "yaw_rate", "jerk_mag",
    "speed_imp", "pos_pred_err", "pos_trap_err", "spd_pred_err",
    "speed_mismatch", "pos_err_vs_noise",
    "is_same_pos", "is_same_spd",
    "replay_min_dist",
    "roll_err_mean", "roll_err_max",
    "roll_dt_mean", "roll_dt_min", "roll_dt_std",
    "roll_spd_std", "roll_step_std",
    "roll_same_pos_rate", "roll_angle_diff_mean",
]


def _wrap_angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = np.abs(a - b)
    return np.where(diff > np.pi, 2.0 * np.pi - diff, diff)


def engineer_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the 79-feature causal kinematic + trajectory consistency matrix.
    Sorts ascending by (`senderPseudo`, `sendTime`, `messageID`) and uses strictly
    positive shifts (t-1, t-2, t-3) and trailing rolling windows (<= t).
    """
    work = df.sort_values(["senderPseudo", "sendTime", "messageID"]).reset_index(drop=True)
    eps = 1e-6
    dt_eps = 1e-4

    # Single-frame physical magnitudes
    speed_mag = np.sqrt(work["spdx"]**2 + work["spdy"]**2 + work["spdz"]**2)
    accel_mag = np.sqrt(work["aclx"]**2 + work["acly"]**2 + work["aclz"]**2)
    pos_noise_mag = np.sqrt(work["posx_n"]**2 + work["posy_n"]**2 + work["posz_n"]**2)
    spd_noise_mag = np.sqrt(work["spdx_n"]**2 + work["spdy_n"]**2 + work["spdz_n"]**2)
    acl_noise_mag = np.sqrt(work["aclx_n"]**2 + work["acly_n"]**2 + work["aclz_n"]**2)
    hed_noise_mag = np.sqrt(work["hedx_n"]**2 + work["hedy_n"]**2 + work["hedz_n"]**2)

    v_norm = np.maximum(speed_mag.values, eps)
    h_norm = np.maximum(np.sqrt(work["hedx"].values**2 + work["hedy"].values**2), eps)
    a_norm = np.maximum(accel_mag.values, eps)

    hed_spd_cos = (work["spdx"].values * work["hedx"].values + work["spdy"].values * work["hedy"].values) / (v_norm * h_norm)
    hed_spd_sin = np.abs(work["spdx"].values * work["hedy"].values - work["spdy"].values * work["hedx"].values) / (v_norm * h_norm)
    theta_hed = np.arctan2(work["hedy"].values, work["hedx"].values)
    theta_spd = np.arctan2(work["spdy"].values, work["spdx"].values)
    angle_diff = _wrap_angle_diff(theta_hed, theta_spd)

    vel_acc_cos = (work["spdx"].values * work["aclx"].values + work["spdy"].values * work["acly"].values) / (v_norm * a_norm)
    accel_tangential = (work["spdx"].values * work["aclx"].values + work["spdy"].values * work["acly"].values) / v_norm
    accel_normal = np.abs(work["spdx"].values * work["acly"].values - work["spdy"].values * work["aclx"].values) / v_norm

    curvature_proxy = accel_normal / (v_norm**2 + 0.1)
    kinetic_energy = 0.5 * (speed_mag.values**2)
    power_proxy = work["spdx"].values * work["aclx"].values + work["spdy"].values * work["acly"].values

    dist_center = np.sqrt((work["posx"].values - 750.0)**2 + (work["posy"].values - 750.0)**2)
    pos_ratio_xy = work["posx"].values / (np.abs(work["posy"].values) + 1.0)
    grid_mod_25_x = np.mod(work["posx"].values, 25.0)
    grid_mod_25_y = np.mod(work["posy"].values, 25.0)
    grid_sin_25 = np.sin(np.pi * work["posx"].values / 25.0)**2 + np.sin(np.pi * work["posy"].values / 25.0)**2
    grid_sin_50 = np.sin(np.pi * work["posx"].values / 50.0)**2 + np.sin(np.pi * work["posy"].values / 50.0)**2
    pos_to_noise = pos_noise_mag.values / (v_norm + 0.1)
    spd_to_noise = spd_noise_mag.values / (v_norm + 0.1)

    # Causal temporal tracking (lags 1, 2, 3 strictly <= present packet)
    work["theta_hed"] = theta_hed
    grp = work.groupby("senderPseudo", sort=False)
    prev_time = grp["sendTime"].shift(1)
    has_prev = (~prev_time.isna()).astype(float).values
    dt = np.where(has_prev > 0, (work["sendTime"] - prev_time).values, 1.0)
    dt_safe = np.maximum(dt, dt_eps)

    dx = np.where(has_prev > 0, (work["posx"] - grp["posx"].shift(1)).values, 0.0)
    dy = np.where(has_prev > 0, (work["posy"] - grp["posy"].shift(1)).values, 0.0)
    dist_step = np.sqrt(dx**2 + dy**2)

    dvx = np.where(has_prev > 0, (work["spdx"] - grp["spdx"].shift(1)).values, 0.0)
    dvy = np.where(has_prev > 0, (work["spdy"] - grp["spdy"].shift(1)).values, 0.0)
    dhed_x = np.where(has_prev > 0, (work["hedx"] - grp["hedx"].shift(1)).values, 0.0)
    dhed_y = np.where(has_prev > 0, (work["hedy"] - grp["hedy"].shift(1)).values, 0.0)
    dhed = np.sqrt(dhed_x**2 + dhed_y**2)

    prev_theta_hed = grp["theta_hed"].shift(1).fillna(pd.Series(theta_hed)).values
    delta_theta_hed = np.where(has_prev > 0, _wrap_angle_diff(theta_hed, prev_theta_hed), 0.0)
    yaw_rate = np.where(has_prev > 0, delta_theta_hed / dt_safe, 0.0)

    dax = np.where(has_prev > 0, (work["aclx"] - grp["aclx"].shift(1)).values, 0.0)
    day = np.where(has_prev > 0, (work["acly"] - grp["acly"].shift(1)).values, 0.0)
    jerk_mag = np.where(has_prev > 0, np.sqrt(dax**2 + day**2) / dt_safe, 0.0)

    vx_imp = np.where(has_prev > 0, dx / dt_safe, work["spdx"].values)
    vy_imp = np.where(has_prev > 0, dy / dt_safe, work["spdy"].values)
    speed_imp = np.sqrt(vx_imp**2 + vy_imp**2)

    pos_pred_err = np.where(
        has_prev > 0,
        np.sqrt((dx - work["spdx"].values * dt)**2 + (dy - work["spdy"].values * dt)**2),
        0.0
    )
    vprev_x = grp["spdx"].shift(1).fillna(work["spdx"]).values
    vprev_y = grp["spdy"].shift(1).fillna(work["spdy"]).values
    pos_trap_err = np.where(
        has_prev > 0,
        np.sqrt((dx - 0.5 * (work["spdx"].values + vprev_x) * dt)**2 + (dy - 0.5 * (work["spdy"].values + vprev_y) * dt)**2),
        0.0
    )
    spd_pred_err = np.where(
        has_prev > 0,
        np.sqrt((dvx - work["aclx"].values * dt)**2 + (dvy - work["acly"].values * dt)**2),
        0.0
    )
    speed_mismatch = np.abs(speed_imp - speed_mag.values)
    pos_err_vs_noise = pos_pred_err / (pos_noise_mag.values + 0.1)

    is_same_pos = ((np.abs(dx) < 1e-5) & (np.abs(dy) < 1e-5) & (has_prev > 0)).astype(float)
    is_same_spd = ((np.abs(dvx) < 1e-5) & (np.abs(dvy) < 1e-5) & (has_prev > 0)).astype(float)

    # Replay detection: min distance to past states t-1, t-2, t-3
    replay_min_dist = np.where(has_prev > 0, np.sqrt(dx**2 + dy**2 + dvx**2 + dvy**2), 100.0)
    for lag in (2, 3):
        lx = grp["posx"].shift(lag)
        ly = grp["posy"].shift(lag)
        lvx = grp["spdx"].shift(lag)
        lvy = grp["spdy"].shift(lag)
        valid_lag = (~lx.isna()).values
        d_lag = np.where(
            valid_lag,
            np.sqrt((work["posx"].values - lx.fillna(0).values)**2 +
                    (work["posy"].values - ly.fillna(0).values)**2 +
                    (work["spdx"].values - lvx.fillna(0).values)**2 +
                    (work["spdy"].values - lvy.fillna(0).values)**2),
            100.0
        )
        replay_min_dist = np.minimum(replay_min_dist, d_lag)

    # Vectorized trailing rolling window (window=5, min_periods=1)
    tmp = pd.DataFrame({
        "sp": work["senderPseudo"].values,
        "err": pos_pred_err,
        "dt": dt,
        "spd": speed_mag.values,
        "step": dist_step,
        "same": is_same_pos,
        "adiff": angle_diff,
    })
    g = tmp.groupby("sp", sort=False)
    roll_err_mean = g["err"].rolling(5, min_periods=1).mean().to_numpy()
    roll_err_max = g["err"].rolling(5, min_periods=1).max().to_numpy()
    roll_dt_mean = g["dt"].rolling(5, min_periods=1).mean().to_numpy()
    roll_dt_min = g["dt"].rolling(5, min_periods=1).min().to_numpy()
    roll_dt_std = g["dt"].rolling(5, min_periods=1).std().fillna(0.0).to_numpy()
    roll_spd_std = g["spd"].rolling(5, min_periods=1).std().fillna(0.0).to_numpy()
    roll_step_std = g["step"].rolling(5, min_periods=1).std().fillna(0.0).to_numpy()
    roll_same_pos_rate = g["same"].rolling(5, min_periods=1).mean().to_numpy()
    roll_angle_diff_mean = g["adiff"].rolling(5, min_periods=1).mean().to_numpy()

    out = pd.DataFrame({
        "type": work["type"].values,
        "posx": work["posx"].values, "posy": work["posy"].values, "posz": work["posz"].values,
        "posx_n": work["posx_n"].values, "posy_n": work["posy_n"].values, "posz_n": work["posz_n"].values,
        "spdx": work["spdx"].values, "spdy": work["spdy"].values, "spdz": work["spdz"].values,
        "spdx_n": work["spdx_n"].values, "spdy_n": work["spdy_n"].values, "spdz_n": work["spdz_n"].values,
        "aclx": work["aclx"].values, "acly": work["acly"].values, "aclz": work["aclz"].values,
        "aclx_n": work["aclx_n"].values, "acly_n": work["acly_n"].values, "aclz_n": work["aclz_n"].values,
        "hedx": work["hedx"].values, "hedy": work["hedy"].values, "hedz": work["hedz"].values,
        "hedx_n": work["hedx_n"].values, "hedy_n": work["hedy_n"].values, "hedz_n": work["hedz_n"].values,
        "speed_mag": speed_mag.values, "accel_mag": accel_mag.values,
        "pos_noise_mag": pos_noise_mag.values, "spd_noise_mag": spd_noise_mag.values,
        "acl_noise_mag": acl_noise_mag.values, "hed_noise_mag": hed_noise_mag.values,
        "hed_spd_cos": hed_spd_cos, "hed_spd_sin": hed_spd_sin,
        "theta_hed": theta_hed, "theta_spd": theta_spd, "angle_diff": angle_diff,
        "vel_acc_cos": vel_acc_cos, "accel_tangential": accel_tangential, "accel_normal": accel_normal,
        "curvature_proxy": curvature_proxy, "kinetic_energy": kinetic_energy, "power_proxy": power_proxy,
        "dist_center": dist_center, "pos_ratio_xy": pos_ratio_xy,
        "grid_mod_25_x": grid_mod_25_x, "grid_mod_25_y": grid_mod_25_y,
        "grid_sin_25": grid_sin_25, "grid_sin_50": grid_sin_50,
        "pos_to_noise": pos_to_noise, "spd_to_noise": spd_to_noise,
        "dt": dt, "has_prev": has_prev,
        "dx": dx, "dy": dy, "dist_step": dist_step,
        "dvx": dvx, "dvy": dvy, "dhed": dhed,
        "delta_theta_hed": delta_theta_hed, "yaw_rate": yaw_rate, "jerk_mag": jerk_mag,
        "speed_imp": speed_imp, "pos_pred_err": pos_pred_err,
        "pos_trap_err": pos_trap_err, "spd_pred_err": spd_pred_err,
        "speed_mismatch": speed_mismatch, "pos_err_vs_noise": pos_err_vs_noise,
        "is_same_pos": is_same_pos, "is_same_spd": is_same_spd,
        "replay_min_dist": replay_min_dist,
        "roll_err_mean": roll_err_mean, "roll_err_max": roll_err_max,
        "roll_dt_mean": roll_dt_mean, "roll_dt_min": roll_dt_min, "roll_dt_std": roll_dt_std,
        "roll_spd_std": roll_spd_std, "roll_step_std": roll_step_std,
        "roll_same_pos_rate": roll_same_pos_rate, "roll_angle_diff_mean": roll_angle_diff_mean,
    })

    out.attrs["y"] = work["class"].values if "class" in work.columns else None
    out.attrs["sender"] = work["sender"].values if "sender" in work.columns else None
    return out[FEATURE_NAMES]


def _safe_float(packet: Dict[str, Any], k: str, default: float = 0.0) -> float:
    val = packet.get(k)
    if val is None or val == "":
        return default
    try:
        f_val = float(val)
        return default if (math.isnan(f_val) or math.isinf(f_val)) else f_val
    except (ValueError, TypeError):
        return default


def extract_features_from_dict(
    packet: Dict[str, Any],
    history: Optional[Deque[Dict[str, float]]] = None
) -> List[float]:
    """
    Extract exact 79 features for a single incoming BSM packet using causal vehicle history
    (matching engineer_features_df down to floating-point precision).
    """
    packet_type = _safe_float(packet, "type", 4.0)
    posx = _safe_float(packet, "posx", 0.0)
    posy = _safe_float(packet, "posy", 0.0)
    posz = _safe_float(packet, "posz", 0.0)

    posx_n = _safe_float(packet, "posx_n", 3.45)
    posy_n = _safe_float(packet, "posy_n", 3.45)
    posz_n = _safe_float(packet, "posz_n", 0.0)

    spdx = _safe_float(packet, "spdx", 0.0)
    spdy = _safe_float(packet, "spdy", 0.0)
    spdz = _safe_float(packet, "spdz", 0.0)

    spdx_n = _safe_float(packet, "spdx_n", 0.004)
    spdy_n = _safe_float(packet, "spdy_n", 0.004)
    spdz_n = _safe_float(packet, "spdz_n", 0.0)

    aclx = _safe_float(packet, "aclx", 0.0)
    acly = _safe_float(packet, "acly", 0.0)
    aclz = _safe_float(packet, "aclz", 0.0)

    aclx_n = _safe_float(packet, "aclx_n", 0.0005)
    acly_n = _safe_float(packet, "acly_n", 0.0005)
    aclz_n = _safe_float(packet, "aclz_n", 0.0)

    hedx = _safe_float(packet, "hedx", 1.0)
    hedy = _safe_float(packet, "hedy", 0.0)
    hedz = _safe_float(packet, "hedz", 0.0)

    hedx_n = _safe_float(packet, "hedx_n", 2.5)
    hedy_n = _safe_float(packet, "hedy_n", 2.1)
    hedz_n = _safe_float(packet, "hedz_n", 0.0)

    speed_mag = math.sqrt(spdx**2 + spdy**2 + spdz**2)
    accel_mag = math.sqrt(aclx**2 + acly**2 + aclz**2)
    pos_noise_mag = math.sqrt(posx_n**2 + posy_n**2 + posz_n**2)
    spd_noise_mag = math.sqrt(spdx_n**2 + spdy_n**2 + spdz_n**2)
    acl_noise_mag = math.sqrt(aclx_n**2 + acly_n**2 + aclz_n**2)
    hed_noise_mag = math.sqrt(hedx_n**2 + hedy_n**2 + hedz_n**2)

    eps = 1e-6
    v_norm = max(speed_mag, eps)
    h_norm = max(math.sqrt(hedx**2 + hedy**2), eps)
    a_norm = max(accel_mag, eps)

    hed_spd_cos = (spdx * hedx + spdy * hedy) / (v_norm * h_norm)
    hed_spd_sin = abs(spdx * hedy - spdy * hedx) / (v_norm * h_norm)
    theta_hed = math.atan2(hedy, hedx)
    theta_spd = math.atan2(spdy, spdx)
    raw_diff = abs(theta_hed - theta_spd)
    angle_diff = (2 * math.pi - raw_diff) if raw_diff > math.pi else raw_diff

    vel_acc_cos = (spdx * aclx + spdy * acly) / (v_norm * a_norm)
    accel_tangential = (spdx * aclx + spdy * acly) / v_norm
    accel_normal = abs(spdx * acly - spdy * aclx) / v_norm

    curvature_proxy = accel_normal / (v_norm**2 + 0.1)
    kinetic_energy = 0.5 * (speed_mag**2)
    power_proxy = spdx * aclx + spdy * acly

    dist_center = math.sqrt((posx - 750.0)**2 + (posy - 750.0)**2)
    pos_ratio_xy = posx / (abs(posy) + 1.0)
    grid_mod_25_x = posx % 25.0
    grid_mod_25_y = posy % 25.0
    grid_sin_25 = math.sin(math.pi * posx / 25.0)**2 + math.sin(math.pi * posy / 25.0)**2
    grid_sin_50 = math.sin(math.pi * posx / 50.0)**2 + math.sin(math.pi * posy / 50.0)**2
    pos_to_noise = pos_noise_mag / (v_norm + 0.1)
    spd_to_noise = spd_noise_mag / (v_norm + 0.1)

    send_time = packet.get("sendTime")
    explicit_dt = packet.get("dt")
    has_explicit_delta = (
        explicit_dt is not None
        or packet.get("dx") is not None
        or packet.get("dy") is not None
    )

    if history and len(history) > 0:
        prev = history[-1]
        has_prev = 1.0
        if explicit_dt is not None:
            dt = _safe_float(packet, "dt", 1.0)
        elif send_time is not None and prev.get("sendTime") is not None:
            dt = _safe_float(packet, "sendTime", 0.0) - float(prev["sendTime"])
        else:
            dt = 1.0
        dt_safe = max(dt, 1e-4)
        dx = _safe_float(packet, "dx", posx - prev["posx"]) if packet.get("dx") is not None else (posx - prev["posx"])
        dy = _safe_float(packet, "dy", posy - prev["posy"]) if packet.get("dy") is not None else (posy - prev["posy"])
        dvx = _safe_float(packet, "dvx", spdx - prev["spdx"]) if packet.get("dvx") is not None else (spdx - prev["spdx"])
        dvy = _safe_float(packet, "dvy", spdy - prev["spdy"]) if packet.get("dvy") is not None else (spdy - prev["spdy"])
        dhed_x = hedx - prev["hedx"]
        dhed_y = hedy - prev["hedy"]
        dax = aclx - prev["aclx"]
        day = acly - prev["acly"]
        raw_t = abs(theta_hed - prev["theta_hed"])
        delta_theta_hed = (2 * math.pi - raw_t) if raw_t > math.pi else raw_t
        yaw_rate = delta_theta_hed / dt_safe
        jerk_mag = math.sqrt(dax**2 + day**2) / dt_safe
        vprev_x, vprev_y = prev["spdx"], prev["spdy"]
    elif has_explicit_delta:
        has_prev = 1.0
        dt = _safe_float(packet, "dt", 1.0) if explicit_dt is not None else 1.0
        dt_safe = max(dt, 1e-4)
        dx = _safe_float(packet, "dx", spdx * dt)
        dy = _safe_float(packet, "dy", spdy * dt)
        dvx = _safe_float(packet, "dvx", aclx * dt)
        dvy = _safe_float(packet, "dvy", acly * dt)
        dhed_x, dhed_y = 0.0, 0.0
        delta_theta_hed = _safe_float(packet, "delta_theta_hed", 0.0)
        yaw_rate = delta_theta_hed / dt_safe
        jerk_mag = 0.0
        vprev_x, vprev_y = spdx - dvx, spdy - dvy
    else:
        has_prev = 0.0
        dt = 1.0
        dt_safe = 1.0
        dx, dy = 0.0, 0.0
        dvx, dvy = 0.0, 0.0
        dhed_x, dhed_y = 0.0, 0.0
        delta_theta_hed = 0.0
        yaw_rate = 0.0
        jerk_mag = 0.0
        vprev_x, vprev_y = spdx, spdy

    dist_step = math.sqrt(dx**2 + dy**2)
    dhed = math.sqrt(dhed_x**2 + dhed_y**2)

    if has_prev > 0:
        vx_imp = dx / dt_safe
        vy_imp = dy / dt_safe
        speed_imp = math.sqrt(vx_imp**2 + vy_imp**2)
        pos_pred_err = math.sqrt((dx - spdx * dt)**2 + (dy - spdy * dt)**2)
        pos_trap_err = math.sqrt((dx - 0.5 * (spdx + vprev_x) * dt)**2 + (dy - 0.5 * (spdy + vprev_y) * dt)**2)
        spd_pred_err = math.sqrt((dvx - aclx * dt)**2 + (dvy - acly * dt)**2)
        is_same_pos = 1.0 if (abs(dx) < 1e-5 and abs(dy) < 1e-5) else 0.0
        is_same_spd = 1.0 if (abs(dvx) < 1e-5 and abs(dvy) < 1e-5) else 0.0
        replay_min_dist = math.sqrt(dx**2 + dy**2 + dvx**2 + dvy**2)
        if history and len(history) >= 2:
            for lag_idx in (-2, -3):
                if abs(lag_idx) <= len(history):
                    hp = history[lag_idx]
                    d_l = math.sqrt((posx - hp["posx"])**2 + (posy - hp["posy"])**2 +
                                    (spdx - hp["spdx"])**2 + (spdy - hp["spdy"])**2)
                    replay_min_dist = min(replay_min_dist, d_l)
    else:
        speed_imp = speed_mag
        pos_pred_err = 0.0
        pos_trap_err = 0.0
        spd_pred_err = 0.0
        is_same_pos = 0.0
        is_same_spd = 0.0
        replay_min_dist = 100.0

    speed_mismatch = abs(speed_imp - speed_mag)
    pos_err_vs_noise = pos_pred_err / (pos_noise_mag + 0.1)

    if history and len(history) > 0:
        recent = list(history)[-4:]
        errs = [r["pos_pred_err"] for r in recent] + [pos_pred_err]
        dts = [r["dt"] for r in recent] + [dt]
        spds = [r["speed_mag"] for r in recent] + [speed_mag]
        steps = [r["dist_step"] for r in recent] + [dist_step]
        sames = [r["is_same_pos"] for r in recent] + [is_same_pos]
        adiffs = [r["angle_diff"] for r in recent] + [angle_diff]

        roll_err_mean = sum(errs) / len(errs)
        roll_err_max = max(errs)
        roll_dt_mean = sum(dts) / len(dts)
        roll_dt_min = min(dts)
        roll_dt_std = math.sqrt(sum((x - roll_dt_mean)**2 for x in dts) / (len(dts) - 1)) if len(dts) > 1 else 0.0
        mean_spd = sum(spds) / len(spds)
        mean_step = sum(steps) / len(steps)
        roll_spd_std = math.sqrt(sum((x - mean_spd)**2 for x in spds) / (len(spds) - 1)) if len(spds) > 1 else 0.0
        roll_step_std = math.sqrt(sum((x - mean_step)**2 for x in steps) / (len(steps) - 1)) if len(steps) > 1 else 0.0
        roll_same_pos_rate = sum(sames) / len(sames)
        roll_angle_diff_mean = sum(adiffs) / len(adiffs)
    else:
        roll_err_mean = pos_pred_err
        roll_err_max = pos_pred_err
        roll_dt_mean = dt
        roll_dt_min = dt
        roll_dt_std = 0.0
        roll_spd_std = 0.0
        roll_step_std = 0.0
        roll_same_pos_rate = is_same_pos
        roll_angle_diff_mean = angle_diff

    state_snapshot = {
        "sendTime": _safe_float(packet, "sendTime", 0.0) if send_time is not None else None,
        "posx": posx, "posy": posy,
        "spdx": spdx, "spdy": spdy,
        "aclx": aclx, "acly": acly,
        "hedx": hedx, "hedy": hedy,
        "theta_hed": theta_hed,
        "pos_pred_err": pos_pred_err,
        "dt": dt,
        "speed_mag": speed_mag,
        "dist_step": dist_step,
        "is_same_pos": is_same_pos,
        "angle_diff": angle_diff,
    }
    if history is not None:
        history.append(state_snapshot)

    return [
        packet_type,
        posx, posy, posz,
        posx_n, posy_n, posz_n,
        spdx, spdy, spdz,
        spdx_n, spdy_n, spdz_n,
        aclx, acly, aclz,
        aclx_n, acly_n, aclz_n,
        hedx, hedy, hedz,
        hedx_n, hedy_n, hedz_n,
        speed_mag, accel_mag,
        pos_noise_mag, spd_noise_mag, acl_noise_mag, hed_noise_mag,
        hed_spd_cos, hed_spd_sin, theta_hed, theta_spd, angle_diff,
        vel_acc_cos, accel_tangential, accel_normal,
        curvature_proxy, kinetic_energy, power_proxy,
        dist_center, pos_ratio_xy,
        grid_mod_25_x, grid_mod_25_y,
        grid_sin_25, grid_sin_50,
        pos_to_noise, spd_to_noise,
        dt, has_prev,
        dx, dy, dist_step,
        dvx, dvy, dhed,
        delta_theta_hed, yaw_rate, jerk_mag,
        speed_imp, pos_pred_err, pos_trap_err, spd_pred_err,
        speed_mismatch, pos_err_vs_noise,
        is_same_pos, is_same_spd,
        replay_min_dist,
        roll_err_mean, roll_err_max,
        roll_dt_mean, roll_dt_min, roll_dt_std,
        roll_spd_std, roll_step_std,
        roll_same_pos_rate, roll_angle_diff_mean,
    ]
