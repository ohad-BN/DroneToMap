"""Coordinate conversions (NEU -> ENU), height-drift diagnostics & IMU quaternion math (M1.P2.2)."""
from __future__ import annotations

import numpy as np

from d2m.osv.schema import HeightDriftNotice


def neu_to_enu_vec(x_north: float, y_east: float, z_neg_alt: float) -> tuple[float, float, float]:
    """Convert DJI local NEU-style coordinates ``(north, east, -altitude)`` to right-handed ENU.

    Matches verified mapping in legacy ``drone360/telemetry.py`` (``east=pos_y, north=pos_x, up=-pos_z``).
    """
    return (float(y_east), float(x_north), float(-z_neg_alt))


def neu_to_enu_array(pos_neu: np.ndarray) -> np.ndarray:
    """Vectorized NEU ``(north, east, -altitude)`` -> right-handed ENU ``(east, north, up)``."""
    arr = np.asarray(pos_neu, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected shape (N, 3), got {arr.shape}")
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 1]
    out[:, 1] = arr[:, 0]
    out[:, 2] = -arr[:, 2]
    return out


def check_right_handed(basis_3x3: np.ndarray, *, tol: float = 1e-6) -> bool:
    """Return True iff *basis_3x3* is a proper right-handed orthonormal frame (det == +1)."""
    mat = np.asarray(basis_3x3, dtype=np.float64)
    if mat.shape != (3, 3):
        return False
    det_ok = bool(np.isclose(np.linalg.det(mat), 1.0, atol=tol))
    ortho_ok = bool(np.allclose(mat @ mat.T, np.eye(3), atol=tol))
    return det_ok and ortho_ok


def normalize_quaternions(quats_wxyz: np.ndarray) -> tuple[np.ndarray, float]:
    """Normalize ``(N, 4)`` quaternions ``(w, x, y, z)``; return ``(unit_quats, max_norm_err)``."""
    q = np.asarray(quats_wxyz, dtype=np.float64)
    if q.size == 0:
        return q.reshape(0, 4), 0.0
    if q.ndim != 2 or q.shape[1] != 4:
        raise ValueError(f"Expected shape (N, 4), got {q.shape}")
    norms = np.linalg.norm(q, axis=1)
    max_err = float(np.max(np.abs(norms - 1.0)))
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = q / safe_norms[:, None]
    # Replace degenerate zero-norm rows with identity quaternion
    deg = norms <= 1e-12
    if np.any(deg):
        unit[deg] = np.array([1.0, 0.0, 0.0, 0.0])
    return unit, max_err


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for arrays of ``(w, x, y, z)`` quaternions."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    out = np.array(q, dtype=np.float64, copy=True)
    out[..., 1:] *= -1.0
    return out


def compute_angular_velocity(
    quats_wxyz: np.ndarray,
    dt_s: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute angular velocity ``(omega_rad_s [N-1, 3], omega_deg_s_norm [N-1])`` from quaternions.

    Enforces shortest-arc hemisphere (``w >= 0``) on ``q_delta = q_{k+1} * q_k^{-1}``
    so antipodal sign flips (``q`` vs ``-q``) never create fake spikes.
    """
    unit, _ = normalize_quaternions(quats_wxyz)
    if len(unit) < 2:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    q_curr = unit[:-1]
    q_next = unit[1:]
    q_delta = quat_mul_wxyz(q_next, quat_conj_wxyz(q_curr))
    # Shortest-arc enforcement
    flip = q_delta[:, 0] < 0.0
    q_delta[flip] *= -1.0

    w = np.clip(q_delta[:, 0], -1.0, 1.0)
    xyz = q_delta[:, 1:]
    xyz_norm = np.linalg.norm(xyz, axis=1)
    angle_rad = 2.0 * np.arctan2(xyz_norm, w)

    safe_xyz_norm = np.where(xyz_norm > 1e-12, xyz_norm, 1.0)
    axis = np.where((xyz_norm > 1e-12)[:, None], xyz / safe_xyz_norm[:, None], 0.0)

    dt_arr = np.asarray(dt_s, dtype=np.float64)
    if dt_arr.ndim == 0:
        dt_vec = np.full(len(angle_rad), float(dt_arr), dtype=np.float64)
    else:
        dt_vec = dt_arr
    if np.any(dt_vec <= 0.0):
        raise ValueError("Time step dt_s must be strictly positive")

    omega_rad_s = axis * (angle_rad / dt_vec)[:, None]
    omega_deg_s_norm = np.degrees(angle_rad / dt_vec)
    return omega_rad_s, omega_deg_s_norm


def detect_height_drift(
    t_s: np.ndarray,
    east_m: np.ndarray,
    north_m: np.ndarray,
    up_m: np.ndarray,
    *,
    vert_closure_thresh_m: float = 0.5,
    horiz_roundtrip_thresh_m: float = 3.0,
) -> HeightDriftNotice:
    """Flag likely indoor DJI telemetry height drift (1.3-1.4 m downward step hazard)."""
    if len(t_s) < 2 or len(up_m) < 2:
        return HeightDriftNotice()

    horiz_closure = float(np.hypot(east_m[-1] - east_m[0], north_m[-1] - north_m[0]))
    vert_closure = float(abs(up_m[-1] - up_m[0]))
    dt = np.diff(t_s)
    valid = dt > 1e-6
    max_abs_vz = float(np.max(np.abs(np.diff(up_m)[valid] / dt[valid]))) if np.any(valid) else 0.0

    likely_drift = (horiz_closure <= horiz_roundtrip_thresh_m) and (vert_closure >= vert_closure_thresh_m)
    warning = ""
    if likely_drift:
        warning = (
            f"Round-trip horizontal closure is {horiz_closure:.2f} m but telemetry height drifted "
            f"{vert_closure:.2f} m (max |vz|={max_abs_vz:.2f} m/s). Treat indoor height strictly as a soft prior!"
        )
    return HeightDriftNotice(
        start_end_horiz_m=round(horiz_closure, 4),
        start_end_vert_m=round(vert_closure, 4),
        max_abs_vert_vel_m_s=round(max_abs_vz, 4),
        likely_indoor_drift=likely_drift,
        warning=warning,
    )
