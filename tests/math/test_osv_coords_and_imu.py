"""Math & geometric invariant tests for d2m.osv.coords (Layer 2, M1.P2.2)."""
from __future__ import annotations

import numpy as np
import pytest

from d2m.osv.coords import (
    check_right_handed,
    compute_angular_velocity,
    detect_height_drift,
    neu_to_enu_array,
    neu_to_enu_vec,
    normalize_quaternions,
)


@pytest.mark.math
def test_neu_to_enu_is_right_handed_and_non_mirroring() -> None:
    e, n, u = neu_to_enu_vec(10.0, 2.5, -3.0)
    assert (e, n, u) == pytest.approx((2.5, 10.0, 3.0))

    # Basis vectors mapped from NEU -> ENU
    basis = np.column_stack([
        neu_to_enu_vec(0.0, 1.0, 0.0),   # east
        neu_to_enu_vec(1.0, 0.0, 0.0),   # north
        neu_to_enu_vec(0.0, 0.0, -1.0),  # up
    ])
    assert check_right_handed(basis) is True
    arr = neu_to_enu_array(np.array([[10.0, 2.5, -3.0], [0.0, 0.0, -1.0]]))
    assert np.allclose(arr, [[2.5, 10.0, 3.0], [0.0, 0.0, 1.0]])


@pytest.mark.math
def test_compute_angular_velocity_recovers_constant_yaw_and_ignores_sign_flip() -> None:
    rate_deg_s = 90.0
    dt_s = 0.001
    n = 100
    angles = np.radians(np.arange(n) * rate_deg_s * dt_s)
    quats = np.column_stack([np.cos(angles / 2.0), np.zeros(n), np.zeros(n), np.sin(angles / 2.0)])
    # Flip sign of every second quaternion to verify shortest-arc invariance (q == -q)
    quats[1::2] *= -1.0

    unit, max_err = normalize_quaternions(quats)
    assert max_err < 1e-6
    omega_rad, omega_deg_norm = compute_angular_velocity(unit, dt_s)
    assert np.allclose(omega_deg_norm, rate_deg_s, atol=1e-4)
    assert np.allclose(omega_rad[:, 2], np.radians(rate_deg_s), atol=1e-4)


@pytest.mark.math
def test_detect_height_drift_flags_garage_pattern() -> None:
    t = np.linspace(0.0, 140.0, 100)
    east = np.sin(t / 20.0) * 5.0
    north = np.cos(t / 20.0) * 5.0 - 5.0
    # Horizontal returns near start, vertical drifts 1.4 m down
    east[-1], north[-1] = 0.3, 0.2
    up = np.linspace(2.0, 0.6, 100)
    notice = detect_height_drift(t, east, north, up)
    assert notice.likely_indoor_drift is True
    assert notice.start_end_vert_m == pytest.approx(1.4, abs=1e-3)
    assert "soft prior" in notice.warning
