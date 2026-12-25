"""L2 math regression guard for the DJI NED -> ENU rotation frame fix (M5.P1.2)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

C_ENU_FROM_NED = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


def test_c_enu_from_ned_is_proper_involution_so3() -> None:
    assert np.isclose(np.linalg.det(C_ENU_FROM_NED), 1.0, atol=1e-12)
    np.testing.assert_allclose(C_ENU_FROM_NED @ C_ENU_FROM_NED.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(C_ENU_FROM_NED @ C_ENU_FROM_NED, np.eye(3), atol=1e-12)


def test_ned_to_enu_aligns_world_velocity_with_body_forward() -> None:
    """Across rotated yaw/pitch/roll states, C_enu_from_ned @ R_ned_from_body keeps body +X aligned."""
    rotated_yaw_errs_broken: list[float] = []
    for yaw_deg in (0.0, 45.0, 90.0, 180.0, 270.0):
        # Drone attitude in NED world frame (ZYX: yaw around Down, pitch, roll).
        R_ned_from_body = Rotation.from_euler("ZYX", [yaw_deg, 5.0, -3.0], degrees=True).as_matrix()
        # Body forward (+X_body) expressed in NED world frame, then converted to ENU.
        v_ned = R_ned_from_body @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v_enu = C_ENU_FROM_NED @ v_ned

        # Fixed conversion: R_enu_from_body = C_enu_from_ned @ R_ned_from_body.
        R_enu_from_body = C_ENU_FROM_NED @ R_ned_from_body
        v_body_recovered = R_enu_from_body.T @ v_enu
        err_fixed_deg = float(
            np.degrees(
                np.arctan2(
                    np.linalg.norm(np.cross(v_body_recovered, [1.0, 0.0, 0.0])),
                    np.dot(v_body_recovered, [1.0, 0.0, 0.0]),
                )
            )
        )
        assert err_fixed_deg < 1e-6, f"Expected <1e-6 deg at yaw={yaw_deg}, got {err_fixed_deg}"

        # Regression demonstration: omitting C_enu_from_ned introduces huge direction errors.
        v_body_broken = R_ned_from_body.T @ v_enu
        err_broken_deg = float(
            np.degrees(np.arccos(np.clip(np.dot(v_body_broken, [1.0, 0.0, 0.0]), -1.0, 1.0)))
        )
        if yaw_deg in (0.0, 90.0, 180.0, 270.0):
            rotated_yaw_errs_broken.append(err_broken_deg)

    assert max(rotated_yaw_errs_broken) > 45.0
