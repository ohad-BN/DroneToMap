"""Mathematical & geometric convention smoke tests (Layer 2, M0)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.mark.math
def test_enu_right_handed_basis_determinant_positive() -> None:
    # Right-handed ENU basis vectors
    east = np.array([1.0, 0.0, 0.0])
    north = np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    R = np.stack([east, north, up], axis=1)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
    assert np.allclose(np.cross(east, north), up, atol=1e-6)


@pytest.mark.math
def test_quaternion_unit_norm_and_rotation_orthogonality() -> None:
    # Sample DJI-style (w, x, y, z) quaternion -> scipy uses (x, y, z, w)
    q_wxyz = np.array([0.9238795, 0.0, 0.0, 0.3826834])  # 45 deg yaw
    q_wxyz = q_wxyz / np.linalg.norm(q_wxyz)
    assert abs(np.linalg.norm(q_wxyz) - 1.0) < 1e-6

    q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
    R = Rotation.from_quat(q_xyzw).as_matrix()
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
