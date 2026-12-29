"""Exact factory lens model on top of the repo's 4-term Kannala-Brandt cameras.

The factory model has 5 radial and 2 tangential terms, which 4-term KB cannot express (about 1 px at 1024).
Instead of threading more coefficients through every solver, pixels are moved between two images:

* *raw*: the recorded frame, described by the factory model;
* *ideal*: a virtual frame described exactly by ``base``, the closest 4-term KB lens.

Features are moved raw -> ideal before bundle adjustment, crop maps ideal -> raw before sampling.
"""
from __future__ import annotations

import functools

import numpy as np
from scipy.optimize import least_squares

from d2m.osv.schema import FactoryLensParams
from d2m.pose.rig import scale_principal_point

MAX_FIT_THETA_DEG = 98.0


def _radial(theta: np.ndarray, k: tuple[float, ...] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``theta_d`` and its derivative for ``theta * (1 + k1*theta^2 + k2*theta^4 + ...)``."""
    t2 = theta * theta
    poly = np.ones_like(theta)
    dpoly = np.ones_like(theta)
    power = np.ones_like(theta)
    for i, c in enumerate(k):
        power = power * t2
        poly = poly + c * power
        dpoly = dpoly + (2 * i + 3) * c * power
    return theta * poly, dpoly


def _invert_radial(theta_d: np.ndarray, k: tuple[float, ...] | np.ndarray) -> np.ndarray:
    theta = theta_d.copy()
    for _ in range(12):
        val, deriv = _radial(theta, k)
        theta = theta - (val - theta_d) / np.where(np.abs(deriv) > 1e-6, deriv, 1.0)
    return theta


def _tangential(x: np.ndarray, y: np.ndarray, p: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    r2 = x * x + y * y
    return (
        2.0 * p[0] * x * y + p[1] * (r2 + 2.0 * x * x),
        p[0] * (r2 + 2.0 * y * y) + 2.0 * p[1] * x * y,
    )


def _rescale_radius(x: np.ndarray, y: np.ndarray, k_from: np.ndarray, k_to: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Re-express distorted coordinates of lens *k_from* as those of lens *k_to* (same ray)."""
    r = np.hypot(x, y)
    r_to, _ = _radial(_invert_radial(r, k_from), k_to)
    scale = np.where(r > 1e-9, r_to / np.maximum(r, 1e-9), 1.0)
    return x * scale, y * scale


@functools.lru_cache(maxsize=16)
def fit_base_kb4(lens: FactoryLensParams) -> tuple[float, float, float, float, float, float, float]:
    """Closest ``(f, cx, cy, k1, k2, k3, k4)`` to *lens*, in pixels of the factory frame."""
    theta, phi = np.meshgrid(np.radians(np.arange(1.0, MAX_FIT_THETA_DEG + 0.1, 2.0)), np.radians(np.arange(0.0, 360.0, 10.0)))
    theta, phi = theta.ravel(), phi.ravel()
    r_d, _ = _radial(theta, lens.k)
    x, y = r_d * np.cos(phi), r_d * np.sin(phi)
    dx, dy = _tangential(x, y, lens.p)
    u = lens.fx * (x + dx) + lens.cx
    v = lens.fy * (y + dy) + lens.cy
    weight = np.sqrt(np.sin(theta))  # equal solid angle

    def residual(q: np.ndarray) -> np.ndarray:
        r, _ = _radial(theta, q[3:])
        return np.concatenate(
            [(q[0] * r * np.cos(phi) + q[1] - u) * weight, (q[0] * r * np.sin(phi) + q[2] - v) * weight]
        )

    x0 = np.array([lens.fx, lens.cx, lens.cy, *lens.k[:4]])
    sol = least_squares(residual, x0, x_scale=np.array([1.0, 1.0, 1.0, 1e-2, 1e-2, 1e-2, 1e-2]))
    return tuple(float(q) for q in sol.x)  # type: ignore[return-value]


class FactoryLens:
    """Moves pixels between raw and ideal images of one lens, at any (square-scaled) image width."""

    def __init__(self, params: FactoryLensParams) -> None:
        self.params = params
        self.base = fit_base_kb4(params)

    def base_intrinsics(self, width: int) -> dict[str, float]:
        """The ideal lens as repo intrinsics for an image *width* pixels wide."""
        s = float(width) / self.params.width
        f, cx, cy, k1, k2, k3, k4 = self.base
        return {
            "f": f * s, "cx": scale_principal_point(cx, s), "cy": scale_principal_point(cy, s),
            "k1": k1, "k2": k2, "k3": k3, "k4": k4,
        }

    def ideal_to_raw(self, u: np.ndarray, v: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
        s = float(width) / self.params.width
        lens, b = self.params, self.base_intrinsics(width)
        x = (np.asarray(u, dtype=np.float64) - b["cx"]) / b["f"]
        y = (np.asarray(v, dtype=np.float64) - b["cy"]) / b["f"]
        x, y = _rescale_radius(x, y, np.asarray(self.base[3:]), np.asarray(lens.k))
        dx, dy = _tangential(x, y, lens.p)
        return (
            lens.fx * s * (x + dx) + scale_principal_point(lens.cx, s),
            lens.fy * s * (y + dy) + scale_principal_point(lens.cy, s),
        )

    def raw_to_ideal(self, u: np.ndarray, v: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
        s = float(width) / self.params.width
        lens, b = self.params, self.base_intrinsics(width)
        xd = (np.asarray(u, dtype=np.float64) - scale_principal_point(lens.cx, s)) / (lens.fx * s)
        yd = (np.asarray(v, dtype=np.float64) - scale_principal_point(lens.cy, s)) / (lens.fy * s)
        x, y = xd, yd
        for _ in range(12):
            dx, dy = _tangential(x, y, lens.p)
            x, y = xd - dx, yd - dy
        x, y = _rescale_radius(x, y, np.asarray(lens.k), np.asarray(self.base[3:]))
        return b["f"] * x + b["cx"], b["f"] * y + b["cy"]
