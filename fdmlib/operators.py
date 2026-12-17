"""Finite-difference operators for one- and two-dimensional arrays.

The boundary nodes keep zero values in the derivative arrays. The caller applies
the boundary conditions through :mod:`fdmlib.boundary` or through the solvers.
"""

from __future__ import annotations

import numpy as np


def d1_forward(u: np.ndarray, h: float) -> np.ndarray:
    """First derivative with a forward difference, nodes ``0 .. n-1``."""
    if u.ndim != 1:
        raise ValueError("d1_forward expects a one-dimensional array")
    return (u[1:] - u[:-1]) / h


def d1_backward(u: np.ndarray, h: float) -> np.ndarray:
    """First derivative with a backward difference, nodes ``1 .. n``."""
    if u.ndim != 1:
        raise ValueError("d1_backward expects a one-dimensional array")
    return (u[1:] - u[:-1]) / h


def d1_central(u: np.ndarray, h: float) -> np.ndarray:
    """First derivative with central differences in the interior.

    One-sided differences are used at the two end nodes so that the result has
    the same length as the input.
    """
    if u.ndim != 1:
        raise ValueError("d1_central expects a one-dimensional array")
    out = np.zeros_like(u, dtype=float)
    out[1:-1] = (u[2:] - u[:-2]) / (2.0 * h)
    out[0] = (u[1] - u[0]) / h
    out[-1] = (u[-1] - u[-2]) / h
    return out


def d2(u: np.ndarray, h: float) -> np.ndarray:
    """Second derivative with the three-point central difference."""
    if u.ndim != 1:
        raise ValueError("d2 expects a one-dimensional array")
    out = np.zeros_like(u, dtype=float)
    out[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (h * h)
    return out


def laplacian2d(u: np.ndarray, hx: float, hy: float) -> np.ndarray:
    """Five-point Laplacian in the interior of a two-dimensional array."""
    if u.ndim != 2:
        raise ValueError("laplacian2d expects a two-dimensional array")
    out = np.zeros_like(u, dtype=float)
    out[1:-1, 1:-1] = (
        (u[2:, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / (hx * hx)
        + (u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2]) / (hy * hy)
    )
    return out


def gradient2d(u: np.ndarray, hx: float, hy: float) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference gradient of a two-dimensional array."""
    gx = np.zeros_like(u, dtype=float)
    gy = np.zeros_like(u, dtype=float)
    gx[1:-1, :] = (u[2:, :] - u[:-2, :]) / (2.0 * hx)
    gy[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (2.0 * hy)
    return gx, gy


def divergence2d(vx: np.ndarray, vy: np.ndarray, hx: float, hy: float) -> np.ndarray:
    """Central-difference divergence of a two-dimensional vector field."""
    if vx.shape != vy.shape:
        raise ValueError("vx and vy must have the same shape")
    out = np.zeros_like(vx, dtype=float)
    out[1:-1, :] += (vx[2:, :] - vx[:-2, :]) / (2.0 * hx)
    out[:, 1:-1] += (vy[:, 2:] - vy[:, :-2]) / (2.0 * hy)
    return out
