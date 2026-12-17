"""Time-integration schemes for the heat equation."""

from __future__ import annotations

from typing import Callable, Union

import numpy as np

from .boundary import BoundaryConditions2D
from .grid import Grid2D
from .linalg import solve_tridiagonal

BoundaryValue = Union[float, Callable[[float], float]]


def _value(value: BoundaryValue, t: float) -> float:
    return float(value(t)) if callable(value) else float(value)


def heat_1d_explicit(
    u0: np.ndarray,
    alpha: float,
    dx: float,
    dt: float,
    nt: int,
    left: BoundaryValue = 0.0,
    right: BoundaryValue = 0.0,
) -> np.ndarray:
    """Explicit Euler scheme for ``u_t = alpha u_xx`` on a uniform grid."""
    if alpha <= 0.0 or dx <= 0.0 or dt <= 0.0 or nt < 1:
        raise ValueError("invalid heat-equation parameters")
    r = alpha * dt / (dx * dx)
    if r > 0.5 + 1.0e-12:
        raise ValueError("the explicit heat scheme is unstable: alpha*dt/dx^2 > 0.5")
    u = np.array(u0, dtype=float, copy=True)
    for step in range(1, nt + 1):
        u[1:-1] += r * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        u[0] = _value(left, step * dt)
        u[-1] = _value(right, step * dt)
    return u


def heat_1d_implicit(
    u0: np.ndarray,
    alpha: float,
    dx: float,
    dt: float,
    nt: int,
    left: BoundaryValue = 0.0,
    right: BoundaryValue = 0.0,
) -> np.ndarray:
    """Backward-time central-space scheme for ``u_t = alpha u_xx``."""
    if alpha <= 0.0 or dx <= 0.0 or dt <= 0.0 or nt < 1:
        raise ValueError("invalid heat-equation parameters")
    r = alpha * dt / (dx * dx)
    u = np.array(u0, dtype=float, copy=True)
    m = u.size - 2
    if m < 1:
        return u
    lower = np.full(m - 1, -r, dtype=float)
    diagonal = np.full(m, 1.0 + 2.0 * r, dtype=float)
    upper = np.full(m - 1, -r, dtype=float)
    for step in range(1, nt + 1):
        rhs = u[1:-1].copy()
        rhs[0] += r * _value(left, step * dt)
        rhs[-1] += r * _value(right, step * dt)
        u[1:-1] = solve_tridiagonal(lower, diagonal, upper, rhs)
        u[0] = _value(left, step * dt)
        u[-1] = _value(right, step * dt)
    return u


def heat_2d_explicit(
    u0: np.ndarray,
    alpha: float,
    grid: Grid2D,
    dt: float,
    nt: int,
    bc: BoundaryConditions2D,
) -> np.ndarray:
    """Explicit Euler scheme for the two-dimensional heat equation."""
    if alpha <= 0.0 or dt <= 0.0 or nt < 1:
        raise ValueError("invalid heat-equation parameters")
    rx = alpha * dt / (grid.hx * grid.hx)
    ry = alpha * dt / (grid.hy * grid.hy)
    if rx + ry > 0.5 + 1.0e-12:
        raise ValueError("the two-dimensional explicit scheme is unstable")
    u = np.array(u0, dtype=float, copy=True)
    for _ in range(nt):
        u[1:-1, 1:-1] += (
            rx * (u[2:, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[:-2, 1:-1])
            + ry * (u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2])
        )
        bc.apply(u, grid)
    return u
