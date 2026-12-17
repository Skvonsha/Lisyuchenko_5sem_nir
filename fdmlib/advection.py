"""Finite-difference schemes for one-dimensional linear advection."""

from __future__ import annotations

import numpy as np


def _check_cfl(c: float, dx: float, dt: float) -> float:
    cfl = c * dt / dx
    if abs(cfl) > 1.0 + 1.0e-12:
        raise ValueError("the CFL number must not exceed one")
    return cfl


def advection_1d_upwind(
    u0: np.ndarray,
    c: float,
    dx: float,
    dt: float,
    nt: int,
) -> np.ndarray:
    """First-order upwind scheme with periodic boundary conditions."""
    cfl = _check_cfl(c, dx, dt)
    u = np.array(u0, dtype=float, copy=True)
    for _ in range(nt):
        if c >= 0.0:
            u = u - cfl * (u - np.roll(u, 1))
        else:
            u = u - cfl * (np.roll(u, -1) - u)
    return u


def advection_1d_lax_wendroff(
    u0: np.ndarray,
    c: float,
    dx: float,
    dt: float,
    nt: int,
) -> np.ndarray:
    """Second-order Lax-Wendroff scheme with periodic boundary conditions."""
    cfl = _check_cfl(c, dx, dt)
    u = np.array(u0, dtype=float, copy=True)
    for _ in range(nt):
        u = (
            u
            - 0.5 * cfl * (np.roll(u, -1) - np.roll(u, 1))
            + 0.5 * cfl * cfl
            * (np.roll(u, -1) - 2.0 * u + np.roll(u, 1))
        )
    return u


def exact_advection_periodic(
    initial: np.ndarray,
    c: float,
    dx: float,
    time: float,
) -> np.ndarray:
    """Shift a periodic profile by ``c * time`` using linear interpolation."""
    x = np.arange(initial.size) * dx
    period = initial.size * dx
    shifted = np.mod(x - c * time, period)
    return np.interp(shifted, x, initial, period=period)
