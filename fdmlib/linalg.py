"""Small linear-algebra helpers that avoid an external sparse solver."""

from __future__ import annotations

import numpy as np


def solve_tridiagonal(
    lower: np.ndarray,
    diagonal: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Solve a tridiagonal system by the Thomas algorithm.

    ``lower`` has length ``m - 1``, ``diagonal`` and ``rhs`` have length ``m``,
    and ``upper`` has length ``m - 1``.
    """
    diagonal = np.asarray(diagonal, dtype=float).copy()
    lower = np.asarray(lower, dtype=float).copy()
    upper = np.asarray(upper, dtype=float).copy()
    rhs = np.asarray(rhs, dtype=float).copy()
    m = diagonal.size
    if m == 0:
        return np.zeros(0, dtype=float)
    if lower.size != m - 1 or upper.size != m - 1 or rhs.size != m:
        raise ValueError("inconsistent tridiagonal system sizes")
    if np.any(np.abs(diagonal) < 1.0e-15):
        raise ValueError("zero diagonal element in the tridiagonal system")

    for i in range(1, m):
        factor = lower[i - 1] / diagonal[i - 1]
        diagonal[i] -= factor * upper[i - 1]
        rhs[i] -= factor * rhs[i - 1]

    solution = np.zeros(m, dtype=float)
    solution[-1] = rhs[-1] / diagonal[-1]
    for i in range(m - 2, -1, -1):
        solution[i] = (rhs[i] - upper[i] * solution[i + 1]) / diagonal[i]
    return solution
