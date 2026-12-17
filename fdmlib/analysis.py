"""Error norms and convergence-order utilities."""

from __future__ import annotations

import math

import numpy as np


def l2_error(u: np.ndarray, exact: np.ndarray, dx: float, dy: float | None = None) -> float:
    """Discrete :math:`L_2` norm of the error."""
    diff = np.asarray(u, dtype=float) - np.asarray(exact, dtype=float)
    if dy is None:
        return math.sqrt(dx * float(np.sum(diff * diff)))
    return math.sqrt(dx * dy * float(np.sum(diff * diff)))


def linf_error(u: np.ndarray, exact: np.ndarray) -> float:
    """Discrete :math:`L_\\infty` norm of the error."""
    diff = np.asarray(u, dtype=float) - np.asarray(exact, dtype=float)
    return float(np.max(np.abs(diff)))


def observed_order(error_coarse: float, error_fine: float, h_coarse: float, h_fine: float) -> float:
    """Observed convergence order for two grids."""
    if error_fine <= 0.0 or h_coarse <= h_fine:
        raise ValueError("invalid errors or grid sizes")
    return math.log(error_coarse / error_fine) / math.log(h_coarse / h_fine)


def convergence_orders(errors: list[float], steps: list[float]) -> list[float]:
    """Observed orders for a sequence of errors and grid steps."""
    return [
        observed_order(errors[i], errors[i + 1], steps[i], steps[i + 1])
        for i in range(len(errors) - 1)
    ]
