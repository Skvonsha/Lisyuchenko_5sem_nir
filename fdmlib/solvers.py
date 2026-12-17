"""Iterative solvers for the five-point Poisson equation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .boundary import BoundaryConditions2D, Neumann
from .grid import Grid2D


@dataclass
class SolverResult:
    """Result of one iterative solve."""

    u: np.ndarray
    iterations: int
    residual: float
    method: str
    history: list[float] = field(default_factory=list)
    elapsed: float = 0.0


def _neumann_value(condition: object, x: float, y: float) -> float:
    if isinstance(condition, Neumann):
        return condition.evaluate(x, y)
    return 0.0


def solve_poisson(
    grid: Grid2D,
    f: np.ndarray,
    bc: BoundaryConditions2D,
    method: str = "sor",
    omega: float = 1.5,
    tol: float = 1.0e-8,
    max_iter: int = 100_000,
) -> SolverResult:
    """Solve ``-Laplacian(u) = f`` with Dirichlet and Neumann sides.

    The methods are ``jacobi``, ``gauss_seidel`` and ``sor``. The convergence
    criterion is the maximum change of the solution per iteration.
    """
    if f.shape != grid.shape:
        raise ValueError("f must have the shape of the grid")
    method = method.lower()
    if method not in {"jacobi", "gauss_seidel", "sor"}:
        raise ValueError("unknown method")
    if method == "sor" and not 0.0 < omega < 2.0:
        raise ValueError("omega must be between zero and two")

    hx = grid.hx
    hy = grid.hy
    denom = 2.0 / (hx * hx) + 2.0 / (hy * hy)
    mask = bc.dirichlet_mask(grid)
    u = np.zeros(grid.shape, dtype=float)
    bc.apply(u, grid)
    history: list[float] = []
    start = time.perf_counter()

    for iteration in range(1, max_iter + 1):
        old = u.copy()
        if method == "jacobi":
            padded = np.zeros((grid.nx + 3, grid.ny + 3), dtype=float)
            padded[1:-1, 1:-1] = u
            bc.fill_ghosts(padded, grid)
            neighbours = (
                (padded[:-2, 1:-1] + padded[2:, 1:-1]) / (hx * hx)
                + (padded[1:-1, :-2] + padded[1:-1, 2:]) / (hy * hy)
            )
            u = (neighbours + f) / denom
            bc.apply(u, grid)
        else:
            for i in range(grid.nx + 1):
                for j in range(grid.ny + 1):
                    if mask[i, j]:
                        continue
                    if i > 0:
                        left = u[i - 1, j]
                    else:
                        left = u[1, j] - 2.0 * hx * _neumann_value(bc.left, grid.x[0], grid.y[j])
                    if i < grid.nx:
                        right = u[i + 1, j]
                    else:
                        right = u[i - 1, j] + 2.0 * hx * _neumann_value(bc.right, grid.x[-1], grid.y[j])
                    if j > 0:
                        down = u[i, j - 1]
                    else:
                        down = u[i, 1] - 2.0 * hy * _neumann_value(bc.bottom, grid.x[i], grid.y[0])
                    if j < grid.ny:
                        up = u[i, j + 1]
                    else:
                        up = u[i, j - 1] + 2.0 * hy * _neumann_value(bc.top, grid.x[i], grid.y[-1])
                    value = (
                        (left + right) / (hx * hx)
                        + (down + up) / (hy * hy)
                        + f[i, j]
                    ) / denom
                    if method == "gauss_seidel":
                        u[i, j] = value
                    else:
                        u[i, j] = (1.0 - omega) * u[i, j] + omega * value
            bc.apply(u, grid)
        change = float(np.max(np.abs(u - old)))
        history.append(change)
        if change < tol:
            break
    else:
        raise RuntimeError("the iterative solver did not converge")

    elapsed = time.perf_counter() - start
    return SolverResult(
        u=u,
        iterations=iteration,
        residual=history[-1],
        method=method,
        history=history,
        elapsed=elapsed,
    )
