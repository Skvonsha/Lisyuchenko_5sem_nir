"""Boundary conditions for two-dimensional elliptic and parabolic problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Union

import numpy as np

from .grid import Grid2D

Value = Union[float, Callable[[float, float], float]]


def _evaluate(value: Value, x: float, y: float) -> float:
    if callable(value):
        return float(value(x, y))
    return float(value)


@dataclass(frozen=True)
class Dirichlet:
    """Dirichlet condition ``u = value`` on one side."""

    value: Value = 0.0

    def evaluate(self, x: float, y: float) -> float:
        return _evaluate(self.value, x, y)


@dataclass(frozen=True)
class Neumann:
    """Neumann condition ``du/dn = value`` on one side.

    The derivative is taken in the positive coordinate direction, that is
    ``du/dx`` on the left and right sides and ``du/dy`` on the bottom and top
    sides.
    """

    value: Value = 0.0

    def evaluate(self, x: float, y: float) -> float:
        return _evaluate(self.value, x, y)


SideCondition = Union[Dirichlet, Neumann]


@dataclass(frozen=True)
class BoundaryConditions2D:
    """Conditions on the four sides of a rectangular domain."""

    left: SideCondition = Dirichlet(0.0)
    right: SideCondition = Dirichlet(0.0)
    bottom: SideCondition = Dirichlet(0.0)
    top: SideCondition = Dirichlet(0.0)

    def apply(self, u: np.ndarray, grid: Grid2D) -> None:
        """Fix all Dirichlet nodes and leave the Neumann nodes free."""
        x = grid.x
        y = grid.y
        if isinstance(self.left, Dirichlet):
            u[0, :] = [self.left.evaluate(x[0], yy) for yy in y]
        if isinstance(self.right, Dirichlet):
            u[-1, :] = [self.right.evaluate(x[-1], yy) for yy in y]
        if isinstance(self.bottom, Dirichlet):
            u[:, 0] = [self.bottom.evaluate(xx, y[0]) for xx in x]
        if isinstance(self.top, Dirichlet):
            u[:, -1] = [self.top.evaluate(xx, y[-1]) for xx in x]
        self._fix_corners(u, grid)

    def _fix_corners(self, u: np.ndarray, grid: Grid2D) -> None:
        """Give a corner a definite value when at least one adjacent side is Dirichlet."""
        x = grid.x
        y = grid.y
        corners = (
            (0, 0, self.left, self.bottom, x[0], y[0]),
            (0, -1, self.left, self.top, x[0], y[-1]),
            (-1, 0, self.right, self.bottom, x[-1], y[0]),
            (-1, -1, self.right, self.top, x[-1], y[-1]),
        )
        for i, j, side_a, side_b, xx, yy in corners:
            if isinstance(side_a, Dirichlet):
                u[i, j] = side_a.evaluate(xx, yy)
            elif isinstance(side_b, Dirichlet):
                u[i, j] = side_b.evaluate(xx, yy)

    def dirichlet_mask(self, grid: Grid2D) -> np.ndarray:
        """Boolean mask of the nodes whose values are fixed by Dirichlet conditions."""
        mask = np.zeros(grid.shape, dtype=bool)
        if isinstance(self.left, Dirichlet):
            mask[0, :] = True
        if isinstance(self.right, Dirichlet):
            mask[-1, :] = True
        if isinstance(self.bottom, Dirichlet):
            mask[:, 0] = True
        if isinstance(self.top, Dirichlet):
            mask[:, -1] = True
        return mask

    def fill_ghosts(self, padded: np.ndarray, grid: Grid2D) -> None:
        """Fill one ghost layer around the physical array.

        ``padded`` has shape ``(nx + 3, ny + 3)``. The physical array sits in
        ``padded[1:-1, 1:-1]``. Dirichlet ghost values mirror the fixed boundary
        value, while Neumann ghosts follow from the finite-difference form of
        the derivative condition.
        """
        hx = grid.hx
        hy = grid.hy
        x = grid.x
        y = grid.y

        if isinstance(self.left, Dirichlet):
            padded[0, 1:-1] = [
                self.left.evaluate(x[0], yy) for yy in y
            ]
        else:
            padded[0, 1:-1] = (
                padded[2, 1:-1]
                - 2.0 * hx * np.array([self.left.evaluate(x[0], yy) for yy in y])
            )
        if isinstance(self.right, Dirichlet):
            padded[-1, 1:-1] = [
                self.right.evaluate(x[-1], yy) for yy in y
            ]
        else:
            padded[-1, 1:-1] = (
                padded[-3, 1:-1]
                + 2.0 * hx * np.array([self.right.evaluate(x[-1], yy) for yy in y])
            )
        if isinstance(self.bottom, Dirichlet):
            padded[1:-1, 0] = [
                self.bottom.evaluate(xx, y[0]) for xx in x
            ]
        else:
            padded[1:-1, 0] = (
                padded[1:-1, 2]
                - 2.0 * hy * np.array([self.bottom.evaluate(xx, y[0]) for xx in x])
            )
        if isinstance(self.top, Dirichlet):
            padded[1:-1, -1] = [
                self.top.evaluate(xx, y[-1]) for xx in x
            ]
        else:
            padded[1:-1, -1] = (
                padded[1:-1, -2]
                + 2.0 * hy * np.array([self.top.evaluate(xx, y[-1]) for xx in x])
            )

        padded[0, 0] = 0.5 * (padded[0, 1] + padded[1, 0])
        padded[0, -1] = 0.5 * (padded[0, -2] + padded[1, -1])
        padded[-1, 0] = 0.5 * (padded[-1, 1] + padded[-2, 0])
        padded[-1, -1] = 0.5 * (padded[-1, -2] + padded[-2, -1])
