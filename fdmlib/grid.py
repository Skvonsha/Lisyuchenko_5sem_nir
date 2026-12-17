"""Uniform one- and two-dimensional grids used by the finite-difference library."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid1D:
    """Uniform node-centered grid on the interval ``[0, length]``.

    The grid contains ``n + 1`` nodes, so ``n`` is the number of intervals.
    """

    n: int
    length: float = 1.0

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("n must be at least one")
        if self.length <= 0.0:
            raise ValueError("length must be positive")

    @property
    def h(self) -> float:
        return self.length / self.n

    @property
    def x(self) -> np.ndarray:
        return np.linspace(0.0, self.length, self.n + 1)


@dataclass(frozen=True)
class Grid2D:
    """Uniform node-centered grid on the rectangle ``[0, lx] x [0, ly]``."""

    nx: int
    ny: int
    lx: float = 1.0
    ly: float = 1.0

    def __post_init__(self) -> None:
        if self.nx < 1 or self.ny < 1:
            raise ValueError("nx and ny must be at least one")
        if self.lx <= 0.0 or self.ly <= 0.0:
            raise ValueError("lx and ly must be positive")

    @property
    def hx(self) -> float:
        return self.lx / self.nx

    @property
    def hy(self) -> float:
        return self.ly / self.ny

    @property
    def x(self) -> np.ndarray:
        return np.linspace(0.0, self.lx, self.nx + 1)

    @property
    def y(self) -> np.ndarray:
        return np.linspace(0.0, self.ly, self.ny + 1)

    @property
    def shape(self) -> tuple[int, int]:
        return self.nx + 1, self.ny + 1

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x, self.y, indexing="ij")
