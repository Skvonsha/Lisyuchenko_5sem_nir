"""Unit tests for the finite-difference library."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fdmlib import (  # noqa: E402
    BoundaryConditions2D,
    Dirichlet,
    Grid1D,
    Grid2D,
    Neumann,
    advection_1d_lax_wendroff,
    advection_1d_upwind,
    exact_advection_periodic,
    heat_1d_explicit,
    heat_1d_implicit,
    l2_error,
    observed_order,
    solve_poisson,
)
from fdmlib.linalg import solve_tridiagonal  # noqa: E402
from fdmlib.operators import d1_central, d2, laplacian2d  # noqa: E402


class GridTests(unittest.TestCase):
    def test_grid1d(self) -> None:
        grid = Grid1D(4, 2.0)
        self.assertAlmostEqual(grid.h, 0.5)
        self.assertEqual(grid.x.size, 5)
        self.assertAlmostEqual(grid.x[-1], 2.0)

    def test_grid2d(self) -> None:
        grid = Grid2D(3, 4, 1.0, 2.0)
        self.assertEqual(grid.shape, (4, 5))
        self.assertAlmostEqual(grid.hx, 1.0 / 3.0)
        self.assertAlmostEqual(grid.hy, 0.5)


class OperatorTests(unittest.TestCase):
    def test_central_first_derivative_of_square(self) -> None:
        grid = Grid1D(10)
        x = grid.x
        derivative = d1_central(x * x, grid.h)
        np.testing.assert_allclose(derivative[1:-1], 2.0 * x[1:-1], atol=1.0e-12)

    def test_second_derivative_of_square(self) -> None:
        grid = Grid1D(10)
        second = d2(grid.x * grid.x, grid.h)
        np.testing.assert_allclose(second[1:-1], 2.0, atol=1.0e-12)

    def test_laplacian_of_quadratic(self) -> None:
        grid = Grid2D(8, 8)
        x, y = grid.mesh()
        values = x * x + y * y
        result = laplacian2d(values, grid.hx, grid.hy)
        np.testing.assert_allclose(result[1:-1, 1:-1], 4.0, atol=1.0e-12)


class LinearAlgebraTests(unittest.TestCase):
    def test_tridiagonal_matches_dense_solution(self) -> None:
        lower = np.array([-1.0, -1.0, -1.0])
        diagonal = np.array([4.0, 4.0, 4.0, 4.0])
        upper = np.array([-1.0, -1.0, -1.0])
        rhs = np.array([1.0, 2.0, 3.0, 4.0])
        matrix = np.diag(diagonal) + np.diag(lower, -1) + np.diag(upper, 1)
        expected = np.linalg.solve(matrix, rhs)
        np.testing.assert_allclose(solve_tridiagonal(lower, diagonal, upper, rhs), expected)


class SolverTests(unittest.TestCase):
    def test_poisson_dirichlet(self) -> None:
        grid = Grid2D(16, 16)
        x, y = grid.mesh()
        exact = np.sin(np.pi * x) * np.sin(np.pi * y)
        f = 2.0 * np.pi * np.pi * exact
        result = solve_poisson(
            grid,
            f,
            BoundaryConditions2D(),
            method="sor",
            omega=2.0 / (1.0 + math.sin(math.pi / 16)),
            tol=1.0e-9,
        )
        self.assertLess(l2_error(result.u, exact, grid.hx, grid.hy), 5.0e-3)
        self.assertLess(result.iterations, 200)

    def test_poisson_mixed_boundary(self) -> None:
        grid = Grid2D(16, 16)
        x, y = grid.mesh()
        exact = np.sin(0.5 * np.pi * x) * np.sin(np.pi * y)
        f = 1.25 * np.pi * np.pi * exact
        bc = BoundaryConditions2D(
            left=Dirichlet(0.0),
            right=Neumann(0.0),
            bottom=Dirichlet(0.0),
            top=Dirichlet(0.0),
        )
        result = solve_poisson(
            grid,
            f,
            bc,
            method="sor",
            omega=2.0 / (1.0 + math.sin(math.pi / 16)),
            tol=1.0e-9,
        )
        self.assertLess(l2_error(result.u, exact, grid.hx, grid.hy), 1.0e-2)

    def test_sor_is_faster_than_jacobi_in_iterations(self) -> None:
        grid = Grid2D(16, 16)
        x, y = grid.mesh()
        f = 2.0 * np.pi * np.pi * np.sin(np.pi * x) * np.sin(np.pi * y)
        jacobi = solve_poisson(grid, f, BoundaryConditions2D(), method="jacobi", tol=1.0e-6)
        sor = solve_poisson(
            grid,
            f,
            BoundaryConditions2D(),
            method="sor",
            omega=2.0 / (1.0 + math.sin(math.pi / 16)),
            tol=1.0e-6,
        )
        self.assertLess(sor.iterations, jacobi.iterations)


class HeatTests(unittest.TestCase):
    def test_explicit_heat(self) -> None:
        grid = Grid1D(50)
        x = grid.x
        u0 = np.sin(np.pi * x)
        dt = 0.4 * grid.h * grid.h
        nt = int(round(0.05 / dt))
        dt = 0.05 / nt
        exact = np.exp(-np.pi * np.pi * 0.05) * np.sin(np.pi * x)
        result = heat_1d_explicit(u0, 1.0, grid.h, dt, nt)
        self.assertLess(l2_error(result, exact, grid.h), 2.0e-3)

    def test_implicit_heat(self) -> None:
        grid = Grid1D(50)
        x = grid.x
        u0 = np.sin(np.pi * x)
        dt = 0.001
        nt = 50
        exact = np.exp(-np.pi * np.pi * 0.05) * np.sin(np.pi * x)
        result = heat_1d_implicit(u0, 1.0, grid.h, dt, nt)
        self.assertLess(l2_error(result, exact, grid.h), 2.0e-3)

    def test_explicit_stability_guard(self) -> None:
        grid = Grid1D(20)
        with self.assertRaises(ValueError):
            heat_1d_explicit(np.zeros(grid.x.size), 1.0, grid.h, 0.6 * grid.h * grid.h, 10)


class AdvectionTests(unittest.TestCase):
    def test_upwind_and_lax_wendroff(self) -> None:
        grid = Grid1D(100)
        x = grid.x
        u0 = np.exp(-100.0 * (x - 0.3) ** 2)
        dt = 0.5 * grid.h
        nt = 100
        upwind = advection_1d_upwind(u0, 1.0, grid.h, dt, nt)
        lax = advection_1d_lax_wendroff(u0, 1.0, grid.h, dt, nt)
        exact = exact_advection_periodic(u0, 1.0, grid.h, 0.5)
        self.assertEqual(upwind.shape, u0.shape)
        self.assertLess(l2_error(lax, exact, grid.h), l2_error(upwind, exact, grid.h))

    def test_cfl_guard(self) -> None:
        grid = Grid1D(20)
        with self.assertRaises(ValueError):
            advection_1d_upwind(np.zeros(grid.x.size), 1.0, grid.h, 2.0 * grid.h, 5)


class AnalysisTests(unittest.TestCase):
    def test_observed_second_order(self) -> None:
        self.assertAlmostEqual(observed_order(4.0e-4, 1.0e-4, 1.0 / 32.0, 1.0 / 64.0), 2.0)


if __name__ == "__main__":
    unittest.main()
