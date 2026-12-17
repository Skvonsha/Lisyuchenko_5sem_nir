"""Numerical experiments that produce every number and array used in the report."""

from __future__ import annotations

import math
import platform
import time
from datetime import datetime, timezone

import numpy as np

from fdmlib import (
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
    linf_error,
    observed_order,
    solve_poisson,
)


def _order(values: list[float], steps: list[float]) -> list[float | None]:
    result: list[float | None] = [None]
    for i in range(len(values) - 1):
        result.append(observed_order(values[i], values[i + 1], steps[i], steps[i + 1]))
    return result


def _poisson_exact(grid: Grid2D) -> tuple[np.ndarray, np.ndarray]:
    x, y = grid.mesh()
    exact = np.sin(np.pi * x) * np.sin(np.pi * y)
    return exact, 2.0 * np.pi * np.pi * exact


def _poisson_mixed_exact(grid: Grid2D) -> tuple[np.ndarray, np.ndarray]:
    x, y = grid.mesh()
    exact = np.sin(0.5 * np.pi * x) * np.sin(np.pi * y)
    return exact, (0.25 + 1.0) * np.pi * np.pi * exact


def _mixed_boundary() -> BoundaryConditions2D:
    return BoundaryConditions2D(
        left=Dirichlet(0.0),
        right=Neumann(0.0),
        bottom=Dirichlet(0.0),
        top=Dirichlet(0.0),
    )


def run_poisson_dirichlet() -> tuple[dict, dict]:
    rows = []
    errors_l2 = []
    errors_linf = []
    steps = []
    solution = None
    exact_solution = None
    for n in (16, 32, 64, 128):
        grid = Grid2D(n, n)
        exact, f = _poisson_exact(grid)
        omega = 2.0 / (1.0 + math.sin(math.pi / n))
        result = solve_poisson(
            grid,
            f,
            BoundaryConditions2D(),
            method="sor",
            omega=omega,
            tol=1.0e-10,
            max_iter=200_000,
        )
        error_l2 = l2_error(result.u, exact, grid.hx, grid.hy)
        error_linf = linf_error(result.u, exact)
        rows.append(
            {
                "n": n,
                "h": grid.hx,
                "l2": error_l2,
                "linf": error_linf,
                "iterations": result.iterations,
                "time": result.elapsed,
            }
        )
        errors_l2.append(error_l2)
        errors_linf.append(error_linf)
        steps.append(grid.hx)
        if n == 64:
            solution = result.u.copy()
            exact_solution = exact.copy()
    for row, order_l2, order_linf in zip(
        rows, _order(errors_l2, steps), _order(errors_linf, steps)
    ):
        row["order_l2"] = order_l2
        row["order_linf"] = order_linf
    fields = {
        "poisson_x": np.array(Grid2D(64, 64).x),
        "poisson_y": np.array(Grid2D(64, 64).y),
        "poisson_u": solution,
        "poisson_exact": exact_solution,
        "poisson_hs": np.array(steps),
        "poisson_l2": np.array(errors_l2),
        "poisson_linf": np.array(errors_linf),
    }
    return {"rows": rows}, fields


def run_poisson_mixed() -> dict:
    grid = Grid2D(64, 64)
    exact, f = _poisson_mixed_exact(grid)
    omega = 2.0 / (1.0 + math.sin(math.pi / 64))
    result = solve_poisson(
        grid,
        f,
        _mixed_boundary(),
        method="sor",
        omega=omega,
        tol=1.0e-10,
        max_iter=200_000,
    )
    return {
        "n": 64,
        "h": grid.hx,
        "l2": l2_error(result.u, exact, grid.hx, grid.hy),
        "linf": linf_error(result.u, exact),
        "iterations": result.iterations,
        "time": result.elapsed,
    }


def run_solver_comparison() -> list[dict]:
    rows = []
    for n in (16, 32, 64):
        grid = Grid2D(n, n)
        exact, f = _poisson_exact(grid)
        omega = 2.0 / (1.0 + math.sin(math.pi / n))
        for method in ("jacobi", "gauss_seidel", "sor"):
            result = solve_poisson(
                grid,
                f,
                BoundaryConditions2D(),
                method=method,
                omega=omega,
                tol=1.0e-8,
                max_iter=200_000,
            )
            rows.append(
                {
                    "n": n,
                    "method": method,
                    "iterations": result.iterations,
                    "time": result.elapsed,
                    "l2": l2_error(result.u, exact, grid.hx, grid.hy),
                }
            )
    return rows


def run_sor_omega() -> tuple[list[dict], float, int]:
    n = 64
    grid = Grid2D(n, n)
    _, f = _poisson_exact(grid)
    optimal = 2.0 / (1.0 + math.sin(math.pi / n))
    omegas = [round(1.0 + 0.05 * k, 2) for k in range(20)]
    omegas.append(round(optimal, 3))
    rows = []
    best_iterations = 10**9
    best_omega = 1.0
    for omega in sorted(set(omegas)):
        result = solve_poisson(
            grid,
            f,
            BoundaryConditions2D(),
            method="sor",
            omega=omega,
            tol=1.0e-8,
            max_iter=200_000,
        )
        rows.append({"omega": omega, "iterations": result.iterations, "time": result.elapsed})
        if result.iterations < best_iterations:
            best_iterations = result.iterations
            best_omega = omega
    return rows, best_omega, best_iterations


def run_heat() -> tuple[dict, dict]:
    alpha = 1.0
    spatial_rows = []
    spatial_errors = []
    spatial_steps = []
    for n in (25, 50, 100):
        grid = Grid1D(n)
        x = grid.x
        u0 = np.sin(np.pi * x)
        dt = 0.01 * grid.h * grid.h / alpha
        nt = int(round(0.05 / dt))
        dt = 0.05 / nt
        exact = np.exp(-np.pi * np.pi * alpha * 0.05) * np.sin(np.pi * x)
        implicit = heat_1d_implicit(u0, alpha, grid.h, dt, nt)
        error = l2_error(implicit, exact, grid.h)
        spatial_rows.append(
            {"n": n, "h": grid.h, "dt": dt, "l2": error, "iterations": nt}
        )
        spatial_errors.append(error)
        spatial_steps.append(grid.h)
    for row, order in zip(spatial_rows, _order(spatial_errors, spatial_steps)):
        row["order"] = order

    temporal_rows = []
    temporal_errors = []
    temporal_steps = []
    n = 20
    grid = Grid1D(n)
    x = grid.x
    u0 = np.sin(np.pi * x)
    exact = np.exp(-np.pi * np.pi * alpha * 0.5) * np.sin(np.pi * x)
    for dt in (0.05, 0.025, 0.0125):
        nt = int(round(0.5 / dt))
        step = 0.5 / nt
        implicit = heat_1d_implicit(u0, alpha, grid.h, step, nt)
        error = l2_error(implicit, exact, grid.h)
        temporal_rows.append({"dt": step, "l2": error, "iterations": nt})
        temporal_errors.append(error)
        temporal_steps.append(step)
    for row, order in zip(temporal_rows, _order(temporal_errors, temporal_steps)):
        row["order"] = order

    n = 100
    grid = Grid1D(n)
    x = grid.x
    u0 = np.sin(np.pi * x)
    dt_explicit = 0.4 * grid.h * grid.h / alpha
    nt_explicit = int(round(0.05 / dt_explicit))
    dt_explicit = 0.05 / nt_explicit
    exact = np.exp(-np.pi * np.pi * alpha * 0.05) * np.sin(np.pi * x)
    explicit = heat_1d_explicit(u0, alpha, grid.h, dt_explicit, nt_explicit)
    implicit = heat_1d_implicit(u0, alpha, grid.h, dt_explicit, nt_explicit)
    stability_error = None
    try:
        heat_1d_explicit(u0, alpha, grid.h, 0.6 * grid.h * grid.h / alpha, 10)
    except ValueError as exc:
        stability_error = str(exc)
    fields = {
        "heat_x": x,
        "heat_exact": exact,
        "heat_explicit": explicit,
        "heat_implicit": implicit,
        "heat_spatial_hs": np.array(spatial_steps),
        "heat_spatial_errors": np.array(spatial_errors),
        "heat_temporal_dts": np.array(temporal_steps),
        "heat_temporal_errors": np.array(temporal_errors),
    }
    return (
        {
            "spatial": spatial_rows,
            "temporal": temporal_rows,
            "explicit_l2": l2_error(explicit, exact, grid.h),
            "implicit_l2": l2_error(implicit, exact, grid.h),
            "explicit_dt": dt_explicit,
            "explicit_nt": nt_explicit,
            "stability_error": stability_error,
        },
        fields,
    )


def run_advection() -> tuple[dict, dict]:
    c = 1.0
    final_time = 0.5
    rows = []
    upwind_errors = []
    lw_errors = []
    steps = []
    for n in (50, 100, 200, 400):
        grid = Grid1D(n)
        x = grid.x
        u0 = np.exp(-100.0 * (x - 0.3) ** 2)
        dt = 0.5 * grid.h / c
        nt = int(round(final_time / dt))
        dt = final_time / nt
        exact = exact_advection_periodic(u0, c, grid.h, final_time)
        upwind = advection_1d_upwind(u0, c, grid.h, dt, nt)
        lax_wendroff = advection_1d_lax_wendroff(u0, c, grid.h, dt, nt)
        error_upwind = l2_error(upwind, exact, grid.h)
        error_lw = l2_error(lax_wendroff, exact, grid.h)
        rows.append(
            {
                "n": n,
                "h": grid.h,
                "upwind": error_upwind,
                "lw": error_lw,
                "cfl": c * dt / grid.h,
            }
        )
        upwind_errors.append(error_upwind)
        lw_errors.append(error_lw)
        steps.append(grid.h)
        if n == 200:
            profile_exact = exact.copy()
            profile_upwind = upwind.copy()
            profile_lw = lax_wendroff.copy()
            profile_x = x.copy()
    for row, order_upwind, order_lw in zip(
        rows, _order(upwind_errors, steps), _order(lw_errors, steps)
    ):
        row["order_upwind"] = order_upwind
        row["order_lw"] = order_lw
    fields = {
        "advection_x": profile_x,
        "advection_exact": profile_exact,
        "advection_upwind": profile_upwind,
        "advection_lw": profile_lw,
        "advection_hs": np.array(steps),
        "advection_upwind_errors": np.array(upwind_errors),
        "advection_lw_errors": np.array(lw_errors),
    }
    return {"rows": rows}, fields


def run_timing() -> tuple[list[dict], dict]:
    rows = []
    sor_times = []
    jacobi_times = []
    gs_times = []
    ns = []
    for n in (32, 64, 128):
        grid = Grid2D(n, n)
        _, f = _poisson_exact(grid)
        omega = 2.0 / (1.0 + math.sin(math.pi / n))
        row = {"n": n}
        result = solve_poisson(
            grid, f, BoundaryConditions2D(), method="sor", omega=omega, tol=1.0e-8, max_iter=200_000
        )
        row["sor"] = result.elapsed
        row["sor_iterations"] = result.iterations
        if n <= 64:
            result = solve_poisson(
                grid, f, BoundaryConditions2D(), method="jacobi", tol=1.0e-8, max_iter=200_000
            )
            row["jacobi"] = result.elapsed
            row["jacobi_iterations"] = result.iterations
            result = solve_poisson(
                grid, f, BoundaryConditions2D(), method="gauss_seidel", tol=1.0e-8, max_iter=200_000
            )
            row["gauss_seidel"] = result.elapsed
            row["gauss_seidel_iterations"] = result.iterations
        rows.append(row)
        ns.append(n)
        sor_times.append(row["sor"])
        if "jacobi" in row:
            jacobi_times.append(row["jacobi"])
            gs_times.append(row["gauss_seidel"])
    fields = {
        "timing_ns": np.array(ns),
        "timing_sor": np.array(sor_times),
        "timing_jacobi": np.array(jacobi_times),
        "timing_gs": np.array(gs_times),
    }
    return rows, fields


def _count_tests(code_dir) -> int:
    import ast

    total = 0
    for path in sorted((code_dir / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                total += 1
    return total


def run_all_experiments(code_dir) -> tuple[dict, dict]:
    started = time.perf_counter()
    poisson, poisson_fields = run_poisson_dirichlet()
    mixed = run_poisson_mixed()
    solvers = run_solver_comparison()
    omega_rows, omega_best, omega_iterations = run_sor_omega()
    heat, heat_fields = run_heat()
    advection, advection_fields = run_advection()
    timing, timing_fields = run_timing()
    fields = {
        **poisson_fields,
        **heat_fields,
        **advection_fields,
        **timing_fields,
        "omega_values": np.array([row["omega"] for row in omega_rows]),
        "omega_iterations": np.array([row["iterations"] for row in omega_rows]),
        "omega_times": np.array([row["time"] for row in omega_rows]),
    }
    metrics = {
        "seed": 42,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed": time.perf_counter() - started,
        "tests": _count_tests(code_dir),
        "poisson": poisson["rows"],
        "poisson_mixed": mixed,
        "solvers": solvers,
        "sor_omega": {
            "rows": omega_rows,
            "best_omega": omega_best,
            "best_iterations": omega_iterations,
        },
        "heat": heat,
        "advection": advection["rows"],
        "timing": timing,
    }
    return metrics, fields
