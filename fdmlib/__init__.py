"""A small finite-difference library for elliptic, parabolic and hyperbolic PDEs."""

from .advection import (
    advection_1d_lax_wendroff,
    advection_1d_upwind,
    exact_advection_periodic,
)
from .analysis import convergence_orders, l2_error, linf_error, observed_order
from .boundary import BoundaryConditions2D, Dirichlet, Neumann
from .grid import Grid1D, Grid2D
from .solvers import SolverResult, solve_poisson
from .timestepping import heat_1d_explicit, heat_1d_implicit, heat_2d_explicit

__all__ = [
    "BoundaryConditions2D",
    "Dirichlet",
    "Grid1D",
    "Grid2D",
    "Neumann",
    "SolverResult",
    "advection_1d_lax_wendroff",
    "advection_1d_upwind",
    "convergence_orders",
    "exact_advection_periodic",
    "heat_1d_explicit",
    "heat_1d_implicit",
    "heat_2d_explicit",
    "l2_error",
    "linf_error",
    "observed_order",
    "solve_poisson",
]
