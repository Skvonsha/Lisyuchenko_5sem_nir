"""Figure generator for the report.

Every figure is written as a vector PDF with a natural width of 6.7 inches,
which equals the text width of the report. The text inside a figure is set at
14.4 pt, so an inclusion at ``width=\\linewidth`` keeps the body size.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import NullFormatter

FIG_DIR = Path(__file__).resolve().parent.parent / "latex" / "fig"
PREVIEW_DIR = Path(__file__).resolve().parent / "results" / "figures"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 14.4,
            "axes.titlesize": 14.4,
            "axes.labelsize": 14.4,
            "xtick.labelsize": 14.4,
            "ytick.labelsize": 14.4,
            "legend.fontsize": 14.4,
            "figure.dpi": 200,
            "savefig.dpi": 200,
            "axes.edgecolor": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "text.color": "black",
            "mathtext.fontset": "dejavuserif",
        }
    )


def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIG_DIR / name,
        format="pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None},
    )
    fig.savefig(PREVIEW_DIR / name.replace(".pdf", ".png"), format="png", bbox_inches="tight")
    plt.close(fig)


def plot_poisson_solution(fields: dict[str, np.ndarray]) -> None:
    u = fields["poisson_u"]
    exact = fields["poisson_exact"]
    x = fields["poisson_x"]
    y = fields["poisson_y"]
    vmin = min(float(u.min()), float(exact.min()))
    vmax = max(float(u.max()), float(exact.max()))
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.5), constrained_layout=True)
    for ax, data, title in zip(
        axes, (u, exact), ("а) численное решение", "б) точное решение")
    ):
        image = ax.imshow(
            data.T,
            origin="lower",
            extent=(float(x[0]), float(x[-1]), float(y[0]), float(y[-1])),
            vmin=vmin,
            vmax=vmax,
            cmap="viridis",
            aspect="equal",
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(title)
    colorbar = fig.colorbar(image, ax=axes, shrink=0.9)
    colorbar.set_label("u(x, y)")
    _save(fig, "fig_poisson_solution.pdf")


def plot_poisson_convergence(fields: dict[str, np.ndarray]) -> None:
    hs = fields["poisson_hs"]
    fig, ax = plt.subplots(figsize=(6.7, 4.2))
    ax.loglog(hs, fields["poisson_l2"], "o-", label=r"$L_2$")
    ax.loglog(hs, fields["poisson_linf"], "s--", label=r"$L_\infty$")
    reference = fields["poisson_l2"][0] * (hs / hs[0]) ** 2
    ax.loglog(hs, reference, ":", color="0.4", label="наклон 2")
    ax.set_xticks(hs)
    ax.set_xticklabels([f"{value:.4f}" for value in hs])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("шаг сетки h")
    ax.set_ylabel("норма ошибки")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    _save(fig, "fig_poisson_convergence.pdf")


def plot_solver_iterations(metrics: dict) -> None:
    names = {"jacobi": "Якоби", "gauss_seidel": "Гаусс-Зейдель", "sor": "SOR"}
    fig, ax = plt.subplots(figsize=(6.7, 4.2))
    for method, label in names.items():
        rows = [row for row in metrics["solvers"] if row["method"] == method]
        ax.loglog([row["n"] for row in rows], [row["iterations"] for row in rows], "o-", label=label)
    ax.set_xlabel("число разбиений N")
    ax.set_ylabel("число итераций")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    _save(fig, "fig_solver_iterations.pdf")


def plot_sor_omega(fields: dict[str, np.ndarray], metrics: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.7, 4.2))
    ax.plot(fields["omega_values"], fields["omega_iterations"], "o-")
    best = metrics["sor_omega"]["best_omega"]
    ax.axvline(best, color="0.4", linestyle=":", label=f"оптимум {best:.3f}")
    ax.set_xlabel(r"параметр релаксации $\omega$")
    ax.set_ylabel("число итераций")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, "fig_sor_omega.pdf")


def plot_heat_profiles(fields: dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize=(6.7, 4.2))
    ax.plot(fields["heat_x"], fields["heat_exact"], "k-", linewidth=2.0, label="точное")
    ax.plot(fields["heat_x"], fields["heat_explicit"], "o", markersize=3.5, label="явная схема")
    ax.plot(fields["heat_x"], fields["heat_implicit"], "s", markersize=3.5, label="неявная схема")
    ax.set_xlabel("x")
    ax.set_ylabel("u(x, t)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, "fig_heat_profiles.pdf")


def plot_heat_spatial(fields: dict[str, np.ndarray]) -> None:
    hs = fields["heat_spatial_hs"]
    fig, ax = plt.subplots(figsize=(6.7, 4.2))
    ax.loglog(hs, fields["heat_spatial_errors"], "o-", label="неявная схема")
    reference = fields["heat_spatial_errors"][0] * (hs / hs[0]) ** 2
    ax.loglog(hs, reference, ":", color="0.4", label="наклон 2")
    ax.set_xlabel("шаг сетки h")
    ax.set_ylabel("норма ошибки")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    _save(fig, "fig_heat_spatial.pdf")


def plot_heat_temporal(fields: dict[str, np.ndarray]) -> None:
    dts = fields["heat_temporal_dts"]
    fig, ax = plt.subplots(figsize=(6.7, 4.2))
    ax.loglog(dts, fields["heat_temporal_errors"], "o-", label="неявная схема")
    reference = fields["heat_temporal_errors"][0] * (dts / dts[0])
    ax.loglog(dts, reference, ":", color="0.4", label="наклон 1")
    ax.set_xlabel("шаг по времени")
    ax.set_ylabel("норма ошибки")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    _save(fig, "fig_heat_temporal.pdf")


def plot_advection_profiles(fields: dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize=(6.7, 4.2))
    ax.plot(fields["advection_x"], fields["advection_exact"], "k-", linewidth=2.0, label="точное")
    ax.plot(fields["advection_x"], fields["advection_upwind"], "o", markersize=3.5, label="upwind")
    ax.plot(fields["advection_x"], fields["advection_lw"], "s", markersize=3.5, label="Лакс-Вендрофф")
    ax.set_xlabel("x")
    ax.set_ylabel("u(x, t)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, "fig_advection_profiles.pdf")


def plot_advection_convergence(fields: dict[str, np.ndarray]) -> None:
    hs = fields["advection_hs"]
    fig, ax = plt.subplots(figsize=(6.7, 4.2))
    ax.loglog(hs, fields["advection_upwind_errors"], "o-", label="upwind")
    ax.loglog(hs, fields["advection_lw_errors"], "s-", label="Лакс-Вендрофф")
    reference_1 = fields["advection_upwind_errors"][0] * (hs / hs[0])
    reference_2 = fields["advection_lw_errors"][0] * (hs / hs[0]) ** 2
    ax.loglog(hs, reference_1, ":", color="0.4", label="наклон 1")
    ax.loglog(hs, reference_2, "--", color="0.4", label="наклон 2")
    ax.set_xlabel("шаг сетки h")
    ax.set_ylabel("норма ошибки")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    _save(fig, "fig_advection_convergence.pdf")


def plot_timing(fields: dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize=(6.7, 4.2))
    ax.loglog(fields["timing_ns"], fields["timing_sor"], "o-", label="SOR")
    ax.loglog(fields["timing_ns"][: fields["timing_jacobi"].size], fields["timing_jacobi"], "s-", label="Якоби")
    ax.loglog(fields["timing_ns"][: fields["timing_gs"].size], fields["timing_gs"], "^-", label="Гаусс-Зейдель")
    ax.set_xlabel("число разбиений N")
    ax.set_ylabel("время решения, с")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    _save(fig, "fig_timing.pdf")


def _box(ax, x: float, y: float, width: float, height: float, text: str) -> None:
    patch = FancyBboxPatch(
        (x - width / 2.0, y - height / 2.0),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.0,
        edgecolor="black",
        facecolor="white",
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", wrap=True)


def _arrow(ax, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.0,
            color="black",
            shrinkA=2.0,
            shrinkB=2.0,
        )
    )


def draw_architecture() -> None:
    fig, ax = plt.subplots(figsize=(6.7, 5.8))
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 8.2)
    ax.axis("off")
    boxes = {
        "run": (5.0, 7.6, 5.0, 0.8, "run_all.py\nзапуск расчетов"),
        "exp": (5.0, 6.3, 5.0, 0.8, "experiments.py\nсценарии расчетов"),
        "grid": (2.4, 5.0, 4.5, 0.8, "grid.py\nсетки"),
        "oper": (2.4, 3.8, 4.5, 0.8, "operators.py\nоператоры"),
        "bc": (2.4, 2.6, 4.5, 0.8, "boundary.py\nграничные условия"),
        "solv": (2.4, 1.4, 4.5, 0.8, "solvers.py\nтри метода"),
        "time": (7.6, 5.0, 4.5, 0.8, "timestepping.py\nсхемы по времени"),
        "adv": (7.6, 3.8, 4.5, 0.8, "advection.py\nперенос"),
        "anal": (7.6, 2.6, 4.5, 0.8, "analysis.py\nнормы и порядки"),
        "rep": (7.6, 1.4, 4.5, 0.8, "report_numbers.py\nGenerated.tex"),
    }
    for x, y, w, h, text in boxes.values():
        _box(ax, x, y, w, h, text)
    _arrow(ax, (5.0, 7.2), (5.0, 6.7))
    _arrow(ax, (4.2, 5.9), (2.6, 5.4))
    _arrow(ax, (5.8, 5.9), (7.4, 5.4))
    _arrow(ax, (2.4, 4.6), (2.4, 4.2))
    _arrow(ax, (2.4, 3.4), (2.4, 3.0))
    _arrow(ax, (2.4, 2.2), (2.4, 1.8))
    _arrow(ax, (7.6, 4.6), (7.6, 4.2))
    _arrow(ax, (7.6, 3.4), (7.6, 3.0))
    _arrow(ax, (7.6, 2.2), (7.6, 1.8))
    _save(fig, "fig_architecture.pdf")


def draw_solver_flow() -> None:
    fig, ax = plt.subplots(figsize=(6.7, 5.6))
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 8.0)
    ax.axis("off")
    _box(ax, 5.0, 7.3, 7.0, 0.8, "Начальное приближение\nи граничные условия")
    _box(ax, 5.0, 5.9, 7.0, 0.8, "Один шаг выбранного\nитерационного метода")
    _box(ax, 5.0, 4.5, 7.0, 0.8, "Применить граничные\nусловия")
    diamond = plt.Polygon(
        [(5.0, 3.6), (7.0, 2.7), (5.0, 1.8), (3.0, 2.7)],
        closed=True,
        fill=False,
        edgecolor="black",
        linewidth=1.0,
    )
    ax.add_patch(diamond)
    ax.text(5.0, 2.7, "Продолжить\nитерации?", ha="center", va="center")
    _box(ax, 5.0, 0.6, 2.2, 0.6, "Конец")
    _arrow(ax, (5.0, 6.9), (5.0, 6.3))
    _arrow(ax, (5.0, 5.5), (5.0, 4.9))
    _arrow(ax, (5.0, 4.1), (5.0, 3.6))
    _arrow(ax, (5.0, 1.8), (5.0, 0.9))
    ax.text(5.25, 1.35, "нет", ha="left", va="center")
    ax.plot([3.0, 1.2, 1.2], [2.7, 2.7, 5.9], color="black", linewidth=1.0)
    _arrow(ax, (1.2, 5.9), (1.5, 5.9))
    ax.text(0.55, 4.2, "да", ha="center", va="center")
    _save(fig, "fig_solver_flow.pdf")


def make_all_figures(fields: dict[str, np.ndarray], metrics: dict) -> None:
    _style()
    plot_poisson_solution(fields)
    plot_poisson_convergence(fields)
    plot_solver_iterations(metrics)
    plot_sor_omega(fields, metrics)
    plot_heat_profiles(fields)
    plot_heat_spatial(fields)
    plot_heat_temporal(fields)
    plot_advection_profiles(fields)
    plot_advection_convergence(fields)
    plot_timing(fields)
    draw_architecture()
    draw_solver_flow()
