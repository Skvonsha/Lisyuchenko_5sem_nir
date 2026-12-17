"""Turn metrics.json and Bib.bib into the LaTeX macros used by the report."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path


def _count_tests(code_dir: Path) -> int:
    import ast

    total = 0
    for path in sorted((code_dir / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                total += 1
    return total


def _fmt(value: float, digits: int = 3) -> str:
    if value == 0.0:
        return "0"
    if abs(value) < 1.0e-3:
        exponent = int(math.floor(math.log10(abs(value))))
        mantissa = value / (10.0**exponent)
        return f"{mantissa:.{digits - 1}f}\\cdot10^{{{exponent}}}"
    text = f"{value:.{digits}g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        return f"{float(mantissa):.{digits - 1}f}\\cdot10^{{{int(exponent)}}}"
    return text


def _math(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "--"
    return f"${_fmt(float(value), digits)}$"


def _text(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "--"
    return _fmt(float(value), digits)


def _order(value: float | None) -> str:
    if value is None:
        return "--"
    return f"{float(value):.2f}"


def _define(name: str, value: str, spaced: bool = True) -> str:
    suffix = r"\xspace" if spaced else ""
    return f"\\newcommand{{\\{name}}}{{{value}{suffix}}}"


def _bib_stats(path: Path) -> dict[str, int | float]:
    text = path.read_text(encoding="utf-8")
    entries = re.findall(r"@\w+\{([^,]+),", text)
    total = len(entries)
    english = len(re.findall(r"hyphenation\s*=\s*\{english\}", text))
    years = [int(year) for year in re.findall(r"\byear\s*=\s*\{(\d{4})\}", text)]
    recent = sum(1 for year in years if year >= 2016)
    return {
        "total": total,
        "english": english,
        "russian": total - english,
        "recent": recent,
        "foreign_share": 100.0 * english / total if total else 0.0,
    }


def _poisson_rows(rows: list[dict]) -> str:
    lines = []
    for row in rows:
        lines.append(
            " & ".join(
                [
                    str(row["n"]),
                    _text(row["h"], 4),
                    _math(row["l2"]),
                    _order(row["order_l2"]),
                    _math(row["linf"]),
                    str(row["iterations"]),
                ]
            )
            + r" \\"
        )
    return "\n".join(lines)


def _solver_rows(rows: list[dict]) -> str:
    by_n: dict[int, dict[str, dict]] = {}
    for row in rows:
        by_n.setdefault(row["n"], {})[row["method"]] = row
    lines = []
    for n in sorted(by_n):
        methods = by_n[n]
        lines.append(
            " & ".join(
                [
                    str(n),
                    str(methods["jacobi"]["iterations"]),
                    _text(methods["jacobi"]["time"], 2),
                    str(methods["gauss_seidel"]["iterations"]),
                    _text(methods["gauss_seidel"]["time"], 2),
                    str(methods["sor"]["iterations"]),
                    _text(methods["sor"]["time"], 2),
                ]
            )
            + r" \\"
        )
    return "\n".join(lines)


def _omega_rows(rows: list[dict], best: float) -> str:
    chosen = [row for row in rows if abs(row["omega"] - 1.0) < 1e-9]
    chosen += [row for row in rows if abs(row["omega"] - 1.5) < 1e-9]
    chosen += [row for row in rows if abs(row["omega"] - 1.8) < 1e-9]
    chosen += [row for row in rows if abs(row["omega"] - best) < 1e-9]
    seen = []
    for row in chosen:
        if row["omega"] not in seen:
            seen.append(row["omega"])
    lines = []
    for row in rows:
        if row["omega"] in seen:
            lines.append(
                f"{_text(row['omega'], 3)} & {row['iterations']} & {_text(row['time'], 2)}"
                + r" \\"
            )
    return "\n".join(lines)


def _heat_spatial_rows(rows: list[dict]) -> str:
    lines = []
    for row in rows:
        lines.append(
            " & ".join(
                [
                    str(row["n"]),
                    _text(row["h"], 3),
                    _math(row["dt"], 5),
                    _math(row["l2"]),
                    _order(row["order"]),
                ]
            )
            + r" \\"
        )
    return "\n".join(lines)


def _heat_temporal_rows(rows: list[dict]) -> str:
    lines = []
    for row in rows:
        lines.append(
            " & ".join(
                [
                    _math(row["dt"], 4),
                    _math(row["l2"]),
                    _order(row["order"]),
                    str(row["iterations"]),
                ]
            )
            + r" \\"
        )
    return "\n".join(lines)


def _advection_rows(rows: list[dict]) -> str:
    lines = []
    for row in rows:
        lines.append(
            " & ".join(
                [
                    str(row["n"]),
                    _math(row["upwind"]),
                    _order(row["order_upwind"]),
                    _math(row["lw"]),
                    _order(row["order_lw"]),
                ]
            )
            + r" \\"
        )
    return "\n".join(lines)


def _timing_rows(rows: list[dict]) -> str:
    lines = []
    for row in rows:
        lines.append(
            " & ".join(
                [
                    str(row["n"]),
                    _text(row["sor"], 2),
                    _text(row.get("jacobi"), 2),
                    _text(row.get("gauss_seidel"), 2),
                ]
            )
            + r" \\"
        )
    return "\n".join(lines)


def _last(rows: list[dict], key: str) -> float | None:
    return rows[-1].get(key) if rows else None


def build(metrics_path: Path, bib_path: Path, output_path: Path) -> Path:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    stats = _bib_stats(bib_path)
    test_count = _count_tests(Path(__file__).resolve().parent)
    poisson = metrics["poisson"]
    solvers = metrics["solvers"]
    omega = metrics["sor_omega"]
    heat = metrics["heat"]
    advection = metrics["advection"]
    timing = metrics["timing"]

    macros = [
        r"\xspaceaddexceptions{»}",
        r"\xspaceaddexceptions{\%}",
        _define("NumSeed", "42"),
        _define("NumTests", str(test_count)),
        _define("NumBibAll", str(stats["total"])),
        _define("NumBibRussian", str(stats["russian"])),
        _define("NumBibEnglish", str(stats["english"])),
        _define("NumBibRecent", str(stats["recent"])),
        _define("NumBibForeignShare", f"{stats['foreign_share']:.1f}"),
        _define("NumPoissonNMin", str(poisson[0]["n"])),
        _define("NumPoissonNMax", str(poisson[-1]["n"])),
        _define("NumPoissonErrorMin", _math(poisson[-1]["l2"])),
        _define("NumPoissonErrorMax", _math(poisson[0]["l2"])),
        _define("NumPoissonOrderMin", _order(min(row["order_l2"] for row in poisson[1:]))),
        _define("NumPoissonOrderMax", _order(max(row["order_l2"] for row in poisson[1:]))),
        _define("NumPoissonIterMin", str(poisson[0]["iterations"])),
        _define("NumPoissonIterMax", str(poisson[-1]["iterations"])),
        _define("NumPoissonTimeMin", _text(poisson[0]["time"], 2)),
        _define("NumPoissonTimeMax", _text(poisson[-1]["time"], 2)),
        _define("NumMixedError", _math(metrics["poisson_mixed"]["l2"])),
        _define("NumMixedIterations", str(metrics["poisson_mixed"]["iterations"])),
        _define("NumOmegaBest", _text(omega["best_omega"], 3)),
        _define("NumOmegaBestIter", str(omega["best_iterations"])),
        _define(
            "NumJacobiIterSixtyFour",
            str(next(row["iterations"] for row in solvers if row["n"] == 64 and row["method"] == "jacobi")),
        ),
        _define(
            "NumGsIterSixtyFour",
            str(next(row["iterations"] for row in solvers if row["n"] == 64 and row["method"] == "gauss_seidel")),
        ),
        _define(
            "NumSorIterSixtyFour",
            str(next(row["iterations"] for row in solvers if row["n"] == 64 and row["method"] == "sor")),
        ),
        _define(
            "NumJacobiTimeSixtyFour",
            _text(next(row["time"] for row in solvers if row["n"] == 64 and row["method"] == "jacobi"), 2),
        ),
        _define(
            "NumGsTimeSixtyFour",
            _text(next(row["time"] for row in solvers if row["n"] == 64 and row["method"] == "gauss_seidel"), 2),
        ),
        _define(
            "NumSorTimeSixtyFour",
            _text(next(row["time"] for row in solvers if row["n"] == 64 and row["method"] == "sor"), 2),
        ),
        _define("NumHeatSpatialOrder", _order(_last(heat["spatial"], "order"))),
        _define("NumHeatTemporalOrder", _order(_last(heat["temporal"], "order"))),
        _define("NumHeatExplicitError", _math(heat["explicit_l2"])),
        _define("NumHeatImplicitError", _math(heat["implicit_l2"])),
        _define("NumHeatExplicitDt", _math(heat["explicit_dt"])),
        _define("NumAdvUpwindOrder", _order(_last(advection, "order_upwind"))),
        _define("NumAdvLwOrder", _order(_last(advection, "order_lw"))),
        _define("NumAdvUpwindError", _math(advection[2]["upwind"])),
        _define("NumAdvLwError", _math(advection[2]["lw"])),
        _define("NumTimingSorMax", _text(_last(timing, "sor"), 2)),
        _define("NumTimingSorMin", _text(timing[0]["sor"], 2)),
        _define("PoissonTableRows", _poisson_rows(poisson), spaced=False),
        _define("SolverTableRows", _solver_rows(solvers), spaced=False),
        _define("OmegaTableRows", _omega_rows(omega["rows"], omega["best_omega"]), spaced=False),
        _define("HeatSpatialRows", _heat_spatial_rows(heat["spatial"]), spaced=False),
        _define("HeatTemporalRows", _heat_temporal_rows(heat["temporal"]), spaced=False),
        _define("AdvectionTableRows", _advection_rows(advection), spaced=False),
        _define("TimingTableRows", _timing_rows(timing), spaced=False),
    ]
    output_path.write_text("\n".join(macros) + "\n", encoding="utf-8")
    return output_path
