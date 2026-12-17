#!/usr/bin/env python3
"""Run the experiments, write metrics, figures and Generated.tex."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LATEX = ROOT.parent / "latex"
sys.path.insert(0, str(ROOT))

from experiments import run_all_experiments  # noqa: E402
from fdmlib.io import save_json, save_fields  # noqa: E402
from figures import make_all_figures  # noqa: E402
from report_numbers import build  # noqa: E402


def main() -> int:
    np.random.seed(42)
    metrics, fields = run_all_experiments(ROOT)
    save_json(ROOT / "results" / "metrics.json", metrics)
    save_fields(ROOT / "results" / "fields.npz", fields)
    make_all_figures(fields, metrics)
    build(ROOT / "results" / "metrics.json", LATEX / "Bib.bib", LATEX / "Generated.tex")
    print(f"tests={metrics['tests']} elapsed={metrics['elapsed']:.1f}s")
    print(f"metrics={ROOT / 'results' / 'metrics.json'}")
    print(f"generated={LATEX / 'Generated.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
