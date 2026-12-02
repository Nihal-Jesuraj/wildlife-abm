"""One run = one (parameter overrides, seed) pair. Importable, so multiprocessing 'spawn' can use it.

Parameters travel as a plain dict of *overrides* of the defaults, which keeps result files small and
makes every cell of every experiment reproducible from its stored config.
"""
from __future__ import annotations

import time

from .metrics import arrays, summarise
from .model import ParkModel
from .params import Params


def build_params(overrides: dict | None = None) -> Params:
    kw = dict(overrides or {})
    for k in ("station",):
        if k in kw:
            kw[k] = tuple(kw[k])
    if "entry_points" in kw:
        kw["entry_points"] = tuple(tuple(e) for e in kw["entry_points"])
    return Params(**kw)


def run_one(overrides: dict, seed: int, check: bool = False, with_arrays: bool = False):
    """Run one full B+T simulation. Returns (summary dict, arrays dict or None)."""
    p = build_params(overrides)
    t0 = time.perf_counter()
    model = ParkModel(p, seed=seed, check=check).run()
    summary = summarise(model)
    summary["runtime_s"] = time.perf_counter() - t0
    return summary, (arrays(model) if with_arrays else None)


def run_series(overrides: dict, seed: int):
    """Run and return the per-tick series (used by reproducibility tests across processes)."""
    p = build_params(overrides)
    model = ParkModel(p, seed=seed).run()
    a = arrays(model)
    return {k: a[k].tolist() for k in ("N", "kills_t", "poachers")}
