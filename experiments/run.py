"""Experiment runner: config grid -> runs -> result files (plan sections 4.2 and 6.5, M6).

    python -m experiments.run --exp E1 --workers 4                 # one experiment, 50 seeds
    python -m experiments.run --exp all --seeds 25 --workers 8     # all confirmatory runs, N = 25
    python -m experiments.run --exp E0 --workers 4                 # pilot (seeds 1000-1019)
    python -m experiments.run --time                               # Week-2 timing decision
    python -m experiments.run --exp E1 --list                      # list what would run

Every run writes results/<exp>/<cell>__s<seed>.json (summary + the full parameter overrides) and a
compressed .npz with series and maps. Runs whose json exists are skipped, so the command is resumable.
Seeds are explicit (never derived by a framework), which is what the CRN design of plan 4.3 needs.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

from experiments import configs
from wildlife.runner import run_one


def _write(out: Path, spec, summary, arrays):
    d = out / spec.exp
    d.mkdir(parents=True, exist_ok=True)
    if arrays is not None:
        tmp = d / f".{spec.stem}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, d / f"{spec.stem}.npz")
    rec = {"exp": spec.exp, "cell": spec.cell, "seed": spec.seed, "overrides": spec.over, **summary}
    tmp = d / f".{spec.stem}.tmp.json"
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, d / f"{spec.stem}.json")          # json last: its presence means "done"


def _work(args):
    spec, out, with_arrays, check = args
    summary, arrays = run_one(spec.over, spec.seed, check=check, with_arrays=with_arrays)
    _write(Path(out), spec, summary, arrays)
    return spec.exp, spec.stem, summary["runtime_s"]


def timing(base, n_total=2430, cores=None):
    """Week-2 rule: keep N = 50 if n_total * t_run / cores <= 8 h, else N = 25 (then cut S / drop A1)."""
    cores = cores or os.cpu_count() or 1
    ts = []
    for pol in configs.POLICIES:
        s, _ = run_one({**base, "policy": pol}, seed=0)
        ts.append(s["runtime_s"])
        print(f"  {pol}: {s['runtime_s']:.2f} s per 1,100-tick run")
    t_run = float(np.mean(ts))
    hours = n_total * t_run / cores / 3600
    print(f"mean t_run = {t_run:.2f} s, {cores} cores -> {n_total} runs ~ {hours:.2f} h")
    print("decision:", "keep N = 50" if hours <= 8 else "use N = 25 (then cut S to 15 seeds / drop A1)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="E1", help="B0 E1 E2 E3 S A1 E0 or 'all' (confirmatory set)")
    ap.add_argument("--seeds", type=int, default=50, help="seeds 0..N-1 (ignored for S and E0)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="results")
    ap.add_argument("--params", default="experiments/calibrated_params.json",
                    help="frozen calibrated overrides (json); missing file means plan defaults")
    ap.add_argument("--no-arrays", action="store_true", help="do not store series/maps (.npz)")
    ap.add_argument("--check", action="store_true", help="run invariants every tick (slow)")
    ap.add_argument("--only", default=None, help="only cells whose name contains this text, e.g. p_detect=0.3")
    ap.add_argument("--list", action="store_true", help="only list the planned runs")
    ap.add_argument("--time", action="store_true", help="time full runs and apply the Week-2 rule")
    a = ap.parse_args(argv)

    base = configs.load_base(a.params)
    if a.time:
        return timing(base, cores=a.workers)

    names = configs.CONFIRMATORY if a.exp == "all" else (a.exp,)
    specs = configs.all_specs(base, names, a.seeds)
    if a.only:
        specs = [s for s in specs if a.only in s.cell]
    out = Path(a.out)
    todo = [s for s in specs if not (out / s.exp / f"{s.stem}.json").exists()]
    print(f"{len(specs)} planned runs, {len(todo)} to do, base overrides: {base or 'none (defaults)'}")
    if a.list:
        for s in todo[:20]:
            print(" ", s.exp, s.stem, s.over)
        return
    jobs = [(s, str(out), not a.no_arrays, a.check) for s in todo]
    t0 = time.time()
    done = 0
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for exp, stem, rt in pool.imap_unordered(_work, jobs, chunksize=4):
            done += 1
            if done % 50 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} done, {time.time() - t0:.0f} s elapsed", flush=True)
    print("finished.")


if __name__ == "__main__":
    sys.exit(main())
