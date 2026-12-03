"""Calibration diagnostics C-b .. C-e of plan section 5.2, on pilot seeds 1000-1019 ONLY.

    python -m experiments.calibrate --stage b                       # zero-ranger harvest h0
    python -m experiments.calibrate --stage b,c,d,e --set p_arrival=0.05 --workers 4
    python -m experiments.calibrate --stage e --out results/pilot --report calibration_report.md

This script MEASURES and applies the plan's decision rules; the choice of what to tune (p_arrival, then
p_kill, quota, max_poachers; lambda, delta_R; tau) and the two-round limit stay with the team. Step C-a
(animals-only equilibrium) is the test suite (tests/test_limits_crn.py::test_animals_only_equilibrium).
Parameters are frozen by writing experiments/calibrated_params.json and tagging git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from experiments import configs
from experiments.contrasts import Cells, all_contrasts, load_dir
from experiments.run import _work
from experiments.stats import required_n, t_interval, t_quantile
from wildlife.params import Params
from wildlife.runner import build_params

H0_BAND = (0.12, 0.30)          # animals/tick, zero-ranger harvest [A]
H_TARGET_BAND = (0.5, 0.9)      # adaptive policy manipulation check [A]
SAFETY = 0.35                   # p_arrival * quota must not exceed this
MSY = None                      # computed from the parameters below
VALID_STAGES = frozenset({"b", "c", "d", "e"})


def _parse_sets(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"expected key=value override, got {it!r}")
        k, v = it.split("=", 1)
        if not v:
            raise ValueError(f"empty value for override {k!r}")
        low = v.lower()
        if low in ("true", "false"):
            out[k] = (low == "true")
        elif low in ("null", "none"):
            out[k] = None
        elif v[0] in "-0123456789[":
            out[k] = json.loads(v)
        else:
            out[k] = v
    return out


def _pilot_dir(root: str | Path, base: dict) -> Path:
    if not base:
        return Path(root) / "defaults"
    raw = "".join(f"{k}{v}_" for k, v in sorted(base.items()))
    digest = hashlib.blake2b(json.dumps(base, sort_keys=True).encode("utf-8"), digest_size=4).hexdigest()
    return Path(root) / f"{raw[:70]}{digest}"


def _ensure_runs(specs, out, workers):
    todo = [s for s in specs if not (Path(out) / s.exp / f"{s.stem}.json").exists()]
    if not todo:
        return
    print(f"  running {len(todo)} pilot runs ...", flush=True)
    jobs = [(s, str(out), False, False) for s in todo]
    with mp.get_context("spawn").Pool(workers) as pool:
        for _ in pool.imap_unordered(_work, jobs, chunksize=4):
            pass


def stage_b(df, base, lines):
    p = build_params(base)
    msy = p.K * (p.r - p.d) ** 2 / (4 * p.r)
    z = df[df.cell == "zero_rangers"]
    if z.empty:
        lines += ["## C-b  zero-ranger harvest h0", "- no `zero_rangers` runs found."]
        return
    h = z["h_last500"].to_numpy()
    ok_band = H0_BAND[0] <= h.mean() <= H0_BAND[1]
    ok_collapse = int(z["collapsed"].sum()) == 0
    ok_safety = p.p_arrival * p.quota <= SAFETY
    lines += [
        "## C-b  zero-ranger harvest h0 (n_teams = 0, kills/tick over the last 500 ticks)",
        f"- seeds: {len(z)}; h0 mean {h.mean():.3f}, min {h.min():.3f}, max {h.max():.3f}; "
        f"MSY = {msy:.2f}/tick, mean h0 = {100 * h.mean() / msy:.0f}% of MSY",
        f"- cap-hit fraction (max_poachers present) mean {z['cap_hit_fraction'].mean():.2f}; "
        f"blocked arrivals mean {z['arrivals_blocked'].mean():.1f}; collapsed runs {int(z['collapsed'].sum())}",
        f"- band {H0_BAND}: **{'MET' if ok_band else 'NOT MET'}**; no collapse: "
        f"**{'MET' if ok_collapse else 'NOT MET'}**; p_arrival * quota = {p.p_arrival * p.quota:.2f} "
        f"<= {SAFETY}: **{'MET' if ok_safety else 'NOT MET'}**",
    ]
    if not ok_band:
        lines.append("- decision rule: tune p_arrival (<= 0.08), then p_kill, quota, max_poachers (<= 8), "
                     "keeping p_arrival * quota <= 0.35; if h0 < 0.12 is the best feasible value, accept "
                     "it, record it, and let the pilot power rule (stage e) decide N. At most two rounds.")


def stage_c(df, lines):
    on = df[df.cell == "fix_ON"].set_index("seed")["P"].sort_index()
    off = df[df.cell == "fix_OFF"].set_index("seed")["P"].sort_index()
    d = (on - off).dropna().to_numpy()
    if len(d) < 2:
        lines += ["## C-c  learning has a detectable effect", f"- need >= 2 paired seeds, found {len(d)}."]
        return
    m, lo, hi = t_interval(d)
    ok = lo > 0 or hi < 0
    lines += ["## C-c  learning has a detectable effect (fixed route, 3 teams, ON vs OFF)",
              f"- n = {len(d)} seeds; mean P(ON) - P(OFF) = {m:.2f}, 95% t-interval [{lo:.2f}, {hi:.2f}]: "
              f"**{'MET' if ok else 'NOT MET'}**"]
    if not ok:
        lines.append("- decision rule: raise lambda (<= 6), then delta_R (<= 0.995); if still inconclusive, "
                     "proceed and state in advance that C2 and C4 are likely inconclusive.")


def stage_d(df, lines):
    lines.append("## C-d  predictability manipulation check (H_target, learning ON, 3 teams)")
    vals = {}
    for pol in configs.POLICIES:
        g = df[df.cell == f"{pol}_ON"]
        vals[pol] = (g["H_target"].mean(), g["H_visit"].mean())
        lines.append(f"- {pol}: H_target {vals[pol][0]:.3f}, H_visit {vals[pol][1]:.3f}")
    h = vals["ada"][0]
    ok = H_TARGET_BAND[0] <= h <= H_TARGET_BAND[1]
    lines.append(f"- H_target(adaptive) = {h:.3f} within {H_TARGET_BAND}: **{'MET' if ok else 'NOT MET'}**; "
                 f"order over policies: {' < '.join(sorted(vals, key=lambda k: vals[k][0]))}")
    if not ok:
        lines.append("- decision rule: change tau within 0.25-4 and re-run this stage (record the order).")
    for tau in configs.TAUS:
        g = df[df.cell == f"ada_ON_tau{tau}"]
        if len(g):
            lines.append(f"- ada tau = {tau}: H_target {g['H_target'].mean():.3f}")


def stage_e(df, lines):
    lines.append("## C-e  pilot power: per-seed SD of the contrasts and the required n")
    lines.append("| contrast | mean | s_C | delta = 10% of reference mean | required n (Bonferroni, t at n=50) |")
    lines.append("|---|---|---|---|---|")
    c = Cells(df, "P")
    rows = all_contrasts(c)
    worst = 0.0
    for name, (v, ref) in rows.items():
        s = float(np.std(v, ddof=1))
        delta = 0.10 * float(np.mean(ref))
        n_req = required_n(s, delta, bonferroni=True) if delta > 0 else float("inf")
        worst = max(worst, n_req)
        lines.append(f"| {name} | {np.mean(v):.2f} | {s:.2f} | {delta:.2f} | {n_req:.0f} |")
    if worst <= 50:
        rule = "n <= 50 for every contrast: use N = 50."
    elif worst <= 100:
        rule = ("50 < n <= 100 for at least one contrast: if time allows run seeds 50-99 for ALL of E1-E3 "
                "before any confirmatory result is inspected; no extension afterwards.")
    else:
        rule = ("n > 100 for at least one contrast: keep N = 50, report intervals as statements of "
                "precision, and expect some contrasts to be inconclusive.")
    lines.append(f"- pilot rule: {rule}")
    lines.append("- the per-seed contrasts above come from 20 pilot seeds; treat the required n as a rough "
                 "guide, it depends on the pilot's own noise.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="b,c,d,e")
    ap.add_argument("--set", nargs="*", help="parameter overrides, e.g. p_arrival=0.05 lam=4.0")
    ap.add_argument("--params", default="experiments/calibrated_params.json")
    ap.add_argument("--out", default="results/pilot")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seeds", type=int, default=20, help="number of seeds")
    ap.add_argument("--seed0", type=int, default=1000,
                    help="first seed; the pilot set is 1000-1019, use other values for exploration")
    ap.add_argument("--report", default=None, help="write the report to this markdown file")
    a = ap.parse_args(argv)

    base = {**configs.load_base(a.params), **_parse_sets(a.set)}
    stages = {s.strip() for s in a.stage.split(",") if s.strip()}
    unknown = stages - VALID_STAGES
    if not stages or unknown:
        raise ValueError(f"invalid calibration stage(s): {sorted(unknown) or 'empty'}; expected subset of {sorted(VALID_STAGES)}")
    seeds = tuple(range(a.seed0, a.seed0 + a.seeds))
    out = _pilot_dir(a.out, base)
    all_specs = configs.pilot(base, seeds)
    keep = []
    for s in all_specs:
        if s.cell == "zero_rangers" and "b" in stages:
            keep.append(s)
        elif s.cell.startswith("E1__") and stages & {"c", "d", "e"}:
            keep.append(s)
        elif s.cell.startswith(("E2__", "E3__")) and "e" in stages:
            keep.append(s)
        elif s.cell.startswith("E3__") and "d" in stages:
            keep.append(s)
    _ensure_runs(keep, out, a.workers)
    df = load_dir(out)
    lines = [f"# Calibration report (seeds {seeds[0]}-{seeds[-1]}"
             + ("" if a.seed0 == 1000 else "; NOT the pilot set: exploration only") + ")",
             f"Overrides of the plan defaults: `{json.dumps(base, sort_keys=True)}`", ""]
    if "b" in stages:
        stage_b(df, base, lines)
    if "c" in stages:
        stage_c(df, lines)
    if "d" in stages:
        stage_d(df, lines)
    if "e" in stages:
        stage_e(df, lines)
    text = "\n".join(lines)
    print(text)
    if a.report:
        Path(a.report).write_text(text + "\n")


if __name__ == "__main__":
    main()
