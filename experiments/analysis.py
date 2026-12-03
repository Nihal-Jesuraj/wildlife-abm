"""Analysis from STORED results only (plan sections 4.4, 4.5, 6.5 M7).

    python -m experiments.analysis --results results --out results/analysis

One command regenerates every table (csv + markdown) and figure. Nothing here runs the model.
Confirmatory family: C1-C4 with Bonferroni (m = 4). Everything else is labelled exploratory and carries
unadjusted 95% intervals. Arrests are never used as evidence of protection.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import configs
from experiments.contrasts import (HYPOTHESES, PREDICTED, Cells, all_contrasts, load_dir)
from experiments.stats import (bootstrap_interval, skewness, t_interval, verdict)

POL_LABEL = {"ran": "Random", "fix": "Fixed route", "hot": "Hotspot", "ada": "Adaptive-rand."}
COLORS = {"ran": "#7f7f7f", "fix": "#1f77b4", "hot": "#d62728", "ada": "#2ca02c"}


def md_table(df: pd.DataFrame, floatfmt: str = ".3g") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def save_table(df, out: Path, name: str, title: str, md_parts: list, note: str = ""):
    df.to_csv(out / f"{name}.csv", index=False)
    md_parts.append(f"## {title}\n" + (f"{note}\n\n" if note else "\n") + md_table(df) + "\n")


# ----------------------------------------------------------------------------- confirmatory
def confirmatory_table(cells: Cells) -> pd.DataFrame:
    rows = []
    for name, (v, ref) in all_contrasts(cells).items():
        n = len(v)
        if n < 2:
            continue
        m, lo95, hi95 = t_interval(v)
        _, lob, hib = t_interval(v, bonferroni=True)
        blo, bhi = bootstrap_interval(v, bonferroni=True)
        rlo, rhi = bootstrap_interval(v, ref=ref)
        sign = PREDICTED[name]
        v_t = verdict(lob, hib, sign)
        v_b = verdict(blo, bhi, sign)
        if (v_t == "inconclusive") != (v_b == "inconclusive"):
            final = "inconclusive (t-interval and bootstrap disagree on excluding 0)"
        else:
            final = v_t
        sd = float(np.std(v, ddof=1))
        ref_mean = float(np.mean(ref))
        rows.append({
            "hypothesis": HYPOTHESES[name], "contrast": name,
            "predicted": "< 0" if sign < 0 else "> 0", "n": n,
            "mean diff (animals)": m, "sd": sd,
            "95% lo": lo95, "95% hi": hi95,
            "Bonf lo": lob, "Bonf hi": hib, "boot Bonf lo": blo, "boot Bonf hi": bhi,
            "relative effect": (m / ref_mean) if ref_mean != 0 else float("nan"),
            "rel 95% boot lo": rlo, "rel 95% boot hi": rhi,
            "d_z": (m / sd) if sd > 0 else float("nan"), "skew": skewness(v), "verdict": final,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- cell summaries
def cell_summary(df: pd.DataFrame) -> pd.DataFrame:
    b0 = df[df.cell == "B0"].set_index("seed")["N_last200_mean"]
    d = df.copy()
    d["rho"] = d["N_last200_mean"] / d["seed"].map(b0)
    rows = []
    for (exp, cell), g in d[d.cell != "B0"].groupby(["exp", "cell"]):
        q = g["rho"].quantile([0.25, 0.5, 0.75]).to_numpy() if g["rho"].notna().any() else [np.nan] * 3
        rows.append({
            "exp": exp, "cell": cell, "n": len(g), "P mean": g["P"].mean(), "P sd": g["P"].std(ddof=1),
            "rho median": q[1], "rho Q1": q[0], "rho Q3": q[2], "collapsed": int(g["collapsed"].sum()),
            "A mean": g["A"].mean(), "S mean": g["S"].mean(), "escape rate": g["escape_rate"].mean(),
            "H_target": g["H_target"].mean(), "H_visit": g["H_visit"].mean(),
            "cap-hit": g["cap_hit_fraction"].mean(),
        })
    return pd.DataFrame(rows)


def exploratory_table(cells: Cells) -> pd.DataFrame:
    """Single-policy learning effects P(ON) - P(OFF) and the two halves of C2 (unadjusted 95%)."""
    rows = []
    for pol in configs.POLICIES:
        if cells.has(pol, "ON") and cells.has(pol, "OFF"):
            a, b = cells.get(pol, "ON"), cells.get(pol, "OFF")
            idx = a.index.intersection(b.index)
            if len(idx) < 2:
                continue
            m, lo, hi = t_interval((a.loc[idx] - b.loc[idx]).to_numpy())
            rows.append({"contrast": f"P({pol},ON) - P({pol},OFF)", "mean": m, "95% lo": lo, "95% hi": hi,
                         "n": len(idx)})
    return pd.DataFrame(rows)


def crn_diagnostic(cells: Cells) -> pd.DataFrame:
    """Across-seed correlation between policies: how much the partial pairing can help."""
    rows = []
    for L in ("OFF", "ON"):
        for i, a in enumerate(configs.POLICIES):
            for b in configs.POLICIES[i + 1:]:
                if cells.has(a, L) and cells.has(b, L):
                    x, y = cells.get(a, L), cells.get(b, L)
                    idx = x.index.intersection(y.index)
                    if len(idx) < 2:
                        continue
                    xv, yv = x.loc[idx].to_numpy(dtype=float), y.loc[idx].to_numpy(dtype=float)
                    corr = float(np.corrcoef(xv, yv)[0, 1]) if (xv.std() > 0 and yv.std() > 0) else float("nan")
                    rows.append({"learning": L, "pair": f"{a} vs {b}", "corr(P)": corr})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- sensitivity
def sensitivity(df: pd.DataFrame, base: dict):
    """C1, C2 at every setting (unadjusted 95%), ranking of P (ON arm), fragile flags, tornado data."""
    seeds = set(configs.SEEDS_SENS)
    s_df = df[df.exp == "S"].copy()
    if s_df.empty:
        return None, None
    e1 = df[(df.exp == "E1") & df.seed.isin(seeds)]
    settings = [("default", "-", e1)]
    for par, val, _, _, _ in configs.sens_settings(base):
        sub = s_df[s_df.cell.str.startswith(f"{par}={val}__")].copy()
        sub["cell"] = sub["cell"].str.split("__", n=1).str[1]
        settings.append((par, val, sub))
    rows, tornado, default_sign = [], [], {}
    ada_default = Cells(e1).get("ada", "ON") if not e1.empty and Cells(e1).has("ada", "ON") else None
    for par, val, sub in settings:
        c = Cells(sub)
        cons = all_contrasts(c)
        row = {"parameter": par, "value": val}
        for name in ("C1", "C2"):
            try:
                v, _ = cons[name]
                m, lo, hi = t_interval(v)
                row[name] = m; row[f"{name} lo"] = lo; row[f"{name} hi"] = hi
                if par == "default":
                    default_sign[name] = np.sign(m)
                row[f"{name} fragile"] = bool(par != "default" and np.sign(m) != default_sign.get(name, np.sign(m)))
            except (KeyError, ValueError):
                row[name] = np.nan
        if all(c.has(p, "ON") for p in configs.POLICIES):
            means = {p: float(c.get(p, "ON").mean()) for p in configs.POLICIES}
            row["P ranking (ON, low->high)"] = " < ".join(sorted(means, key=means.get))
        rows.append(row)
        if par != "default" and c.has("ada", "ON") and ada_default is not None:
            a = c.get("ada", "ON")
            idx = a.index.intersection(ada_default.index)
            if len(idx) >= 2:
                d = (a.loc[idx] - ada_default.loc[idx]).to_numpy()
                m, lo, hi = t_interval(d)
                tornado.append({"parameter": par, "value": val, "dP ada ON": m, "lo": lo, "hi": hi})
    return pd.DataFrame(rows), pd.DataFrame(tornado)


# ----------------------------------------------------------------------------- pattern checks (Q1-Q6)
Q4_MIN_CORR = 0.3        # [A] qualitative threshold for "concentrates near the hotspots"


def pattern_checks(df: pd.DataFrame, results: Path, cells: Cells) -> pd.DataFrame:
    """Qualitative pattern checks of plan 5.3, written before any run so that they can fail."""
    rows = []

    def add(q, what, observed, passed):
        rows.append({"check": q, "expectation": what, "observed": observed,
                     "passed": "yes" if passed else ("NO" if passed is False else "n/a")})

    # Q1: more teams -> fewer animals poached (E2 + E1, learning ON, mean of the four policies)
    levels = [n for n in (1, 2, 3, 4, 6) if all(cells.has(p, "ON", n=n) for p in configs.POLICIES)]
    if len(levels) >= 3:
        pb = [float(np.mean([cells.get(p, "ON", n=n).mean() for p in configs.POLICIES])) for n in levels]
        add("Q1", "mean P falls as teams increase", ", ".join(f"n={n}: {v:.1f}" for n, v in zip(levels, pb)),
            all(b < a for a, b in zip(pb, pb[1:])))
    # Q2: zero rangers gives the largest P (needs a zero-ranger cell; produced in the calibration stage)
    if (df.cell == "zero_rangers").any() and all(cells.has(p, "ON") for p in configs.POLICIES):
        z = df[df.cell == "zero_rangers"]["P"].mean()
        mx = max(cells.get(p, "ON").mean() for p in configs.POLICIES)
        add("Q2", "zero-ranger P exceeds every policy's P", f"zero {z:.1f} vs max policy {mx:.1f}", z > mx)
    # Q3: higher p_detect -> smaller P (sensitivity runs vs default, learning ON, mean of policies)
    s_df = df[df.exp == "S"]
    e1 = df[(df.exp == "E1") & df.seed.isin(configs.SEEDS_SENS)]
    if not s_df.empty and not e1.empty:
        def mean_on(frame, pref=""):
            g = frame[frame.cell.str.endswith("_ON") & frame.cell.str.startswith(pref)]
            return g.groupby("cell")["P"].mean().mean() if len(g) else np.nan
        lo = mean_on(s_df, "p_detect=0.3__"); mid = mean_on(e1); hi = mean_on(s_df, "p_detect=0.9__")
        if not np.isnan([lo, mid, hi]).any():
            add("Q3", "P falls as p_detect rises (0.3 > 0.6 > 0.9)", f"{lo:.1f} > {mid:.1f} > {hi:.1f}",
                lo > mid > hi)
    # Q4: animals and kills concentrate near habitat hotspots (correlation of maps, E1 runs)
    cors_k, cors_a = [], []
    e1_dir = results / "E1"
    for f in sorted(e1_dir.glob("*_ON__s*.npz")) if e1_dir.exists() else []:
        z = np.load(f)
        if "kill_map" not in z.files:
            continue
        H = z["H"].ravel()
        if H.std() == 0:
            continue
        if z["kill_map"].sum() > 0:
            cors_k.append(np.corrcoef(H, z["kill_map"].ravel())[0, 1])
        if z["animals_end"].sum() > 0:
            cors_a.append(np.corrcoef(H, z["animals_end"].ravel())[0, 1])
    if cors_k and cors_a:
        add("Q4", f"kills and animals correlate with habitat H (r > {Q4_MIN_CORR}) [A threshold]",
            f"kills r = {np.mean(cors_k):.2f}, animals r = {np.mean(cors_a):.2f} ({len(cors_k)} runs)",
            bool(np.mean(cors_k) > Q4_MIN_CORR and np.mean(cors_a) > Q4_MIN_CORR))
    # Q5: hotspot patrols concentrate (low H_visit), random patrols spread (highest H_visit)
    hv = {p: df[(df.exp == "E1") & (df.cell == f"{p}_ON")]["H_visit"].mean() for p in configs.POLICIES}
    if not np.isnan(list(hv.values())).any():
        add("Q5", "H_visit: hotspot < random, and random is the highest of the four",
            ", ".join(f"{p} {v:.2f}" for p, v in hv.items()), hv["hot"] < hv["ran"] and hv["ran"] == max(hv.values()))
    add("Q6", "learning ON: risk map shows avoidance around a fixed route (descriptive)",
        "see fig_maps_seed0.png (poacher risk map R, fixed-route panel)", None)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def fig_e1(cells, out):
    has_any = any(cells.has(pol, L) and len(cells.get(pol, L)) >= 2 for L in ("OFF", "ON") for pol in configs.POLICIES)
    if not has_any:
        return
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for k, L in enumerate(("OFF", "ON")):
        for i, pol in enumerate(configs.POLICIES):
            if cells.has(pol, L) and len(cells.get(pol, L)) >= 2:
                v = cells.get(pol, L).to_numpy(dtype=float)
                m, lo, hi = t_interval(v)
                ax.errorbar(i + (k - 0.5) * 0.18, m, yerr=[[m - lo], [hi - m]], fmt="o" if L == "ON" else "s",
                            color=COLORS[pol], mfc="white" if L == "OFF" else COLORS[pol], capsize=3)
    ax.set_xticks(range(4)); ax.set_xticklabels([POL_LABEL[p] for p in configs.POLICIES])
    ax.set_ylabel("animals poached, P (mean, 95% CI)")
    ax.set_title("E1: filled = learning ON, hollow = OFF")
    fig.tight_layout(); fig.savefig(out / "fig_E1_policies.png", dpi=150); plt.close(fig)


def fig_e2(cells, out):
    levels = [n for n in (1, 2, 3, 4, 6) if all(cells.has(p, "ON", n=n) for p in configs.POLICIES)]
    if len(levels) < 2:
        return
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for pol in configs.POLICIES:
        ms = [cells.get(pol, "ON", n=n).mean() for n in levels]
        ax.plot(levels, ms, "o-", color=COLORS[pol], label=POL_LABEL[pol])
    ax.plot(levels, [np.mean([cells.get(p, "ON", n=n).mean() for p in configs.POLICIES]) for n in levels],
            "k--", label="mean of four")
    ax.set_xlabel("ranger teams"); ax.set_ylabel("animals poached, P"); ax.legend(fontsize=8)
    ax.set_title("E2: patrol effort (learning ON)")
    fig.tight_layout(); fig.savefig(out / "fig_E2_teams.png", dpi=150); plt.close(fig)


def fig_e3(cells, out):
    taus = [0.25, 1.0, 4.0]
    ys, errs = [], []
    for tau in taus:
        kw = {"tau": tau} if tau != 1.0 else {}
        if not (cells.has("ada", "ON", **kw) and cells.has("ada", "OFF", **kw)):
            return
        a, b = cells.get("ada", "ON", **kw), cells.get("ada", "OFF", **kw)
        idx = a.index.intersection(b.index)
        if len(idx) < 2:
            return
        m, lo, hi = t_interval((a.loc[idx] - b.loc[idx]).to_numpy())
        ys.append(m); errs.append([m - lo, hi - m])
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.errorbar(range(3), ys, yerr=np.array(errs).T, fmt="o-", capsize=3, color=COLORS["ada"])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"tau={t:g}" for t in taus])
    ax.set_ylabel("learning penalty L(tau) = P(ON) - P(OFF)")
    ax.set_title("E3: adaptive policy dose-response")
    fig.tight_layout(); fig.savefig(out / "fig_E3_tau.png", dpi=150); plt.close(fig)


def fig_forest(conf, out):
    if conf.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 2.8))
    for i, r in conf.reset_index(drop=True).iterrows():
        ax.errorbar(r["mean diff (animals)"], i, xerr=[[r["mean diff (animals)"] - r["Bonf lo"]],
                    [r["Bonf hi"] - r["mean diff (animals)"]]], fmt="o", capsize=3, color="k")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(range(len(conf))); ax.set_yticklabels(conf["contrast"])
    ax.set_xlabel("per-seed contrast, animals (Bonferroni 95% interval)")
    fig.tight_layout(); fig.savefig(out / "fig_contrasts_forest.png", dpi=150); plt.close(fig)


def fig_qq(cells, out):
    cons = all_contrasts(cells)
    if not cons:
        return
    fig, axes = plt.subplots(1, len(cons), figsize=(3 * len(cons), 3))
    axes = np.atleast_1d(axes)
    nd = NormalDist()
    for ax, (name, (v, _)) in zip(axes, cons.items()):
        v = np.sort(v)
        q = [nd.inv_cdf((i + 0.5) / len(v)) for i in range(len(v))]
        ax.plot(q, v, "o", ms=3)
        ax.set_title(f"{name} QQ (skew {skewness(v):.2f})"); ax.set_xlabel("normal quantile")
    fig.tight_layout(); fig.savefig(out / "fig_qq_contrasts.png", dpi=150); plt.close(fig)


def fig_maps(results: Path, out: Path, seed: int = 0):
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    ok = False
    for j, pol in enumerate(configs.POLICIES):
        f = results / "E1" / f"{pol}_ON__s{seed}.npz"
        if not f.exists():
            continue
        z = np.load(f); ok = True
        axes[0, j].imshow(z["H"].T, origin="lower", cmap="Greens"); axes[0, j].set_title(f"{POL_LABEL[pol]}: habitat")
        axes[1, j].imshow(z["V"].T, origin="lower", cmap="magma"); axes[1, j].set_title("team occupancy V")
        axes[2, j].imshow(z["R_end"].T, origin="lower", cmap="viridis"); axes[2, j].set_title("poacher risk map R (end)")
        if "kill_map" in z.files:
            axes[3, j].imshow(z["kill_map"].T, origin="lower", cmap="Reds"); axes[3, j].set_title("kill sites")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    if ok:
        fig.tight_layout(); fig.savefig(out / f"fig_maps_seed{seed}.png", dpi=130)
    plt.close(fig)


def fig_traj(results: Path, out: Path, base: dict | None = None):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    any_ = False
    for cell, col, lab in [("B0", "k", "no poachers (B0)")] + [(f"{p}_ON", COLORS[p], POL_LABEL[p])
                                                            for p in configs.POLICIES]:
        exp = "B0" if cell == "B0" else "E1"
        files = sorted((results / exp).glob(f"{cell}__s*.npz"))
        if not files:
            continue
        N = np.array([np.load(f)["N"] for f in files], dtype=float)
        ax.plot(N.mean(axis=0), color=col, label=lab, lw=1.2); any_ = True
    if any_:
        burn_in = configs.build_params(base or {}).B if hasattr(configs, "build_params") else 100
        ax.axvline(burn_in, color="grey", ls=":")
        ax.set_xlabel("tick"); ax.set_ylabel("animals (mean over seeds)"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "fig_population.png", dpi=150)
    plt.close(fig)


def fig_tornado(tor: pd.DataFrame, out: Path):
    if tor is None or tor.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 3.4))
    lab = [f"{r.parameter} = {r.value}" for r in tor.itertuples()]
    y = np.arange(len(tor))
    ax.barh(y, tor["dP ada ON"], xerr=[tor["dP ada ON"] - tor["lo"], tor["hi"] - tor["dP ada ON"]],
            color=COLORS["ada"], alpha=0.8, capsize=2)
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=8); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("change in P, adaptive policy, learning ON (95% CI)")
    fig.tight_layout(); fig.savefig(out / "fig_sensitivity_tornado.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/analysis")
    ap.add_argument("--params", default="experiments/calibrated_params.json")
    a = ap.parse_args(argv)
    results, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_dir(results, exps={"B0", "E1", "E2", "E3", "A1", "S"})
    if df.empty:
        raise SystemExit(f"no results under {results}")
    base = configs.load_base(a.params)
    md = ["# Results (generated from stored runs; nothing here re-runs the model)\n"]

    cells = Cells(df[df.exp.isin(["E1", "E2", "E3"])])
    conf = confirmatory_table(cells)
    if not conf.empty:
        save_table(conf, out, "confirmatory_contrasts", "Confirmatory family (C1-C4, Bonferroni m = 4)", md,
                   "Decision rule: Bonferroni 95% t-interval excludes 0 in the predicted direction = supported; "
                   "opposite = contradicted; else inconclusive. The bootstrap is the pre-declared robustness check.")
    summary_df = cell_summary(df)
    if not summary_df.empty:
        save_table(summary_df, out, "cell_summary", "Cell summaries (exploratory; rho = N_last200 / paired B0)", md,
                   "Arrests (A) are not a protection measure; read them next to P.")
    expl = exploratory_table(cells)
    if not expl.empty:
        save_table(expl, out, "exploratory_learning_effects", "Exploratory: learning effect per policy (unadjusted 95%)", md)
    crn = crn_diagnostic(cells)
    if not crn.empty:
        save_table(crn, out, "crn_diagnostic", "Diagnostic: across-seed correlation of P between policies (partial CRN)", md)
    a1 = df[df.exp == "A1"]
    if not a1.empty:
        rows = []
        for L in ("ON", "OFF"):
            x = a1[a1.cell == f"hot_{L}_rexcl0"].set_index("seed")["P"]
            y = df[(df.exp == "E1") & (df.cell == f"hot_{L}")].set_index("seed")["P"]
            idx = x.index.intersection(y.index)
            if len(idx) >= 2:
                m, lo, hi = t_interval((x.loc[idx] - y.loc[idx]).to_numpy())
                rows.append({"learning": L, "P(r_excl=0) - P(r_excl=4)": m, "95% lo": lo, "95% hi": hi, "n": len(idx)})
        if rows:
            save_table(pd.DataFrame(rows), out, "ablation_A1", "Optional ablation A1: hotspot without exclusion (exploratory)", md)
    pc = pattern_checks(df, results, cells)
    if not pc.empty:
        save_table(pc, out, "pattern_checks", "Qualitative pattern checks Q1-Q6 (face validity only)", md,
                   "These support face validity only; they are not validation against data.")
    sens, tor = sensitivity(df, base)
    if sens is not None:
        save_table(sens, out, "sensitivity", "Sensitivity, one parameter at a time (20 seeds, unadjusted 95%)", md,
                   "Fragile = point estimate of C1 or C2 changes sign relative to the default setting; with 20 seeds "
                   "a sign change inside the interval is a warning, not a refutation. Supports direction and ranking "
                   "only, not parameter importance, interactions or structural robustness.")
        if tor is not None and not tor.empty:
            tor.to_csv(out / "sensitivity_tornado.csv", index=False)

    fig_e1(cells, out); fig_e2(cells, out); fig_e3(cells, out); fig_forest(conf, out)
    fig_qq(cells, out); fig_maps(results, out); fig_traj(results, out, base=base); fig_tornado(tor, out)
    (out / "results.md").write_text("\n".join(md))
    print((out / "results.md").read_text())
    print(f"\nwrote tables and figures to {out}")


if __name__ == "__main__":
    main()
