"""Result loading and the four pre-specified contrasts C1-C4 (plan section 4.1).

Every contrast is computed PER SEED and then summarised over seeds (section 4.4). Canonical cell names:
    E1   <pol>_<ON|OFF>                 n_teams = 3, default tau
    E2   <pol>_ON_n<n>                  learning ON, n_teams = n
    E3   ada_<ON|OFF>_tau<tau>          tau in {0.25, 4.0}
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.configs import POLICIES


def load_dir(results: str | Path, exps=None) -> pd.DataFrame:
    """Read every run summary json under results/<exp>/ into one DataFrame."""
    rows = []
    root = Path(results)
    for d in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        if exps and d.name not in exps:
            continue
        for f in d.glob("*.json"):
            if f.name.startswith("."):
                continue
            rows.append(json.loads(f.read_text()))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["cell"] = df["cell"].str.replace(r"^E\d__", "", regex=True)   # pilot cells carry a prefix
    return df


class Cells:
    """Per-seed arrays of one outcome, looked up by (policy, learning, n_teams, tau)."""

    def __init__(self, df: pd.DataFrame, outcome: str = "P"):
        self.outcome = outcome
        self.table = {c: g.sort_values("seed").set_index("seed")[outcome]
                      for c, g in df.groupby("cell")}

    @staticmethod
    def name(pol, L, n=3, tau=None) -> str:
        if tau is not None:
            return f"ada_{L}_tau{float(tau)}"
        return f"{pol}_{L}" if n == 3 else f"{pol}_ON_n{n}"

    def has(self, pol, L, n=3, tau=None) -> bool:
        return self.name(pol, L, n, tau) in self.table

    def get(self, pol, L, n=3, tau=None) -> pd.Series:
        return self.table[self.name(pol, L, n, tau)]


def _align(*series):
    idx = series[0].index
    for s in series[1:]:
        idx = idx.intersection(s.index)
    return [s.loc[idx].to_numpy(dtype=float) for s in series]


def c1(c: Cells):
    """H1: evidence use pays when poachers do not learn. Predicted < 0 (E1, OFF arm)."""
    hot, ada, ran, fix = _align(c.get("hot", "OFF"), c.get("ada", "OFF"),
                                c.get("ran", "OFF"), c.get("fix", "OFF"))
    return 0.5 * (hot + ada) - 0.5 * (ran + fix), 0.5 * (ran + fix)


def c2(c: Cells):
    """H2: learning penalises deterministic targeting more. Predicted > 0 (E1)."""
    a = {(p, L): c.get(p, L) for p in POLICIES for L in ("ON", "OFF")}
    keys = list(a)
    arr = dict(zip(keys, _align(*[a[k] for k in keys])))

    def gap(L):
        return 0.5 * (arr[("hot", L)] + arr[("fix", L)]) - 0.5 * (arr[("ada", L)] + arr[("ran", L)])
    return gap("ON") - gap("OFF"), 0.5 * (arr[("ada", "ON")] + arr[("ran", "ON")])


def p_bar(c: Cells, n: int):
    s = _align(*[c.get(p, "ON", n=n) for p in POLICIES])
    return np.mean(s, axis=0)


def c3(c: Cells):
    """H3: diminishing returns of more teams. Predicted > 0 (E2, learning ON).

    Main form  C3 = (P1 - P3)/2 - (P3 - P6)/3.
    5-week fallback (no n = 6 level)  C3' = (P1 - P2) - (P3 - P4).
    """
    if all(c.has(p, "ON", n=6) for p in POLICIES):
        p1, p3, p6 = _pbars(c, (1, 3, 6))
        return (p1 - p3) / 2 - (p3 - p6) / 3, p1, "C3"
    p1, p2, p3, p4 = _pbars(c, (1, 2, 3, 4))
    return (p1 - p2) - (p3 - p4), p1, "C3'"


def _pbars(c: Cells, levels):
    idx = None
    for n in levels:
        i = c.get("ran", "ON", n=n).index
        idx = i if idx is None else idx.intersection(i)
    return [np.mean([c.get(p, "ON", n=n).loc[idx].to_numpy(dtype=float) for p in POLICIES], axis=0)
            for n in levels]


def c4(c: Cells):
    """H4: learning penalty of the adaptive policy is larger when targeting is less random.
    C4 = L(0.25) - L(4), L(tau) = P(ada,ON;tau) - P(ada,OFF;tau). Predicted > 0 (E3)."""
    on_lo, off_lo, on_hi, off_hi = _align(c.get("ada", "ON", tau=0.25), c.get("ada", "OFF", tau=0.25),
                                          c.get("ada", "ON", tau=4.0), c.get("ada", "OFF", tau=4.0))
    ref = _align(c.get("ada", "OFF"))[0] if c.has("ada", "OFF") else off_hi
    return (on_lo - off_lo) - (on_hi - off_hi), ref


PREDICTED = {"C1": -1, "C2": +1, "C3": +1, "C3'": +1, "C4": +1}
HYPOTHESES = {"C1": "H1", "C2": "H2", "C3": "H3", "C3'": "H3", "C4": "H4"}


def all_contrasts(c: Cells) -> dict:
    """name -> (per-seed contrast, per-seed reference level for the relative effect)."""
    out = {}
    for name, fn in (("C1", c1), ("C2", c2)):
        try:
            out[name] = fn(c)
        except KeyError:
            pass
    try:
        v, ref, name = c3(c)
        out[name] = (v, ref)
    except KeyError:
        pass
    try:
        out["C4"] = c4(c)
    except KeyError:
        pass
    return out
