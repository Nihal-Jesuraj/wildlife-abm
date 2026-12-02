"""Experiment grids of plan section 4.2: every run is (experiment, cell, overrides, seed).

`base` is the frozen calibrated parameter set (overrides of the defaults, from calibrated_params.json).
Cells shared with other experiments are NOT re-run: E2's n_teams = 3 cells and E3's default-tau
cells are the E1 cells; the sensitivity analysis' default setting is E1 seeds 0-19.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

from wildlife.runner import build_params

POLICIES = ("ran", "fix", "hot", "ada")
LEARN = {"ON": True, "OFF": False}
SEEDS_MAIN = tuple(range(50))
SEEDS_SENS = tuple(range(20))
SEEDS_PILOT = tuple(range(1000, 1020))
TEAM_LEVELS = (1, 2, 4, 6)
TAUS = (0.25, 4.0)


@dataclass(frozen=True)
class RunSpec:
    exp: str
    cell: str
    overrides: tuple      # sorted (key, value) pairs, hashable
    seed: int

    @property
    def over(self) -> dict:
        return dict(self.overrides)

    @property
    def stem(self) -> str:
        return f"{self.cell}__s{self.seed}"


def _spec(exp, cell, base, extra, seed) -> RunSpec:
    over = {**base, **extra}
    return RunSpec(exp, cell, tuple(sorted(over.items())), seed)


def load_base(path: str | Path | None) -> dict:
    if path is None or not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text())


def cell_name(pol: str, learn: str, **extra) -> str:
    tail = "".join(f"_{k}{v}" for k, v in extra.items())
    return f"{pol}_{learn}{tail}"


def b0(base, seeds=SEEDS_MAIN):
    return [_spec("B0", "B0", base, {"p_arrival": 0.0, "n_teams": 0}, s) for s in seeds]


def e1(base, seeds=SEEDS_MAIN):
    return [_spec("E1", cell_name(pol, L), base, {"policy": pol, "learning": LEARN[L]}, s)
            for pol, L, s in itertools.product(POLICIES, LEARN, seeds)]


def e2(base, seeds=SEEDS_MAIN, levels=TEAM_LEVELS):
    return [_spec("E2", cell_name(pol, "ON", n=n), base,
                  {"policy": pol, "learning": True, "n_teams": n}, s)
            for pol, n, s in itertools.product(POLICIES, levels, seeds)]


def e3(base, seeds=SEEDS_MAIN):
    return [_spec("E3", cell_name("ada", L, tau=tau), base,
                  {"policy": "ada", "learning": LEARN[L], "tau": tau}, s)
            for tau, L, s in itertools.product(TAUS, LEARN, seeds)]


def a1(base, seeds=SEEDS_MAIN):
    return [_spec("A1", cell_name("hot", L, rexcl0=""), base,
                  {"policy": "hot", "learning": LEARN[L], "r_excl": 0}, s)
            for L, s in itertools.product(LEARN, seeds)]


def sens_settings(base):
    """(parameter, value label, overrides, policies, learning arms) for the one-at-a-time analysis."""
    p0 = build_params(base).p_arrival
    return [
        ("p_detect", "0.3", {"p_detect": 0.3}, POLICIES, ("ON", "OFF")),
        ("p_detect", "0.9", {"p_detect": 0.9}, POLICIES, ("ON", "OFF")),
        ("p_arrival", "x0.5", {"p_arrival": round(p0 * 0.5, 6)}, POLICIES, ("ON", "OFF")),
        ("p_arrival", "x1.5", {"p_arrival": round(p0 * 1.5, 6)}, POLICIES, ("ON", "OFF")),
        ("delta_R", "0.95", {"delta_R": 0.95}, POLICIES, ("ON",)),
        ("delta_R", "0.995", {"delta_R": 0.995}, POLICIES, ("ON",)),
        ("beta", "0", {"beta": 0.0}, ("ada",), ("ON", "OFF")),
        ("beta", "2", {"beta": 2.0}, ("ada",), ("ON", "OFF")),
    ]


def sens(base, seeds=SEEDS_SENS):
    out = []
    for par, val, extra, pols, arms in sens_settings(base):
        for pol, L, s in itertools.product(pols, arms, seeds):
            out.append(_spec("S", f"{par}={val}__{cell_name(pol, L)}", base,
                             {**extra, "policy": pol, "learning": LEARN[L]}, s))
    return out


def pilot(base, seeds=SEEDS_PILOT):
    """E0 pilot runs on seeds 1000-1019: E1 + E3 + the n_teams = 1 and 6 levels of E2, + zero-ranger."""
    specs = [RunSpec("E0", "zero_rangers", tuple(sorted({**base, "n_teams": 0}.items())), s)
             for s in seeds]
    for fn in (e1, e3):
        specs += [RunSpec("E0", f"{x.exp}__{x.cell}", x.overrides, x.seed) for x in fn(base, seeds)]
    specs += [RunSpec("E0", f"E2__{x.cell}", x.overrides, x.seed)
              for x in e2(base, seeds, levels=(1, 6))]
    return specs


GROUPS = {"B0": b0, "E1": e1, "E2": e2, "E3": e3, "A1": a1, "S": sens, "E0": pilot}
CONFIRMATORY = ("B0", "E1", "E2", "E3", "S", "A1")


def all_specs(base, names=CONFIRMATORY, n_seeds: int = 50):
    seeds = tuple(range(n_seeds))
    out = []
    for name in names:
        fn = GROUPS[name]
        if name == "S":
            out += fn(base)
        elif name == "E0":
            out += fn(base)
        else:
            out += fn(base, seeds)
    return out
