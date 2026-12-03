"""The four ranger patrol policies of plan section 3.5.4 behind one interface (Strategy pattern).

A policy is called when a team stands on its target or has none. It returns a target cell (x, y).
Policies read model state through a small interface (see `PolicyContext` below) and draw only
from the ranger stream, so they cannot disturb the animal or poacher streams.

    (a) ran  Random              ignores evidence, randomized
    (b) fix  Fixed route         ignores evidence, deterministic
    (c) hot  Hotspot             uses evidence,    deterministic (with team exclusion)
    (d) ada  Adaptive-randomized uses evidence,    randomized (softmax over threat + recency)

No Mesa imports here: policies work on NumPy arrays and plain tuples.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

# 12 sector-centre waypoints, (column, row) visited cyclically in this exact order.
ROUTE_X = (5, 15, 25, 35)
ROUTE_Y = (7, 20, 33)
ROUTE_ORDER = (
    (0, 0), (1, 0), (2, 0), (3, 0),
    (3, 1), (3, 2),
    (2, 2), (2, 1),
    (1, 1), (1, 2),
    (0, 2), (0, 1),
)
WAYPOINTS = tuple((ROUTE_X[c], ROUTE_Y[r]) for c, r in ROUTE_ORDER)


class PolicyContext(Protocol):
    """What a policy may read. Implemented by ParkModel."""
    params: object
    rng_ranger: np.random.Generator
    threat: np.ndarray          # T_t(c)
    last_visit: np.ndarray      # ell(c)
    t: int                      # current tick (1-based)

    def other_targets(self, team) -> list: ...


class Policy:
    name = "base"

    def choose(self, team, ctx: PolicyContext) -> tuple[int, int]:
        raise NotImplementedError


def _flat_to_xy(i: int, height: int) -> tuple[int, int]:
    return int(i // height), int(i % height)


def _allowed_mask(p, team, ctx: PolicyContext) -> np.ndarray:
    """Boolean (width, height) mask excluding cells within r_excl of other teams' targets."""
    allowed = np.ones((p.width, p.height), dtype=bool)
    if p.r_excl > 0:
        for tx, ty in ctx.other_targets(team):
            x0, x1 = max(0, tx - p.r_excl), min(p.width, tx + p.r_excl + 1)
            y0, y1 = max(0, ty - p.r_excl), min(p.height, ty + p.r_excl + 1)
            allowed[x0:x1, y0:y1] = False
        if not allowed.any():
            allowed[:] = True
    return allowed


class RandomPolicy(Policy):
    """(a) target uniform over all M cells."""
    name = "ran"

    def choose(self, team, ctx):
        p = ctx.params
        i = int(ctx.rng_ranger.integers(p.M))
        return _flat_to_xy(i, p.height)


class FixedRoutePolicy(Policy):
    """(b) cycle through the 12 waypoints; team j starts at waypoint floor(12 j / n_teams)."""
    name = "fix"

    def choose(self, team, ctx):
        n = len(WAYPOINTS)
        if team.wp_idx is None:
            team.wp_idx = (n * team.index) // max(1, ctx.params.n_teams)
        else:
            team.wp_idx = (team.wp_idx + 1) % n
        return WAYPOINTS[team.wp_idx]


class HotspotPolicy(Policy):
    """(c) argmax of the threat map over cells not within r_excl of another team's target.

    r_excl = 0 switches the exclusion off (teams may coincide). Ties, including an all-zero map,
    are broken uniformly over the argmax set.
    """
    name = "hot"

    def choose(self, team, ctx):
        p = ctx.params
        T = ctx.threat
        allowed = _allowed_mask(p, team, ctx)
        vals = np.where(allowed, T, -np.inf)
        idx = np.flatnonzero(vals.ravel() == vals.max())
        pick = idx[int(ctx.rng_ranger.integers(len(idx)))]
        return _flat_to_xy(int(pick), p.height)


class AdaptiveRandomizedPolicy(Policy):
    """(d) softmax over z(c) = (T_t(c) + beta * rho(c)) / tau, rho = min(t - ell, Delta) / Delta."""
    name = "ada"

    @staticmethod
    def probabilities(T: np.ndarray, last_visit: np.ndarray, t: int, beta: float,
                      Delta: int, tau: float) -> np.ndarray:
        rho = np.minimum(t - last_visit, Delta) / Delta
        z = (T + beta * rho) / tau
        w = np.exp(z - z.max())
        return (w / w.sum()).ravel()

    def choose(self, team, ctx):
        p = ctx.params
        prob = self.probabilities(ctx.threat, ctx.last_visit, ctx.t, p.beta, p.Delta, p.tau)
        if getattr(p, "ada_excl", False) and p.r_excl > 0:
            masked = np.where(_allowed_mask(p, team, ctx).ravel(), prob, 0.0)
            if masked.sum() > 0.0:
                prob = masked
        cdf = np.cumsum(prob)
        u = ctx.rng_ranger.random() * cdf[-1]
        i = min(int(np.searchsorted(cdf, u, side="right")), prob.size - 1)
        return _flat_to_xy(i, p.height)


REGISTRY: dict[str, type[Policy]] = {
    "ran": RandomPolicy,
    "fix": FixedRoutePolicy,
    "hot": HotspotPolicy,
    "ada": AdaptiveRandomizedPolicy,
}


def make_policy(name: str) -> Policy:
    return REGISTRY[name]()
