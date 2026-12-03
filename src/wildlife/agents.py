"""The three agent types: Animal, Poacher, RangerTeam (plan sections 3.4-3.5).

Mesa-specific calls (CellAgent, `.cell`, `.remove()`) live here and in model.py. Decision rules are
plain Python/NumPy and draw from the phase's own stream (animal / poacher / ranger).
"""
from __future__ import annotations

import math

from mesa.discrete_space import CellAgent

from .fields import chebyshev, deposit

SEARCH, HUNT, FLEE = "SEARCH", "HUNT", "FLEE"


def _sign(v: int) -> int:
    return (v > 0) - (v < 0)


class Animal(CellAgent):
    """Moves (habitat-biased random walk), dies, reproduces. Ignores poachers and rangers [A]."""

    def __init__(self, model, cell):
        super().__init__(model)
        self.cell = cell

    def step(self):
        m = self.model
        p = m.params
        rng = m.streams.animal
        x, y = self.cell.coordinate
        # Fixed number of uniforms per animal-step keeps the animal stream aligned across conditions.
        u, v = rng.random(), rng.random()
        cands = m.best_nb[x][y] if u < p.p_bias else m.neigh[x][y]
        nx, ny = cands[int(v * len(cands))]
        m.animal_count[x, y] -= 1
        m.animal_count[nx, ny] += 1
        self.cell = m.cells[nx][ny]
        if rng.random() < p.d:                       # death
            m.animal_count[nx, ny] -= 1
            m.n_animals -= 1
            m.deaths += 1
            self.remove()
            return
        if rng.random() < m.birth_prob:              # reproduction, probability from N-hat
            nb = m.neigh[nx][ny]
            cx, cy = nb[int(rng.random() * len(nb))]
            m.spawn_animal(cx, cy)
            m.births += 1


class Poacher(CellAgent):
    """One trip from entry to exit: SEARCH -> HUNT -> SEARCH ... -> FLEE -> escape (or arrest)."""

    def __init__(self, model, cell):
        super().__init__(model)
        self.cell = cell
        self.mode = SEARCH
        self.k = 0               # kills this trip
        self.a = 0               # age in ticks
        self.hunt_left = 0

    # ------------------------------------------------------------------ one step per tick
    def step(self):
        self.a += 1
        if self.mode == SEARCH:
            self._search()
        elif self.mode == HUNT:
            self._hunt()
        else:
            self._flee()

    def _search(self):
        m = self.model
        p = m.params
        if self.k >= p.quota or self.a >= p.t_max:
            self.mode = FLEE                        # transition step: no movement this tick
            return
        x, y = self.cell.coordinate
        if m.animals_near(x, y):
            self.mode = HUNT
            self.hunt_left = p.t_hunt
            return
        rng = m.streams.poacher
        target = m.nearest_animal(x, y, p.r_see, rng)
        nb = m.neigh[x][y]
        lam = p.lam_eff
        d_here = chebyshev((x, y), target) if target is not None else 0
        gs = [p.pull if (target is not None and chebyshev(c, target) < d_here) else 1.0 for c in nb]
        weights = [math.exp(-lam * m.risk[c]) * g for c, g in zip(nb, gs)]
        total = sum(weights)
        if total <= 0.0:
            # Extreme risk * lam underflowed all neighbours to 0: shift in log space so weights stay uniform/ordered.
            log_w = [-lam * m.risk[c] for c in nb]
            max_lw = max(log_w)
            weights = [math.exp(lw - max_lw) * g for lw, g in zip(log_w, gs)]
            total = sum(weights)
        u = rng.random() * total
        acc = 0.0
        pick = nb[-1]
        for c, w in zip(nb, weights):
            acc += w
            if u < acc:
                pick = c
                break
        self.cell = m.cells[pick[0]][pick[1]]

    def _hunt(self):
        m = self.model
        p = m.params
        self.hunt_left -= 1
        if self.hunt_left > 0:
            return
        x, y = self.cell.coordinate
        near = m.animals_near(x, y)
        if near:
            rng = m.streams.poacher
            if rng.random() < p.p_kill:
                victim = near[int(rng.random() * len(near))]
                m.kill_animal(victim)
                self.k += 1
                m.add_evidence(x, y)
        self.mode = SEARCH

    def _flee(self):
        m = self.model
        pos = self.cell.coordinate
        if pos not in m.entry_set:
            entries = m.params.entry_points
            dists = [chebyshev(pos, e) for e in entries]
            e = entries[dists.index(min(dists))]    # nearest; ties -> lowest index
            nx = pos[0] + _sign(e[0] - pos[0])
            ny = pos[1] + _sign(e[1] - pos[1])
            self.cell = m.cells[nx][ny]
            pos = (nx, ny)
        if pos in m.entry_set:
            m.poacher_escaped(self)


class RangerTeam(CellAgent):
    """One patrol team. Perceive -> record visit -> (re)target -> move one Chebyshev step."""

    def __init__(self, model, cell, index: int, policy):
        super().__init__(model)
        self.cell = cell
        self.index = index
        self.policy = policy
        self.target = None
        self.wp_idx = None        # waypoint index, used by the fixed route only

    def step(self):
        m = self.model
        self._perceive()
        x, y = self.cell.coordinate
        m.visits[x, y] += 1
        m.last_visit[x, y] = m.t
        if self.target is None or self.target == (x, y):
            self.target = self.policy.choose(self, m)
            m.target_counts[self.target] += 1
        tx, ty = self.target
        if (tx, ty) != (x, y):                      # else: idle this tick (budget still spent)
            self.cell = m.cells[x + _sign(tx - x)][y + _sign(ty - y)]

    def _perceive(self):
        m = self.model
        p = m.params
        rng = m.streams.ranger
        pos = self.cell.coordinate
        for poacher in list(m.agents_by_type.get(Poacher, ())):
            if poacher.cell is None:                # already removed this phase
                continue
            ppos = poacher.cell.coordinate
            dist = chebyshev(pos, ppos)
            if dist > p.r_detect:
                continue
            if rng.random() >= p.p_detect:
                continue
            m.detections += 1
            deposit(m.risk, ppos[0], ppos[1], p.r_dep)
            deposit(m.threat, ppos[0], ppos[1], p.r_dep)
            if dist <= p.r_arrest and rng.random() < p.p_arrest:
                m.poacher_arrested(poacher)
            else:
                poacher.mode = FLEE
        if m.evidence:
            ticks = getattr(m, "_evidence_ticks", None)
            use_ticks = ticks is not None and len(ticks) == len(m.evidence)
            remaining = []
            remaining_ticks = []
            for idx_item, item in enumerate(m.evidence):
                if chebyshev(pos, item) <= p.r_detect:      # found with probability 1 [A]
                    deposit(m.threat, item[0], item[1], p.r_dep)
                    m.evidence_found += 1
                else:
                    remaining.append(item)
                    if use_ticks:
                        remaining_ticks.append(ticks[idx_item])
            m.evidence = remaining
            if ticks is not None:
                m._evidence_ticks = remaining_ticks
