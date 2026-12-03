"""ParkModel: set-up, the fixed tick order of plan section 3.4, counters and the DataCollector.

Tick index t = model.steps is 1-based (Mesa increments `steps` before `step()` runs; checked on 3.5.4).

Phases (Mesa shuffles agents *inside* a phase with model.random; decisions use the five streams):
  0  at t = B+1 only: create the RangerTeams at the station, reset recency
  1  decay of the risk map R, threat map T, and optional kill-evidence TTL
  2  arrivals  (coin and entry index drawn every tick, whether or not a poacher can enter)
  3  animals   (move -> die -> reproduce, birth probability from N-hat at the start of the phase)
  4  poachers  (state machine)
  5  rangers   (perceive -> record visit -> (re)target -> move)
  6  bookkeeping and DataCollector.collect()
"""
from __future__ import annotations

import numpy as np
from mesa import DataCollector, Model
from mesa.discrete_space import OrthogonalMooreGrid

from .agents import Animal, Poacher, RangerTeam
from .fields import (best_neighbours, draw_hotspot_centres, make_habitat,
                     moore_neighbours)
from .params import Params
from .policies import make_policy
from .streams import make_streams


class ParkModel(Model):
    def __init__(self, params: Params | None = None, seed: int = 0, check: bool = False):
        # rng=<int> seeds model.random (used ONLY for Mesa's activation shuffling) and model.rng.
        super().__init__(rng=seed)
        p = params if params is not None else Params()
        self.params = p
        self.seed = seed
        self.check = check
        self.streams = make_streams(seed)

        # --- Mesa space: a bounded 8-neighbour grid, several agents allowed per cell -----------
        self.grid = OrthogonalMooreGrid((p.width, p.height), torus=False, capacity=None,
                                        random=self.random)
        self.cells = [[None] * p.height for _ in range(p.width)]
        for c in self.grid.all_cells:
            x, y = c.coordinate
            self.cells[x][y] = c
        self.neigh = moore_neighbours(p)
        self.entry_set = set(p.entry_points)
        self.station_cell = self.cells[p.station[0]][p.station[1]]

        # --- Environment (env stream) -----------------------------------------------------------
        self.centres = draw_hotspot_centres(p, self.streams.env)
        self.habitat = make_habitat(p, self.centres)
        self.best_nb = best_neighbours(self.habitat, self.neigh)

        # --- Maps and counters (NumPy, indexed [x, y]) ------------------------------------------
        shape = (p.width, p.height)
        self.risk = np.zeros(shape)                  # R_t, poachers' shared risk memory
        self.threat = np.zeros(shape)                # T_t, rangers' shared threat map
        self.visits = np.zeros(shape, dtype=np.int64)         # V: team occupancy counts
        self.target_counts = np.zeros(shape, dtype=np.int64)  # Q: times chosen as a target
        self.last_visit = np.full(shape, float(p.B + 1 - p.Delta))   # ell
        self.animal_count = np.zeros(shape, dtype=np.int64)
        self.kill_map = np.zeros(shape, dtype=np.int64)       # where kills happened (Q4 heatmaps)
        self.evidence: list[tuple[int, int]] = []
        self._evidence_ticks: list[int] = []

        self.n_animals = 0
        self.births = self.deaths = 0
        self.kills = 0               # P (all kills happen in W, because poachers arrive only for t > B)
        self.kills_this_tick = 0
        self.arrivals = self.arrivals_blocked = 0
        self.arrests = 0             # A
        self.escapes = 0
        self.escapes_k1 = 0          # escapes with k >= 1
        self.completed_trips = 0
        self.completed_trips_k1 = 0  # completed trips (escape or arrest) with k >= 1
        self.completed_kills = 0
        self.n_poachers = 0
        self.detections = 0
        self.evidence_found = 0
        self.birth_prob = 0.0
        self.teams: list[RangerTeam] = []
        self.arrival_proposals: list[tuple[float, int]] = []

        # --- Initial animals: N0 cells drawn with probability proportional to H (env stream) ----
        w = (self.habitat / self.habitat.sum()).ravel()
        flat = self.streams.env.choice(p.M, size=p.N0, p=w)
        self.initial_animal_cells = [(int(i // p.height), int(i % p.height)) for i in flat]
        for x, y in self.initial_animal_cells:
            self.spawn_animal(x, y)

        self.datacollector = DataCollector(model_reporters={
            "N": lambda m: m.n_animals,
            "P": lambda m: m.kills,
            "A": lambda m: m.arrests,
            "kills_t": lambda m: m.kills_this_tick,
            "poachers": lambda m: m.n_poachers,
        })

    # --------------------------------------------------------------------- PolicyContext
    @property
    def t(self) -> int:
        return self.steps

    @property
    def rng_ranger(self):
        return self.streams.ranger

    def other_targets(self, team) -> list:
        return [o.target for o in self.teams if o is not team and o.target is not None]

    def add_evidence(self, x: int, y: int) -> None:
        self.evidence.append((x, y))
        self._evidence_ticks.append(int(self.steps))

    # --------------------------------------------------------------------- animal helpers
    def spawn_animal(self, x: int, y: int) -> Animal:
        a = Animal(self, self.cells[x][y])
        self.animal_count[x, y] += 1
        self.n_animals += 1
        return a

    def _block(self, x: int, y: int, r: int):
        x0, x1 = max(0, x - r), min(self.params.width, x + r + 1)
        y0, y1 = max(0, y - r), min(self.params.height, y + r + 1)
        return x0, x1, y0, y1

    def animals_near(self, x: int, y: int) -> list:
        """Animals within d_inf <= 1 of (x, y), own cell included."""
        x0, x1, y0, y1 = self._block(x, y, 1)
        if self.animal_count[x0:x1, y0:y1].sum() == 0:
            return []
        out = []
        for cx in range(x0, x1):
            for cy in range(y0, y1):
                if self.animal_count[cx, cy]:
                    out.extend(a for a in self.cells[cx][cy].agents if isinstance(a, Animal))
        return out

    def nearest_animal(self, x: int, y: int, r: int, rng):
        """Cell of the nearest animal within d_inf <= r (ties uniform over animals), else None."""
        x0, x1, y0, y1 = self._block(x, y, r)
        block = self.animal_count[x0:x1, y0:y1]
        pos = np.argwhere(block > 0)
        if len(pos) == 0:
            return None
        cx = pos[:, 0] + x0
        cy = pos[:, 1] + y0
        dist = np.maximum(np.abs(cx - x), np.abs(cy - y))
        tied = dist == dist.min()
        cx, cy = cx[tied], cy[tied]
        counts = self.animal_count[cx, cy]
        k = int(rng.random() * counts.sum())
        i = int(np.searchsorted(np.cumsum(counts), k, side="right"))
        return int(cx[i]), int(cy[i])

    def kill_animal(self, animal: Animal) -> None:
        x, y = animal.cell.coordinate
        self.animal_count[x, y] -= 1
        self.n_animals -= 1
        self.kills += 1
        self.kills_this_tick += 1
        self.kill_map[x, y] += 1
        animal.remove()

    # --------------------------------------------------------------------- poacher helpers
    def _end_trip(self, poacher: Poacher, escaped: bool) -> None:
        self.completed_trips += 1
        self.completed_kills += poacher.k
        if poacher.k >= 1:
            self.completed_trips_k1 += 1
            if escaped:
                self.escapes_k1 += 1
        self.n_poachers -= 1
        poacher.remove()

    def poacher_escaped(self, poacher: Poacher) -> None:
        self.escapes += 1
        self._end_trip(poacher, escaped=True)

    def poacher_arrested(self, poacher: Poacher) -> None:
        self.arrests += 1
        self._end_trip(poacher, escaped=False)

    # --------------------------------------------------------------------- the tick
    def step(self):
        p = self.params
        t = self.steps
        self.kills_this_tick = 0

        # Phase 0
        if t == p.B + 1:
            for j in range(p.n_teams):
                self.teams.append(RangerTeam(self, self.station_cell, j, make_policy(p.policy)))
            self.last_visit[:] = float(p.B + 1 - p.Delta)

        # Phase 1: decay
        self.risk *= p.delta_R
        self.threat *= p.delta_T
        if p.evidence_ttl is not None and self.evidence and len(self._evidence_ticks) == len(self.evidence):
            kept = [(ev, et) for ev, et in zip(self.evidence, self._evidence_ticks) if (t - et) <= p.evidence_ttl]
            self.evidence = [ev for ev, _ in kept]
            self._evidence_ticks = [et for _, et in kept]

        # Phase 2: arrivals (always draw, so the proposed schedule is shared across conditions)
        rng = self.streams.arrival
        u = float(rng.random())
        e = int(rng.integers(len(p.entry_points)))
        self.arrival_proposals.append((u, e))
        if t > p.B and u < p.p_arrival:
            if self.n_poachers < p.max_poachers:
                ex, ey = p.entry_points[e]
                Poacher(self, self.cells[ex][ey])
                self.n_poachers += 1
                self.arrivals += 1
            else:
                self.arrivals_blocked += 1

        # Phase 3: animals, birth probability from the population at the start of the phase
        n_hat = self.n_animals
        self.birth_prob = max(0.0, p.r * (1.0 - n_hat / p.K))
        animals = self.agents_by_type.get(Animal)
        if animals is not None:
            animals.shuffle_do("step")

        # Phase 4: poachers
        poachers = self.agents_by_type.get(Poacher)
        if poachers is not None:
            poachers.shuffle_do("step")

        # Phase 5: rangers
        rangers = self.agents_by_type.get(RangerTeam)
        if rangers is not None:
            rangers.shuffle_do("step")

        # Phase 6: bookkeeping
        self.datacollector.collect(self)
        if self.check:
            self.check_invariants(deep=(t % 50 == 0))

    # --------------------------------------------------------------------- run helpers
    def run(self, n_steps: int | None = None) -> "ParkModel":
        for _ in range(self.params.n_steps if n_steps is None else n_steps):
            self.step()
        return self

    def check_invariants(self, deep: bool = True) -> None:
        """Per-tick invariants of plan section 5.1; raises AssertionError on violation.

        `deep` adds the per-cell animal-count comparison (1,600 cells), which is slow per tick.
        """
        p = self.params
        animals = list(self.agents_by_type.get(Animal, ()))
        poachers = list(self.agents_by_type.get(Poacher, ()))
        teams = list(self.agents_by_type.get(RangerTeam, ()))
        for ag in animals + poachers + teams:
            x, y = ag.cell.coordinate
            assert 0 <= x < p.width and 0 <= y < p.height, "agent outside the grid"
        assert self.n_animals == len(animals) >= 0, "animal counter mismatch"
        assert int(self.animal_count.sum()) == self.n_animals, "animal_count mismatch"
        assert self.n_animals == p.N0 + self.births - self.deaths - self.kills, \
            "animals: N != N0 + births - deaths - kills"
        assert self.n_poachers == len(poachers), "poacher counter mismatch"
        assert self.arrivals == self.n_poachers + self.escapes + self.arrests, \
            "arrivals != active + escaped + arrested"
        assert self.completed_trips == self.escapes + self.arrests
        assert (self.risk >= 0).all() and (self.threat >= 0).all(), "negative map"
        assert self.risk.min() >= 0 and self.threat.min() >= 0
        if not deep:
            return
        for cx in range(p.width):
            for cy in range(p.height):
                n = sum(isinstance(a, Animal) for a in self.cells[cx][cy].agents)
                assert n == self.animal_count[cx, cy], "per-cell animal count mismatch"
