"""Every parameter of plan section 3.3, with unit and default. All values are assumptions [A]."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

POLICIES = ("ran", "fix", "hot", "ada")


@dataclass(frozen=True)
class Params:
    # --- Park (fixed) -----------------------------------------------------------
    width: int = 40                      # cells
    height: int = 40                     # cells
    station: tuple = (20, 20)            # cell
    entry_points: tuple = ((20, 0), (39, 20), (20, 39), (0, 20))  # cells; index order matters
    n_h: int = 3                         # number of habitat hotspots (1-5)
    sigma: float = 5.0                   # hotspot width, cells (3-8)
    min_d_station: int = 8               # hotspot centre d_inf to station >=
    min_d_entry: int = 6                 # hotspot centre d_inf to every entry >=
    min_d_pair: int = 10                 # pairwise hotspot centre d_inf >=

    # --- Time ---------------------------------------------------------------------
    B: int = 100                         # burn-in ticks (animals only)
    T: int = 1000                        # evaluation ticks

    # --- Animals ------------------------------------------------------------------
    N0: int = 200                        # initial animals (100-300)
    K: float = 400.0                     # carrying capacity (200-600)
    r: float = 0.02                      # birth probability scale, 1/tick (need r > d)
    d: float = 0.01                      # death probability, 1/tick
    p_bias: float = 0.3                  # probability of moving up the habitat gradient (0-0.6)

    # --- Poachers -----------------------------------------------------------------
    p_arrival: float = 0.06              # arrivals, 1/tick (calibrated, 0.02-0.08)
    max_poachers: int = 5                # cap on simultaneous poachers (3-8)
    r_see: int = 3                       # cells (2-5)
    pull: float = 4.0                    # step-weight multiplier toward the target animal (2-8)
    p_kill: float = 0.5                  # per hunt (0.3-0.7)
    t_hunt: int = 2                      # ticks (1-3)
    quota: int = 4                       # kills before fleeing (2-6)
    t_max: int = 150                     # trip length limit, ticks (100-250)
    lam: float = 3.0                     # learning strength lambda: ON 3.0, OFF 0 (0-6)
    delta_R: float = 0.98                # decay of risk map (0.95-0.995)
    r_dep: int = 2                       # map deposit radius, cells (1-3)

    # --- Rangers ------------------------------------------------------------------
    policy: str = "ran"                  # one of POLICIES
    n_teams: int = 3                     # teams (0 only for limiting-case/calibration runs)
    r_detect: int = 2                    # cells (1-4)
    p_detect: float = 0.6                # per team-poacher-tick (0.3-0.9)
    r_arrest: int = 1                    # cells (fixed)
    p_arrest: float = 0.7                # per detection within r_arrest (0.4-0.9)
    delta_T: float = 0.99                # decay of threat map (0.97-0.999)
    r_excl: int = 4                      # hotspot exclusion radius, cells; 0 = off (0-6)
    beta: float = 1.0                    # recency weight of the adaptive policy (0-2)
    Delta: int = 100                     # recency saturation, ticks (50-200)
    tau: float = 1.0                     # softmax temperature of the adaptive policy (0.25-4)

    # --- Switches -----------------------------------------------------------------
    learning: bool = True                # poacher learning ON/OFF (OFF forces lambda = 0)

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {self.policy!r}")
        if not self.r > self.d:
            raise ValueError("need r > d for a viable animal population")
        if self.tau <= 0:
            raise ValueError("tau must be > 0")

    @property
    def lam_eff(self) -> float:
        """Effective lambda: learning OFF means lambda = 0 (the risk map R is still updated)."""
        return self.lam if self.learning else 0.0

    @property
    def n_steps(self) -> int:
        return self.B + self.T

    @property
    def M(self) -> int:
        return self.width * self.height

    @property
    def n_star(self) -> float:
        """Animals-only equilibrium N* = K (1 - d/r)."""
        return self.K * (1.0 - self.d / self.r)

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}
