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

    # --- Switches & optional extensions -------------------------------------------
    learning: bool = True                # poacher learning ON/OFF (OFF forces lambda = 0)
    evidence_ttl: int | None = None      # optional kill-evidence expiry in ticks (None = no expiry)
    ada_excl: bool = False               # optional r_excl team exclusion for adaptive policy

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {self.policy!r}")
        if not isinstance(self.learning, bool):
            raise TypeError(f"learning must be bool, got {type(self.learning).__name__}")
        if not isinstance(self.ada_excl, bool):
            raise TypeError(f"ada_excl must be bool, got {type(self.ada_excl).__name__}")
        if self.width < 1 or self.height < 1:
            raise ValueError("width and height must be >= 1")
        sx, sy = self.station
        if not (0 <= sx < self.width and 0 <= sy < self.height):
            raise ValueError(f"station {self.station!r} out of bounds for {self.width}x{self.height}")
        if not self.entry_points:
            raise ValueError("entry_points must not be empty")
        for ex, ey in self.entry_points:
            if not (0 <= ex < self.width and 0 <= ey < self.height):
                raise ValueError(f"entry point {(ex, ey)!r} out of bounds for {self.width}x{self.height}")
        if self.B < 0 or self.T < 1:
            raise ValueError("need B >= 0 and T >= 1")
        if self.N0 < 0 or self.K <= 0:
            raise ValueError("need N0 >= 0 and K > 0")
        if self.d < 0 or not self.r > self.d:
            raise ValueError("need r > d >= 0 for a viable animal population")
        for name in ("p_bias", "p_arrival", "p_kill", "p_detect", "p_arrest", "delta_R", "delta_T"):
            val = getattr(self, name)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {val!r}")
        for name in ("n_teams", "max_poachers", "quota", "r_see", "r_dep", "r_detect", "r_arrest", "r_excl"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)!r}")
        for name in ("t_hunt", "t_max", "Delta"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)!r}")
        for name in ("sigma", "tau"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)!r}")
        for name in ("pull", "lam", "beta"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)!r}")
        if self.evidence_ttl is not None:
            if isinstance(self.evidence_ttl, bool) or not isinstance(self.evidence_ttl, int) or self.evidence_ttl < 1:
                raise ValueError(f"evidence_ttl must be None or int >= 1, got {self.evidence_ttl!r}")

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
