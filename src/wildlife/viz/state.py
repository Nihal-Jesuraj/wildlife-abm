"""Pure extraction layer for the live visualisation: ParkModel -> plain NumPy arrays, lists, dataclasses.

Nothing here imports Streamlit or ``mesa.visualization``, and nothing here changes the model: every
function only READS attributes of a ParkModel (the single exception is ``advance``, which calls
``model.step()``, exactly what ``ParkModel.run()`` does). That makes this the unit-testable layer; every
component in ``web.py`` reads from it and nothing is recomputed from the simulation.

Conventions (inherited from the model):
  * arrays are indexed ``[x, y]``; the origin of the park is the lower-left corner;
  * ``to_display`` turns an ``[x, y]`` array into the ``[row, column]`` array an image / ``imshow`` wants;
  * ``model.steps`` is the 1-based tick, DataCollector row ``i`` is tick ``i + 1`` (README, choice 11);
  * burn-in = ticks ``1..B`` (animals only), evaluation = ticks ``B+1 ..`` (teams and poachers exist).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wildlife.agents import FLEE, HUNT, SEARCH, Poacher

MODES = (SEARCH, HUNT, FLEE)
BURN_IN, EVALUATION = "burn-in", "evaluation"
SERIES = ("N", "P", "A", "poachers")          # DataCollector columns shown as time-series
LAYER_NAMES = ("habitat", "animals", "risk", "threat", "visits", "kills")


# ------------------------------------------------------------------------------------ dataclasses
@dataclass(frozen=True)
class Counters:
    """The numbers of the counters panel, all read from the model as they are."""
    tick: int              # model.steps
    phase: str             # BURN_IN while tick <= B, else EVALUATION
    n_animals: int         # model.n_animals            (N)
    kills: int             # model.kills                (P)
    arrests: int           # model.arrests              (A)
    n_poachers: int        # model.n_poachers           (active poachers)
    detections: int        # model.detections
    burn_in: int           # params.B
    horizon: int           # params.B + params.T


@dataclass(frozen=True)
class PoacherMark:
    uid: int
    x: int
    y: int
    mode: str              # SEARCH / HUNT / FLEE
    kills: int             # kills this trip (agent.k)


@dataclass(frozen=True)
class TeamMark:
    index: int
    x: int
    y: int
    target: tuple[int, int] | None     # team.target, None until the first (re)target


@dataclass(frozen=True)
class History:
    """The DataCollector columns as arrays; ``ticks[i] = i + 1`` is the tick of row ``i``."""
    ticks: np.ndarray
    N: np.ndarray
    P: np.ndarray
    A: np.ndarray
    kills_t: np.ndarray
    poachers: np.ndarray
    boundary: int                       # first evaluation tick, B + 1

    def series(self, name: str) -> np.ndarray:
        return getattr(self, name)

    def __len__(self) -> int:
        return len(self.ticks)


@dataclass(frozen=True)
class Snapshot:
    """Everything one map frame needs. Arrays are COPIES, so a snapshot never changes afterwards."""
    counters: Counters
    layers: dict[str, np.ndarray]                   # LAYER_NAMES -> [x, y] arrays
    poachers: list[PoacherMark]
    teams: list[TeamMark]
    evidence: list[tuple[int, int]]
    station: tuple[int, int]
    entry_points: list[tuple[int, int]]
    detection_boxes: list[tuple[float, float, float, float]]   # (x0, y0, x1, y1) in cell-edge units
    width: int = 40
    height: int = 40


@dataclass(frozen=True)
class CRNCheck:
    """Common-random-numbers audit of two models run with the same seed (compare mode)."""
    habitat_equal: bool
    initial_animals_equal: bool
    burn_in_animals_equal: bool | None  # None before the first tick
    arrivals_equal: bool                # proposed arrival schedule (u, entry) over the common ticks
    ticks_compared: int
    first_animal_divergence: int | None  # first tick where N differs, None if never (yet)


# ------------------------------------------------------------------------------------ counters
def phase_of(tick: int, burn_in: int) -> str:
    """Burn-in while ``tick <= B`` (tick 0, before the first step, included), evaluation after."""
    return BURN_IN if tick <= burn_in else EVALUATION


def counters(model) -> Counters:
    p = model.params
    return Counters(
        tick=int(model.steps),
        phase=phase_of(int(model.steps), p.B),
        n_animals=int(model.n_animals),
        kills=int(model.kills),
        arrests=int(model.arrests),
        n_poachers=int(model.n_poachers),
        detections=int(model.detections),
        burn_in=int(p.B),
        horizon=int(p.n_steps),
    )


# ------------------------------------------------------------------------------------ arrays
def layers(model) -> dict[str, np.ndarray]:
    """Copies of the six model arrays used by the map, keyed by LAYER_NAMES (all ``[x, y]``)."""
    return {
        "habitat": np.array(model.habitat, dtype=float),
        "animals": np.array(model.animal_count, dtype=np.int64),
        "risk": np.array(model.risk, dtype=float),
        "threat": np.array(model.threat, dtype=float),
        "visits": np.array(model.visits, dtype=np.int64),
        "kills": np.array(model.kill_map, dtype=np.int64),
    }


def to_display(a: np.ndarray, top_origin: bool = False) -> np.ndarray:
    """``[x, y]`` -> ``[row, col]``.

    ``top_origin=False``: plain transpose, rows run upwards (use with ``imshow(origin="lower")``).
    ``top_origin=True`` : rows flipped so row 0 is the TOP of the park (the order image files use);
    the lower-left park cell ``(0, 0)`` then lands in the bottom-left pixel.
    """
    t = np.asarray(a).swapaxes(0, 1)
    return t[::-1] if top_origin else t


# ------------------------------------------------------------------------------------ markers
def poacher_marks(model) -> list[PoacherMark]:
    """Active poachers from ``model.agents_by_type``, sorted by id for a stable order."""
    out = []
    for a in model.agents_by_type.get(Poacher, ()):
        if a.cell is None:                      # removed during this tick
            continue
        x, y = a.cell.coordinate
        out.append(PoacherMark(int(a.unique_id), int(x), int(y), a.mode, int(a.k)))
    out.sort(key=lambda m: m.uid)
    return out


def team_marks(model) -> list[TeamMark]:
    out = []
    for t in model.teams:
        x, y = t.cell.coordinate
        tgt = None if t.target is None else (int(t.target[0]), int(t.target[1]))
        out.append(TeamMark(int(t.index), int(x), int(y), tgt))
    return out


def evidence_points(model) -> list[tuple[int, int]]:
    return [(int(x), int(y)) for x, y in model.evidence]


def detection_boxes(model) -> list[tuple[float, float, float, float]]:
    """Detection region of every team: {c : d_inf(c, team) <= r_detect}, a square in the Chebyshev metric.

    Returned as (x0, y0, x1, y1) cell EDGES (cell (x, y) spans x-0.5..x+0.5), clipped to the park.
    """
    p = model.params
    r = p.r_detect
    out = []
    for t in model.teams:
        x, y = t.cell.coordinate
        out.append((max(-0.5, x - r - 0.5), max(-0.5, y - r - 0.5),
                    min(p.width - 0.5, x + r + 0.5), min(p.height - 0.5, y + r + 0.5)))
    return out


def snapshot(model) -> Snapshot:
    p = model.params
    return Snapshot(
        counters=counters(model),
        layers=layers(model),
        poachers=poacher_marks(model),
        teams=team_marks(model),
        evidence=evidence_points(model),
        station=(int(p.station[0]), int(p.station[1])),
        entry_points=[(int(x), int(y)) for x, y in p.entry_points],
        detection_boxes=detection_boxes(model),
        width=int(p.width),
        height=int(p.height),
    )


# ------------------------------------------------------------------------------------ history
def history(model) -> History:
    """Read the DataCollector (never a second copy of the simulation). Row i is tick i + 1."""
    mv = model.datacollector.model_vars

    def col(name):
        return np.asarray(mv[name], dtype=np.int64)

    n = len(mv["N"])
    return History(
        ticks=np.arange(1, n + 1, dtype=np.int64),
        N=col("N"), P=col("P"), A=col("A"), kills_t=col("kills_t"), poachers=col("poachers"),
        boundary=int(model.params.B) + 1,
    )


def downsample(x: np.ndarray, y: np.ndarray, max_points: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """Thin a series to at most ``max_points`` by striding; the last point is always kept."""
    n = len(x)
    if n <= max_points:
        return np.asarray(x), np.asarray(y)
    stride = -(-n // max_points)                     # ceil
    idx = np.arange(0, n, stride)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    return np.asarray(x)[idx], np.asarray(y)[idx]


def nice_ceil(v: float, floor: float = 1.0) -> float:
    """Round ``v`` up to 1, 2, 2.5, 5 or 10 times a power of ten, never below ``floor`` (stable y-axes)."""
    v = max(float(v), float(floor))
    mag = 10.0 ** np.floor(np.log10(v))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if v <= m * mag:
            return float(m * mag)
    return float(10.0 * mag)


# ------------------------------------------------------------------------------------ driving
def advance(model, n_ticks: int = 1) -> Snapshot:
    """Step the model ``n_ticks`` times (``model.step()`` only) and return a snapshot of the result.

    This is the whole "driver" of the app: no state of its own, no second copy of the simulation.
    """
    for _ in range(int(n_ticks)):
        model.step()
    return snapshot(model)


# ------------------------------------------------------------------------------------ compare mode
def crn_check(a, b) -> CRNCheck:
    """Audit the common-random-numbers design of two ParkModels built with the same seed.

    Same park (habitat + hotspot centres), same initial animals, same animal trajectory during burn-in
    (before any ranger exists) and same *proposed* arrival schedule (the arrival stream is drawn every
    tick whether or not a poacher can enter, README + model.step phase 2).
    """
    habitat_equal = bool(np.array_equal(a.habitat, b.habitat) and list(a.centres) == list(b.centres))
    initial_equal = list(a.initial_animal_cells) == list(b.initial_animal_cells)
    n = min(len(a.datacollector.model_vars["N"]), len(b.datacollector.model_vars["N"]))
    na = np.asarray(a.datacollector.model_vars["N"][:n])
    nb = np.asarray(b.datacollector.model_vars["N"][:n])
    burn = min(n, int(a.params.B))
    burn_equal = None if burn == 0 else bool(np.array_equal(na[:burn], nb[:burn]))
    m = min(len(a.arrival_proposals), len(b.arrival_proposals))
    arrivals_equal = a.arrival_proposals[:m] == b.arrival_proposals[:m]
    diff = np.flatnonzero(na != nb)
    return CRNCheck(
        habitat_equal=habitat_equal,
        initial_animals_equal=initial_equal,
        burn_in_animals_equal=burn_equal,
        arrivals_equal=bool(arrivals_equal),
        ticks_compared=int(m),
        first_animal_divergence=None if len(diff) == 0 else int(diff[0]) + 1,
    )
