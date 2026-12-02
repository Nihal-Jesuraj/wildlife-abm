"""KPIs and diagnostics (plan section 3.7).

Primary outcome  P  = animals poached in the evaluation window W = {B+1, ..., B+T}.
Supporting       rho (needs the paired no-poacher run B0), A, S, H_target, H_visit.
Diagnostics      collapse flag, cap-hit fraction, zero-ranger harvest h0, kills per completed trip.

`summarise` returns only plain numbers so a run can be stored as JSON. rho is NOT computed here:
it needs the baseline B0 run of the same seed, so the run stores N_last200_mean and analysis.py
divides by the B0 value.
"""
from __future__ import annotations

import numpy as np

from .fields import entropy

COLLAPSE_N = 50          # operational threshold [A]
LAST = 200               # ticks used for the "population retained" mean


def series(model) -> dict[str, np.ndarray]:
    """Per-tick series from the DataCollector; element i belongs to tick t = i + 1."""
    df = model.datacollector.get_model_vars_dataframe()
    return {c: df[c].to_numpy() for c in df.columns}


def window(arr: np.ndarray, B: int, T: int) -> np.ndarray:
    """Slice an array indexed by t-1 down to W = {B+1, ..., B+T}."""
    return arr[B:B + T]


def summarise(model) -> dict:
    p = model.params
    s = series(model)
    N_w = window(s["N"], p.B, p.T)
    k_w = window(s["kills_t"], p.B, p.T)
    poachers_w = window(s["poachers"], p.B, p.T)

    completed = model.completed_trips
    out = {
        "seed": model.seed,
        "policy": p.policy,
        "learning": bool(p.learning),
        "n_teams": p.n_teams,
        # primary and supporting outcomes
        "P": int(k_w.sum()),
        "A": int(model.arrests),
        "N_last200_mean": float(N_w[-LAST:].mean()),
        "N_end": int(N_w[-1]),
        "N_min": int(N_w.min()),
        "collapsed": bool((N_w < COLLAPSE_N).any()),
        # trips (S and its components)
        "arrivals": int(model.arrivals),
        "completed_trips": int(completed),
        "escapes": int(model.escapes),
        "escapes_k1": int(model.escapes_k1),
        "completed_trips_k1": int(model.completed_trips_k1),
        "S": (model.escapes_k1 / completed) if completed else float("nan"),
        "escape_rate": (model.escapes / completed) if completed else float("nan"),
        "share_trips_k1": (model.completed_trips_k1 / completed) if completed else float("nan"),
        "kills_per_completed_trip": (model.completed_kills / completed) if completed else float("nan"),
        "active_trips_end": int(model.n_poachers),
        # patrol entropy, all teams pooled, over W (teams exist only inside W)
        "H_target": entropy(model.target_counts),
        "H_visit": entropy(model.visits),
        # diagnostics
        "cap_hit_fraction": float((poachers_w >= p.max_poachers).mean()),
        "arrivals_blocked": int(model.arrivals_blocked),
        "detections": int(model.detections),
        "evidence_found": int(model.evidence_found),
        "h_last500": float(k_w[-500:].sum() / min(500, len(k_w))),   # kills/tick, last 500 ticks
    }
    return out


def arrays(model) -> dict[str, np.ndarray]:
    """Arrays stored beside the summary (series for plots, maps for heatmaps)."""
    s = series(model)
    return {
        "N": s["N"].astype(np.int32),
        "kills_t": s["kills_t"].astype(np.int16),
        "poachers": s["poachers"].astype(np.int8),
        "V": model.visits.astype(np.int32),
        "Q": model.target_counts.astype(np.int32),
        "R_end": model.risk.astype(np.float32),
        "T_end": model.threat.astype(np.float32),
        "H": model.habitat.astype(np.float32),
        "kill_map": model.kill_map.astype(np.int32),
        "animals_end": model.animal_count.astype(np.int32),
    }


def rho(n_last200_poached: float, n_last200_baseline: float) -> float:
    """Population retained: mean N (last 200 ticks of W) over the paired no-poacher run."""
    return n_last200_poached / n_last200_baseline
