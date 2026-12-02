"""Habitat, decaying maps and the deposit operator (plan sections 3.2 and 3.5.1/3.5.3).

Arrays are indexed [x, y]. Everything here is plain NumPy: no Mesa import.
"""
from __future__ import annotations

import numpy as np

from .params import Params


def chebyshev(a, b) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def draw_hotspot_centres(p: Params, rng: np.random.Generator, max_tries: int = 100_000):
    """Rejection-sample n_h integer hotspot centres.

    Constraints (d_inf): to the station >= min_d_station, to every entry point >= min_d_entry,
    pairwise >= min_d_pair. Uses the env stream.
    """
    centres: list[tuple[int, int]] = []
    tries = 0
    while len(centres) < p.n_h:
        tries += 1
        if tries > max_tries:
            raise RuntimeError("could not place hotspot centres; relax the constraints")
        c = (int(rng.integers(p.width)), int(rng.integers(p.height)))
        if chebyshev(c, p.station) < p.min_d_station:
            continue
        if any(chebyshev(c, e) < p.min_d_entry for e in p.entry_points):
            continue
        if any(chebyshev(c, o) < p.min_d_pair for o in centres):
            continue
        centres.append(c)
    return centres


def make_habitat(p: Params, centres) -> np.ndarray:
    """H(c) = min{1, sum_k exp(-||c - mu_k||_2^2 / (2 sigma^2))}, shape (width, height)."""
    xs, ys = np.meshgrid(np.arange(p.width), np.arange(p.height), indexing="ij")
    H = np.zeros((p.width, p.height))
    for mx, my in centres:
        H += np.exp(-((xs - mx) ** 2 + (ys - my) ** 2) / (2.0 * p.sigma**2))
    return np.minimum(1.0, H)


def moore_neighbours(p: Params):
    """neigh[x][y] -> list of (x', y') Moore neighbours, border-clipped."""
    out = [[None] * p.height for _ in range(p.width)]
    for x in range(p.width):
        for y in range(p.height):
            out[x][y] = [
                (x + dx, y + dy)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                if (dx or dy) and 0 <= x + dx < p.width and 0 <= y + dy < p.height
            ]
    return out


def best_neighbours(H: np.ndarray, neigh) -> list:
    """best[x][y] -> list of the neighbours with maximal H (exact ties kept)."""
    W, Hh = H.shape
    out = [[None] * Hh for _ in range(W)]
    for x in range(W):
        for y in range(Hh):
            nb = neigh[x][y]
            vals = [H[c] for c in nb]
            m = max(vals)
            out[x][y] = [c for c, v in zip(nb, vals) if v == m]
    return out


def deposit(arr: np.ndarray, x: int, y: int, radius: int, amount: float = 1.0) -> None:
    """Add `amount` over the block {c : d_inf(c, (x, y)) <= radius}, clipped to the grid.

    25 cells in the interior and 9 at a corner for radius 2.
    """
    x0, x1 = max(0, x - radius), min(arr.shape[0], x + radius + 1)
    y0, y1 = max(0, y - radius), min(arr.shape[1], y + radius + 1)
    arr[x0:x1, y0:y1] += amount


def entropy(counts: np.ndarray) -> float:
    """Normalised Shannon entropy H = -sum p ln p / ln M over all M cells (0 if no counts)."""
    flat = np.asarray(counts, dtype=float).ravel()
    total = flat.sum()
    if total <= 0:
        return 0.0
    p = flat[flat > 0] / total
    return float(-(p * np.log(p)).sum() / np.log(flat.size))
