"""Pixel-art rendering of the park (pure NumPy and the standard library: no Streamlit, no Mesa).

The map is painted as an illustrated aerial valley instead of a plain heat-map. It is built as an *index
image* into a fixed 38-colour palette, so every pixel of the static terrain is one of those colours (no
continuous shading, no anti-aliasing, no stray colours). The composition follows the reference valley:

  * forest covers 30-45 % of the park, on the high-habitat cells and the corners;
  * cliffs cover 8-15 %, hugging the forest and drawn as 3-4 hard rock bands with a dark lower outline and
    a little scree at the foot;
  * fields cover at most 30 %, as irregular parcels with hedgerows; only about 40 % of parcels carry crop
    rows, and those rows differ from the parcel by <= 12 % luminance;
  * meadow is the calm remainder.

The STATIC terrain (``paint_terrain``) is painted once per park from ``model.habitat`` and cached. The
DYNAMIC layer (``paint_dynamic``) is a transparent PNG holding the animals (a 7 x 5 outlined tan deer, two
mirrored variants, up to ``MAX_SPRITES`` per cell) and the optional risk / threat / occupancy / kill
overlays, which are banded and ordered-dithered rather than smooth.

Everything that looks random (noise, parcel shapes, tree placement, trail wobble, sprite jitter inside a
cell) comes from a LOCAL ``numpy.random.default_rng`` seeded with the park seed, or from fixed hashes: it
never touches the model's five random streams, and a park always looks the same for the same seed (the two
panes of compare mode therefore show the same landscape). The habitat grid is the only model data the
terrain depends on; the stream, the extra cottages and the scattered scenery are decorative and are
labelled as such in the legend.

Images are ``[row, column]`` with row 0 at the TOP; park cell ``(x, y)`` (origin lower-left) occupies the
``SCALE x SCALE`` block whose lower-left pixel is ``(column x*SCALE, row (H-1-y)*SCALE + SCALE-1)``.
"""
from __future__ import annotations

import base64
import hashlib
import math
import struct
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from wildlife.viz import state, symbols
from wildlife.viz.symbols import (
    BAYER_4X4 as _BAYER,
    BRIDGE_TMPL as _BRIDGE,
    BUSH_TMPL as _BUSH,
    CONIFER_SMALL_TMPL as _CONIFER_SMALL,
    CONIFER_TMPL as _CONIFER,
    COTTAGE_TMPL as _COTTAGE,
    CREAM,
    CROWN_TMPL as _CROWN,
    DEER,
    DEER_L as _DEER_L,
    DEER_R as _DEER_R,
    F0,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    G0,
    G1,
    G2,
    G3,
    G4,
    GATE_TMPL as _GATE,
    HEDGE,
    HEX_PALETTE as _HEX,
    INK,
    KILL_X as _KILL_X,
    KILLS,
    M0,
    M1,
    M2,
    M3,
    PALETTE,
    PAL_FLOAT as _PAL_F,
    PAL_RGB as _PAL,
    R0,
    R1,
    R2,
    R3,
    R4,
    RISK,
    ROOF,
    ROOF_HI,
    SPRITE_MAPS as _SPRITE_MAPS,
    STATION_TMPL as _STATION,
    THREAT,
    TRAIL,
    TRAIL_EDGE,
    VISITS,
    WALL,
    WATER,
    WATER_HI,
    WATER_LO,
    WOOD,
)

SCALE = 9                    # pixels per park cell: a 40 x 40 park is a 360 x 360 picture
MAX_SPRITES = 8              # animals drawn per cell (more animals in a cell just saturate)
PAD = 14                     # paint on a padded canvas, then crop, so sprites never clip at the edge

_FOREST = np.array([F0, F1, F2, F3, F4, F5, F6], dtype=np.int16)
_MEADOW = np.array([M0, M1, M2, M3], dtype=np.int16)
_FIELD = np.array([G0, G1, G2, G3, G4], dtype=np.int16)
_ROCK = np.array([R0, R1, R2, R3, R4], dtype=np.int16)
_FIELD_DARK = {G0: G0, G1: G0, G2: G1, G3: G2, G4: G4}

# Class codes returned by ``class_map``.
MEADOW, FOREST, FIELD, CLIFF = 0, 1, 2, 3
CLASS_NAMES = ("meadow", "forest", "field", "cliff")


@dataclass(frozen=True)
class OverlayFlags:
    risk: bool = False
    threat: bool = False
    detection: bool = True
    visits: bool = False
    kills: bool = True


# ------------------------------------------------------------------------------------ numpy helpers
def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _resample_axis(a: np.ndarray, n_out: int, axis: int, smooth: bool = False) -> np.ndarray:
    """Linear resampling of ``a`` along ``axis`` to ``n_out`` samples, cell-centre aligned."""
    n = a.shape[axis]
    p = (np.arange(n_out) + 0.5) * (n / n_out) - 0.5
    fl = np.floor(p)
    i0 = np.clip(fl.astype(int), 0, n - 1)
    i1 = np.clip(fl.astype(int) + 1, 0, n - 1)
    f = np.clip(p - fl, 0.0, 1.0)
    if smooth:
        f = f * f * (3.0 - 2.0 * f)
    shape = [1] * a.ndim
    shape[axis] = n_out
    f = f.reshape(shape)
    return np.take(a, i0, axis=axis) * (1.0 - f) + np.take(a, i1, axis=axis) * f


def _upsample(a: np.ndarray, h: int, w: int, smooth: bool = False) -> np.ndarray:
    return _resample_axis(_resample_axis(a, h, 0, smooth), w, 1, smooth)


def _box_blur(a: np.ndarray, r: int) -> np.ndarray:
    """Separable moving average with edge padding (no SciPy)."""
    k = 2 * r + 1
    p = np.pad(a, ((r, r), (0, 0)), mode="edge")
    c = np.cumsum(p, axis=0, dtype=np.float64)
    c = np.vstack([np.zeros((1, c.shape[1])), c])
    a = (c[k:] - c[:-k]) / k
    p = np.pad(a, ((0, 0), (r, r)), mode="edge")
    c = np.cumsum(p, axis=1, dtype=np.float64)
    c = np.hstack([np.zeros((c.shape[0], 1)), c])
    return (c[:, k:] - c[:, :-k]) / k


def _value_noise(rng, h: int, w: int, wavelength: float, octaves: int = 3) -> np.ndarray:
    """Smooth fractal value noise in [0, 1], ``wavelength`` pixels for the first octave."""
    out = np.zeros((h, w))
    amp, total = 1.0, 0.0
    for o in range(octaves):
        wl = max(wavelength / (2 ** o), 2.0)
        grid = rng.random((int(h / wl) + 3, int(w / wl) + 3))
        out += amp * _upsample(grid, h, w, smooth=True)[:h, :w]
        total += amp
        amp *= 0.5
    return out / total


def _hash2(ix: np.ndarray, iy: np.ndarray, salt: int = 0) -> np.ndarray:
    """Deterministic integer-lattice hash -> uniform [0, 1)."""
    h = (ix.astype(np.uint64) * np.uint64(73856093)) ^ (iy.astype(np.uint64) * np.uint64(19349663)) ^ np.uint64(salt * 83492791 + 12345)
    h ^= h >> np.uint64(13)
    h *= np.uint64(0x5BD1E995)
    h ^= h >> np.uint64(15)
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(0x1000000)


def _dither(h: int, w: int) -> np.ndarray:
    return _BAYER[np.arange(h)[:, None] % 4, np.arange(w)[None, :] % 4]


def _dilate(mask: np.ndarray, r: int = 1) -> np.ndarray:
    out = mask.copy()
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dr, axis=0), dc, axis=1)
    return out


def _erode(mask: np.ndarray, r: int = 1) -> np.ndarray:
    out = mask.copy()
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            out &= np.roll(np.roll(mask, dr, axis=0), dc, axis=1)
    return out


def _drop_small(mask: np.ndarray, min_size: int = 40) -> np.ndarray:
    """Remove connected blobs smaller than ``min_size`` pixels (pure NumPy; keeps the map free of specks)."""
    H, W = mask.shape
    seen = np.zeros_like(mask, bool)
    out = np.zeros_like(mask, bool)
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if seen[y0, x0]:
            continue
        stack = [(int(y0), int(x0))]
        seen[y0, x0] = True
        comp = []
        while stack:
            y, x = stack.pop()
            comp.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(comp) >= min_size:
            for y, x in comp:
                out[y, x] = True
    return out


def _shift_group(idx: np.ndarray, mask: np.ndarray, group: np.ndarray, delta) -> None:
    """Move the palette index of every masked pixel up/down inside its own colour group."""
    if not mask.any():
        return
    g = np.asarray(group)
    rank = np.searchsorted(g, idx[mask])
    if np.ndim(delta):
        rank = rank + np.asarray(delta)[mask]
    else:
        rank = rank + int(delta)
    idx[mask] = g[np.clip(rank, 0, len(g) - 1)]


# ------------------------------------------------------------------------------------ sprites
def _sprite(template: list[str], colours: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    h, w = len(template), len(template[0])
    mask = np.zeros((h, w), bool)
    vals = np.zeros((h, w), np.int16)
    for r, row in enumerate(template):
        for c, ch in enumerate(row):
            if ch in colours:
                mask[r, c] = True
                vals[r, c] = colours[ch]
    return mask, vals


def _paste_idx(img: np.ndarray, top: int, left: int, mask: np.ndarray, vals: np.ndarray) -> None:
    h, w = mask.shape
    r0, c0 = max(top, 0), max(left, 0)
    r1, c1 = min(top + h, img.shape[0]), min(left + w, img.shape[1])
    if r1 <= r0 or c1 <= c0:
        return
    m = mask[r0 - top:r1 - top, c0 - left:c1 - left]
    v = vals[r0 - top:r1 - top, c0 - left:c1 - left]
    img[r0:r1, c0:c1][m] = v[m]


# ------------------------------------------------------------------------------------ composition
def _composition(habitat: np.ndarray, seed: int = 0, station: tuple[int, int] = (20, 20)) -> dict:
    """Pixel-resolution land-cover masks on a padded canvas, plus the field parcels.

    Quantile thresholds on smooth scores give the target shares without any hard-coded geometry: forest
    follows the high-habitat cells, cliffs hug the forest, fields fill the low, flat valley floor, and the
    remainder is meadow. A fine noise term makes the forest edge ragged instead of axis-aligned.
    """
    hab = state.to_display(np.clip(np.asarray(habitat, float), 0.0, 1.0), top_origin=True)   # row 0 = top
    Hc, Wc = hab.shape
    H, W = Hc * SCALE, Wc * SCALE
    pc = int(np.ceil(PAD / SCALE)) + 1
    habp = np.pad(hab, pc, mode="edge")
    Hp, Wp = habp.shape[0] * SCALE, habp.shape[1] * SCALE
    off = pc * SCALE - PAD
    yy, xx = np.mgrid[0:Hp, 0:Wp]
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 20260131])

    hup = _upsample(habp, Hp, Wp, smooth=True)
    hs = _box_blur(_box_blur(hup, 18), 18)
    n_big = _value_noise(rng, Hp, Wp, 120, 3)
    n_mid = _value_noise(rng, Hp, Wp, 46, 3)
    n_warp_y = _value_noise(rng, Hp, Wp, 38, 2)
    n_warp_x = _value_noise(rng, Hp, Wp, 38, 2)
    n_fine = _value_noise(rng, Hp, Wp, 9, 2)
    n_rag = _value_noise(rng, Hp, Wp, 3, 1)
    n_rag2 = _value_noise(rng, Hp, Wp, 3, 1)
    n_micro = rng.random((Hp, Wp))

    # Multi-octave domain warp on the habitat field so forest boundaries meander organically
    # instead of following axis-aligned grid steps or forming rectangular border strips.
    wy = np.clip(np.rint(yy + 18.0 * (n_warp_y - 0.5) + 5.0 * (n_fine - 0.5)).astype(int), 0, Hp - 1)
    wx = np.clip(np.rint(xx + 18.0 * (n_warp_x - 0.5) + 5.0 * (n_rag2 - 0.5)).astype(int), 0, Wp - 1)
    hs_warped = hs[wy, wx]

    cx0, cy0 = pc * SCALE + W / 2.0, pc * SCALE + H / 2.0
    bowl = 1.0 - np.sqrt(((xx - cx0) / (W / 2.0)) ** 2 + ((yy - cy0) / (H / 2.0)) ** 2) / 1.414
    elev = 0.56 * hs_warped + 0.26 * n_big + 0.12 * n_mid + 0.10 * bowl
    gy, gx = np.gradient(elev)
    slope = np.hypot(gx, gy)
    sn = slope / (np.percentile(slope, 98) + 1e-9)

    # --- land cover (target: forest 42 %, cliff 10 %, field 27 %, meadow 21 %) -----------------------
    # Quantiles are measured on the *interior* (the padded canvas is only a painting margin), so the
    # visible shares are the target shares and do not drift with the seed.
    inside = np.zeros((Hp, Wp), bool)
    inside[off:off + H, off:off + W] = True
    fs = (0.88 * hs_warped + 0.22 * n_big + 0.14 * n_mid + 0.08 * sn
          + 0.10 * (n_fine - 0.5) + 0.09 * (n_rag - 0.5))
    forest = fs >= np.quantile(fs[inside], 0.58)
    forest = _drop_small(forest, 24)                              # no stray 1-4 px forest specks in fields
    near = _box_blur(forest.astype(float), 16)
    cs = 0.50 * sn + 0.30 * elev + 0.20 * n_mid + 0.55 * near
    cand = ~forest
    ci = cand & inside
    ci_frac = ci.sum() / inside.sum()
    cliff = cand & (cs >= np.quantile(cs[ci], 1.0 - 0.12 / float(ci_frac)))
    cliff = _box_blur(cliff.astype(float), 1) > 0.5                 # drop isolated specks, keep the bands
    cliff = _box_blur(cliff.astype(float), 2) > 0.54                # smooth organic rock massifs (no square rectangles)
    cliff = _drop_small(cliff, 80)                                  # no free-floating pebbles
    cliff &= ~forest
    cand2 = ~forest & ~cliff
    c2 = cand2 & inside
    c2_frac = c2.sum() / inside.sum()
    gs = 0.44 * (1 - hs_warped) + 0.24 * (1 - elev) + 0.40 * n_big + 0.06 * n_mid + 0.05 * (n_fine - 0.5)
    gs = _box_blur(gs, 3)                                          # larger, calmer field regions
    field = cand2 & (gs >= np.quantile(gs[c2], 1.0 - 0.27 / float(c2_frac)))
    meadow = ~(forest | cliff | field)

    # --- field parcels: more, smaller parcels near the village; fewer, larger ones far away -----------
    sx = pc * SCALE + (station[0] + 0.5) * SCALE
    sy = pc * SCALE + (Hc - 1 - station[1] + 0.5) * SCALE
    n_cand = 5000
    px = rng.uniform(0, Wp, n_cand)
    py = rng.uniform(0, Hp, n_cand)
    dist = np.hypot(px - sx, py - sy)
    density = 0.006 + 0.055 * np.exp(-dist / (0.30 * Wp))
    keep = rng.random(n_cand) < density
    sites = np.stack([px[keep], py[keep]], axis=1)
    n_sites = len(sites)
    tones = rng.choice(len(_FIELD), n_sites, p=[0.22, 0.30, 0.26, 0.10, 0.12])
    stripe = rng.random(n_sites) < 0.40
    angle = rng.uniform(0.0, math.pi, n_sites)
    period = rng.uniform(5.0, 9.0, n_sites)
    phase = rng.uniform(0.0, 2.0 * math.pi, n_sites)

    # gently wavy Voronoi boundaries (no high-frequency zigzag)
    vx = xx + 6.5 * (n_fine - 0.5)
    vy = yy + 6.5 * (n_fine - 0.5)
    best = np.full((Hp, Wp), np.inf)
    second = np.full((Hp, Wp), np.inf)
    pid = np.full((Hp, Wp), -1, dtype=np.int16)
    for i, (ax, ay) in enumerate(sites):
        d = (vx - ax) ** 2 + (vy - ay) ** 2
        closer = d < best
        second = np.where(closer, best, np.minimum(second, d))
        best = np.where(closer, d, best)
        pid[closer] = i
    edge_dist = np.sqrt(second) - np.sqrt(best)

    return dict(hab=hab, Hc=Hc, Wc=Wc, H=H, W=W, Hp=Hp, Wp=Wp, pc=pc, off=off,
                forest=forest, cliff=cliff, field=field, meadow=meadow,
                hs=hs, elev=elev, gx=gx, gy=gy, slope=slope,
                n_big=n_big, n_mid=n_mid, n_fine=n_fine, n_rag=n_rag, n_micro=n_micro,
                parcel_id=pid, edge_dist=edge_dist, sites=sites,
                tones=tones, stripe=stripe, angle=angle, period=period, phase=phase)


def _crop(a: np.ndarray, d: dict) -> np.ndarray:
    o, H, W = d["off"], d["H"], d["W"]
    return a[o:o + H, o:o + W]


def class_map(habitat: np.ndarray, seed: int = 0, station: tuple[int, int] = (20, 20)) -> np.ndarray:
    """Land-cover classes at park-cell resolution: 0 meadow, 1 forest, 2 field, 3 cliff.

    The painted picture is a supersampled version of this map, so the shares and the habitat correlation
    can be checked without decoding the PNG.
    """
    d = _composition(habitat, seed, station)
    labels = np.zeros((d["Hp"], d["Wp"]), np.uint8)
    labels[d["forest"]] = FOREST
    labels[d["field"]] = FIELD
    labels[d["cliff"]] = CLIFF
    # sample the centre of each cell: the painted picture is a supersampled version of this map, so the
    # shares match the painting instead of being biased by majority voting on a fragmented edge.
    o, H, W, S = d["off"], d["H"], d["W"], SCALE
    cm = labels[o + S // 2:o + H:S, o + S // 2:o + W:S]          # [row, col], row 0 = top
    return np.ascontiguousarray(cm[::-1].T)                       # [x, y], origin lower-left (model convention)


def parcel_areas(habitat: np.ndarray, seed: int = 0, station: tuple[int, int] = (20, 20)) -> np.ndarray:
    """Pixel area of every field parcel that is actually visible (for the parcel-size test)."""
    d = _composition(habitat, seed, station)
    ids = d["parcel_id"][d["field"]]
    ids = ids[ids >= 0]
    counts = np.bincount(ids, minlength=len(d["sites"]))
    return counts[counts > 0].astype(float)


# ------------------------------------------------------------------------------------ the static terrain
def _trail_points(rng, a: tuple[float, float], b: tuple[float, float], n: int = 320) -> tuple[np.ndarray, np.ndarray]:
    """A gently meandering path from ``a`` to ``b`` (pixel x, y), pinned at both ends."""
    t = np.linspace(0.0, 1.0, n)
    x = a[0] + (b[0] - a[0]) * t
    y = a[1] + (b[1] - a[1]) * t
    nx, ny = -(b[1] - a[1]), (b[0] - a[0])
    ln = math.hypot(nx, ny) or 1.0
    nx, ny = nx / ln, ny / ln
    wob = np.zeros(n)
    for k in range(1, 4):
        wob += rng.uniform(0.4, 0.9) / k * np.sin(2 * math.pi * (k * 0.7 + rng.uniform(0, 0.4)) * t + rng.uniform(0, 6.28))
    wob *= 16.0 * np.sin(math.pi * t) ** 0.8
    return x + nx * wob, y + ny * wob


def _stamp_path(mask: np.ndarray, px, py, radius: float, xx, yy) -> None:
    for x0, y0 in zip(px, py):
        c0, c1 = int(max(x0 - radius, 0)), int(min(x0 + radius + 1, mask.shape[1]))
        r0, r1 = int(max(y0 - radius, 0)), int(min(y0 + radius + 1, mask.shape[0]))
        if r1 > r0 and c1 > c0:
            sub = (xx[r0:r1, c0:c1] - x0) ** 2 + (yy[r0:r1, c0:c1] - y0) ** 2 <= radius * radius
            mask[r0:r1, c0:c1] |= sub


def _ellipse(cy: float, cx: float, ry: float, rx: float, H: int, W: int):
    """Slices and a boolean ellipse mask for a small painted patch."""
    r0, r1 = max(int(cy - ry), 0), min(int(cy + ry) + 1, H)
    c0, c1 = max(int(cx - rx), 0), min(int(cx + rx) + 1, W)
    rs, cs = slice(r0, r1), slice(c0, c1)
    yy, xx = np.mgrid[r0:r1, c0:c1]
    m = ((yy - cy) / max(ry, 0.5)) ** 2 + ((xx - cx) / max(rx, 0.5)) ** 2 <= 1.0
    return rs, cs, m


def paint_terrain(habitat: np.ndarray, station: tuple[int, int], entry_points, seed: int = 0) -> np.ndarray:
    """RGB uint8 picture ``[H*SCALE, W*SCALE, 3]`` (row 0 = top) of the park for this habitat grid."""
    S = SCALE
    d = _composition(habitat, seed, station)
    Hp, Wp, H, W, pc, off = d["Hp"], d["Wp"], d["H"], d["W"], d["pc"], d["off"]
    forest, cliff, field, meadow = d["forest"], d["cliff"], d["field"], d["meadow"]
    yy, xx = np.mgrid[0:Hp, 0:Wp]
    dith = _dither(Hp, Wp)
    art = np.random.default_rng([int(seed) & 0xFFFFFFFF, 20260132])
    idx = np.full((Hp, Wp), M1, dtype=np.int16)

    # --- meadow: calm, low-contrast grass with tufts, shrubs, footpaths, and small rocks ------------
    mead_t = np.clip(0.45 * d["n_mid"] + 0.40 * d["n_big"] + 0.15 * d["n_fine"], 0, 0.999)
    idx[meadow] = _MEADOW[np.floor(mead_t * len(_MEADOW)).astype(int)][meadow]
    # low-contrast grass tufts (2-px little clusters, never stripes)
    tuft = meadow & ((yy % 3 == 0) & (xx % 4 == 1) & (d["n_fine"] > 0.68) & (d["n_micro"] > 0.55))
    _shift_group(idx, tuft, _MEADOW, -1)
    tuft_hi = meadow & ((yy % 4 == 2) & (xx % 5 == 3) & (d["n_fine"] < 0.32) & (d["n_micro"] > 0.65))
    _shift_group(idx, tuft_hi, _MEADOW, +1)

    # --- fields: irregular parcels, soft dark-olive hedgerows, crop rows on ~40% of parcels --------
    pid, edge = d["parcel_id"], d["edge_dist"]
    base = _FIELD[d["tones"]]
    for i in range(len(d["sites"])):
        m = field & (pid == i)
        if not m.any():
            continue
        b = int(base[i])
        idx[m] = b
        if d["stripe"][i] and b != G4:
            u = xx * math.cos(d["angle"][i]) + yy * math.sin(d["angle"][i])
            rows = np.sin(2.0 * math.pi * u / d["period"][i] + d["phase"][i]) > 0.15
            idx[m & rows] = _FIELD_DARK[b]
        elif not d["stripe"][i]:
            idx[m & (d["n_fine"] > 0.80) & (d["n_micro"] > 0.86)] = _FIELD_DARK[b]   # subtle texture, no pits
    # thicker, softer dark-olive hedgerows (never harsh black zigzags)
    hedge = field & (edge < 1.65) & (d["n_fine"] > 0.22)
    idx[hedge] = HEDGE
    idx[hedge & (d["n_mid"] > 0.56)] = F4
    idx[hedge & (d["n_fine"] > 0.72)] = M0

    # --- rock: 3-4 hard bands, faceted variation, dark lower/right outline, lit top, scree --------
    if cliff.any():
        lo, hi = np.percentile(d["elev"][cliff], [4, 96])
        band_t = np.clip((d["elev"] - lo) / (hi - lo + 1e-9)
                         + 0.24 * (d["n_mid"] - 0.5) + 0.20 * (d["n_fine"] - 0.5), 0, 0.999)
        band = np.clip(np.floor(band_t * 4).astype(int), 0, 3)
        idx[cliff] = _ROCK[band][cliff]
        light = d["gx"] * 0.7 + d["gy"] * 0.7
        idx[cliff & (band == 3) & (light > 0.002)] = R4
        top = cliff & ~np.roll(cliff, 1, axis=0)
        left_edge = cliff & ~np.roll(cliff, 1, axis=1)
        bottom = cliff & ~np.roll(cliff, -1, axis=0)
        right = cliff & ~np.roll(cliff, -1, axis=1)
        idx[(top | left_edge) & (d["n_micro"] > 0.30)] = R3
        idx[top & (d["n_micro"] > 0.55)] = R4
        idx[(bottom | right)] = R0
        idx[bottom & (d["n_micro"] > 0.50)] = F1
        # scree: a few loose stones just below the cliff foot
        foot = np.roll(cliff, 1, axis=0) & ~cliff
        scree = foot & (meadow | field) & (d["n_micro"] > 0.72)
        idx[scree] = R1

    # --- forest: deep olive/moss canopy in soft blotches + clustered 2-4 px sawtooth boughs ----------
    # Center blotch on the forest pixels so every seed lands on dominant L ~ 49 (F2/F1/F3)
    f_cluster = _value_noise(art, Hp, Wp, 16, 2)
    f_bough = _value_noise(art, Hp, Wp, 7, 2)
    f_raw = 0.48 * d["n_big"] + 0.34 * d["n_mid"] + 0.18 * f_cluster
    f_lo, f_hi = np.percentile(f_raw[forest], [8, 92])
    blotch = np.clip((f_raw - f_lo) / (f_hi - f_lo + 1e-9), 0.0, 0.999)
    # Core canopy values F1..F3 centered at F2 (index 2, L=47.3)
    for_lvl = np.clip(np.floor(blotch * 3.0).astype(int) + 1, 1, 3)
    # Clustered stair-step / sawtooth bough clusters (2-4 px stepped crests, broken by cluster noise)
    step_x = (xx + np.rint(5.0 * f_cluster).astype(int)) // 3
    bough_phase = (yy + step_x + np.rint(8.0 * f_cluster + 4.0 * d["n_mid"]).astype(int)) % 4
    crest = (bough_phase == 0) & (f_bough > 0.44)
    gully = (bough_phase == 3) & (f_bough < 0.62)
    for_lvl = np.where(crest, for_lvl + 1, np.where(gully, for_lvl - 1, for_lvl))
    idx[forest] = _FOREST[np.clip(for_lvl, 0, len(_FOREST) - 1)][forest]

    # --- hillshade: choose a darker/lighter palette entry, never blend colours ----------------------
    light = d["gx"] * 0.7 + d["gy"] * 0.7
    shade = np.floor(np.clip(0.5 + 55.0 * light, 0, 0.999) * 3).astype(int) - 1
    # Asymmetric forest hillshade: warm sunlit upper-left faces reach F4..F6, cool gullies stay F0..F2
    forest_shade = np.where(light > 0.008, 2, np.where(light > 0.002, 1, np.where(light < -0.004, -1, 0)))
    _shift_group(idx, forest, _FOREST, forest_shade)
    _shift_group(idx, meadow, _MEADOW, shade)
    _shift_group(idx, cliff, _ROCK, shade)

    # sawtooth treeline shadow strip on the open-ground side (stronger on lower-right cast side)
    treeline_1px = _dilate(forest, 1) & ~forest & (meadow | field)
    cast_lr = (np.roll(np.roll(forest, 2, 0), 2, 1) | np.roll(np.roll(forest, 3, 0), 2, 1)) & ~forest & (meadow | field)
    idx[treeline_1px] = F0
    idx[cast_lr & (dith > 0.30)] = F0
    idx[cast_lr & (dith <= 0.30)] = F1

    # lower-right cast shadows: one palette step darker on the ground just below/right of high ground
    high = forest | (d["elev"] > np.quantile(d["elev"], 0.62))
    shadow = (np.roll(np.roll(high, 3, 0), 3, 1) | np.roll(np.roll(high, 4, 0), 5, 1)) & ~high
    shadow &= meadow | cliff
    _shift_group(idx, shadow, _MEADOW, -1)
    _shift_group(idx, shadow, _ROCK, -1)

    # --- narrow stream along the bottom, with pale banks, light ripples, and a plank bridge ---------
    stream_x = np.linspace(-10, Wp + 10, 360)
    stream_y = (pc * S + H - 20.0) + 8.5 * np.sin(np.linspace(0, 2.8 * math.pi, 360)) + 2.5 * np.sin(np.linspace(0, 7.5, 360))
    stream_mask = np.zeros((Hp, Wp), bool)
    bank_mask = np.zeros((Hp, Wp), bool)
    _stamp_path(stream_mask, stream_x, stream_y, 2.6, xx, yy)
    _stamp_path(bank_mask, stream_x, stream_y, 4.3, xx, yy)
    # Slight organic edge ripple on banks/water
    edge_wobble = d["n_fine"] > 0.62
    stream_mask &= ~((~_erode(stream_mask, 1)) & (d["n_fine"] < 0.28))
    bank_mask &= ~stream_mask
    idx[bank_mask] = TRAIL
    idx[bank_mask & (dith > 0.62)] = R4
    idx[bank_mask & ~_erode(bank_mask | stream_mask, 1) & edge_wobble] = TRAIL_EDGE
    water_top = stream_mask & ~np.roll(stream_mask, 1, axis=0)
    idx[stream_mask] = WATER
    idx[water_top] = WATER_LO
    ripple = ((yy % 2 == 0) & (d["n_fine"] > 0.64)) | ((d["n_fine"] > 0.78) & (dith > 0.45))
    idx[stream_mask & ripple] = WATER_HI

    # --- trails: entry points -> station -----------------------------------------------------------
    def to_px(cx: float, cy: float) -> tuple[float, float]:
        return pc * S + (cx + 0.5) * S, pc * S + (Hc0 - 1 - cy + 0.5) * S

    Hc0, Wc0 = d["Hc"], d["Wc"]
    sx, sy = to_px(*station)
    trail_mask = np.zeros((Hp, Wp), bool)
    edge_mask = np.zeros((Hp, Wp), bool)
    center_mask = np.zeros((Hp, Wp), bool)
    south_cross = None
    for ex, ey in entry_points:
        px, py = _trail_points(art, to_px(ex, ey), (sx, sy))
        _stamp_path(edge_mask, px, py, 2.3, xx, yy)
        _stamp_path(trail_mask, px, py, 1.5, xx, yy)
        _stamp_path(center_mask, px, py, 0.35, xx, yy)
        if ey == min(pt[1] for pt in entry_points):
            # Find where the southern trail crosses the stream for bridge placement
            ix = np.clip(np.rint(px).astype(int), 0, Wp - 1)
            iy = np.clip(np.rint(py).astype(int), 0, Hp - 1)
            hits = np.nonzero(stream_mask[iy, ix])[0]
            if len(hits):
                mid_i = hits[len(hits) // 2]
                south_cross = (float(px[mid_i]), float(py[mid_i]))
    idx[edge_mask] = TRAIL_EDGE
    idx[trail_mask] = TRAIL
    idx[center_mask] = R4

    # --- hamlet: bare-earth yard, wooden fence, garden plots (no round stippled discs) -------------
    hamlet = np.zeros((Hp, Wp), bool)
    for cx_cell, cy_cell in ((station[0], station[1]), (station[0] - 3, station[1] + 2),
                             (station[0] + 3, station[1] - 2), (station[0] + 2, station[1] + 3)):
        cx, cy = to_px(cx_cell, cy_cell)
        rs, cs, em = _ellipse(cy + 2.0, cx, 7.5, 9.5, Hp, Wp)
        hamlet[rs, cs] |= em
    yard = np.zeros((Hp, Wp), bool)
    for cx_cell, cy_cell in ((station[0], station[1]), (station[0] - 3, station[1] + 2),
                             (station[0] + 3, station[1] - 2), (station[0] + 2, station[1] + 3)):
        cx, cy = to_px(cx_cell, cy_cell)
        rs, cs, em = _ellipse(cy + 4.0, cx, 4.2, 6.2, Hp, Wp)
        yard[rs, cs] |= em
    idx[yard & (meadow | field) & (d["n_fine"] > 0.30)] = TRAIL_EDGE
    idx[yard & (meadow | field) & (d["n_fine"] > 0.60)] = TRAIL
    # small fenced garden plots beside the station and south-east cottage
    for gx_off, gy_off in ((-13, 6), (11, -9)):
        gr0, gc0 = int(sy + gy_off), int(sx + gx_off)
        if 4 <= gr0 < Hp - 10 and 4 <= gc0 < Wp - 12:
            plot = np.zeros((Hp, Wp), bool)
            plot[gr0:gr0 + 6, gc0:gc0 + 8] = True
            idx[plot] = TRAIL_EDGE
            idx[gr0 + 1:gr0 + 5, gc0 + 1:gc0 + 7] = G4
            idx[gr0 + 2:gr0 + 5:2, gc0 + 1:gc0 + 7] = F4
            idx[gr0, gc0:gc0 + 8:2] = WOOD
            idx[gr0 + 5, gc0:gc0 + 8:2] = WOOD
            idx[gr0:gr0 + 6:2, gc0] = WOOD
            hamlet |= plot
    # subtle footpaths winding across the open meadow
    for a_cell, b_cell in (((max(4, station[0] - 9), max(4, station[1] - 6)), (station[0] - 3, station[1] + 2)),
                           ((min(Wc0 - 5, station[0] + 8), min(Hc0 - 5, station[1] + 7)), (station[0] + 2, station[1] + 3))):
        fpx, fpy = _trail_points(art, to_px(*a_cell), to_px(*b_cell), n=120)
        fp_mask = np.zeros((Hp, Wp), bool)
        _stamp_path(fp_mask, fpx, fpy, 0.75, xx, yy)
        fp_mask &= meadow & ~forest
        idx[fp_mask & (d["n_fine"] > 0.32)] = TRAIL_EDGE
        idx[fp_mask & (d["n_fine"] > 0.65)] = TRAIL
        hamlet |= fp_mask

    def draw_house(template, colours, cx, cy):
        m, v = _sprite(template, colours)
        h, w = m.shape
        _paste_idx(idx, int(cy) - h // 2, int(cx) - w // 2, m, v)

    cols = _SPRITE_MAPS["station"]
    draw_house(_STATION, cols, sx, sy)
    dark = _SPRITE_MAPS["cottage"]
    for cx_cell, cy_cell in ((station[0] - 3, station[1] + 2), (station[0] + 3, station[1] - 2),
                             (station[0] + 2, station[1] + 3)):
        cx, cy = to_px(cx_cell, cy_cell)
        draw_house(_COTTAGE, dark, cx, cy)

    g_mask, g_vals = _sprite(_GATE, _SPRITE_MAPS["gate"])
    gh, gw = g_mask.shape
    for ex, ey in entry_points:
        px, py = to_px(ex, ey)
        _paste_idx(idx, int(py) - gh // 2, int(px) - gw // 2, g_mask, g_vals)
    b_mask, b_vals = _sprite(_BRIDGE, _SPRITE_MAPS["bridge"])
    bh, bw = b_mask.shape
    if south_cross is not None:
        bx, by = south_cross
    else:
        bx, by = to_px(*entry_points[0])
    # Transpose bridge so planks span across the east-west stream along the north-south road
    _paste_idx(idx, int(by) - bw // 2, int(bx) - bh // 2, b_mask.T, b_vals.T)

    # --- trees & meadow details: conifers at edges/clearings/hedgerows, shrubs & stones in meadow ---
    keep_clear = trail_mask | edge_mask | stream_mask | bank_mask | hamlet
    forest_interior = _erode(forest, 3)
    forest_edge = forest & ~forest_interior
    hedge_zone = _dilate(hedge, 1) & ~forest
    tree_mask, tree_vals = _sprite(_CONIFER_SMALL, {"h": F5, "m": F3, "d": F0})
    big_mask, big_vals = _sprite(_CONIFER, {"h": F5, "m": F3, "d": F0})
    crown_mask, crown_vals = _sprite(_CROWN, {"h": F5, "m": F3, "d": F1})
    bush_mask, bush_vals = _sprite(_BUSH, {"h": M3, "m": HEDGE, "d": F1})
    shrub_mask, shrub_vals = _sprite(_BUSH, {"h": M2, "m": M0, "d": HEDGE})
    step = 5
    for gy0 in range(0, Hp, step):
        for gx0 in range(0, Wp, step):
            jy, jx = int(art.integers(0, step)), int(art.integers(0, step))
            py, px = min(gy0 + jy, Hp - 1), min(gx0 + jx, Wp - 1)
            if keep_clear[py, px]:
                continue
            if forest_edge[py, px]:
                r = art.random()
                if r < 0.45:
                    _paste_idx(idx, py - 2, px - 1, crown_mask, crown_vals)
                elif r < 0.80:
                    _paste_idx(idx, py - 3, px - 2, tree_mask, tree_vals)
                elif r < 0.92:
                    _paste_idx(idx, py - 5, px - 3, big_mask, big_vals)
            elif hedge_zone[py, px]:
                r = art.random()
                if r < 0.22:
                    _paste_idx(idx, py - 2, px - 2, bush_mask, bush_vals)
                elif r < 0.29:
                    _paste_idx(idx, py - 3, px - 2, tree_mask, tree_vals)
            elif meadow[py, px]:
                r = art.random()
                if r < 0.045:
                    _paste_idx(idx, py - 2, px - 2, shrub_mask, shrub_vals)
                elif r < 0.060:
                    _paste_idx(idx, py - 3, px - 2, tree_mask, tree_vals)
                elif r < 0.072 and 1 <= py < Hp - 2 and 1 <= px < Wp - 2:
                    idx[py, px:px + 2] = R2
                    idx[py + 1, px:px + 2] = R0
            elif field[py, px]:
                if art.random() < 0.008:
                    _paste_idx(idx, py - 2, px - 2, bush_mask, bush_vals)

    img = _PAL[np.clip(idx, 0, len(_HEX) - 1)]
    return np.ascontiguousarray(img[off:off + H, off:off + W])


# ------------------------------------------------------------------------------------ PNG
def png_bytes(arr: np.ndarray) -> bytes:
    """Encode an ``(h, w, 3)`` RGB or ``(h, w, 4)`` RGBA uint8 array as a PNG (zlib + struct only)."""
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, ch = arr.shape
    if ch not in (3, 4):
        raise ValueError("expected 3 (RGB) or 4 (RGBA) channels")
    raw = np.concatenate([np.zeros((h, 1), np.uint8), arr.reshape(h, w * ch)], axis=1).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ctype = 2 if ch == 3 else 6
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def data_uri(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


# ------------------------------------------------------------------------------------ cached static layer
def _habitat_key(habitat, station, entry_points, seed) -> tuple:
    digest = hashlib.blake2b(np.ascontiguousarray(habitat, dtype=np.float64).tobytes(), digest_size=8).hexdigest()
    return (digest, tuple(station), tuple(map(tuple, entry_points)), int(seed))


@lru_cache(maxsize=6)
def _terrain_uri_cached(key: tuple, habitat_bytes: bytes, shape: tuple) -> str:
    habitat = np.frombuffer(habitat_bytes, dtype=np.float64).reshape(shape)
    _, station, entries, seed = key
    return data_uri(png_bytes(paint_terrain(habitat, station, entries, seed)))


def terrain_uri(habitat, station, entry_points, seed: int = 0) -> str:
    """Data URI of the static terrain. The same string OBJECT is returned for the same park, so an unchanged
    element costs nothing to compare and is never re-sent to the browser."""
    h = np.ascontiguousarray(habitat, dtype=np.float64)
    return _terrain_uri_cached(_habitat_key(h, station, entry_points, seed), h.tobytes(), h.shape)


# ------------------------------------------------------------------------------------ dynamic layer
@lru_cache(maxsize=4)
def _sprite_offsets(width: int, height: int) -> np.ndarray:
    """Fixed pseudo-random sprite positions inside each cell, ``[x, y, k, (dx, dy)]``, so herds do not jitter."""
    ix, iy = np.meshgrid(np.arange(width), np.arange(height), indexing="ij")
    out = np.zeros((width, height, MAX_SPRITES, 2), dtype=np.int64)
    for k in range(MAX_SPRITES):
        out[..., k, 0] = np.floor(_hash2(ix, iy, 11 + 2 * k) * max(SCALE - 6, 1)).astype(np.int64)   # 0..2 for 7-wide deer
        out[..., k, 1] = np.floor(_hash2(ix, iy, 12 + 2 * k) * max(SCALE - 4, 1)).astype(np.int64)   # 0..4 for 5-tall deer
    return out


def _banded(values: np.ndarray, h: int, w: int, *, log: bool = False, power: float = 1.4,
            levels: int = 4) -> np.ndarray:
    """Cell values -> a hard-banded, ordered-dithered 0..1 field (never a smooth gradient)."""
    v = state.to_display(np.asarray(values, dtype=float), top_origin=True)   # [x, y] -> [row, col], row 0 = top
    if log:
        v = np.log1p(np.maximum(v, 0.0))
    top = float(v.max()) if v.size else 0.0
    if top <= 0:
        return np.zeros((h, w))
    v = v / top
    v = _upsample(v, h, w, smooth=True)
    v = np.clip(1.0 - np.exp(-power * v), 0.0, 1.0)
    q = np.floor(v * levels + _dither(h, w))
    return np.clip(q, 0, levels) / float(levels)


def paint_dynamic(layers: dict[str, np.ndarray], flags: OverlayFlags) -> np.ndarray:
    """Transparent RGBA picture ``[H*SCALE, W*SCALE, 4]`` (row 0 = top): overlays, then the deer."""
    S = SCALE
    W, Hc = layers["habitat"].shape
    H, Wp = Hc * S, W * S
    out = np.zeros((H, Wp, 4), dtype=np.float64)

    def c(name: str) -> np.ndarray:
        return _PAL_F[_PALETTE_INDEX[name]]

    def add(colour: np.ndarray, alpha: np.ndarray) -> None:
        nonlocal out
        a = np.clip(alpha, 0.0, 1.0)[..., None]
        src = np.concatenate([np.broadcast_to(colour, (H, Wp, 3)), a], axis=-1)
        out[..., :3] = src[..., :3] * a + out[..., :3] * (1.0 - a)
        out[..., 3:] = a + out[..., 3:] * (1.0 - a)

    if flags.visits:
        f = _banded(layers["visits"], H, Wp, log=True, power=1.1)
        add(c("visits"), 0.55 * f)
    if flags.threat:
        f = _banded(layers["threat"], H, Wp, power=1.5)
        add(c("threat"), 0.62 * f)
    if flags.risk:
        f = _banded(layers["risk"], H, Wp, power=1.5)
        add(c("risk"), 0.64 * f)
    if flags.kills:
        f = _banded(layers["kills"], H, Wp, power=1.0)
        add(c("kills"), 0.38 * f)

    animals = layers["animals"]
    offs = _sprite_offsets(W, Hc)
    xs_all, ys_all = np.nonzero(animals > 0)
    counts = animals[xs_all, ys_all]

    # a small bare olive-brown clearing under every occupied cell so herds stay visible in the canopy
    if len(xs_all):
        clear = np.zeros((H, Wp))
        for x, y in zip(xs_all, ys_all):
            cx = x * S + S // 2
            cy = (Hc - 1 - y) * S + S // 2
            rs, cs, em = _ellipse(cy, cx, 3.6, 4.0, H, Wp)
            clear[rs, cs] = np.where(em, 0.42, clear[rs, cs])
        add(c("trail_edge"), clear)

    # 7x5 outlined tan deer with cream rump and antler/ear; herds face mostly the same direction
    deer_cols = _SPRITE_MAPS["deer"]
    masks = {}
    for name, tmpl in (("R", _DEER_R), ("L", _DEER_L)):
        masks[name] = [(r, cc, deer_cols[ch]) for r, row in enumerate(tmpl) for cc, ch in enumerate(row) if ch != "."]
    herd_right = _hash2(xs_all, ys_all, 41) < 0.5
    for k in range(MAX_SPRITES):
        sel = counts > k
        if not sel.any():
            break
        xs, ys = xs_all[sel], ys_all[sel]
        # Lead animal (k=0) follows herd direction; in herds, ~82% face the same way
        keep_herd = True if k == 0 else (_hash2(xs, ys, 61 + k) < 0.82)
        right = np.where(keep_herd, herd_right[sel], ~herd_right[sel])
        col = xs * S + offs[xs, ys, k, 0]
        row = (Hc - 1 - ys) * S + offs[xs, ys, k, 1]
        for name, right_side in (("R", right), ("L", ~right)):
            if not right_side.any():
                continue
            rr, cc0 = row[right_side], col[right_side]
            for dr, dc, pidx in masks[name]:
                out[rr + dr, cc0 + dc, :3] = _PAL_F[pidx]
                out[rr + dr, cc0 + dc, 3] = 1.0

    # kill sites: bold 7x7 crimson 'x' with 1px cream outline drawn ABOVE deer & overlays; 3+ gets small digit
    if flags.kills:
        kill_sprite = symbols.sprite_rgba(_KILL_X, _SPRITE_MAPS["kill_cross"]).astype(np.float64) / 255.0
        kh, kw = kill_sprite.shape[:2]
        km = kill_sprite[..., 3] > 0
        xs, ys = np.nonzero(layers["kills"] > 0)
        for cx, cy in zip(xs, ys):
            kcount = int(layers["kills"][cx, cy])
            shift = -1 if kcount >= 3 else 0
            r0 = (Hc - 1 - cy) * S + (S - kh) // 2 + shift
            c0 = cx * S + (S - kw) // 2 + shift
            r1, c1 = min(r0 + kh, H), min(c0 + kw, Wp)
            sr0, sc0 = max(0, -r0), max(0, -c0)
            rr0, cc0 = max(0, r0), max(0, c0)
            sub_m = km[sr0:sr0 + (r1 - rr0), sc0:sc0 + (c1 - cc0)]
            sub_rgb = kill_sprite[sr0:sr0 + (r1 - rr0), sc0:sc0 + (c1 - cc0), :3]
            out[rr0:r1, cc0:c1, :3][sub_m] = sub_rgb[sub_m]
            out[rr0:r1, cc0:c1, 3][sub_m] = 1.0
            if kcount >= 3:
                badge = symbols.kill_digit_rgba(str(kcount)).astype(np.float64) / 255.0
                bh, bw = badge.shape[:2]
                bm = badge[..., 3] > 0
                br0 = min((Hc - 1 - cy) * S + S - bh, H - bh)
                bc0 = min(cx * S + S - bw, Wp - bw)
                br0, bc0 = max(0, br0), max(0, bc0)
                out[br0:br0 + bh, bc0:bc0 + bw, :3][bm] = badge[..., :3][bm]
                out[br0:br0 + bh, bc0:bc0 + bw, 3][bm] = 1.0

    rgba = np.clip(np.rint(out * 255), 0, 255).astype(np.uint8)
    # Posterise the translucent overlay to a small palette: it keeps the per-frame PNG tiny and makes the
    # heat-maps read as banded, dithered fields. Opaque pixels (deer, crosses) stay exactly as painted.
    opaque = rgba[..., 3] == 255
    quant = (np.rint(rgba.astype(np.float64) / 16.0) * 16.0).clip(0, 255).astype(np.uint8)
    quant[opaque] = rgba[opaque]
    return quant


_PALETTE_INDEX = {
    "forest": F2, "meadow": M2, "gold": G1, "rock": R2,
    "trail": TRAIL, "trail_edge": TRAIL_EDGE, "trail_light": R4, "hedge": HEDGE,
    "tree_hi": F5, "tree_mid": F3, "tree_lo": F0, "tree_shadow": F0,
    "bush_hi": M3, "bush_mid": F4, "bush_lo": F2,
    "wall": WALL, "wall_shade": TRAIL_EDGE, "roof": ROOF, "roof_hi": ROOF_HI, "roof_lo": WOOD,
    "door": WOOD, "ground": M1, "wood": WOOD, "wood_hi": TRAIL_EDGE,
    "water": WATER, "water_hi": WATER_HI, "water_lo": WATER_LO, "bank": TRAIL,
    "animal": DEER, "animal_shadow": INK, "animal_rump": CREAM,
    "cream": CREAM, "ink": INK,
    "risk": RISK, "threat": THREAT, "visits": VISITS, "kills": KILLS,
}


def dynamic_uri(layers: dict[str, np.ndarray], flags: OverlayFlags) -> str:
    return data_uri(png_bytes(paint_dynamic(layers, flags)))
