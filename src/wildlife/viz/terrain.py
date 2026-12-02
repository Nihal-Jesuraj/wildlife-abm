"""Pixel-art rendering of the park (pure NumPy and the standard library: no Solara, no Mesa).

The map is painted as an illustrated aerial valley instead of a plain heat-map:

  * the STATIC terrain (``paint_terrain``) is painted once per park from ``model.habitat`` and cached:
    forested hills where habitat quality is high, a valley floor of irregular golden/green field parcels
    with hedgerows, grey rock outcrops on the high ground, a stream along the southern edge, dirt trails
    from every entry point to the ranger station, a red-roofed station hamlet and wooden entry gates;
  * the DYNAMIC layer (``paint_dynamic``) is a transparent PNG holding the animals (one small sprite per
    animal, up to ``MAX_SPRITES`` per cell) and the optional risk / threat / occupancy / kill overlays.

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

from wildlife.viz import state

SCALE = 9                    # pixels per park cell: a 40 x 40 park is a 360 x 360 picture
MAX_SPRITES = 8              # animals drawn per cell (more animals in a cell just saturate)


def _rgb(hex_colour: str) -> np.ndarray:
    h = hex_colour.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


# Palette taken from the reference landscape: deep conifer greens, meadow, ripe-field golds, grey cliffs,
# a pale dirt trail, a red roof and a blue-grey stream.
PALETTE = {
    "forest": ["#142417", "#1b2f1c", "#243c22", "#2e4a28", "#3a592f"],
    "meadow": ["#5c7f3c", "#6d9145", "#7fa24e", "#91b258"],
    "gold": ["#b99a37", "#cfb049", "#dfc45e", "#ead677"],
    "rock": ["#3f443f", "#4f544d", "#61665d", "#74786d", "#898b7d", "#a3a294", "#c2bfae"],
    "trail": "#b09c6c", "trail_edge": "#7b6a46", "trail_light": "#c9b78b",
    "tree_hi": "#6c9a4c", "tree_mid": "#3e6c36", "tree_lo": "#244222", "tree_shadow": "#101c12",
    "bush_hi": "#9bc255", "bush_mid": "#6f9c3e", "bush_lo": "#3f6a2e",
    "wall": "#ebdfc4", "wall_shade": "#bfae8a", "roof": "#b4392c", "roof_hi": "#d9594a", "roof_lo": "#7b2219",
    "door": "#3a2a1d", "ground": "#bda877",
    "wood": "#6b4a2b", "wood_hi": "#9a7142",
    "water": "#4e7f8a", "water_hi": "#75a7ad", "water_lo": "#315b66", "bank": "#8c8064",
    # dynamic layer
    "animal": "#f6ecc9", "animal_shadow": "#33210f",
    "risk": "#e0245e", "threat": "#19d3e6", "visits": "#fff2b0", "kills": "#2a0505",
}

_P = {k: ([_rgb(c) for c in v] if isinstance(v, list) else _rgb(v)) for k, v in PALETTE.items()}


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
    i1 = np.clip(fl.astype(int) + 1, 0, n - 1)          # both indices clipped separately: constant beyond the ends
    f = np.clip(p - fl, 0.0, 1.0)
    if smooth:
        f = f * f * (3.0 - 2.0 * f)
    shape = [1] * a.ndim
    shape[axis] = n_out
    f = f.reshape(shape)
    return np.take(a, i0, axis=axis) * (1.0 - f) + np.take(a, i1, axis=axis) * f


def _upsample(a: np.ndarray, h: int, w: int, smooth: bool = False) -> np.ndarray:
    return _resample_axis(_resample_axis(a, h, 0, smooth), w, 1, smooth)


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


def _pick(palette: list[np.ndarray], idx: np.ndarray) -> np.ndarray:
    pal = np.stack(palette)
    return pal[np.clip(idx, 0, len(palette) - 1)]


# ------------------------------------------------------------------------------------ sprites
_CONIFER = ["...h...",
            "..hmm..",
            "..hmm..",
            ".hmmmd.",
            ".hmmmd.",
            "hmmmmmd",
            "..mdd..",
            "...d..."]
_CONIFER_SMALL = ["..h..",
                  ".hmm.",
                  ".hmmd",
                  "hmmmd",
                  "..d.."]
_BROAD = [".hhm..",
          "hmmmmd",
          "hmmmmd",
          ".mdd..",
          "..d..."]
_BUSH = [".hhm.",
         "hhmmd",
         "hmmmd",
         ".mdd."]


def _sprite(template: list[str], colours: dict[str, np.ndarray]):
    h, w = len(template), len(template[0])
    mask = np.zeros((h, w), bool)
    rgb = np.zeros((h, w, 3))
    for r, row in enumerate(template):
        for c, ch in enumerate(row):
            if ch in colours:
                mask[r, c] = True
                rgb[r, c] = colours[ch]
    return mask, rgb


def _paste(img: np.ndarray, top: int, left: int, mask: np.ndarray, rgb: np.ndarray) -> None:
    h, w = mask.shape
    r0, c0 = max(top, 0), max(left, 0)
    r1, c1 = min(top + h, img.shape[0]), min(left + w, img.shape[1])
    if r1 <= r0 or c1 <= c0:
        return
    m = mask[r0 - top:r1 - top, c0 - left:c1 - left]
    img[r0:r1, c0:c1][m] = rgb[r0 - top:r1 - top, c0 - left:c1 - left][m]


def _shade(img: np.ndarray, top: int, left: int, mask: np.ndarray, amount: float) -> None:
    h, w = mask.shape
    r0, c0 = max(top, 0), max(left, 0)
    r1, c1 = min(top + h, img.shape[0]), min(left + w, img.shape[1])
    if r1 <= r0 or c1 <= c0:
        return
    m = mask[r0 - top:r1 - top, c0 - left:c1 - left]
    img[r0:r1, c0:c1][m] *= amount


_STATION = ["..........rr......",
            ".........rRRr.....",
            "........rRRRRr....",
            ".....rrrRRRRRRr...",
            "...rrRRRRRRRRRRr..",
            ".rrRRRRRRRRRRRRRRr",
            "rRRRRRRRRRRRRRRRRr",
            ".llllllllllllllll.",
            "..wwwwwwwwwwwwww..",
            "..wwwwddddwwwwww..",
            "..wwwwddddwwwwss..",
            "..wwwwddddwwwwss..",
            "..wwwwwwwwwwwwss..",
            "...ssssssssssss..."]
_COTTAGE = ["....rrrr....",
            "..rrRRRRrr..",
            ".rRRRRRRRRr.",
            "rrRRRRRRRRRr",
            "llllllllllll",
            ".wwwwwwwwww.",
            ".wwwwddwwww.",
            ".wwwwddwwss.",
            ".ssssssssss."]
_GATE = ["bb.....bb",
         "bB.....bB",
         "bBbbbbbBb",
         "bB.....bB",
         "bb.....bb"]
_BRIDGE = ["..wwwwwwwwwwww..",
           "..wWWWWWWWWWWw..",
           "..wWWWWWWWWWWw..",
           "..wwwwwwwwwwww.."]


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
    wob *= 16.0 * np.sin(math.pi * t) ** 0.8                           # zero wobble at both ends
    return x + nx * wob, y + ny * wob


def _stamp_path(mask: np.ndarray, px, py, radius: float, xx, yy) -> None:
    for x0, y0 in zip(px, py):
        c0, c1 = int(max(x0 - radius, 0)), int(min(x0 + radius + 1, mask.shape[1]))
        r0, r1 = int(max(y0 - radius, 0)), int(min(y0 + radius + 1, mask.shape[0]))
        if r1 > r0 and c1 > c0:
            sub = (xx[r0:r1, c0:c1] - x0) ** 2 + (yy[r0:r1, c0:c1] - y0) ** 2 <= radius * radius
            mask[r0:r1, c0:c1] |= sub


def _voronoi(xx, yy, sites):
    """Nearest-site field and distance to the second-nearest site (for hedgerow boundaries)."""
    H, W = xx.shape
    best = np.full((H, W), np.inf, dtype=np.float32)
    second = np.full((H, W), np.inf, dtype=np.float32)
    idx = np.zeros((H, W), dtype=np.int32)
    for i, (sx, sy) in enumerate(sites):
        d = ((xx - sx) ** 2 + (yy - sy) ** 2).astype(np.float32)
        closer = d < best
        second = np.where(closer, best, np.minimum(second, d))
        best = np.where(closer, d, best)
        idx[closer] = i
    return idx, np.sqrt(second) - np.sqrt(best)


_BAYER = np.array([[0, 8, 2, 10],
                   [12, 4, 14, 6],
                   [3, 11, 1, 9],
                   [15, 7, 13, 5]], dtype=float) / 16.0


def _dither(xx, yy):
    return _BAYER[yy % 4, xx % 4]


def paint_terrain(habitat: np.ndarray, station: tuple[int, int], entry_points, seed: int = 0) -> np.ndarray:
    """RGB uint8 picture ``[H*SCALE, W*SCALE, 3]`` (row 0 = top) of the park for this habitat grid."""
    S = SCALE
    hab = state.to_display(np.clip(np.asarray(habitat, float), 0.0, 1.0), top_origin=True)    # [row, col], row 0 = top
    Hc, Wc = hab.shape
    H, W = Hc * S, Wc * S
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 20260131])                          # LOCAL generator: model streams untouched
    yy, xx = np.mgrid[0:H, 0:W]
    dith = _dither(xx, yy)

    hup = _upsample(hab, H, W, smooth=True)
    n_big = _value_noise(rng, H, W, 110, 3)
    n_mid = _value_noise(rng, H, W, 38, 3)
    n_fine = _value_noise(rng, H, W, 11, 2)
    n_micro = rng.random((H, W))

    # --- domain warp: break the radial Gaussian habitat into organic ridges and valleys ----------------
    wx = np.clip((xx + 24 * (n_mid - 0.5) + 10 * (n_fine - 0.5)).astype(int), 0, W - 1)
    wy = np.clip((yy + 24 * (n_big - 0.5) + 10 * (n_fine - 0.5)).astype(int), 0, H - 1)
    hw = hup[wy, wx]

    # --- elevation: high habitat is upland; a soft bowl keeps the middle a valley floor ---------------
    bowl = 1.0 - np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 1.414
    elev = 0.62 * hw + 0.30 * n_big + 0.12 * n_mid + 0.10 * bowl
    gy, gx = np.gradient(elev)
    slope = np.hypot(gx, gy)

    # --- land cover -----------------------------------------------------------------------------------
    forest_d = _smoothstep(0.28, 0.68, hw + 0.16 * (n_mid - 0.5) + 0.06 * (n_fine - 0.5))
    rim = np.minimum(np.minimum(xx, W - 1 - xx), np.minimum(yy, H - 1 - yy)) < 22
    rock_score = 0.52 * elev + 0.30 * n_mid + 0.26 * slope + 0.10 * (n_fine - 0.5)
    rock = ((rock_score > 0.43) & (hw > 0.24) & (elev > 0.36)
            & (hw < 0.70) & (rim | (slope > 0.0055)))
    forest = ((forest_d > 0.44) | (rim & (n_big > 0.44))) & ~rock
    forest_d = np.where(forest, np.maximum(forest_d, 0.52), forest_d)
    field = (~forest) & (~rock) & (hw < 0.50) & (elev < 0.72)
    meadow = (~forest) & (~rock) & (~field)

    img = np.zeros((H, W, 3))

    # --- valley floor: meadow and field base -----------------------------------------------------------
    mead_t = np.clip(0.55 * n_mid + 0.35 * n_fine + 0.10 * dith, 0, 0.999)
    img[meadow] = _pick(_P["meadow"], np.floor(mead_t * len(_P["meadow"])).astype(int))[meadow]
    img[field] = _P["gold"][1]

    # --- irregular field parcels with hedgerows and crop rows -------------------------------------------
    hedge = np.zeros((H, W), bool)
    if field.any():
        gx0, gy0 = np.meshgrid(np.linspace(4, W - 4, 8), np.linspace(4, H - 4, 7))
        sites = np.stack([gx0.ravel(), gy0.ravel()], axis=1)
        sites += rng.uniform(-W / 13, W / 13, sites.shape)
        idx, edge_dist = _voronoi(xx, yy, sites)
        parcels = [rng.integers(0, 6) for _ in sites]
        angles = rng.uniform(0, math.pi, len(sites))
        periods = rng.uniform(4.0, 8.0, len(sites))
        phases = rng.uniform(0, 2 * math.pi, len(sites))
        palettes = [
            [_rgb("#c9a84a"), _rgb("#d8bb5c"), _rgb("#b8933c")],
            [_rgb("#d4b24e"), _rgb("#e2c56a"), _rgb("#c09a3e")],
            [_rgb("#a8b34a"), _rgb("#bcc45e"), _rgb("#8f9c3c")],
            [_rgb("#8fa84a"), _rgb("#a4bb5c"), _rgb("#78913c")],
            [_rgb("#c2a04a"), _rgb("#d2b25c"), _rgb("#a98738")],
            [_rgb("#b5a44a"), _rgb("#c6b45c"), _rgb("#9a8a3a")],
        ]
        for i in range(len(sites)):
            m = field & (idx == i)
            if not m.any():
                continue
            pal = palettes[parcels[i]]
            u = xx * math.cos(angles[i]) + yy * math.sin(angles[i])
            rows = 0.5 + 0.5 * np.sin(2 * math.pi * u / periods[i] + phases[i])
            tone = np.floor((0.46 * rows + 0.54 * n_fine + 0.12 * dith) * 3).astype(int)
            img[m] = _pick(pal, tone)[m]
            speck = m & (n_micro > 0.93)                                         # stubble / soil speckle
            img[speck] = pal[2] * 0.88
        hedge = field & (edge_dist < 1.25)
        img[hedge] = _rgb("#41552b")
        img[hedge & (dith > 0.55)] = _rgb("#556b35")

    # --- meadow texture: grass tufts and wildflowers ----------------------------------------------------
    img[meadow & (n_micro > 0.90) & (n_fine > 0.45)] = _rgb("#4f6f34")
    img[meadow & (n_micro > 0.985)] = _rgb("#e8d36a")
    img[meadow & (n_micro < 0.008)] = _rgb("#f1e8d0")

    # --- rock: faceted cliffs, lit from the upper left ---------------------------------------------------
    if rock.any():
        band = np.floor(np.clip(0.55 * (elev - 0.45) / 0.5 + 0.30 * n_fine + 0.20 * dith, 0, 0.999) * len(_P["rock"])).astype(int)
        img[rock] = _pick(_P["rock"], band)[rock]
        lit = rock & (gx * 0.7 + gy * 0.7 < -0.002)
        img[lit] = _pick(_P["rock"], np.clip(band + 2, 0, len(_P["rock"]) - 1))[lit]
        img[rock & (n_fine < 0.18) & (slope > 0.006)] = _P["rock"][0]
    rock_edge = (rock & ~np.roll(rock, 1, axis=0)) | (rock & ~np.roll(rock, 1, axis=1))
    img[rock_edge & (n_micro > 0.55)] = _P["rock"][2]

    # --- stream along the bottom, with banks and a bridge ------------------------------------------------
    stream_x = np.linspace(-10, W + 10, 300)
    stream_y = (H - 22.0) + 10.0 * np.sin(np.linspace(0, 2.8 * math.pi, 300)) + 3.0 * np.sin(np.linspace(0, 7.5, 300))
    stream_mask = np.zeros((H, W), bool)
    bank_mask = np.zeros((H, W), bool)
    _stamp_path(stream_mask, stream_x, stream_y, 4.4, xx, yy)
    _stamp_path(bank_mask, stream_x, stream_y, 6.8, xx, yy)
    bank_mask &= ~stream_mask
    img[bank_mask] = _P["bank"] * (0.92 + 0.12 * n_fine[bank_mask, None])
    water_t = np.clip(0.45 + 0.35 * n_fine + 0.2 * dith, 0, 0.999)
    img[stream_mask] = _pick([_P["water_lo"], _P["water"], _P["water_hi"]], np.floor(water_t * 3).astype(int))[stream_mask]
    img[stream_mask & (n_micro > 0.90)] = _P["water_hi"]

    # --- trails: entry points -> station -----------------------------------------------------------------
    def to_px(cx: float, cy: float) -> tuple[float, float]:
        return (cx + 0.5) * S, (Hc - 1 - cy + 0.5) * S

    sx, sy = to_px(*station)
    trail_mask = np.zeros((H, W), bool)
    edge_mask = np.zeros((H, W), bool)
    center_mask = np.zeros((H, W), bool)
    for ex, ey in entry_points:
        px, py = _trail_points(rng, to_px(ex, ey), (sx, sy))
        _stamp_path(edge_mask, px, py, 2.4, xx, yy)
        _stamp_path(trail_mask, px, py, 1.6, xx, yy)
        _stamp_path(center_mask, px, py, 0.7, xx, yy)
    img[edge_mask] = _P["trail_edge"]
    img[trail_mask] = _P["trail"]
    img[center_mask] = _P["trail_light"]
    img[trail_mask & ~center_mask & (((xx + yy) % 5) == 0)] = _P["trail_edge"] * 0.92
    img[edge_mask & (n_micro > 0.90)] = _P["rock"][3]

    # --- forest canopy: layered conifers on a mottled base ------------------------------------------------
    for_t = np.clip(0.55 * forest_d + 0.30 * n_fine + 0.15 * dith, 0, 0.999)
    img[forest] = _pick(_P["forest"], np.floor(for_t * len(_P["forest"])).astype(int))[forest]

    cons_mask, cons_rgb = _sprite(_CONIFER, {"h": _P["tree_hi"], "m": _P["tree_mid"], "d": _P["tree_lo"]})
    small_mask, small_rgb = _sprite(_CONIFER_SMALL, {"h": _P["tree_hi"], "m": _P["tree_mid"], "d": _P["tree_lo"]})
    broad_mask, broad_rgb = _sprite(_BROAD, {"h": _P["bush_hi"], "m": _P["bush_mid"], "d": _P["bush_lo"]})
    bush_mask, bush_rgb = _sprite(_BUSH, {"h": _P["bush_hi"], "m": _P["bush_mid"], "d": _P["bush_lo"]})

    keep_clear = trail_mask | edge_mask | stream_mask | bank_mask
    trees: list[tuple[int, str, int, int]] = []
    step = 4
    for gy0 in range(0, H, step):
        for gx0 in range(0, W, step):
            jy, jx = rng.integers(0, step), rng.integers(0, step)
            py, px = min(gy0 + jy, H - 1), min(gx0 + jx, W - 1)
            if keep_clear[py, px]:
                continue
            fd = forest_d[py, px]
            if forest[py, px]:
                if rng.random() < 0.35 + 0.60 * fd:
                    trees.append((py, "c", py, px))
            elif meadow[py, px]:
                if rng.random() < 0.025 + 0.05 * fd:
                    trees.append((py, "b", py, px))
            elif field[py, px]:
                if rng.random() < 0.008:
                    trees.append((py, "b", py, px))
    for _ in range(150):                                                   # hedgerow and stream-bank trees
        py, px = rng.integers(0, H), rng.integers(0, W)
        if (hedge[py, px] or (bank_mask[py, px] and n_micro[py, px] > 0.72)) and not keep_clear[py, px]:
            trees.append((py, "b", py, px))
    trees.sort()
    for _, kind, py, px in trees:
        if kind == "c":
            if rng.random() < 0.55:
                _shade(img, py - 7, px - 3 + 2, cons_mask, 0.70)
                _paste(img, py - 7, px - 3, cons_mask, cons_rgb)
            else:
                _shade(img, py - 5, px - 2 + 2, small_mask, 0.72)
                _paste(img, py - 5, px - 2, small_mask, small_rgb)
        else:
            if rng.random() < 0.5:
                _shade(img, py - 5, px - 2 + 2, broad_mask, 0.76)
                _paste(img, py - 5, px - 2, broad_mask, broad_rgb)
            else:
                _shade(img, py - 4, px - 2 + 2, bush_mask, 0.78)
                _paste(img, py - 4, px - 2, bush_mask, bush_rgb)

    # --- station hamlet: main red-roofed station plus two cottages ----------------------------------------
    def draw_house(template, colours, cx, cy):
        m, rgb = _sprite(template, colours)
        h, w = m.shape
        _shade(img, int(cy) - h // 2 + 3, int(cx) - w // 2 + 3, m, 0.58)
        _paste(img, int(cy) - h // 2, int(cx) - w // 2, m, rgb)

    cols = {"r": _P["roof_lo"], "R": _P["roof"], "l": _P["roof_hi"], "w": _P["wall"],
            "s": _P["wall_shade"], "d": _P["door"]}
    draw_house(_STATION, cols, sx, sy)
    dark_cols = {"r": _rgb("#2e2a22"), "R": _rgb("#4a3a2a"), "l": _rgb("#6a5238"),
                 "w": _P["wall"], "s": _P["wall_shade"], "d": _P["door"]}
    for cx_cell, cy_cell in ((17, 22), (23, 18), (22, 23)):
        cx, cy = to_px(cx_cell, cy_cell)
        draw_house(_COTTAGE, dark_cols, cx, cy)
    fx0, fx1 = int(sx) - 22, int(sx) + 22
    fy0, fy1 = int(sy) - 18, int(sy) + 18
    for x in range(max(fx0, 0), min(fx1, W), 3):
        if 0 <= fy0 < H:
            img[fy0, x] = _P["wood"]
        if 0 <= fy1 < H:
            img[fy1, x] = _P["wood"]
    for y in range(max(fy0, 0), min(fy1, H), 3):
        if 0 <= fx0 < W:
            img[y, fx0] = _P["wood"]
        if 0 <= fx1 < W:
            img[y, fx1] = _P["wood"]

    # --- gates and the bridge at the bottom gate ----------------------------------------------------------
    g_mask, g_rgb = _sprite(_GATE, {"b": _P["wood"], "B": _P["wood_hi"]})
    gh, gw = g_mask.shape
    for ex, ey in entry_points:
        px, py = to_px(ex, ey)
        _paste(img, int(py) - gh // 2, int(px) - gw // 2, g_mask, g_rgb)
    b_mask, b_rgb = _sprite(_BRIDGE, {"w": _P["wood"], "W": _P["wood_hi"]})
    bh, bw = b_mask.shape
    bx, by = to_px(*entry_points[0])
    _paste(img, int(by) - bh // 2, int(bx) - bw // 2, b_mask, b_rgb)

    # --- global light and a soft vignette ------------------------------------------------------------------
    light = 1.0 + 0.16 * (gx * 0.72 + gy * 0.72)
    img *= np.clip(light, 0.82, 1.18)[..., None]
    edge = np.minimum(np.minimum(xx, W - 1 - xx), np.minimum(yy, H - 1 - yy))
    img *= (0.90 + 0.10 * np.clip(edge / 24.0, 0, 1))[..., None]
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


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
        out[..., k, 0] = np.floor(_hash2(ix, iy, 11 + 2 * k) * (SCALE - 3)).astype(np.int64)
        out[..., k, 1] = np.floor(_hash2(ix, iy, 12 + 2 * k) * (SCALE - 4)).astype(np.int64)
    return out


def _overlay_field(values: np.ndarray, h: int, w: int, *, log: bool = False, power: float = 1.4) -> np.ndarray:
    """Cell-resolution values -> smooth pixel-resolution 0..1 field."""
    v = state.to_display(np.asarray(values, dtype=float), top_origin=True)   # [x, y] -> [row, col], row 0 = top
    if log:
        v = np.log1p(np.maximum(v, 0.0))
    top = float(v.max()) if v.size else 0.0
    if top <= 0:
        return np.zeros((h, w))
    v = v / top
    v = _upsample(v, h, w, smooth=True)
    return np.clip(1.0 - np.exp(-power * v), 0.0, 1.0)


def _contour(field: np.ndarray, levels: int = 4) -> np.ndarray:
    """1-pixel contour lines where a quantised field changes value."""
    q = np.floor(field * levels).astype(np.int16)
    edge = np.zeros(field.shape, bool)
    edge[1:, :] |= q[1:, :] != q[:-1, :]
    edge[:, 1:] |= q[:, 1:] != q[:, :-1]
    return edge & (field > 0.08)


def paint_dynamic(layers: dict[str, np.ndarray], flags: OverlayFlags) -> np.ndarray:
    """Transparent RGBA picture ``[H*SCALE, W*SCALE, 4]`` (row 0 = top): overlays, then one sprite per animal."""
    S = SCALE
    W, Hc = layers["habitat"].shape
    H, Wp = Hc * S, W * S
    out = np.zeros((H, Wp, 4), dtype=np.float64)

    def c(name: str) -> np.ndarray:
        return _P[name] / 255.0

    def add(colour: np.ndarray, alpha: np.ndarray) -> None:
        nonlocal out
        a = np.clip(alpha, 0.0, 1.0)[..., None]
        src = np.concatenate([np.broadcast_to(colour, (H, Wp, 3)), a], axis=-1)
        out[..., :3] = src[..., :3] * a + out[..., :3] * (1.0 - a)
        out[..., 3:] = a + out[..., 3:] * (1.0 - a)

    if flags.visits:
        f = _overlay_field(layers["visits"], H, Wp, log=True, power=1.1)
        add(c("visits"), 0.55 * f)
        out[..., 3] = np.maximum(out[..., 3], 0.30 * _contour(f) * (f > 0))
    if flags.threat:
        f = _overlay_field(layers["threat"], H, Wp, power=1.5)
        add(c("threat"), 0.62 * f)
    if flags.risk:
        f = _overlay_field(layers["risk"], H, Wp, power=1.5)
        add(c("risk"), 0.64 * f)
        out[..., 3] = np.maximum(out[..., 3], 0.34 * _contour(f) * (f > 0.05))
    if flags.kills:
        kills = layers["kills"]
        f = _overlay_field(kills, H, Wp, log=False, power=1.0)
        add(c("kills"), 0.38 * f)
        # small dark crosses on kill cells, so a kill site reads as a site rather than a black block
        xs, ys = np.nonzero(kills > 0)                     # layers are [x, y]: axis 0 is x
        for cx, cy in zip(xs, ys):
            px = int((cx + 0.5) * S)
            py = int((Hc - 1 - cy + 0.5) * S)
            for dr, dc in ((-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0), (0, -2), (0, -1), (0, 1), (0, 2)):
                r, cc = py + dr, px + dc
                if 0 <= r < H and 0 <= cc < Wp:
                    out[r, cc, :3] = c("kills")
                    out[r, cc, 3] = 1.0

    # --- animals: a warm three-pixel body with a dark shadow ------------------------------------------
    animals = layers["animals"]
    offs = _sprite_offsets(W, Hc)
    body, shadow = c("animal"), c("animal_shadow")
    xs_all, ys_all = np.nonzero(animals > 0)
    counts = animals[xs_all, ys_all]
    for k in range(MAX_SPRITES):
        sel = counts > k
        if not sel.any():
            break
        xs, ys = xs_all[sel], ys_all[sel]
        col = xs * S + offs[xs, ys, k, 0]
        row = (Hc - 1 - ys) * S + offs[xs, ys, k, 1]
        for dr, dc, colour in ((0, 1, body), (1, 0, body), (1, 1, body), (1, 2, body), (2, 0, body), (2, 2, body),
                               (2, 1, shadow), (0, 0, shadow)):
            out[row + dr, col + dc, :3] = colour
            out[row + dr, col + dc, 3] = 1.0

    rgba = np.clip(np.rint(out * 255), 0, 255).astype(np.uint8)
    # Posterise the translucent overlay to a small palette: it keeps the per-frame PNG tiny and gives the
    # soft heat-maps a pixel-art texture. Fully opaque pixels (animals, crosses, strong overlay cores) stay
    # exactly as painted.
    opaque = rgba[..., 3] == 255
    quant = (np.rint(rgba.astype(np.float64) / 12.0) * 12.0).clip(0, 255).astype(np.uint8)
    quant[opaque] = rgba[opaque]
    return quant


def dynamic_uri(layers: dict[str, np.ndarray], flags: OverlayFlags) -> str:
    return data_uri(png_bytes(paint_dynamic(layers, flags)))
