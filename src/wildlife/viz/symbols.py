"""Single canonical symbol registry shared by ``terrain.py`` (map raster) and ``web.py`` (map SVG + legend).

Zero Streamlit or Mesa imports: pure NumPy + stdlib. Every map sprite, kill cross, digit, dithered overlay
swatch, and SVG marker/glyph is defined once here so map pixels and legend swatches cannot drift.
"""
from __future__ import annotations

import base64
import struct
import zlib
from functools import lru_cache

import numpy as np

# ------------------------------------------------------------------------------------ shared colours
# Canonical RGB palette (38 indexed colours <= 40). Referenced by terrain.py, map_svg_layer, and legend.
HEX_PALETTE = [
    "#192011",  # 0  F0: forest, near-black shadow
    "#222a18",  # 1  F1: forest, deep cool olive
    "#2c3520",  # 2  F2: forest, dominant dark moss olive
    "#374229",  # 3  F3: forest, mid olive
    "#465134",  # 4  F4: forest, warm olive light
    "#566141",  # 5  F5: forest, sunlit warm moss
    "#6b7451",  # 6  F6: forest, bright sunlit canopy tip
    "#748046",  # 7  M0: meadow, dark
    "#889452",  # 8  M1: meadow, mid
    "#9da860",  # 9  M2: meadow, light
    "#b2bc6f",  # 10 M3: meadow, highlight
    "#b5a64d",  # 11 G0: field, dark gold
    "#c7b858",  # 12 G1: field, gold
    "#d6c765",  # 13 G2: field, light gold
    "#e3d577",  # 14 G3: field, pale gold
    "#9aa74c",  # 15 G4: field, yellow-green
    "#5f6557",  # 16 R0: rock, dark
    "#7b8170",  # 17 R1: rock, mid
    "#9aa08a",  # 18 R2: rock, light
    "#b9bda6",  # 19 R3: rock, pale
    "#d7dac4",  # 20 R4: rock, highlight / trail centre
    "#c2b184",  # 21 TRAIL / pale bank
    "#94825c",  # 22 TRAIL_EDGE / wood highlight / bank
    "#4f7b96",  # 23 WATER, stream blue
    "#9dc0d4",  # 24 WATER_HI, light ripple
    "#385c73",  # 25 WATER_LO, deep blue
    "#8a3b2e",  # 26 ROOF
    "#b2523d",  # 27 ROOF_HI
    "#d9d2ba",  # 28 WALL
    "#4a3a28",  # 29 WOOD / door
    "#c99254",  # 30 DEER warm tan
    "#e0245e",  # 31 RISK overlay
    "#19d3e6",  # 32 THREAT overlay
    "#fff2b0",  # 33 VISITS overlay
    "#d9332b",  # 34 KILL crimson
    "#434f2b",  # 35 HEDGE dark olive
    "#f5eed8",  # 36 CREAM halo / deer rump / kill outline
    "#14100a",  # 37 INK dark outer ring / deer outline
]

F0, F1, F2, F3, F4, F5, F6 = 0, 1, 2, 3, 4, 5, 6
M0, M1, M2, M3 = 7, 8, 9, 10
G0, G1, G2, G3, G4 = 11, 12, 13, 14, 15
R0, R1, R2, R3, R4 = 16, 17, 18, 19, 20
TRAIL, TRAIL_EDGE, WATER, WATER_HI, WATER_LO = 21, 22, 23, 24, 25
ROOF, ROOF_HI, WALL, WOOD, DEER = 26, 27, 28, 29, 30
RISK, THREAT, VISITS = 31, 32, 33
KILLS, HEDGE, CREAM, INK = 34, 35, 36, 37

PALETTE = {
    "forest": [HEX_PALETTE[i] for i in (F0, F1, F2, F3, F4, F5, F6)],
    "meadow": [HEX_PALETTE[i] for i in (M0, M1, M2, M3)],
    "gold": [HEX_PALETTE[i] for i in (G0, G1, G2, G3, G4)],
    "rock": [HEX_PALETTE[i] for i in (R0, R1, R2, R3, R4)],
    "trail": HEX_PALETTE[TRAIL], "trail_edge": HEX_PALETTE[TRAIL_EDGE], "trail_light": HEX_PALETTE[R4],
    "hedge": HEX_PALETTE[HEDGE],
    "tree_hi": HEX_PALETTE[F5], "tree_mid": HEX_PALETTE[F3], "tree_lo": HEX_PALETTE[F0], "tree_shadow": HEX_PALETTE[F0],
    "bush_hi": HEX_PALETTE[M3], "bush_mid": HEX_PALETTE[F4], "bush_lo": HEX_PALETTE[F2],
    "wall": HEX_PALETTE[WALL], "wall_shade": HEX_PALETTE[TRAIL_EDGE], "roof": HEX_PALETTE[ROOF], "roof_hi": HEX_PALETTE[ROOF_HI],
    "roof_lo": HEX_PALETTE[WOOD], "door": HEX_PALETTE[WOOD], "ground": HEX_PALETTE[M1],
    "wood": HEX_PALETTE[WOOD], "wood_hi": HEX_PALETTE[TRAIL_EDGE],
    "water": HEX_PALETTE[WATER], "water_hi": HEX_PALETTE[WATER_HI], "water_lo": HEX_PALETTE[WATER_LO], "bank": HEX_PALETTE[TRAIL],
    "animal": HEX_PALETTE[DEER], "animal_shadow": HEX_PALETTE[INK], "animal_rump": HEX_PALETTE[CREAM],
    "cream": HEX_PALETTE[CREAM], "ink": HEX_PALETTE[INK],
    "risk": HEX_PALETTE[RISK], "threat": HEX_PALETTE[THREAT], "visits": HEX_PALETTE[VISITS], "kills": HEX_PALETTE[KILLS],
}

SVG_COLOURS = {
    "SEARCH": "#e8942a",
    "HUNT": "#d93b2f",
    "FLEE": "#9e5cc2",
    "team": "#3b82b8",
    "target": "#8cc8ef",
    "evidence": "#e8c84a",
    "ring_dark": HEX_PALETTE[INK],
    "ring_cream": HEX_PALETTE[CREAM],
    "kill": HEX_PALETTE[KILLS],
    "series_N": "#3f7a3a",
    "series_P": "#b4553a",
    "series_A": "#3d6f9e",
    "series_poachers": "#c47a24",
    "model_a": "#2f6f9e",
    "model_b": "#c47a24",
}

BAYER_4X4 = np.array([
    [0, 8, 2, 10],
    [12, 4, 14, 6],
    [3, 11, 1, 9],
    [15, 7, 13, 5],
], dtype=float) / 16.0


def _hex_to_rgb(hex_colour: str) -> np.ndarray:
    h = hex_colour.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.uint8)


PAL_RGB = np.stack([_hex_to_rgb(c) for c in HEX_PALETTE])
PAL_FLOAT = PAL_RGB.astype(np.float64) / 255.0

# ------------------------------------------------------------------------------------ canonical raster sprites
# 7 x 5 outlined tan deer (body, raised head, 2 legs, cream rump, antler/ear). Mirrored variant is row reversal.
DEER_R = [
    "....ao.",
    "....oto",
    ".ootto.",
    "orttto.",
    ".o...o.",
]
DEER_L = [row[::-1] for row in DEER_R]

# Bold 7x7 crimson 'x' with a 1 px cream outline (drawn above all layers, readable on all terrains).
KILL_X = [
    "ccc.ccc",
    "ckkckkc",
    "cckkkcc",
    ".ckkkc.",
    "cckkkcc",
    "ckkckkc",
    "ccc.ccc",
]

# Crisp 3x5 pixel digits for cells with 3+ kills (drawn at bottom-right of cell over a 1px cream/ink chip).
DIGITS_3X5 = {
    "0": ["111", "1.1", "1.1", "1.1", "111"],
    "1": [".1.", "11.", ".1.", ".1.", "111"],
    "2": ["111", "..1", "111", "1..", "111"],
    "3": ["111", "..1", "111", "..1", "111"],
    "4": ["1.1", "1.1", "111", "..1", "..1"],
    "5": ["111", "1..", "111", "..1", "111"],
    "6": ["111", "1..", "111", "1.1", "111"],
    "7": ["111", "..1", "..1", "..1", "..1"],
    "8": ["111", "1.1", "111", "1.1", "111"],
    "9": ["111", "1.1", "111", "..1", "111"],
    "+": ["...", ".1.", "111", ".1.", "..."],
}

STATION_TMPL = [
    "..........rr......",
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
    "...ssssssssssss...",
]

COTTAGE_TMPL = [
    "....rrrr....",
    "..rrRRRRrr..",
    ".rRRRRRRRRr.",
    "rrRRRRRRRRRr",
    "llllllllllll",
    ".wwwwwwwwww.",
    ".wwwwddwwww.",
    ".wwwwddwwss.",
    ".ssssssssss.",
]

# 11 x 9 wooden gate with dark outline
GATE_TMPL = [
    "ooo.....ooo",
    "obo.....obo",
    "oboooooooBo",
    "obBbbbbbBbo",
    "oboooooooBo",
    "obBbbbbbBbo",
    "oboooooooBo",
    "obo.....obo",
    "ooo.....ooo",
]

BRIDGE_TMPL = [
    "wwwwwwwwwwww",
    "wTTTTTTTTTTw",
    "WttttttttttW",
    "wTTTTTTTTTTw",
    "WttttttttttW",
    "wwwwwwwwwwww",
]

CONIFER_TMPL = [
    "...h...",
    "..hmm..",
    "..hmm..",
    ".hmmmd.",
    ".hmmmd.",
    "hmmmmmd",
    "..mdd..",
    "...d...",
]

CONIFER_SMALL_TMPL = [
    "..h..",
    ".hmm.",
    ".hmmd",
    "hmmmd",
    "..d..",
]

BUSH_TMPL = [
    ".hhm.",
    "hhmmd",
    "hmmmd",
    ".mdd.",
]

CROWN_TMPL = [
    ".h.",
    "hmd",
    ".d.",
]

SPRITE_MAPS = {
    "deer": {"o": INK, "t": DEER, "r": CREAM, "a": WOOD},
    "kill_cross": {"k": KILLS, "c": CREAM},
    "station": {"r": WOOD, "R": ROOF, "l": ROOF_HI, "w": WALL, "s": TRAIL_EDGE, "d": WOOD},
    "cottage": {"r": F0, "R": WOOD, "l": TRAIL_EDGE, "w": WALL, "s": TRAIL_EDGE, "d": WOOD},
    "gate": {"o": INK, "b": WOOD, "B": TRAIL_EDGE},
    "bridge": {"w": WOOD, "W": TRAIL_EDGE, "T": TRAIL, "t": TRAIL_EDGE},
    "hedge": {"h": M3, "m": HEDGE, "d": F1},
}


def sprite_rgba(template: list[str], colour_map: dict[str, int]) -> np.ndarray:
    """Render a character template + palette index map into an exact (h, w, 4) uint8 RGBA sprite."""
    h, w = len(template), len(template[0])
    out = np.zeros((h, w, 4), dtype=np.uint8)
    for r, row in enumerate(template):
        for c, ch in enumerate(row):
            if ch in colour_map:
                out[r, c, :3] = PAL_RGB[colour_map[ch]]
                out[r, c, 3] = 255
    return out


def kill_digit_rgba(text: str = "3") -> np.ndarray:
    """Render a small kill-count badge (3x5 pixels per char with 1px cream border) as RGBA uint8."""
    chars = list(text)
    cw = 3 * len(chars) + (len(chars) - 1)
    h, w = 7, cw + 2
    out = np.zeros((h, w, 4), dtype=np.uint8)
    # 1px cream backing behind the digit pixels
    mask = np.zeros((h, w), dtype=bool)
    for i, ch in enumerate(chars):
        bmp = DIGITS_3X5.get(ch, DIGITS_3X5["+"])
        x0 = 1 + i * 4
        for r, row in enumerate(bmp):
            for c, px in enumerate(row):
                if px == "1":
                    mask[r + 1, x0 + c] = True
    # 4-connected 1px cream halo (crisp at 1x and leaves neighboring cross pixels readable)
    halo = mask.copy()
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0, r1 = max(0, dr), h + min(0, dr)
        c0, c1 = max(0, dc), w + min(0, dc)
        halo[r0:r1, c0:c1] |= mask[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
    out[halo, :3] = PAL_RGB[CREAM]
    out[halo, 3] = 255
    out[mask, :3] = PAL_RGB[INK]
    out[mask, 3] = 255
    return out


def _png_bytes(arr: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, ch = arr.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), arr.reshape(h, w * ch)], axis=1).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ctype = 2 if ch == 3 else 6
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def swatch_rgba(kind: str) -> np.ndarray:
    """Canonical 1x RGBA pixel array for every raster legend swatch (same pixels as map)."""
    if kind == "deer":
        return sprite_rgba(DEER_R, SPRITE_MAPS["deer"])
    if kind == "kill_cross":
        return sprite_rgba(KILL_X, SPRITE_MAPS["kill_cross"])
    if kind == "kill_digit":
        return kill_digit_rgba("3")
    if kind == "station":
        return sprite_rgba(STATION_TMPL, SPRITE_MAPS["station"])
    if kind == "cottage":
        return sprite_rgba(COTTAGE_TMPL, SPRITE_MAPS["cottage"])
    if kind == "gate":
        return sprite_rgba(GATE_TMPL, SPRITE_MAPS["gate"])
    if kind == "bridge":
        return sprite_rgba(BRIDGE_TMPL, SPRITE_MAPS["bridge"])
    if kind == "hedge":
        # 8x8 olive hedge with bush cluster
        arr = np.zeros((8, 8, 4), dtype=np.uint8)
        arr[2:6, :, :3] = PAL_RGB[HEDGE]
        arr[2:6, :, 3] = 255
        arr[2:5, 2:6, :3] = PAL_RGB[F4]
        bush = sprite_rgba(BUSH_TMPL, SPRITE_MAPS["hedge"])
        m = bush[..., 3] > 0
        arr[1:5, 1:6][m] = bush[m]
        return arr
    if kind == "forest":
        arr = np.zeros((8, 8, 4), dtype=np.uint8)
        patch = np.array([
            [F2, F2, F3, F4, F3, F2, F1, F1],
            [F2, F3, F4, F5, F4, F2, F1, F0],
            [F1, F2, F3, F3, F2, F1, F1, F0],
            [F2, F3, F2, F1, F2, F3, F2, F1],
            [F3, F4, F3, F2, F3, F4, F3, F2],
            [F2, F2, F1, F1, F2, F3, F2, F1],
            [F1, F2, F3, F2, F1, F1, F0, F0],
            [F1, F1, F2, F2, F1, F0, F0, F0],
        ])
        arr[..., :3] = PAL_RGB[patch]
        arr[..., 3] = 255
        return arr
    if kind == "meadow":
        arr = np.zeros((8, 8, 4), dtype=np.uint8)
        patch = np.full((8, 8), M2)
        patch[0:3, 0:4] = M1
        patch[4:7, 4:7] = M3
        patch[2, 5] = M0
        patch[5, 2] = M0
        arr[..., :3] = PAL_RGB[patch]
        arr[..., 3] = 255
        return arr
    if kind == "gold":
        arr = np.zeros((8, 8, 4), dtype=np.uint8)
        patch = np.full((8, 8), G1)
        patch[:, 1::3] = G0
        patch[0:2, :] = HEDGE
        arr[..., :3] = PAL_RGB[patch]
        arr[..., 3] = 255
        return arr
    if kind == "rock":
        arr = np.zeros((8, 8, 4), dtype=np.uint8)
        patch = np.array([
            [R4, R4, R3, R3, R3, R2, R2, R1],
            [R3, R3, R3, R2, R2, R2, R1, R0],
            [R2, R2, R2, R2, R1, R1, R0, R0],
            [R2, R2, R1, R1, R1, R0, R0, R0],
            [R1, R1, R1, R1, R0, R0, F1, F1],
            [R1, R0, R0, R0, F1, F1, F1, F1],
            [R0, R0, F1, F1, F1, F1, F1, F1],
            [R0, F1, F1, F1, F1, F1, F1, F1],
        ])
        arr[..., :3] = PAL_RGB[patch]
        arr[..., 3] = 255
        return arr
    if kind == "water":
        arr = np.zeros((8, 8, 4), dtype=np.uint8)
        patch = np.full((8, 8), WATER)
        patch[0, :] = TRAIL
        patch[7, :] = TRAIL
        patch[1, :] = WATER_LO
        patch[3, 1:5] = WATER_HI
        patch[5, 3:7] = WATER_HI
        arr[..., :3] = PAL_RGB[patch]
        arr[..., 3] = 255
        return arr
    if kind == "trail":
        arr = np.zeros((8, 8, 4), dtype=np.uint8)
        patch = np.full((8, 8), M1)
        patch[2:6, :] = TRAIL_EDGE
        patch[3:5, :] = TRAIL
        patch[3, 1::2] = R4
        arr[..., :3] = PAL_RGB[patch]
        arr[..., 3] = 255
        return arr
    if kind in ("risk", "threat", "visits"):
        idx_map = {"risk": RISK, "threat": THREAT, "visits": VISITS}
        alpha_map = {"risk": 0.64, "threat": 0.62, "visits": 0.55}
        col = PAL_FLOAT[idx_map[kind]]
        # 8x8 ordered Bayer dither ramp across two bands over neutral dark-meadow backdrop
        bg = PAL_FLOAT[M1]
        ramp = np.linspace(0.25, 0.95, 8)[None, :]
        dith = BAYER_4X4[np.arange(8)[:, None] % 4, np.arange(8)[None, :] % 4]
        band = np.clip(np.floor(ramp * 4.0 + dith), 0, 4) / 4.0
        a = alpha_map[kind] * band[..., None]
        rgb = np.clip(np.rint((col * a + bg * (1.0 - a)) * 255.0), 0, 255).astype(np.uint8)
        out = np.empty((8, 8, 4), dtype=np.uint8)
        out[..., :3] = rgb
        out[..., 3] = 255
        return out
    raise KeyError(f"unknown swatch kind: {kind!r}")


@lru_cache(maxsize=32)
def swatch_data_uri(kind: str, scale: int = 2) -> str:
    """2x pixelated PNG data URI for a raster legend swatch, identical to the map sprite pixels."""
    base = swatch_rgba(kind)
    up = np.repeat(np.repeat(base, scale, axis=0), scale, axis=1)
    return "data:image/png;base64," + base64.b64encode(_png_bytes(up)).decode("ascii")


# ------------------------------------------------------------------------------------ canonical SVG markers
def _f(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def poacher_svg_elements(cx: float, cy: float, mode: str, title: str | None = None) -> str:
    """Shared SVG elements for poacher tokens (two-ring outline + fill + SEARCH/HUNT/FLEE glyph).
    Used by both map_svg_layer (cell coords) and legend_html (same local geometry scaled uniformly)."""
    r = 0.68 if mode == "HUNT" else 0.56
    r_cream = r + 0.13
    r_dark = r + 0.23
    title_el = f"<title>{title}</title>" if title else ""
    parts = [
        f'<circle cx="{_f(cx)}" cy="{_f(cy)}" r="{_f(r_dark)}" fill="{SVG_COLOURS["ring_dark"]}"/>',
        f'<circle cx="{_f(cx)}" cy="{_f(cy)}" r="{_f(r_cream)}" fill="{SVG_COLOURS["ring_cream"]}"/>',
        f'<circle cx="{_f(cx)}" cy="{_f(cy)}" r="{_f(r)}" fill="{SVG_COLOURS[mode]}">{title_el}</circle>',
    ]
    if mode == "HUNT":
        # Reticle: circle with 4 ticks (NOT a plus)
        parts.append(f'<circle cx="{_f(cx)}" cy="{_f(cy)}" r="0.22" fill="none" stroke="#fff" stroke-width="0.10"/>')
        parts.append(
            f'<path d="M{_f(cx)},{_f(cy - 0.38)}v0.14M{_f(cx)},{_f(cy + 0.24)}v0.14'
            f'M{_f(cx - 0.38)},{_f(cy)}h0.14M{_f(cx + 0.24)},{_f(cy)}h0.14" '
            f'stroke="#fff" stroke-width="0.10"/>'
        )
    elif mode == "SEARCH":
        # Magnifier
        parts.append(f'<circle cx="{_f(cx - 0.06)}" cy="{_f(cy - 0.06)}" r="0.16" fill="none" stroke="#fff" stroke-width="0.10"/>')
        parts.append(f'<path d="M{_f(cx + 0.07)},{_f(cy + 0.07)}l0.18,0.18" stroke="#fff" stroke-width="0.10"/>')
    else:
        # FLEE: double chevron
        parts.append(
            f'<path d="M{_f(cx - 0.20)},{_f(cy + 0.02)}L{_f(cx)},{_f(cy - 0.20)}L{_f(cx + 0.20)},{_f(cy + 0.02)}'
            f'M{_f(cx - 0.20)},{_f(cy + 0.24)}L{_f(cx)},{_f(cy + 0.02)}L{_f(cx + 0.20)},{_f(cy + 0.24)}" '
            f'fill="none" stroke="#fff" stroke-width="0.10"/>'
        )
    return "".join(parts)


def team_svg_elements(cx: float, cy: float, label: str = "0", title: str | None = None) -> str:
    """Shared SVG elements for ranger team square (dark outer rim + cream inner halo + blue square + digit)."""
    title_el = f"<title>{title}</title>" if title else ""
    return (
        f'<rect x="{_f(cx - 0.74)}" y="{_f(cy - 0.74)}" width="1.48" height="1.48" rx="0.22" fill="{SVG_COLOURS["ring_dark"]}"/>'
        f'<rect x="{_f(cx - 0.66)}" y="{_f(cy - 0.66)}" width="1.32" height="1.32" rx="0.18" fill="{SVG_COLOURS["ring_cream"]}"/>'
        f'<rect x="{_f(cx - 0.56)}" y="{_f(cy - 0.56)}" width="1.12" height="1.12" rx="0.13" fill="{SVG_COLOURS["team"]}">{title_el}</rect>'
        f'<text x="{_f(cx)}" y="{_f(cy + 0.04)}" text-anchor="middle" dominant-baseline="central" '
        f'font-size="0.82" font-weight="700" fill="#fff" font-family="system-ui,sans-serif">{label}</text>'
    )


def target_svg_elements(x1: float, y1: float, x2: float, y2: float, title: str | None = None) -> str:
    """Dashed target line with arrowhead at target + target ring."""
    dx, dy = x2 - x1, y2 - y1
    dist = float(np.hypot(dx, dy)) or 1.0
    ux, uy = dx / dist, dy / dist
    # Stop line/arrow tip at outer edge of target ring (r=0.58)
    tip_x = x2 - ux * 0.58
    tip_y = y2 - uy * 0.58
    back_x = tip_x - ux * 0.34
    back_y = tip_y - uy * 0.34
    px, py = -uy * 0.20, ux * 0.20
    arrow_pts = f"{_f(tip_x)},{_f(tip_y)} {_f(back_x + px)},{_f(back_y + py)} {_f(back_x - px)},{_f(back_y - py)}"
    title_el = f"<title>{title}</title>" if title else ""
    return (
        f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(tip_x)}" y2="{_f(tip_y)}" '
        f'stroke="{SVG_COLOURS["ring_dark"]}" stroke-opacity=".65" stroke-width="0.32"/>'
        f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(tip_x)}" y2="{_f(tip_y)}" '
        f'stroke="{SVG_COLOURS["target"]}" stroke-width="0.17" stroke-dasharray="0.45 0.30"/>'
        f'<polygon points="{arrow_pts}" fill="{SVG_COLOURS["target"]}" stroke="{SVG_COLOURS["ring_dark"]}" stroke-width="0.08"/>'
        f'<circle cx="{_f(x2)}" cy="{_f(y2)}" r="0.58" fill="none" stroke="{SVG_COLOURS["ring_dark"]}" stroke-opacity=".65" stroke-width="0.30"/>'
        f'<circle cx="{_f(x2)}" cy="{_f(y2)}" r="0.58" fill="none" stroke="{SVG_COLOURS["target"]}" stroke-width="0.16">{title_el}</circle>'
    )


def evidence_svg_elements(cx: float, cy: float, title: str | None = None) -> str:
    """Yellow diamond with dark outer ring, cream inner halo, and a 1-px glint."""
    r_d, r_c, r = 0.62, 0.54, 0.45

    def diamond(rad: float) -> str:
        return f"M{_f(cx)},{_f(cy - rad)}L{_f(cx + rad)},{_f(cy)}L{_f(cx)},{_f(cy + rad)}L{_f(cx - rad)},{_f(cy)}Z"

    title_el = f"<title>{title}</title>" if title else ""
    return (
        f'<path d="{diamond(r_d)}" fill="{SVG_COLOURS["ring_dark"]}"/>'
        f'<path d="{diamond(r_c)}" fill="{SVG_COLOURS["ring_cream"]}"/>'
        f'<path d="{diamond(r)}" fill="{SVG_COLOURS["evidence"]}">{title_el}</path>'
        f'<rect x="{_f(cx - 0.12)}" y="{_f(cy - 0.16)}" width="0.12" height="0.12" fill="#fff"/>'
    )


def detection_svg_elements(x: float, y: float, w: float, h: float, title: str | None = None) -> str:
    """Outline-only detection box (no fill, no terrain haze): dark outer casing + dashed cream/white stroke."""
    title_el = f"<title>{title}</title>" if title else ""
    return (
        f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}" fill="none" '
        f'stroke="{SVG_COLOURS["ring_dark"]}" stroke-opacity=".55" stroke-width="0.24"/>'
        f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}" fill="none" '
        f'stroke="{SVG_COLOURS["ring_cream"]}" stroke-width="0.12" stroke-dasharray="0.45 0.30">{title_el}</rect>'
    )


def legend_svg_swatch(kind: str) -> str:
    """SVG swatch built from the EXACT same SVG element builders as the map at a shared viewBox."""
    vb = "0 0 2 2"
    if kind in ("SEARCH", "HUNT", "FLEE"):
        inner = poacher_svg_elements(1.0, 1.0, kind)
    elif kind == "team":
        inner = team_svg_elements(1.0, 1.0, "0")
    elif kind == "target":
        vb = "0 0 3.2 2"
        inner = target_svg_elements(0.25, 1.0, 2.35, 1.0)
    elif kind == "evidence":
        inner = evidence_svg_elements(1.0, 1.0)
    elif kind == "detection":
        vb = "0 0 2.4 2.4"
        inner = detection_svg_elements(0.3, 0.3, 1.8, 1.8)
    else:
        raise KeyError(f"unknown svg swatch kind: {kind!r}")
    return (
        f'<svg width="18" height="18" viewBox="{vb}" xmlns="http://www.w3.org/2000/svg" '
        f'shape-rendering="crispEdges" style="flex:0 0 18px;display:block">{inner}</svg>'
    )
