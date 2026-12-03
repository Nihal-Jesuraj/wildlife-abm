"""Live visualisation of ParkModel as a Streamlit app.

    pip install -e ".[viz]"
    streamlit run src/wildlife/viz/web.py

The app only OBSERVES the model: it calls ``model.step()`` and every number drawn here comes from
``wildlife.viz.state``. This module (with ``compare.py``) is the only place that imports Streamlit.
"""
from __future__ import annotations

import hashlib
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

try:                                   # normal case: `pip install -e .`
    import wildlife  # noqa: F401
except ImportError:                    # source checkout without installing: src/ is two levels up
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from wildlife import ParkModel
from wildlife.params import POLICIES, Params
from wildlife.runner import build_params
from wildlife.viz import state, symbols, terrain
from wildlife.viz.terrain import PALETTE, OverlayFlags

REPO_ROOT = Path(__file__).resolve().parents[3]
CALIBRATED_JSON = REPO_ROOT / "experiments" / "calibrated_params.json"

APP_TITLE = "Wildlife Conservation using MESA Agents"
LIVE_INTERVAL_S = 0.22         # Streamlit fragment timer: ~4.5 frames/s while playing
MAP_PX = terrain.SCALE * 40    # 1:1 standard size (360 px); Large = 2 * MAP_PX (720 px)
MAP_SIZES = {"Standard (360 px)": MAP_PX, "Large (720 px)": MAP_PX * 2}
CELL_MAX_PX = 430              # maximum height of the counters / series cards: nothing grows past a 720 px window

POLICY_NAMES = {
    "ran": "Random Patrol (ran)",
    "fix": "Fixed Perimeter Route (fix)",
    "hot": "Hotspot Greedy (hot)",
    "ada": "Adaptive Softmax (ada)",
}

SCENARIO_PRESETS = {
    "Calibrated Baseline": None,
    "Poaching Surge": {"p_arrival": 0.12, "max_poachers": 8, "n_teams": 2},
    "Memoryless Poachers": {"learning": False, "policy": "hot"},
    "Scarce Patrols": {"n_teams": 1, "p_detect": 0.35},
}


def policy_label(code: str) -> str:
    return POLICY_NAMES.get(str(code), str(code))


# ------------------------------------------------------------------------------------ colours / legend
COLOURS = dict(symbols.SVG_COLOURS)

MAP_THEME = {
    "forest": PALETTE.get("forest", "#3f6b3a"),
    "meadow": PALETTE.get("meadow", "#5c8a4c"),
    "gold": PALETTE.get("gold", "#b98a2e"),
    "cream": PALETTE.get("cream", "#f5eed8"),
    "risk": PALETTE["risk"],
    "threat": PALETTE["threat"],
    "visits": PALETTE["visits"],
    "kills": PALETTE["kills"],
}

LEGEND_GROUPS = (
    ("Habitat", (
        ("raster", "forest", "forest: high habitat quality", None),
        ("raster", "meadow", "meadow: medium habitat", None),
        ("raster", "gold", "open fields: poor habitat", None),
    )),
    ("Scenery", (
        ("raster", "rock", "rock outcrops: scenery only", None),
        ("raster", "trail", "dirt trails: scenery only", None),
        ("raster", "water", "stream: scenery only; does not affect movement", None),
        ("raster", "bridge", "wooden bridge: scenery only", None),
        ("raster", "cottage", "cottages: scenery only", None),
        ("raster", "hedge", "hedgerows: scenery only", None),
    )),
    ("Animals and people", (
        ("raster", "deer", "deer herd", None),
        ("svg", "SEARCH", "poacher: SEARCH", None),
        ("svg", "HUNT", "poacher: HUNT", None),
        ("svg", "FLEE", "poacher: FLEE", None),
        ("svg", "team", "ranger team", None),
        ("svg", "target", "target line and ring", None),
    )),
    ("Places", (
        ("raster", "station", "ranger station", None),
        ("raster", "gate", "entry gate", None),
    )),
    ("Marks", (
        ("svg", "evidence", "evidence item", None),
        ("raster", "kill_cross", "kill site cross (switch)", "kills"),
        ("raster", "kill_digit", "kill count (3+ kills)", "kills"),
        ("svg", "detection", "detection region (switch)", "detection"),
    )),
    ("Overlays", (
        ("raster", "risk", "risk map R (switch)", "risk"),
        ("raster", "threat", "threat map T (switch)", "threat"),
        ("raster", "visits", "team occupancy (switch)", "visits"),
    )),
)
LEGEND = tuple(item for _, items in LEGEND_GROUPS for item in items)

OVERLAY_KEYS = ("risk", "threat", "detection", "visits", "kills")
OVERLAY_LABELS = {"risk": "risk R", "threat": "threat T", "detection": "detection",
                  "visits": "occupancy", "kills": "kill sites"}
OVERLAY_DOTS = {
    "risk": PALETTE["risk"],
    "threat": PALETTE["threat"],
    "detection": PALETTE["cream"],
    "visits": PALETTE["visits"],
    "kills": PALETTE["kills"],
}


# ------------------------------------------------------------------------------------ map: SVG marker layer
def _f(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def map_svg_layer(snap: state.Snapshot, flags: OverlayFlags,
                  trails: dict[int, list[tuple[int, int]]] | None = None,
                  extra_svg: str = "") -> str:
    """Markers and lines in cell units: viewBox is (0, 0, W, H), park cell (x, y) is centred on
    (x + 0.5, H - y - 0.5), so the lower-left origin of the park is the lower-left of the picture."""
    W, H = snap.width, snap.height

    def px(x):
        return x + 0.5

    def py(y):
        return H - y - 0.5

    out: list[str] = []
    if extra_svg:
        out.append(extra_svg)
    sx, sy = snap.station
    out.append(f'<rect x="{_f(px(sx) - 1.1)}" y="{_f(py(sy) - 0.9)}" width="2.2" height="1.8" fill="transparent">'
               f'<title>ranger station ({sx}, {sy})</title></rect>')
    for (ex, ey) in snap.entry_points:
        out.append(f'<rect x="{_f(px(ex) - 0.6)}" y="{_f(py(ey) - 0.5)}" width="1.2" height="1" fill="transparent">'
                   f'<title>entry gate ({ex}, {ey})</title></rect>')
    if flags.detection:
        for (x0, y0, x1, y1) in snap.detection_boxes:
            out.append(symbols.detection_svg_elements(
                x0 + 0.5, H - y1 - 0.5, x1 - x0, y1 - y0,
                title="detection region (d∞ ≤ r_detect)",
            ))
    if trails:
        for tidx, path in sorted(trails.items()):
            if len(path) >= 2:
                pts = " ".join(f"{_f(px(tx))},{_f(py(ty))}" for tx, ty in path)
                out.append(
                    f'<polyline points="{pts}" fill="none" stroke="{COLOURS["team"]}" stroke-width="0.28" '
                    f'stroke-opacity="0.72" stroke-dasharray="0.55 0.35" stroke-linecap="round" '
                    f'stroke-linejoin="round"><title>team {tidx} recent path</title></polyline>'
                )
    for (ex, ey) in snap.evidence:
        out.append(symbols.evidence_svg_elements(px(ex), py(ey), title=f"evidence ({ex}, {ey})"))
    for t in snap.teams:
        if t.target is not None and (t.target[0], t.target[1]) != (t.x, t.y):
            out.append(symbols.target_svg_elements(
                px(t.x), py(t.y), px(t.target[0]), py(t.target[1]),
                title=f"team {t.index} target {t.target}",
            ))
    for pm in snap.poachers:
        out.append(symbols.poacher_svg_elements(
            px(pm.x), py(pm.y), pm.mode,
            title=f"poacher {pm.uid}: {pm.mode}, kills this trip {pm.kills}, cell ({pm.x}, {pm.y})",
        ))
    for t in snap.teams:
        tgt = "none yet" if t.target is None else f"({t.target[0]}, {t.target[1]})"
        out.append(symbols.team_svg_elements(
            px(t.x), py(t.y), str(t.index),
            title=f"team {t.index} at ({t.x}, {t.y}), target {tgt}",
        ))
    return (f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" shape-rendering="crispEdges" '
            f'style="position:absolute;inset:0;width:100%;height:100%">' + "".join(out) + "</svg>")


@lru_cache(maxsize=8)
def _terrain_html(uri: str) -> str:
    return (f'<img alt="" src="{uri}" style="position:absolute;inset:0;width:100%;height:100%;'
            f'image-rendering:pixelated;display:block"/>')


def terrain_class(uri: str) -> str:
    return "wlf-t-" + hashlib.blake2b(uri.encode("ascii"), digest_size=6).hexdigest()


def terrain_style(uri: str, cls: str | None = None) -> str:
    cls = cls or terrain_class(uri)
    return (f"<style>.{cls}{{background-image:url('{uri}');background-size:100% 100%;"
            f"background-repeat:no-repeat;image-rendering:pixelated}}</style>")


def render_dynamic_html(snap: state.Snapshot, flags: OverlayFlags,
                        trails: dict[int, list[tuple[int, int]]] | None = None,
                        extra_svg: str = "") -> str:
    uri = terrain.dynamic_uri(snap.layers, flags)
    return (f'<img class="wlf-dyn" alt="park map" title="" src="{uri}" style="position:absolute;inset:0;width:100%;height:100%;'
            f'object-fit:fill;image-rendering:pixelated;display:block"/>'
            + map_svg_layer(snap, flags, trails=trails, extra_svg=extra_svg))


def map_html(model, flags: OverlayFlags, title: str | None = None, size_px: int = MAP_PX,
             terrain_cls: str | None = None,
             trails: dict[int, list[tuple[int, int]]] | None = None,
             extra_svg: str = "") -> str:
    p = model.params
    uri = terrain.terrain_uri(model.habitat, p.station, p.entry_points, getattr(model, "seed", 0))
    cls = terrain_cls or terrain_class(uri)
    header = title or _map_header(model)
    dim = f"min({size_px}px, 100%, calc(100vh - 220px))" if size_px >= 720 else f"min({size_px}px, 100%)"
    return (f'<div class="wlf-mapcard" title="" style="width:{dim};max-width:100%">'
            f'{header}'
            f'<div class="wlf-map {cls}" title="" style="width:100%;aspect-ratio:1/1">'
            f'{render_dynamic_html(state.snapshot(model), flags, trails=trails, extra_svg=extra_svg)}</div></div>')


# ------------------------------------------------------------------------------------ legend / counters
def _legend_swatch_html(kind_type: str, kind_key: str) -> str:
    if kind_type == "raster":
        uri = symbols.swatch_data_uri(kind_key, scale=2)
        rgba = symbols.swatch_rgba(kind_key)
        h, w = rgba.shape[:2]
        return (f'<span class="wlf-swbox">'
                f'<img alt="{kind_key}" title="" src="{uri}" width="{w * 2}" height="{h * 2}" '
                f'style="max-width:20px;max-height:18px;width:auto;height:auto;image-rendering:pixelated;display:block"/>'
                f'</span>')
    return f'<span class="wlf-swbox">{symbols.legend_svg_swatch(kind_key)}</span>'


def legend_html(flags: OverlayFlags | None = None, compact: bool = False) -> str:
    groups_html = []
    for heading, items in LEGEND_GROUPS:
        item_bits = []
        for kind_type, kind_key, label, ov_key in items:
            off = (flags is not None and ov_key is not None and not bool(getattr(flags, ov_key, True)))
            cls = "wlf-leg wlf-leg-off" if off else "wlf-leg"
            item_bits.append(f'<span class="{cls}">{_legend_swatch_html(kind_type, kind_key)}<span>{label}</span></span>')
        groups_html.append(
            f'<div class="wlf-leg-group">'
            f'<div class="wlf-leg-head">{heading}</div>'
            f'<div class="wlf-leg-items">{"".join(item_bits)}</div>'
            f'</div>'
        )
    wrap_cls = "wlf-legend wlf-legend-compact" if compact else "wlf-legend"
    return f'<div class="{wrap_cls}" title="">{"".join(groups_html)}</div>'


def _activity_html(snap: state.Snapshot, hist: state.History | None = None) -> str:
    animals = snap.layers["animals"]
    occupied = int((animals > 0).sum())
    visited = int((snap.layers["visits"] > 0).sum())
    cells = snap.width * snap.height
    modes = {m: sum(pm.mode == m for pm in snap.poachers) for m in ("SEARCH", "HUNT", "FLEE")}
    mode_bits = "".join(
        f'<span class="wlf-mode"><i style="background:{COLOURS[m]}"></i>{m.title()} <b>{n}</b></span>'
        for m, n in modes.items())

    if hist is not None and len(hist):
        nz = np.nonzero(hist.kills_t > 0)[0]
        last_kill = f"tick {int(hist.ticks[nz[-1]])}" if len(nz) else "none yet"
        recent_50 = int(hist.kills_t[-50:].sum())
    else:
        last_kill = "none yet"
        recent_50 = 0

    def stat(label, value, sub, accent, val_style=""):
        v_css = f' style="{val_style}"' if val_style else ""
        return (f'<div class="wlf-stat-col">'
                f'<div class="wlf-stat-label"><i class="wlf-dot" style="background:{accent}"></i>{label}</div>'
                f'<div class="wlf-stat-value"{v_css}>{value}</div>'
                f'<div class="wlf-stat-sub">{sub}</div></div>')

    return (
        '<div class="wlf-activity">'
        f'<div class="wlf-act-head"><span>Spatial Coverage &amp; Poacher States</span><span class="wlf-sub">{mode_bits}</span></div>'
        '<div class="wlf-stat-row">'
        + stat("occupied cells", occupied, f"{100.0 * occupied / cells:.0f}% of the park", COLOURS["series_N"])
        + stat("team coverage", visited, "cells visited", COLOURS["team"])
        + stat("evidence", len(snap.evidence), "items on the map", COLOURS["evidence"])
        + stat("last kill", last_kill, f"{recent_50} kills in last 50 ticks", COLOURS["kill"],
               val_style=f"color:{COLOURS['kill']};font-size:13.5px")
        + '</div></div>'
    )


def render_counters_html(c: state.Counters, params: Params, seed: int,
                         snap: state.Snapshot | None = None,
                         hist: state.History | None = None) -> str:
    done = c.tick >= c.horizon
    phase_col = "#7b7464" if c.phase == state.BURN_IN else MAP_THEME["forest"]
    phase_title = "Burn-In Phase" if c.phase == state.BURN_IN else "Evaluation Phase"
    pct = 100.0 * min(c.tick, c.horizon) / c.horizon

    def tile(label, sym, value, colour):
        badge = f' <span class="wlf-sym">{sym}</span>' if sym else ""
        return (f'<div class="wlf-kpi" style="border-top-color:{colour}">'
                f'<div class="wlf-kpi-label">{label}{badge}</div>'
                f'<div class="wlf-kpi-value">{value}</div></div>')

    tiles = "".join([
        tile("Animals", "N", c.n_animals, COLOURS["series_N"]),
        tile("Cumulative Kills", "P", c.kills, COLOURS["series_P"]),
        tile("Poacher Arrests", "A", c.arrests, COLOURS["series_A"]),
        tile("Active Poachers", "", c.n_poachers, COLOURS["series_poachers"]),
        tile("Detections", "", c.detections, PALETTE["threat"]),
    ])
    state_note = (f'<span class="wlf-note-strong">finished at tick {c.horizon} — press Reset</span>' if done else "")
    learn_cls = "wlf-tag wlf-tag-forest" if params.learning else "wlf-tag"
    return (
        f'<div>'
        f'<div class="wlf-head"><div>'
        f'<span class="wlf-title">Simulation Telemetry</span> <span class="wlf-sub">Tick {c.tick} / {c.horizon} · {phase_title}</span>'
        f'</div><span class="wlf-pill" style="background:{phase_col}">{c.phase}</span>{state_note}</div>'
        f'<div class="wlf-progress"><div style="width:{pct:.1f}%;background:{phase_col}"></div></div>'
        f'<div class="wlf-sub" style="margin:0 0 6px">Burn-in: ticks 1–{c.burn_in} (animals only) · Evaluation: ticks {c.burn_in + 1}–{c.horizon}</div>'
        f'<div class="wlf-kpis">{tiles}</div>'
        f'<div class="wlf-tags">'
        f'<span class="wlf-tag wlf-tag-forest">policy <b>{policy_label(params.policy)}</b></span>'
        f'<span class="{learn_cls}">learning <b>{"ON" if params.learning else "OFF"}</b></span>'
        f'<span class="wlf-tag"><b>{params.n_teams}</b> teams</span>'
        f'<span class="wlf-tag">seed <b>{seed}</b></span>'
        f'<span class="wlf-tag">p_detect <b>{params.p_detect:g}</b></span>'
        f'<span class="wlf-tag">p_arrival <b>{params.p_arrival:g}</b></span>'
        f'<span class="wlf-tag">max poachers <b>{params.max_poachers}</b></span>'
        f'<span class="wlf-tag">tau <b>{params.tau:g}</b></span></div>'
        + (_activity_html(snap, hist) if snap is not None else "")
        + '<div class="wlf-note" style="margin-top:8px"><b>N</b> animals · <b>P</b> kills · <b>A</b> arrests · <b>R/T</b> risk &amp; threat. Sidebar edits apply on <b>Reset</b>.</div></div>'
    )


def render_inspector_html(snap: state.Snapshot, mode: str, cell_xy: tuple[int, int],
                          agent_key: str | None = None) -> str:
    """Compact telemetry readout for a selected cell or active agent."""
    W, H = snap.width, snap.height
    cx, cy = min(max(int(cell_xy[0]), 0), W - 1), min(max(int(cell_xy[1]), 0), H - 1)
    agent_line = ""

    if mode == "Active agent" and agent_key:
        if agent_key.startswith("team:"):
            idx = int(agent_key.split(":", 1)[1])
            match = [t for t in snap.teams if t.index == idx]
            if match:
                t = match[0]
                cx, cy = t.x, t.y
                tgt = f"({t.target[0]}, {t.target[1]})" if t.target is not None else "selecting..."
                agent_line = (
                    f'<div class="wlf-insp-agent"><i class="wlf-dot" style="background:{COLOURS["team"]}"></i>'
                    f'<b>Ranger Team {t.index}</b> · Cell <code>({t.x}, {t.y})</code> · Target <code>{tgt}</code></div>'
                )
        elif agent_key.startswith("poacher:"):
            uid = int(agent_key.split(":", 1)[1])
            match = [p for p in snap.poachers if p.uid == uid]
            if match:
                pm = match[0]
                cx, cy = pm.x, pm.y
                col = COLOURS.get(pm.mode, "#2c2a21")
                agent_line = (
                    f'<div class="wlf-insp-agent"><i class="wlf-dot" style="background:{col}"></i>'
                    f'<b>Poacher #{pm.uid}</b> · State <b style="color:{col}">{pm.mode}</b> · '
                    f'Trip kills <b>{pm.kills}</b> · Cell <code>({pm.x}, {pm.y})</code></div>'
                )

    hab = float(snap.layers["habitat"][cx, cy])
    land = "Forest (high)" if hab >= 0.65 else ("Meadow (medium)" if hab >= 0.35 else "Open field (low)")
    n_ani = int(snap.layers["animals"][cx, cy])
    r_val = float(snap.layers["risk"][cx, cy])
    t_val = float(snap.layers["threat"][cx, cy])
    v_val = int(snap.layers["visits"][cx, cy])
    k_val = int(snap.layers["kills"][cx, cy])

    def box(lbl, val, sub, accent):
        return (f'<div class="wlf-stat-col">'
                f'<div class="wlf-stat-label"><i class="wlf-dot" style="background:{accent}"></i>{lbl}</div>'
                f'<div class="wlf-stat-value" style="font-size:15px">{val}</div>'
                f'<div class="wlf-stat-sub">{sub}</div></div>')

    return (
        f'<div class="wlf-inspector">'
        f'<div class="wlf-head" style="margin-bottom:5px"><div>'
        f'<span class="wlf-title" style="font-size:14.5px">Cell &amp; Agent Inspector</span> '
        f'<span class="wlf-sub">Cell ({cx}, {cy}) · {land}</span></div></div>'
        f'{agent_line}'
        f'<div class="wlf-stat-row">'
        + box("Habitat H", f"{hab:.2f}", f"{n_ani} deer in cell", COLOURS["series_N"])
        + box("Risk R", f"{r_val:.2f}", "poacher memory", PALETTE["risk"])
        + box("Threat T", f"{t_val:.2f}", "ranger hotspot", PALETTE["threat"])
        + box("Visits / Kills", f"{v_val} / {k_val}", "patrols / kills", MAP_THEME["gold"])
        + '</div></div>'
    )


# ------------------------------------------------------------------------------------ time-series
SERIES_TITLES = {"N": "Animals N", "P": "Cumulative kills P", "A": "Arrests A", "poachers": "Active poachers"}
SERIES_UNITS = {"N": "animals", "P": "kills", "A": "arrests", "poachers": "poachers"}


def _y_max(name: str, hists: list[state.History], p: Params) -> float:
    top = max((int(h.series(name).max()) if len(h) else 0) for h in hists)
    if name == "N":
        return state.nice_ceil(1.1 * max(top, p.N0))
    if name == "poachers":
        return float(max(p.max_poachers, top, 1))
    return state.nice_ceil(top, floor=10 if name == "P" else 5)


def render_series_html(items: list[tuple[str, state.History, str | None]], p: Params,
                       panel_h: int = 72, gap: int = 8, cols: int = 1) -> str:
    B, horizon = p.B, p.n_steps
    bpct = 100.0 * (B + 1) / horizon
    bx = 1000.0 * (B + 1) / horizon
    hists = [h for _, h, _ in items]
    sub_txt = (f"burn-in 1–{B} · eval B+1 = {B + 1}" if cols > 1
               else f"independent y-axes · shaded: burn-in (1–{B}) · dashed: evaluation starts (B+1 = {B + 1})")
    out = [f'<div style="font:11px/1.2 system-ui,sans-serif;padding:0 2px;max-height:{CELL_MAX_PX}px;overflow:hidden">',
           '<div class="wlf-head" style="margin-bottom:4px"><div>'
           '<span class="wlf-title">Ecological &amp; Enforcement Trajectories</span> '
           f'<span class="wlf-sub">{sub_txt}</span></div></div>']
    if cols <= 1:
        out.append(f'<div style="position:relative;height:14px;margin:0 6px 2px 42px">'
                   f'<span style="position:absolute;left:{min(bpct, 72.0):.2f}%;padding-left:4px;opacity:.8;white-space:nowrap">▾ tick {B + 1} (evaluation)</span></div>')

    panels: list[str] = []
    for name in state.SERIES:
        ymax = _y_max(name, hists, p)
        svg = [f'<rect x="0" y="0" width="{bx:.1f}" height="100" fill="rgba(44,42,33,0.08)"/>',
               f'<line x1="{bx:.1f}" y1="0" x2="{bx:.1f}" y2="100" stroke="currentColor" stroke-opacity=".65" '
               f'stroke-dasharray="4 3" vector-effect="non-scaling-stroke"/>']
        for frac in (0.25, 0.5, 0.75):
            y = 100.0 * (1.0 - frac)
            svg.append(f'<line x1="0" y1="{y:.1f}" x2="1000" y2="{y:.1f}" stroke="currentColor" stroke-opacity=".07" '
                       f'stroke-width="0.7" vector-effect="non-scaling-stroke"/>')
        labels = []
        for label, h, colour in items:
            col = colour or COLOURS[f"series_{name}"]
            if len(h):
                xs, ys = state.downsample(h.ticks, h.series(name))
                pts = " ".join(f"{1000.0 * float(a) / horizon:.1f},{100.0 * (1.0 - float(b) / ymax):.1f}" for a, b in zip(xs, ys))
                last_x = 1000.0 * float(xs[-1]) / horizon
                svg.append(f'<polygon points="0,100 {pts} {last_x:.1f},100" fill="{col}" fill-opacity=".12"/>')
                svg.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.9" '
                           f'stroke-linejoin="round" vector-effect="non-scaling-stroke"/>')
                labels.append((label, int(h.series(name)[-1]), col))
        if len(items) == 1:
            head = f'{SERIES_TITLES[name]} = {labels[0][1] if labels else "–"}'
            right = ""
        else:
            head = SERIES_TITLES[name]
            right = "&#160;&#160;".join(f'<span style="color:{c}">{lb}: {v}</span>' for lb, v, c in reversed(labels))
        axis_w = 32 if cols > 1 else 38
        head_pct = min(bpct, 52.0 if cols > 1 else 70.0)
        right_html = (
            f'<span style="position:absolute;right:4px;top:2px;font-weight:600;background:var(--wlf-card);'
            f'padding:0 4px;border-radius:4px">{right}</span>'
        ) if right else ""
        panels.append(
            f'<div style="display:flex;gap:4px;height:{panel_h}px;min-width:0">'
            f'<div style="position:relative;width:{axis_w}px;flex:0 0 {axis_w}px;font-size:9.5px;color:var(--wlf-muted)">'
            f'<span style="position:absolute;right:2px;top:-1px">{int(ymax)}</span>'
            f'<span style="position:absolute;right:2px;bottom:-2px">0</span></div>'
            f'<div class="wlf-chart-track" style="position:relative;flex:1">'
            f'<svg viewBox="0 0 1000 100" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg" '
            f'style="position:absolute;inset:0;width:100%;height:100%">{"".join(svg)}</svg>'
            f'<span style="position:absolute;left:calc({head_pct:.2f}% + 6px);top:3px;font-weight:650;white-space:nowrap;'
            f'color:var(--wlf-ink);background:var(--wlf-card);padding:0 4px;border-radius:4px">{head}</span>'
            f'{right_html}'
            f'<span style="position:absolute;right:6px;bottom:2px;opacity:.55;font-size:9px">{SERIES_UNITS[name]}</span></div></div>')

    if cols > 1:
        out.append(f'<div style="display:grid;grid-template-columns:repeat({cols},minmax(0,1fr));gap:{gap}px 10px;margin-top:4px">'
                   + "".join(panels) + '</div>')
        out.append(f'<div style="display:flex;justify-content:space-between;font-size:9.5px;color:var(--wlf-muted);margin:4px 2px 0 36px">'
                   f'<span>0</span><span>tick {B + 1} (eval)</span><span>{horizon}</span></div></div>')
    else:
        out.append(f'<div style="display:flex;flex-direction:column;gap:{gap}px;margin-right:6px">'
                   + "".join(panels) + '</div>')
        ticks = sorted({0, B + 1, horizon // 3, 2 * horizon // 3, horizon})
        out.append(f'<div style="position:relative;height:14px;margin:2px 6px 0 42px">'
                   + "".join(f'<span style="position:absolute;left:{100.0 * t / horizon:.2f}%;transform:translateX({"-100%" if t == horizon else "-50%"});opacity:.75">{t}</span>' for t in ticks)
                   + "</div></div>")
    return "".join(out)


# ------------------------------------------------------------------------------------ masthead / map header / compass
def masthead_html(badge: str = "", subtitle: str = "") -> str:
    return f'<div id="wlf-top"></div><h1 class="wlf-page-title">{APP_TITLE}</h1>'


def _map_header(model) -> str:
    p = model.params
    phase = "burn-in" if model.steps <= p.B else "evaluation"
    return (f'<div class="wlf-head" style="margin:0 0 6px"><div>'
            f'<span class="wlf-title">Park Terrain &amp; Live Activity</span> '
            f'<span class="wlf-sub">40×40 · <b>{policy_label(p.policy)}</b> · seed <b>{getattr(model, "seed", 0)}</b> · {phase}</span>'
            f'</div><span class="wlf-sub" style="margin-left:auto">origin (0,0) lower-left</span></div>')


def _compass_html(show_jump: bool = True) -> str:
    jump = ('<a href="#map-key" class="wlf-jump-link">↓ Jump to map key</a>' if show_jump else "")
    return (
        '<div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:6px">'
        '<div style="display:flex;align-items:center;gap:10px">'
        '<div class="wlf-compass">'
        '<svg viewBox="0 0 44 44" width="34" height="34" aria-label="north is up">'
        '<circle cx="22" cy="22" r="20" fill="none" stroke="currentColor" stroke-opacity=".28"/>'
        '<path d="M22 5 L27 24 L22 21 L17 24 Z" fill="currentColor" fill-opacity=".85"/>'
        '<text x="22" y="40" text-anchor="middle" font-size="9" fill="currentColor" font-family="system-ui,sans-serif">N</text>'
        '</svg></div>'
        '<div class="wlf-scale"><span style="width:54px"></span>10 cells</div>'
        '</div>'
        f'{jump}'
        '</div>'
    )


def _overlay_ramp_html(flags: OverlayFlags) -> str:
    active = []
    if flags.risk:
        active.append(("Risk R", ["#f8e1e8", "#f19bb5", "#e85a86", PALETTE["risk"]]))
    if flags.threat:
        active.append(("Threat T", ["#daf6f9", "#8de6f0", "#45dce9", PALETTE["threat"]]))
    if flags.visits:
        active.append(("Occupancy", ["#fbf8e6", "#f9f4cf", "#fcf2bb", PALETTE["visits"]]))
    if not active:
        return ""
    strips = []
    for name, cols in active:
        sw = "".join(f'<i style="background:{c}"></i>' for c in cols)
        strips.append(f'<span class="wlf-ramp"><span>{name}: low</span>{sw}<span>high</span></span>')
    return f'<div class="wlf-ramps">{"".join(strips)}</div>'


# ------------------------------------------------------------------------------------ parameters / factory
CONTROL_KEYS = ("policy", "learning", "n_teams", "p_detect", "p_arrival", "max_poachers", "tau")
_INT_KEYS, _FLOAT_KEYS = ("n_teams", "max_poachers"), ("p_detect", "p_arrival", "tau")


def load_calibrated(path: Path | str = CALIBRATED_JSON) -> tuple[dict, str]:
    path = Path(path)
    if not path.exists():
        return {}, "built-in Params defaults (no experiments/calibrated_params.json)"
    try:
        try:
            from experiments.configs import load_base
        except ImportError:
            if not (REPO_ROOT / "experiments" / "configs.py").exists():
                raise
            if str(REPO_ROOT) not in sys.path:
                sys.path.append(str(REPO_ROOT))
            from experiments.configs import load_base
        base = dict(load_base(path))
        build_params(base)
        return base, f"experiments/calibrated_params.json ({len(base)} overrides)"
    except Exception as exc:                                      # noqa: BLE001
        return {}, f"built-in Params defaults (calibrated_params.json not used: {type(exc).__name__})"


BASE_OVERRIDES, SOURCE_NOTE = load_calibrated()


def coerce_seed(value, default: int = 0) -> int:
    try:
        f = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f) or f != int(f) or f < 0:
        return default
    return int(f)


def default_controls(base: dict | None = None) -> dict:
    p = build_params(BASE_OVERRIDES if base is None else base)
    return {k: getattr(p, k) for k in CONTROL_KEYS}


def make_params(flat: dict, base: dict | None = None) -> Params:
    over = dict(BASE_OVERRIDES if base is None else base)
    for k in CONTROL_KEYS:
        if k in flat and flat[k] is not None:
            v = flat[k]
            over[k] = int(v) if k in _INT_KEYS else float(v) if k in _FLOAT_KEYS else bool(v) if k == "learning" else str(v)
    return build_params(over)


class VizParkModel(ParkModel):
    stop_at_horizon = True

    def __init__(self, policy=None, learning=None, n_teams=None, seed=0, p_detect=None, p_arrival=None,
                 max_poachers=None, tau=None):
        flat = dict(policy=policy, learning=learning, n_teams=n_teams, p_detect=p_detect,
                    p_arrival=p_arrival, max_poachers=max_poachers, tau=tau)
        super().__init__(make_params(flat), seed=coerce_seed(seed))

    def step(self):
        super().step()
        if self.stop_at_horizon and self.steps >= self.params.n_steps:
            self.running = False


# ------------------------------------------------------------------------------------ CSS
APP_CSS = f"""
:root {{
  --wlf-bg: #f3eee2; --wlf-card: #fffdf7; --wlf-card2: #f5efe1;
  --wlf-ink: #2c2a21; --wlf-muted: #6d6657; --wlf-border: #d9cdb5;
  --wlf-forest: {MAP_THEME["forest"]}; --wlf-meadow: {MAP_THEME["meadow"]};
  --wlf-gold: {MAP_THEME["gold"]}; --wlf-kill: {COLOURS["kill"]}; --wlf-team: {COLOURS["team"]};
  --wlf-shadow: 0 2px 12px rgba(44,42,33,.045);
  --wlf-serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
}}
html, body, .stApp, [data-testid="stAppViewContainer"] {{ background: var(--wlf-bg) !important; color: var(--wlf-ink) !important; }}
[data-testid="stHeader"] {{ background: transparent !important; }}
[data-testid="stMainBlockContainer"], .block-container {{ padding-top: 1.0rem !important; padding-bottom: 1.25rem !important; max-width: 100% !important; }}
[data-testid="stSidebar"] {{ background: var(--wlf-card2) !important; border-right: 1px solid color-mix(in srgb, var(--wlf-border) 75%, transparent) !important; }}
[data-testid="stSidebar"] * {{ color: var(--wlf-ink); }}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ font-family: var(--wlf-serif); }}
[data-testid="stMarkdownContainer"] > p {{ margin: 0; }}
[data-testid="stMarkdownContainer"] {{ color: var(--wlf-ink); }}
.stButton > button {{ border-radius: 9px !important; font-weight: 600 !important;
  border: 1px solid color-mix(in srgb, var(--wlf-border) 85%, transparent) !important;
  background: var(--wlf-card) !important; color: var(--wlf-ink) !important; min-height: 38px !important; }}
.stButton > button:hover {{ border-color: var(--wlf-forest) !important; color: var(--wlf-forest) !important; }}
:where(button, input, [role="radio"], [role="checkbox"], [role="combobox"]):focus-visible {{ outline: 3px solid var(--wlf-gold) !important; outline-offset: 2px !important; }}
.stButton > button[kind="primary"] {{ background: var(--wlf-forest) !important; color: #fff !important; border-color: var(--wlf-forest) !important; }}
.stButton > button[kind="primary"]:hover {{ background: var(--wlf-meadow) !important; }}
.stCheckbox label, .stSelectbox label, .stSlider label, .stNumberInput label {{ font-size: 12px !important; }}
.stCheckbox {{ margin-bottom: -8px; }}
.wlf-page-title {{ font-family: var(--wlf-serif) !important; font-size: 27px !important; font-weight: 700 !important;
  line-height: 1.15 !important; letter-spacing: -0.015em !important; color: var(--wlf-ink) !important;
  margin: 0 0 6px 0 !important; padding: 0 !important; }}
.wlf-sb-title {{ font-family: var(--wlf-serif); font-size: 16.5px; font-weight: 700; line-height: 1.25;
  color: var(--wlf-ink); margin: 0 0 8px 0; }}
.wlf-sb-sec {{ font-size: 11px; font-weight: 650; color: var(--wlf-muted); margin: 10px 0 4px; }}
.wlf-card {{ background: var(--wlf-card) !important; color: var(--wlf-ink) !important;
  border: 1px solid color-mix(in srgb, var(--wlf-border) 68%, transparent); border-radius: 14px; box-shadow: var(--wlf-shadow);
  padding: 13px 16px; height: auto; box-sizing: border-box; overflow: visible; }}
.wlf-head {{ display: flex; align-items: baseline; gap: 8px; margin-bottom: 5px; flex-wrap: wrap; }}
.wlf-title {{ font-family: var(--wlf-serif); font-size: 15.5px; font-weight: 700; color: var(--wlf-ink); }}
.wlf-sub {{ font-size: 11px; color: var(--wlf-muted); }}
.wlf-pill {{ color: #fff; border-radius: 999px; padding: 1px 8px; font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; }}
.wlf-progress {{ height: 5px; background: color-mix(in srgb, var(--wlf-border) 50%, transparent); border-radius: 999px; margin: 4px 0 4px; overflow: hidden; }}
.wlf-progress > div {{ height: 5px; border-radius: 999px; }}
.wlf-kpis {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 0; margin-top: 6px;
  background: color-mix(in srgb, var(--wlf-card2) 72%, transparent); border-radius: 10px; padding: 6px 0; overflow: hidden; }}
.wlf-kpi {{ background: transparent; border: 0; border-top: 2.5px solid var(--wlf-forest);
  border-left: 1px solid color-mix(in srgb, var(--wlf-border) 55%, transparent);
  border-radius: 0; padding: 4px 8px 2px; min-width: 0; }}
.wlf-kpi:first-child {{ border-left: 0; }}
.wlf-kpi-label {{ font-size: 9.5px; color: var(--wlf-muted); white-space: normal; overflow: visible;
  text-overflow: clip; line-height: 1.2; min-height: 22px; word-break: keep-all; overflow-wrap: normal; hyphens: none; }}
.wlf-sym {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 8.5px; font-weight: 700;
  color: var(--wlf-ink); background: color-mix(in srgb, var(--wlf-border) 55%, transparent); padding: 0 4px; border-radius: 4px; }}
.wlf-kpi-value {{ font-size: 21px; font-weight: 750; font-variant-numeric: tabular-nums; line-height: 1.15; margin-top: 1px; color: var(--wlf-ink); }}
.wlf-tags {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }}
.wlf-tag {{ font-size: 10.5px; color: var(--wlf-muted); background: color-mix(in srgb, var(--wlf-card2) 85%, transparent);
  border: 0; border-radius: 999px; padding: 2px 9px; }}
.wlf-tag b {{ color: var(--wlf-ink); font-weight: 650; }}
.wlf-tag-forest {{ background: color-mix(in srgb, var(--wlf-forest) 12%, var(--wlf-card2)); }}
.wlf-tag-forest b {{ color: var(--wlf-forest); }}
.wlf-note {{ font-size: 10.5px; color: var(--wlf-muted); line-height: 1.4; }}
.wlf-note-strong {{ font-size: 10.5px; color: var(--wlf-kill); font-weight: 700; }}
.wlf-jump-link {{ font-size: 11px; font-weight: 600; color: var(--wlf-forest) !important; text-decoration: none;
  background: var(--wlf-card2); border: 0; border-radius: 999px; padding: 3px 10px; }}
.wlf-jump-link:hover {{ background: color-mix(in srgb, var(--wlf-forest) 12%, var(--wlf-card2)); }}
.wlf-legend {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 255px)); gap: 10px 14px; font-size: 10.5px; color: var(--wlf-ink); }}
.wlf-legend-compact {{ grid-template-columns: repeat(auto-fit, minmax(185px, 240px)); gap: 7px 10px; }}
.wlf-leg-group {{ display: flex; flex-direction: column; gap: 3px; min-width: 0; }}
.wlf-leg-head {{ font-size: 9.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .05em; color: var(--wlf-muted);
  border-bottom: 1px solid color-mix(in srgb, var(--wlf-border) 65%, transparent); padding-bottom: 2px; margin-bottom: 2px; }}
.wlf-leg-items {{ display: flex; flex-direction: column; gap: 3px; }}
.wlf-leg {{ display: inline-flex; align-items: center; gap: 6px; line-height: 1.25; }}
.wlf-leg-off {{ opacity: 0.42; filter: grayscale(0.45); }}
.wlf-swbox {{ width: 20px; height: 18px; flex: 0 0 20px; display: inline-flex; align-items: center; justify-content: center; }}
.wlf-ramps {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; }}
.wlf-ramp {{ display: inline-flex; align-items: center; gap: 3px; font-size: 10px; color: var(--wlf-muted);
  background: var(--wlf-card2); border: 0; border-radius: 999px; padding: 2px 9px; }}
.wlf-ramp i {{ width: 10px; height: 8px; display: inline-block; border: 1px solid rgba(20,16,10,.3); border-radius: 2px; }}
[data-testid="stElementContainer"]:has(.wlf-ov-anchor) + [data-testid="stLayoutWrapper"] [data-testid="stHorizontalBlock"] {{
  gap: 6px !important; flex-wrap: wrap !important; align-items: center !important;
}}
[data-testid="stElementContainer"]:has(.wlf-ov-anchor) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"] {{
  flex: 0 0 auto !important; width: auto !important; min-width: max-content !important;
}}
[data-testid="stElementContainer"]:has(.wlf-ov-anchor) + [data-testid="stLayoutWrapper"] .stCheckbox {{
  background: var(--wlf-card2); border: 0; border-radius: 999px;
  padding: 2px 10px 2px 7px; margin: 0 !important; white-space: nowrap !important;
}}
[data-testid="stElementContainer"]:has(.wlf-ov-anchor) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:nth-child(1) .stCheckbox label p::before {{
  content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: {PALETTE["risk"]}; border: 1px solid #14100a; margin-right: 5px; vertical-align: middle;
}}
[data-testid="stElementContainer"]:has(.wlf-ov-anchor) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:nth-child(2) .stCheckbox label p::before {{
  content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: {PALETTE["threat"]}; border: 1px solid #14100a; margin-right: 5px; vertical-align: middle;
}}
[data-testid="stElementContainer"]:has(.wlf-ov-anchor) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:nth-child(3) .stCheckbox label p::before {{
  content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: {PALETTE["cream"]}; border: 1px solid #14100a; margin-right: 5px; vertical-align: middle;
}}
[data-testid="stElementContainer"]:has(.wlf-ov-anchor) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:nth-child(4) .stCheckbox label p::before {{
  content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: {PALETTE["visits"]}; border: 1px solid #14100a; margin-right: 5px; vertical-align: middle;
}}
[data-testid="stElementContainer"]:has(.wlf-ov-anchor) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:nth-child(5) .stCheckbox label p::before {{
  content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: {PALETTE["kills"]}; border: 1px solid #14100a; margin-right: 5px; vertical-align: middle;
}}
.wlf-activity {{ margin-top: 8px; border-top: 1px solid color-mix(in srgb, var(--wlf-border) 50%, transparent); padding-top: 7px; }}
.wlf-act-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 5px;
  font-size: 11px; font-weight: 700; letter-spacing: .01em; color: var(--wlf-ink); flex-wrap: wrap; }}
.wlf-mode {{ display: inline-flex; align-items: center; gap: 4px; margin-left: 9px; font-size: 10.5px; font-weight: 500; color: var(--wlf-muted); }}
.wlf-mode i {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}
.wlf-mode b {{ color: var(--wlf-ink); }}
.wlf-stat-row {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0;
  background: color-mix(in srgb, var(--wlf-card2) 72%, transparent); border-radius: 10px; padding: 6px 0; }}
.wlf-stat-col {{ background: transparent; border: 0;
  border-left: 1px solid color-mix(in srgb, var(--wlf-border) 55%, transparent);
  border-radius: 0; padding: 2px 9px; min-width: 0; }}
.wlf-stat-col:first-child {{ border-left: 0; }}
.wlf-dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; margin-right: 5px; vertical-align: middle; }}
.wlf-stat-label {{ font-size: 9px; color: var(--wlf-muted); text-transform: uppercase; letter-spacing: .04em; line-height: 1.2; }}
.wlf-stat-value {{ font-size: 15px; font-weight: 700; line-height: 1.25; font-variant-numeric: tabular-nums; margin-top: 1px; color: var(--wlf-ink); }}
.wlf-stat-sub {{ font-size: 9.5px; color: var(--wlf-muted); line-height: 1.15; }}
.wlf-inspector {{ margin-top: 0; }}
.wlf-insp-agent {{ font-size: 11px; color: var(--wlf-ink); background: var(--wlf-card2); border: 0;
  border-radius: 8px; padding: 4px 9px; margin-bottom: 6px; }}
.wlf-inspector code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.5px;
  color: var(--wlf-ink) !important; background: var(--wlf-bg) !important;
  border: 0; border-radius: 4px; padding: 0 4px; }}
.wlf-chart-track {{ background: color-mix(in srgb, var(--wlf-card2) 72%, transparent); border-radius: 8px; overflow: hidden; }}
.wlf-rail-title {{ font-family: var(--wlf-serif); font-size: 12px; font-weight: 700; margin: 7px 0 3px; color: var(--wlf-ink); }}
.wlf-compass {{ color: var(--wlf-muted); }}
.wlf-scale {{ font-size: 9.5px; color: var(--wlf-muted); display: flex; align-items: center; gap: 6px; }}
.wlf-scale span {{ display: inline-block; height: 2px; background: var(--wlf-muted); position: relative; }}
.wlf-scale span::before, .wlf-scale span::after {{ content: ""; position: absolute; top: -3px; width: 2px; height: 8px; background: var(--wlf-muted); }}
.wlf-scale span::before {{ left: 0; }} .wlf-scale span::after {{ right: 0; }}
.wlf-mapcard {{ display: block; }}
.wlf-map {{ position: relative; background-color: #26452a; border-radius: 8px; overflow: hidden;
  box-shadow: 0 0 0 1.5px #2b2b22, 0 3px 10px rgba(0,0,0,.18); }}
.wlf-map > img, .wlf-map > svg {{ position: absolute !important; inset: 0 !important;
  width: 100% !important; height: 100% !important; max-width: none !important; max-height: none !important;
  object-fit: fill !important; image-rendering: pixelated !important; }}
.wlf-deltas {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px; margin: 6px 0 8px; }}
.wlf-delta {{ background: color-mix(in srgb, var(--wlf-card2) 75%, transparent); border: 0; border-radius: 10px; padding: 7px 10px; }}
.wlf-delta-lbl {{ font-size: 9px; text-transform: uppercase; letter-spacing: .04em; color: var(--wlf-muted); }}
.wlf-delta-val {{ font-size: 16px; font-weight: 750; font-variant-numeric: tabular-nums; }}
[data-testid="stAppDeployButton"] {{ display: none !important; }}
[data-stale="true"] {{ opacity: 1 !important; transition: none !important; }}
@media (max-width: 900px) {{
  .wlf-kpis {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  .wlf-legend {{ grid-template-columns: 1fr; }}
}}
"""


def _inject_css() -> None:
    st.markdown(f"<style>{APP_CSS}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------ Streamlit helpers
def _default_state(key: str, value) -> None:
    if key not in st.session_state:
        st.session_state[key] = value


def _overlay_flags(prefix: str) -> OverlayFlags:
    d = OverlayFlags()
    for key in OVERLAY_KEYS:
        _default_state(f"{prefix}_ov_{key}", getattr(d, key))
    return OverlayFlags(**{key: bool(st.session_state[f"{prefix}_ov_{key}"]) for key in OVERLAY_KEYS})


def _overlay_controls(prefix: str, columns: int = 5) -> OverlayFlags:
    st.markdown('<div class="wlf-ov-anchor"></div><div class="wlf-rail-title">Spatial Overlays</div>', unsafe_allow_html=True)
    cols = st.columns(max(1, columns), gap="small")
    for i, key in enumerate(OVERLAY_KEYS):
        with cols[i % len(cols)]:
            st.checkbox(OVERLAY_LABELS[key], key=f"{prefix}_ov_{key}")
    flags = _overlay_flags(prefix)
    ramp = _overlay_ramp_html(flags)
    if ramp:
        st.markdown(ramp, unsafe_allow_html=True)
    return flags


def _record_trails(prefix: str, model) -> dict[int, list[tuple[int, int]]]:
    key_id = f"{prefix}_trail_model_id"
    key_step = f"{prefix}_trail_last_step"
    key_data = f"{prefix}_trail_data"
    mid = id(model)
    step = int(getattr(model, "steps", 0))
    if st.session_state.get(key_id) != mid or step < int(st.session_state.get(key_step, -1)):
        st.session_state[key_id] = mid
        st.session_state[key_step] = -1
        st.session_state[key_data] = {}
    data: dict[int, list[tuple[int, int]]] = st.session_state[key_data]
    if step != st.session_state[key_step]:
        st.session_state[key_step] = step
        for tm in state.team_marks(model):
            pts = data.setdefault(tm.index, [])
            if not pts or pts[-1] != (tm.x, tm.y):
                pts.append((tm.x, tm.y))
                if len(pts) > 18:
                    del pts[:-18]
    return data


def _jump_to(model, target_tick: int, on_step=None) -> None:
    target = min(int(target_tick), int(model.params.n_steps))
    while getattr(model, "running", True) and int(getattr(model, "steps", 0)) < target:
        model.step()
        if on_step is not None:
            on_step(model)


def _playback_controls(prefix: str, model, on_reset, on_step=None):
    playing = bool(st.session_state.get(f"{prefix}_playing", False))
    steps = int(getattr(model, "steps", 0))
    burn_in = int(model.params.B)
    horizon = int(model.params.n_steps)
    running = bool(getattr(model, "running", True)) and steps < horizon

    c1, c2, c3, c4, c5, c6 = st.columns([1.15, 0.85, 1.25, 0.85, 1.05, 0.85], gap="small")
    if c1.button("❚❚ Pause" if playing else "▶ Play", key=f"{prefix}_play",
                 type="primary" if not playing else "secondary", use_container_width=True):
        st.session_state[f"{prefix}_playing"] = not playing
        st.rerun()
    if c2.button("Step", key=f"{prefix}_step", disabled=not running, use_container_width=True):
        st.session_state[f"{prefix}_playing"] = False
        if running:
            model.step()
            if on_step is not None:
                on_step(model)
    if c3.button("Skip burn-in", key=f"{prefix}_skip_burn", disabled=not running or steps >= burn_in + 1,
                 use_container_width=True):
        st.session_state[f"{prefix}_playing"] = False
        _jump_to(model, burn_in + 1, on_step=on_step)
    if c4.button("+100", key=f"{prefix}_jump100", disabled=not running, use_container_width=True):
        st.session_state[f"{prefix}_playing"] = False
        _jump_to(model, steps + 100, on_step=on_step)
    if c5.button("To finish", key=f"{prefix}_finish", disabled=not running, use_container_width=True):
        st.session_state[f"{prefix}_playing"] = False
        _jump_to(model, horizon, on_step=on_step)
    if c6.button("Reset", key=f"{prefix}_reset", use_container_width=True):
        st.session_state[f"{prefix}_playing"] = False
        on_reset()
        st.rerun(scope="app")

    return model


def _advance(model, prefix: str, on_step=None) -> None:
    if not st.session_state.get(f"{prefix}_playing", False):
        return
    n = int(st.session_state.get(f"{prefix}_ticks", 1))
    for _ in range(max(1, n)):
        if not getattr(model, "running", True):
            st.session_state[f"{prefix}_playing"] = False
            break
        model.step()
        if on_step is not None:
            on_step(model)
    if not getattr(model, "running", True):
        st.session_state[f"{prefix}_playing"] = False


def _history_csv(hist: state.History, burn_in: int) -> str:
    lines = ["tick,phase,N,P,A,kills_t,poachers"]
    for i in range(len(hist)):
        t = int(hist.ticks[i])
        ph = state.phase_of(t, burn_in)
        lines.append(f"{t},{ph},{int(hist.N[i])},{int(hist.P[i])},{int(hist.A[i])},{int(hist.kills_t[i])},{int(hist.poachers[i])}")
    return "\n".join(lines) + "\n"


def _live_config() -> dict:
    return {
        "policy": st.session_state["live_policy"],
        "learning": bool(st.session_state["live_learning"]),
        "n_teams": int(st.session_state["live_n_teams"]),
        "seed": coerce_seed(st.session_state["live_seed"]),
        "p_detect": float(st.session_state["live_p_detect"]),
        "p_arrival": float(st.session_state["live_p_arrival"]),
        "max_poachers": int(st.session_state["live_max_poachers"]),
        "tau": float(st.session_state["live_tau"]),
    }


def _reset_live() -> None:
    st.session_state.live_model = VizParkModel(**_live_config())


def _apply_preset(prefix: str, overrides: dict | None, reset_fn) -> None:
    d = default_controls()
    merged = {**d, **(overrides or {})}
    mapping = {
        "learning": f"{prefix}_learning",
        "n_teams": f"{prefix}_n_teams",
        "p_detect": f"{prefix}_p_detect",
        "p_arrival": f"{prefix}_p_arrival",
        "max_poachers": f"{prefix}_max_poachers",
        "tau": f"{prefix}_tau",
    }
    if prefix == "live":
        mapping["policy"] = f"{prefix}_policy"
    for k, sk in mapping.items():
        if sk in st.session_state:
            st.session_state[sk] = merged[k]
    st.session_state[f"{prefix}_playing"] = False
    reset_fn()
    st.rerun(scope="app")


def _apply_query_params() -> None:
    qp = st.query_params
    d = default_controls()

    def text(key):
        v = qp.get(key)
        return None if v is None else str(v).strip()

    policy = text("policy")
    if policy in POLICIES:
        st.session_state["live_policy"] = policy
    seed = text("seed")
    if seed is not None:
        st.session_state["live_seed"] = coerce_seed(seed, default=st.session_state["live_seed"])
    learning = text("learning")
    if learning is not None:
        st.session_state["live_learning"] = learning.lower() in ("1", "true", "yes", "on")
    for key, lo, hi, cast in (("n_teams", 0, max(6, int(d["n_teams"])), int), ("p_detect", 0.0, 1.0, float),
                              ("p_arrival", 0.0, 0.2, float), ("max_poachers", 1, max(10, int(d["max_poachers"])), int),
                              ("tau", 0.25, 4.0, float), ("ticks", 1, 25, int)):
        raw = text(key)
        if raw is None:
            continue
        try:
            value = cast(float(raw)) if cast is int else cast(raw)
        except (TypeError, ValueError):
            continue
        st.session_state[f"live_{key}"] = min(max(value, lo), hi)
    advance = text("advance")
    if advance is not None:
        try:
            st.session_state["live_advance"] = min(max(int(float(advance)), 0), 1100)
        except (TypeError, ValueError):
            pass
    if text("autoplay") is not None and text("autoplay").lower() in ("1", "true", "yes", "on"):
        st.session_state["live_playing"] = True
    size_qp = text("size")
    if size_qp is not None:
        if size_qp.lower() in ("720", "large", "l", "2x"):
            st.session_state["live_map_size"] = "Large (720 px)"
        elif size_qp.lower() in ("360", "standard", "s", "1x"):
            st.session_state["live_map_size"] = "Standard (360 px)"


def _init_live() -> None:
    d = default_controls()
    defaults = {
        "live_policy": d["policy"], "live_learning": d["learning"], "live_n_teams": d["n_teams"],
        "live_seed": 0, "live_p_detect": d["p_detect"], "live_p_arrival": d["p_arrival"],
        "live_max_poachers": d["max_poachers"], "live_tau": d["tau"], "live_ticks": 1,
        "live_map_size": "Standard (360 px)", "live_show_trails": False,
        "live_insp_mode": "Cell coordinates", "live_insp_preset": "Ranger Station",
        "live_insp_x": 20, "live_insp_y": 20, "live_insp_agent": "",
    }
    for key, value in defaults.items():
        _default_state(key, value)
    if "live_model" not in st.session_state:
        _apply_query_params()
        _reset_live()
        for _ in range(int(st.session_state.pop("live_advance", 0) or 0)):
            if st.session_state.live_model.running:
                st.session_state.live_model.step()
    _default_state("live_playing", False)
    _overlay_flags("live")


def _render_presets(prefix: str, reset_fn) -> None:
    st.markdown('<div class="wlf-sb-sec">Quick Scenario Presets</div>', unsafe_allow_html=True)
    names = list(SCENARIO_PRESETS.keys())
    for row in range(0, len(names), 2):
        c1, c2 = st.columns(2, gap="small")
        for col, name in zip((c1, c2), names[row:row + 2]):
            if col.button(name, key=f"{prefix}_preset_{name}", use_container_width=True):
                _apply_preset(prefix, SCENARIO_PRESETS[name], reset_fn)


def _live_sidebar() -> None:
    d = default_controls()
    with st.sidebar:
        _render_presets("live", _reset_live)
        st.markdown('<div class="wlf-sb-sec">Patrol &amp; Learning Strategy</div>', unsafe_allow_html=True)
        st.selectbox("Patrol policy", list(POLICIES), format_func=policy_label, key="live_policy",
                     help="ran = uniform random walk, fix = fixed perimeter loop, hot = greedy threat hotspot, ada = softmax adaptive")
        st.checkbox(f"Poacher learning ON (λ = {build_params(BASE_OVERRIDES).lam:g}; OFF = 0)", key="live_learning",
                    help="When ON, poachers remember ranger detections via risk surface R(x,y).")
        st.slider("Adaptive exploration temperature (τ)", 0.25, 4.0, step=0.25, key="live_tau",
                  help="Controls softmax exploration vs exploitation for Adaptive (ada) patrol teams.")

        st.markdown('<div class="wlf-sb-sec">Park &amp; Poacher Dynamics</div>', unsafe_allow_html=True)
        st.slider("Ranger patrol teams", 0, max(6, int(d["n_teams"])), step=1, key="live_n_teams")
        st.slider("Ranger detection probability", 0.0, 1.0, step=0.05, key="live_p_detect")
        st.slider("Poacher arrival rate", 0.0, 0.2, step=0.005, key="live_p_arrival")
        st.slider("Max simultaneous poachers", 1, max(10, int(d["max_poachers"])), step=1, key="live_max_poachers")

        st.markdown('<div class="wlf-sb-sec">Simulation Seed &amp; Playback</div>', unsafe_allow_html=True)
        st.number_input("Random seed (integer ≥ 0)", min_value=0, step=1, key="live_seed")
        st.slider("Ticks per frame", 1, 25, step=1, key="live_ticks")
        if st.button("Apply & reset run", use_container_width=True):
            _reset_live()
            st.rerun()
        st.caption(SOURCE_NOTE)


def _inspector_card(snap: state.Snapshot) -> None:
    ic1, ic2 = st.columns([1.25, 1.15], gap="small", vertical_alignment="center")
    with ic1:
        insp_mode = st.radio("Inspect", ("Cell coordinates", "Active agent"), key="live_insp_mode",
                             horizontal=True, label_visibility="collapsed")
    cell_xy = (int(st.session_state.get("live_insp_x", snap.station[0])),
               int(st.session_state.get("live_insp_y", snap.station[1])))
    agent_key = None

    with ic2:
        if insp_mode == "Cell coordinates":
            preset = st.selectbox("Quick target", ("Ranger Station", "Peak Risk Cell", "Peak Threat Cell", "Custom (x, y)"),
                                  key="live_insp_preset", label_visibility="collapsed")
            if preset == "Ranger Station":
                cell_xy = snap.station
            elif preset == "Peak Risk Cell":
                idx = int(np.argmax(snap.layers["risk"]))
                cell_xy = (idx // snap.height, idx % snap.height)
            elif preset == "Peak Threat Cell":
                idx = int(np.argmax(snap.layers["threat"]))
                cell_xy = (idx // snap.height, idx % snap.height)
        else:
            options = [f"team:{t.index}" for t in snap.teams] + [f"poacher:{p.uid}" for p in snap.poachers]
            labels = {f"team:{t.index}": f"Ranger Team {t.index} at ({t.x}, {t.y})" for t in snap.teams}
            labels.update({f"poacher:{p.uid}": f"Poacher #{p.uid} · {p.mode} at ({p.x}, {p.y})" for p in snap.poachers})
            if options:
                if st.session_state.get("live_insp_agent") not in options:
                    st.session_state["live_insp_agent"] = options[0]
                agent_key = st.selectbox("Agent", options, format_func=lambda k: labels.get(k, k),
                                         key="live_insp_agent", label_visibility="collapsed")
            else:
                st.caption("No active teams or poachers during burn-in.")

    if insp_mode == "Cell coordinates" and st.session_state.get("live_insp_preset") == "Custom (x, y)":
        cx_col, cy_col = st.columns(2, gap="small")
        with cx_col:
            cx = st.number_input("Cell X (0–39)", min_value=0, max_value=snap.width - 1, step=1, key="live_insp_x")
        with cy_col:
            cy = st.number_input("Cell Y (0–39)", min_value=0, max_value=snap.height - 1, step=1, key="live_insp_y")
        cell_xy = (int(cx), int(cy))

    st.markdown('<div class="wlf-card" title="" style="margin-top:2px">'
                + render_inspector_html(snap, insp_mode, cell_xy, agent_key)
                + '</div>', unsafe_allow_html=True)


def _render_live_body() -> None:
    model = st.session_state.live_model
    tb_play, tb_size, tb_trails = st.columns([2.55, 1.35, 1.0], gap="small", vertical_alignment="bottom")
    with tb_play:
        model = _playback_controls("live", model, _reset_live, on_step=lambda m: _record_trails("live", m))
    with tb_size:
        st.radio("Map size", list(MAP_SIZES.keys()), key="live_map_size", horizontal=True)
    with tb_trails:
        st.checkbox("Show ranger patrol trails", key="live_show_trails")

    _advance(model, "live", on_step=lambda m: _record_trails("live", m))
    trails = _record_trails("live", model)

    size_px = MAP_SIZES.get(st.session_state.get("live_map_size", "Standard (360 px)"), MAP_PX)
    active_trails = trails if st.session_state.get("live_show_trails", False) else None
    flags = _overlay_flags("live")
    snap = state.snapshot(model)
    hist = state.history(model)

    def render_map_block():
        with st.container(border=True):
            st.markdown(map_html(model, flags, size_px=size_px, trails=active_trails), unsafe_allow_html=True)
            flags_now = _overlay_controls("live", columns=5)
            st.markdown(_compass_html(show_jump=True), unsafe_allow_html=True)
        return flags_now

    if size_px >= 720:
        left, right = st.columns([1.3, 1.0], gap="medium", vertical_alignment="top")
        with left:
            flags = render_map_block()
        with right:
            st.markdown('<div class="wlf-card" title="">' + render_counters_html(
                state.counters(model), model.params, model.seed, snap, hist) + '</div>',
                unsafe_allow_html=True)
            _inspector_card(snap)
            st.markdown('<div class="wlf-card" title="" style="margin-top:8px">' + render_series_html(
                [("", hist, None)], model.params, panel_h=52, gap=6, cols=2) + '</div>',
                unsafe_allow_html=True)
    else:
        left, right = st.columns([1.05, 1.25], gap="medium", vertical_alignment="top")
        with left:
            flags = render_map_block()
        with right:
            st.markdown('<div class="wlf-card" title="">' + render_counters_html(
                state.counters(model), model.params, model.seed, snap, hist) + '</div>',
                unsafe_allow_html=True)
            _inspector_card(snap)

        st.markdown('<div class="wlf-card" title="" style="margin-top:10px">' + render_series_html(
            [("", hist, None)], model.params) + '</div>', unsafe_allow_html=True)

    st.markdown('<div id="map-key" class="wlf-card wlf-legend-card" title="" style="margin-top:10px">'
                '<div class="wlf-head"><div><span class="wlf-title">Map Key &amp; Symbology</span> '
                '<span class="wlf-sub">2× pixel-art terrain sprites &amp; WCAG-verified markers</span></div>'
                '<a href="#wlf-top" class="wlf-jump-link" style="margin-left:auto">↑ Back to map</a></div>'
                + legend_html(flags)
                + '</div>', unsafe_allow_html=True)
    with st.expander("Model Mechanics & Calibrated Defaults", expanded=False):
        st.markdown(
            f'<div class="wlf-note" title="">'
            f'<b>Defaults:</b> {SOURCE_NOTE}. Forest, meadow and open fields are the habitat grid; '
            f'rock, trails, the stream, bridge, hedgerows and cottages are scenery only and do not affect movement. '
            f'The map origin (0, 0) is the lower-left corner.<br><br>'
            f'<b>Speed:</b> raise <b>Ticks per frame</b> to run faster; the timer refreshes about 6.7 times '
            f'per second.</div>',
            unsafe_allow_html=True,
        )
        if len(hist):
            st.download_button(
                "Download run history (CSV)",
                data=_history_csv(hist, model.params.B),
                file_name=f"wildlife_abm_{model.params.policy}_seed{model.seed}.csv",
                mime="text/csv",
                key="live_download_csv",
            )


@st.fragment
def _live_fragment_idle() -> None:
    _render_live_body()


@st.fragment(run_every=LIVE_INTERVAL_S)
def _live_fragment_running() -> None:
    _render_live_body()


def _live_fragment() -> None:
    if st.session_state.get("live_playing", False):
        _live_fragment_running()
    else:
        _live_fragment_idle()


def _live_page() -> None:
    _init_live()
    _live_sidebar()
    st.markdown(masthead_html(), unsafe_allow_html=True)
    model = st.session_state.live_model
    uri = terrain.terrain_uri(model.habitat, model.params.station, model.params.entry_points, model.seed)
    st.markdown(terrain_style(uri), unsafe_allow_html=True)
    _live_fragment()


# ------------------------------------------------------------------------------------ the page
def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🦌", layout="wide",
                       initial_sidebar_state="expanded")
    _inject_css()
    with st.sidebar:
        st.markdown(f'<div class="wlf-sb-title">{APP_TITLE}</div>', unsafe_allow_html=True)
    default_page = 1 if str(st.query_params.get("page", "")).lower() in ("compare", "1") else 0
    page = st.sidebar.radio("Simulation Mode", ("Live", "Compare"), key="view_page", horizontal=True, index=default_page)
    if page == "Compare":
        from wildlife.viz import compare
        compare.render_page()
    else:
        _live_page()


if __name__ == "__main__":
    main()
