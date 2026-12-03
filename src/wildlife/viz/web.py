"""Live visualisation of ParkModel as a Streamlit app.

    pip install -e ".[viz]"
    streamlit run src/wildlife/viz/web.py

The app only OBSERVES the model: it calls ``model.step()`` and every number drawn here comes from
``wildlife.viz.state``. This module (with ``compare.py``) is the only place that imports Streamlit.

Why Streamlit? It is a plain Python server with a small runtime: no Mesa ``SolaraViz`` grid, no Vuetify
front-end, no deprecated ``make_space_component``. The map, counters and time-series are ordinary
``st.markdown`` blocks built from the same pure string functions that the tests exercise.

Look and cost of one frame (the pixel-art painting itself is in ``terrain.py``):
  * the park terrain is a PNG painted once per park. It is installed as a CSS background on the map
    element OUTSIDE the auto-refreshing fragment, so it is sent once per park, not once per frame;
  * each frame sends only a small transparent PNG (animals, overlays) plus an SVG marker layer;
  * every panel has a fixed maximum height and a fluid width, so nothing is clipped on a wide or a
    narrow window; the page itself scrolls when the viewport is short.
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
from wildlife.viz import state, terrain
from wildlife.viz.terrain import PALETTE, OverlayFlags

REPO_ROOT = Path(__file__).resolve().parents[3]
CALIBRATED_JSON = REPO_ROOT / "experiments" / "calibrated_params.json"

LIVE_INTERVAL_S = 0.15         # Streamlit fragment timer: about 6.7 frames/s while playing
MAP_PX = terrain.SCALE * 40    # the map is shown 1:1 (360 px) so every painted pixel is a whole screen pixel
CELL_MAX_PX = 430              # maximum height of the counters / series cards: nothing grows past a 720 px window

# ------------------------------------------------------------------------------------ colours / legend
COLOURS = {
    "SEARCH": "#e8942a", "HUNT": "#c93a2e", "FLEE": "#8a4aa8",
    "team": "#2f6f9e", "evidence": "#e8c84a",
    "series_N": "#3f7a3a", "series_P": "#b4553a", "series_A": "#3d6f9e", "series_poachers": "#c47a24",
    "model_a": "#2f6f9e", "model_b": "#c47a24",
}

# (shape, colour, label): the single source of the legend in the app and in the README
LEGEND = (
    ("cell", PALETTE["forest"][3], "forest: high habitat quality"),
    ("cell", PALETTE["meadow"][2], "meadow: medium"),
    ("cell", PALETTE["gold"][2], "golden fields: poor habitat"),
    ("cell", PALETTE["rock"][3], "rock outcrops: scenery"),
    ("cell", PALETTE["water"], "stream: scenery"),
    ("cell", PALETTE["trail"], "dirt trails: scenery"),
    ("dot", PALETTE["animal"], "animal: a 6 x 5 deer, up to 8 per cell"),
    ("circle", COLOURS["SEARCH"], "poacher: SEARCH"),
    ("circle", COLOURS["HUNT"], "poacher: HUNT"),
    ("circle", COLOURS["FLEE"], "poacher: FLEE"),
    ("square", COLOURS["team"], "ranger team (dashed line = target)"),
    ("diamond", COLOURS["evidence"], "evidence item"),
    ("house", PALETTE["roof"], "ranger station"),
    ("house", PALETTE["roof_lo"], "cottage: scenery"),
    ("gate", PALETTE["wood"], "entry gate"),
    ("cell", PALETTE["risk"], "risk map R (switch)"),
    ("cell", PALETTE["threat"], "threat map T (switch)"),
    ("cell", PALETTE["visits"], "team occupancy (switch)"),
    ("cell", PALETTE["kills"], "kill sites (switch)"),
)

OVERLAY_KEYS = ("risk", "threat", "detection", "visits", "kills")
OVERLAY_LABELS = {"risk": "risk R", "threat": "threat T", "detection": "detection",
                  "visits": "occupancy", "kills": "kill sites"}


# ------------------------------------------------------------------------------------ map: SVG marker layer
def _f(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def map_svg_layer(snap: state.Snapshot, flags: OverlayFlags) -> str:
    """Markers and lines in cell units: viewBox is (0, 0, W, H), park cell (x, y) is centred on
    (x + 0.5, H - y - 0.5), so the lower-left origin of the park is the lower-left of the picture.
    Every marker has a dark outline and a light halo, so it reads on forest, grass and rock alike."""
    W, H = snap.width, snap.height

    def px(x):
        return x + 0.5

    def py(y):
        return H - y - 0.5

    out: list[str] = []
    sx, sy = snap.station                                           # hover targets over the painted station and gates
    out.append(f'<rect x="{_f(px(sx) - 1.1)}" y="{_f(py(sy) - 0.9)}" width="2.2" height="1.8" fill="transparent">'
               f'<title>ranger station ({sx}, {sy})</title></rect>')
    for (ex, ey) in snap.entry_points:
        out.append(f'<rect x="{_f(px(ex) - 0.6)}" y="{_f(py(ey) - 0.5)}" width="1.2" height="1" fill="transparent">'
                   f'<title>entry gate ({ex}, {ey})</title></rect>')
    if flags.detection:
        for (x0, y0, x1, y1) in snap.detection_boxes:
            rect = f'x="{_f(x0 + 0.5)}" y="{_f(H - y1 - 0.5)}" width="{_f(x1 - x0)}" height="{_f(y1 - y0)}"'
            out.append(f'<rect {rect} fill="none" stroke="#000" stroke-opacity=".42" stroke-width="0.22"/>')
            out.append(f'<rect {rect} fill="#fff" fill-opacity="0.07" stroke="#fff" stroke-width="0.11" '
                       f'stroke-dasharray="0.45 0.3"><title>detection region (d∞ ≤ r_detect)</title></rect>')
    for (ex, ey) in snap.evidence:
        cx, cy, r = px(ex), py(ey), 0.48
        d = f"M{_f(cx)},{_f(cy - r)}L{_f(cx + r)},{_f(cy)}L{_f(cx)},{_f(cy + r)}L{_f(cx - r)},{_f(cy)}Z"
        out.append(f'<path d="{d}" fill="{COLOURS["evidence"]}" stroke="#1a1408" stroke-width="0.15">'
                   f'<title>evidence ({ex}, {ey})</title></path>')
    for t in snap.teams:                                             # target lines under the markers
        if t.target is not None and (t.target[0], t.target[1]) != (t.x, t.y):
            a = (_f(px(t.x)), _f(py(t.y)), _f(px(t.target[0])), _f(py(t.target[1])))
            out.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{a[2]}" y2="{a[3]}" stroke="#000" stroke-opacity=".45" stroke-width="0.32"/>')
            out.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{a[2]}" y2="{a[3]}" stroke="#8cc8ef" stroke-width="0.17" stroke-dasharray="0.5 0.35"/>')
            out.append(f'<circle cx="{a[2]}" cy="{a[3]}" r="0.58" fill="none" stroke="#000" stroke-opacity=".45" stroke-width="0.30"/>')
            out.append(f'<circle cx="{a[2]}" cy="{a[3]}" r="0.58" fill="none" stroke="#8cc8ef" stroke-width="0.16">'
                       f'<title>team {t.index} target {t.target}</title></circle>')
    for pm in snap.poachers:
        r = 0.68 if pm.mode == "HUNT" else 0.56
        out.append(f'<circle cx="{_f(px(pm.x))}" cy="{_f(py(pm.y))}" r="{_f(r + 0.14)}" fill="#fff" fill-opacity=".82"/>')
        out.append(f'<circle cx="{_f(px(pm.x))}" cy="{_f(py(pm.y))}" r="{r}" fill="{COLOURS[pm.mode]}" stroke="#14100a" '
                   f'stroke-width="0.16"><title>poacher {pm.uid}: {pm.mode}, kills this trip {pm.kills}, cell ({pm.x}, {pm.y})</title></circle>')
        # a tiny mode glyph: magnifier (SEARCH), crosshair (HUNT), chevron (FLEE)
        if pm.mode == "HUNT":
            out.append(f'<path d="M{_f(px(pm.x) - 0.24)},{_f(py(pm.y))}h0.48M{_f(px(pm.x))},{_f(py(pm.y) - 0.24)}v0.48" '
                       f'stroke="#fff" stroke-width="0.10"/>')
        elif pm.mode == "SEARCH":
            out.append(f'<circle cx="{_f(px(pm.x) - 0.05)}" cy="{_f(py(pm.y) - 0.05)}" r="0.15" fill="none" stroke="#fff" stroke-width="0.09"/>')
            out.append(f'<path d="M{_f(px(pm.x) + 0.08)},{_f(py(pm.y) + 0.08)}l0.16,0.16" stroke="#fff" stroke-width="0.09"/>')
        else:
            out.append(f'<path d="M{_f(px(pm.x) - 0.18)},{_f(py(pm.y) + 0.12)}L{_f(px(pm.x))},{_f(py(pm.y) - 0.12)}'
                       f'L{_f(px(pm.x) + 0.18)},{_f(py(pm.y) + 0.12)}" fill="none" stroke="#fff" stroke-width="0.10"/>')
    for t in snap.teams:
        cx, cy = px(t.x), py(t.y)
        tgt = "none yet" if t.target is None else f"({t.target[0]}, {t.target[1]})"
        out.append(f'<rect x="{_f(cx - 0.68)}" y="{_f(cy - 0.68)}" width="1.36" height="1.36" rx="0.18" fill="#0b0b0b" fill-opacity=".72"/>')
        out.append(f'<rect x="{_f(cx - 0.58)}" y="{_f(cy - 0.58)}" width="1.16" height="1.16" rx="0.14" fill="{COLOURS["team"]}" stroke="#fff" '
                   f'stroke-width="0.13"><title>team {t.index} at ({t.x}, {t.y}), target {tgt}</title></rect>')
        out.append(f'<text x="{_f(cx)}" y="{_f(cy + 0.04)}" text-anchor="middle" dominant-baseline="central" '
                   f'font-size="0.86" font-weight="700" fill="#fff" font-family="system-ui,sans-serif">{t.index}</text>')
    return (f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" shape-rendering="crispEdges" '
            f'style="position:absolute;inset:0;width:100%;height:100%">' + "".join(out) + "</svg>")


@lru_cache(maxsize=8)
def _terrain_html(uri: str) -> str:
    """The static painted terrain as an ``<img>``. Kept for callers that want a single element; the app
    itself uses :func:`terrain_style`, which sends the same PNG once as a CSS background."""
    return (f'<img alt="" src="{uri}" style="position:absolute;inset:0;width:100%;height:100%;'
            f'image-rendering:pixelated;display:block"/>')


def terrain_class(uri: str) -> str:
    """A stable CSS class name for one painted park (same park -> same class)."""
    return "wlf-t-" + hashlib.blake2b(uri.encode("ascii"), digest_size=6).hexdigest()


def terrain_style(uri: str, cls: str | None = None) -> str:
    """CSS that installs the static terrain as the map background. Emitted OUTSIDE the auto-refreshing
    fragment, so the ~40 KB data URI crosses the websocket once per park instead of once per frame."""
    cls = cls or terrain_class(uri)
    return (f"<style>.{cls}{{background-image:url('{uri}');background-size:100% 100%;"
            f"background-repeat:no-repeat;image-rendering:pixelated}}</style>")


def render_dynamic_html(snap: state.Snapshot, flags: OverlayFlags) -> str:
    """Per-frame layer: transparent PNG (animals + enabled overlays) and the SVG markers."""
    uri = terrain.dynamic_uri(snap.layers, flags)
    return (f'<img alt="park map" src="{uri}" style="position:absolute;inset:0;width:100%;height:100%;'
            f'image-rendering:pixelated;display:block"/>' + map_svg_layer(snap, flags))


def map_html(model, flags: OverlayFlags, title: str | None = None, size_px: int = MAP_PX,
             terrain_cls: str | None = None) -> str:
    """One complete map block: header, static terrain (CSS background) and the per-frame layer.

    ``terrain_cls`` must match the class emitted by :func:`terrain_style` outside the fragment. When it
    is omitted the class is derived from the terrain URI, so a standalone caller still works."""
    p = model.params
    uri = terrain.terrain_uri(model.habitat, p.station, p.entry_points, getattr(model, "seed", 0))
    cls = terrain_cls or terrain_class(uri)
    header = title or _map_header(model)
    return (f'<div class="wlf-mapcard" style="width:{size_px}px">{header}'
            f'<div class="wlf-map {cls}" style="width:{size_px}px;height:{size_px}px">'
            f'{render_dynamic_html(state.snapshot(model), flags)}</div></div>')


# ------------------------------------------------------------------------------------ legend / counters
def _swatch(shape: str, colour: str) -> str:
    ink = 'stroke="#222" stroke-width="1"'
    body = {
        "circle": f'<circle cx="7" cy="7" r="5" fill="{colour}" {ink}/>',
        "square": f'<rect x="2" y="2" width="10" height="10" rx="2" fill="{colour}" {ink}/>',
        "diamond": f'<polygon points="7,1 13,7 7,13 1,7" fill="{colour}" {ink}/>',
        "cell": f'<rect x="1.5" y="1.5" width="11" height="11" rx="2" fill="{colour}" {ink}/>',
        "dot": (f'<rect x="3" y="4" width="8" height="4" rx="1.5" fill="{colour}" {ink}/>'
                f'<rect x="3" y="8" width="8" height="2" fill="#33210f"/>'),
        "house": (f'<polygon points="1,7.2 7,1 13,7.2" fill="{colour}" {ink}/>'
                  f'<rect x="2.5" y="7.2" width="9" height="5.2" fill="{PALETTE["wall"]}" {ink}/>'),
        "gate": (f'<rect x="1" y="2" width="2.4" height="10" fill="{colour}" {ink}/>'
                 f'<rect x="10.6" y="2" width="2.4" height="10" fill="{colour}" {ink}/>'
                 f'<rect x="1" y="2" width="12" height="2.2" fill="{colour}" {ink}/>'),
    }[shape]
    return f'<svg width="14" height="14" viewBox="0 0 14 14" style="vertical-align:-3px;margin-right:5px">{body}</svg>'


def legend_html() -> str:
    items = "".join(f'<span class="wlf-leg">{_swatch(s, c)}{label}</span>' for s, c, label in LEGEND)
    return f'<div class="wlf-legend">{items}</div>'


def _activity_html(snap: state.Snapshot) -> str:
    """A compact 'at a glance' strip under the KPI tiles: poacher modes and map coverage."""
    animals = snap.layers["animals"]
    occupied = int((animals > 0).sum())
    visited = int((snap.layers["visits"] > 0).sum())
    killsites = int((snap.layers["kills"] > 0).sum())
    cells = snap.width * snap.height
    modes = {m: sum(pm.mode == m for pm in snap.poachers) for m in ("SEARCH", "HUNT", "FLEE")}
    mode_bits = "".join(
        f'<span class="wlf-mode"><i style="background:{COLOURS[m]}"></i>{m.title()} <b>{n}</b></span>'
        for m, n in modes.items())

    def mini(label, value, sub):
        return (f'<div class="wlf-mini"><div class="wlf-mini-label">{label}</div>'
                f'<div class="wlf-mini-value">{value}</div><div class="wlf-mini-sub">{sub}</div></div>')

    return (
        '<div class="wlf-activity">'
        f'<div class="wlf-act-head"><span>At a glance</span><span class="wlf-sub">{mode_bits}</span></div>'
        '<div class="wlf-minis">'
        + mini("occupied cells", occupied, f"{100.0 * occupied / cells:.0f}% of the park")
        + mini("team coverage", visited, "cells visited")
        + mini("evidence", len(snap.evidence), "items on the map")
        + mini("kill sites", killsites, "cells with kills")
        + '</div></div>'
    )


def render_counters_html(c: state.Counters, params: Params, seed: int,
                         snap: state.Snapshot | None = None) -> str:
    done = c.tick >= c.horizon
    phase_col = "#7b7464" if c.phase == state.BURN_IN else "#3f6b3a"
    pct = 100.0 * min(c.tick, c.horizon) / c.horizon

    def tile(label, value, colour):
        return (f'<div class="wlf-kpi" style="border-top-color:{colour}">'
                f'<div class="wlf-kpi-label">{label}</div><div class="wlf-kpi-value">{value}</div></div>')

    tiles = "".join([
        tile("animals N", c.n_animals, COLOURS["series_N"]),
        tile("kills P", c.kills, COLOURS["series_P"]),
        tile("arrests A", c.arrests, COLOURS["series_A"]),
        tile("active poachers", c.n_poachers, COLOURS["series_poachers"]),
        tile("detections", c.detections, "#3f7f86"),
    ])
    state_note = (f'<span class="wlf-note-strong">finished at tick {c.horizon}, press Reset</span>' if done else "")
    return (
        f'<div>'
        f'<div class="wlf-head"><div>'
        f'<span class="wlf-title">Live counters</span> <span class="wlf-sub">tick {c.tick} · {c.phase}</span>'
        f'</div><span class="wlf-pill" style="background:{phase_col}">{c.phase}</span>{state_note}</div>'
        f'<div class="wlf-progress"><div style="width:{pct:.1f}%;background:{phase_col}"></div></div>'
        f'<div class="wlf-sub" style="margin:-2px 0 8px">burn-in = ticks 1–{c.burn_in} · evaluation from tick {c.burn_in + 1} to {c.horizon}</div>'
        f'<div class="wlf-kpis">{tiles}</div>'
        f'<div class="wlf-chips">'
        f'<span class="wlf-chip">policy <b>{params.policy}</b></span>'
        f'<span class="wlf-chip">learning <b>{"ON" if params.learning else "OFF"}</b></span>'
        f'<span class="wlf-chip"><b>{params.n_teams}</b> teams</span>'
        f'<span class="wlf-chip">seed <b>{seed}</b></span>'
        f'<span class="wlf-chip">p_detect <b>{params.p_detect:g}</b></span>'
        f'<span class="wlf-chip">p_arrival <b>{params.p_arrival:g}</b></span>'
        f'<span class="wlf-chip">max poachers <b>{params.max_poachers}</b></span>'
        f'<span class="wlf-chip">tau <b>{params.tau:g}</b></span></div>'
        + (_activity_html(snap) if snap is not None else "")
        + '<div class="wlf-read"><div class="wlf-read-title">Reading the run</div><ul>'
          '<li><b>N</b> animals, <b>P</b> cumulative kills, <b>A</b> arrests; detections are what make arrests possible.</li>'
          '<li><b>R</b> and <b>T</b> are the hot-spot risk and threat surfaces; the occupancy map shows where teams have been.</li>'
          '<li>Burn-in is animals only. Teams and poachers enter at tick B+1; hover any marker for detail.</li>'
          '</ul></div>'
        + '<div class="wlf-note" style="margin-top:6px">Parameters apply on <b>Reset</b>.</div></div>'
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
                       panel_h: int = 72, gap: int = 8) -> str:
    """Four stacked small multiples (own y-axis each) sharing one x-axis 0..B+T, burn-in shaded and the
    boundary marked at tick B+1. FIXED height (about 350 px), fluid width: every panel is an SVG drawn in
    a 1000 x 100 box and stretched to the available width (``preserveAspectRatio="none"``, strokes keep
    their pixel width), and all text is HTML placed by percentage, so nothing is clipped or distorted at
    any window size. ``items`` = [(label, History, colour or None)]; with more than one item (compare
    mode) the colour identifies the model, otherwise each series has its own colour."""
    B, horizon = p.B, p.n_steps
    bpct = 100.0 * (B + 1) / horizon
    bx = 1000.0 * (B + 1) / horizon
    hists = [h for _, h, _ in items]
    margin = "margin:0 6px 0 42px"
    out = [f'<div style="font:11px/1.2 system-ui,sans-serif;padding:0 2px;max-height:{CELL_MAX_PX}px;overflow:hidden">',
           '<div class="wlf-head" style="margin-bottom:4px"><div>'
           '<span class="wlf-title">Population &amp; enforcement</span> '
           '<span class="wlf-sub">one panel per series · independent y-axis</span></div></div>',
           f'<div style="position:relative;height:16px;{margin}">'
           f'<span style="position:absolute;right:{100 - bpct:.2f}%;padding-right:4px;opacity:.75;white-space:nowrap">burn-in</span>'
           f'<span style="position:absolute;left:{bpct:.2f}%;padding-left:4px;opacity:.75;white-space:nowrap">evaluation (from tick B+1 = {B + 1})</span></div>']
    for name in state.SERIES:
        ymax = _y_max(name, hists, p)
        svg = [f'<rect x="0" y="0" width="{bx:.1f}" height="100" fill="currentColor" opacity=".08"/>',
               f'<line x1="{bx:.1f}" y1="0" x2="{bx:.1f}" y2="100" stroke="currentColor" stroke-opacity=".8" '
               f'stroke-dasharray="4 3" vector-effect="non-scaling-stroke"/>']
        for frac in (0.25, 0.5, 0.75):
            y = 100.0 * (1.0 - frac)
            svg.append(f'<line x1="0" y1="{y:.1f}" x2="1000" y2="{y:.1f}" stroke="currentColor" stroke-opacity=".08" '
                       f'stroke-width="0.7" vector-effect="non-scaling-stroke"/>')
        labels = []
        for label, h, colour in items:
            col = colour or COLOURS[f"series_{name}"]
            if len(h):
                xs, ys = state.downsample(h.ticks, h.series(name))
                pts = " ".join(f"{1000.0 * float(a) / horizon:.1f},{100.0 * (1.0 - float(b) / ymax):.1f}" for a, b in zip(xs, ys))
                last_x = 1000.0 * float(xs[-1]) / horizon
                svg.append(f'<polygon points="0,100 {pts} {last_x:.1f},100" fill="{col}" fill-opacity=".10"/>')
                svg.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.9" '
                           f'stroke-linejoin="round" vector-effect="non-scaling-stroke"/>')
                labels.append((label, int(h.series(name)[-1]), col))
        if len(items) == 1:
            head = f'{SERIES_TITLES[name]} = {labels[0][1] if labels else "–"}'
            right = ""
        else:
            head = SERIES_TITLES[name]
            right = ('<span style="position:absolute;right:6px;top:2px;font-weight:600">'
                     + "&#160;&#160;".join(f'<span style="color:{c}">{lb}: {v}</span>' for lb, v, c in reversed(labels)) + "</span>")
        out.append(
            f'<div style="display:flex;gap:4px;height:{panel_h}px;margin:0 6px {gap}px 0">'
            f'<div style="position:relative;width:38px;flex:0 0 38px;font-size:10px;color:var(--wlf-muted)">'
            f'<span style="position:absolute;right:2px;top:-1px">{int(ymax)}</span>'
            f'<span style="position:absolute;right:2px;bottom:-2px">0</span></div>'
            f'<div style="position:relative;flex:1;border:1px solid var(--wlf-border);'
            f'border-radius:6px;overflow:hidden;background:var(--wlf-card2)">'
            f'<svg viewBox="0 0 1000 100" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg" '
            f'style="position:absolute;inset:0;width:100%;height:100%">{"".join(svg)}</svg>'
            f'<span style="position:absolute;left:calc({bpct:.2f}% + 6px);top:3px;font-weight:650;white-space:nowrap;'
            f'color:var(--wlf-ink);background:var(--wlf-card2);padding:0 3px;border-radius:3px">{head}</span>'
            f'<span style="position:absolute;right:4px;top:2px;font-weight:600;background:var(--wlf-card2);'
            f'padding:0 3px;border-radius:3px">{right}</span>'
            f'<span style="position:absolute;right:6px;bottom:2px;opacity:.55;font-size:9.5px">{SERIES_UNITS[name]}</span></div></div>')
    ticks = sorted({0, B + 1, horizon // 3, 2 * horizon // 3, horizon})
    out.append(f'<div style="position:relative;height:14px;{margin}">'
               + "".join(f'<span style="position:absolute;left:{100.0 * t / horizon:.2f}%;transform:translateX({"-100%" if t == horizon else "-50%"});opacity:.75">{t}</span>' for t in ticks)
               + "</div></div>")
    return "".join(out)


# ------------------------------------------------------------------------------------ map header / compass
def _map_header(model) -> str:
    p = model.params
    phase = "burn-in" if model.steps <= p.B else "evaluation"
    return (f'<div class="wlf-head" style="margin:0 0 3px"><div>'
            f'<span class="wlf-title">Park map</span> '
            f'<span class="wlf-sub">policy <b>{p.policy}</b> · seed <b>{getattr(model, "seed", 0)}</b> · {phase}</span>'
            f'</div><span class="wlf-sub" style="margin-left:auto">origin (0,0) lower-left</span></div>')


def _compass_html() -> str:
    return (
        '<div class="wlf-compass">'
        '<svg viewBox="0 0 44 44" width="44" height="44" aria-label="north is up">'
        '<circle cx="22" cy="22" r="20" fill="none" stroke="currentColor" stroke-opacity=".28"/>'
        '<path d="M22 5 L27 24 L22 21 L17 24 Z" fill="currentColor" fill-opacity=".85"/>'
        '<text x="22" y="40" text-anchor="middle" font-size="9" fill="currentColor" font-family="system-ui,sans-serif">N</text>'
        '</svg></div>'
        '<div class="wlf-scale"><span style="width:54px"></span>10 cells</div>'
    )


# ------------------------------------------------------------------------------------ parameters / factory
CONTROL_KEYS = ("policy", "learning", "n_teams", "p_detect", "p_arrival", "max_poachers", "tau")
_INT_KEYS, _FLOAT_KEYS = ("n_teams", "max_poachers"), ("p_detect", "p_arrival", "tau")


def load_calibrated(path: Path | str = CALIBRATED_JSON) -> tuple[dict, str]:
    """Overrides from ``experiments/calibrated_params.json`` (via ``experiments.configs.load_base``) plus a
    note for the UI. Fails soft: any problem (file absent, ``experiments`` not importable, unknown or
    invalid keys) gives ``({}, <reason>)`` and the app starts from the built-in defaults."""
    path = Path(path)
    if not path.exists():
        return {}, "built-in Params defaults (no experiments/calibrated_params.json)"
    try:
        try:
            from experiments.configs import load_base
        except ImportError:
            if not (REPO_ROOT / "experiments" / "configs.py").exists():
                raise
            if str(REPO_ROOT) not in sys.path:                    # repo checkout, `experiments` not importable yet
                sys.path.append(str(REPO_ROOT))
            from experiments.configs import load_base
        base = dict(load_base(path))
        build_params(base)                                        # validate: unknown / invalid keys -> except
        return base, f"experiments/calibrated_params.json ({len(base)} overrides)"
    except Exception as exc:                                      # noqa: BLE001  (fail soft by design)
        return {}, f"built-in Params defaults (calibrated_params.json not used: {type(exc).__name__})"


BASE_OVERRIDES, SOURCE_NOTE = load_calibrated()


def coerce_seed(value, default: int = 0) -> int:
    """Seed from the free-text input: ints, integral floats and numeric strings; anything else (empty,
    text, negative, not integral) falls back to ``default``, because SeedSequence needs an int >= 0."""
    try:
        f = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f) or f != int(f) or f < 0:
        return default
    return int(f)


def default_controls(base: dict | None = None) -> dict:
    """The initial value of every flat control: Params defaults overlaid by the calibrated overrides."""
    p = build_params(BASE_OVERRIDES if base is None else base)
    return {k: getattr(p, k) for k in CONTROL_KEYS}


def make_params(flat: dict, base: dict | None = None) -> Params:
    """Flat control values (+ calibrated overrides ``base``) -> frozen ``Params``. Controls win over base.
    Unknown keys in ``flat`` are ignored; ``seed`` is not a Params field and is handled by the model."""
    over = dict(BASE_OVERRIDES if base is None else base)
    for k in CONTROL_KEYS:
        if k in flat and flat[k] is not None:
            v = flat[k]
            over[k] = int(v) if k in _INT_KEYS else float(v) if k in _FLOAT_KEYS else bool(v) if k == "learning" else str(v)
    return build_params(over)


class VizParkModel(ParkModel):
    """ParkModel with a flat-keyword constructor, which is what the Streamlit controls build.

    The signature has explicit keyword arguments and NO ``**kwargs``: ``seed`` is a named argument and goes
    to ``ParkModel(seed=...)`` exactly as in the experiments. The only behaviour added is ``running =
    False`` once tick B+T is reached (the horizon of every experiment), which stops the Play loop and
    shows the "finished" note. Set ``stop_at_horizon = False`` to let the park run on.
    """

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
APP_CSS = """
:root {
  --wlf-bg: #f3eee2; --wlf-card: #fffdf7; --wlf-card2: #f8f3e7;
  --wlf-ink: #2c2a21; --wlf-muted: #6d6657; --wlf-border: #d9cdb5;
  --wlf-green: #3f6b3a; --wlf-green2: #5c8a4c; --wlf-gold: #b98a2e;
  --wlf-clay: #a9553a; --wlf-blue: #3d6f9e;
  --wlf-shadow: 0 2px 10px rgba(60,45,25,.10);
  --wlf-serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
}
html, body, .stApp, [data-testid="stAppViewContainer"] { background: var(--wlf-bg) !important; color: var(--wlf-ink) !important; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: var(--wlf-card2) !important; border-right: 1px solid var(--wlf-border) !important; }
[data-testid="stSidebar"] * { color: var(--wlf-ink); }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-family: var(--wlf-serif); }
[data-testid="stMarkdownContainer"] > p { margin: 0; }
[data-testid="stMarkdownContainer"] { color: var(--wlf-ink); }
.stButton > button { border-radius: 9px !important; font-weight: 600 !important; border: 1px solid var(--wlf-border) !important;
  background: var(--wlf-card) !important; color: var(--wlf-ink) !important; }
.stButton > button:hover { border-color: var(--wlf-green) !important; color: var(--wlf-green) !important; }
.stButton > button[kind="primary"] { background: var(--wlf-green) !important; color: #fff !important; border-color: var(--wlf-green) !important; }
.stButton > button[kind="primary"]:hover { background: var(--wlf-green2) !important; }
.stCheckbox label, .stSelectbox label, .stSlider label, .stNumberInput label { font-size: 12px !important; }
.stCheckbox { margin-bottom: -8px; }
.wlf-card { background: var(--wlf-card) !important; color: var(--wlf-ink) !important;
  border: 1px solid var(--wlf-border); border-radius: 12px; box-shadow: var(--wlf-shadow);
  padding: 12px 14px; height: auto; box-sizing: border-box; overflow: visible; }
.wlf-head { display: flex; align-items: baseline; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }
.wlf-title { font-family: var(--wlf-serif); font-size: 15px; font-weight: 700; color: var(--wlf-ink); }
.wlf-sub { font-size: 11px; color: var(--wlf-muted); }
.wlf-pill { color: #fff; border-radius: 999px; padding: 1px 9px; font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; }
.wlf-progress { height: 6px; background: color-mix(in srgb, var(--wlf-border) 55%, transparent); border-radius: 999px; margin: 5px 0 5px; overflow: hidden; }
.wlf-progress > div { height: 6px; border-radius: 999px; }
.wlf-kpis { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 7px; margin-top: 2px; }
.wlf-kpi { background: var(--wlf-card2); border: 1px solid var(--wlf-border); border-top: 3px solid var(--wlf-green);
  border-radius: 8px; padding: 6px 8px; min-width: 0; }
.wlf-kpi-label { font-size: 9px; color: var(--wlf-muted); white-space: normal; overflow: visible;
  text-overflow: clip; line-height: 1.12; min-height: 21px; word-break: keep-all; overflow-wrap: normal; hyphens: none; }
.wlf-kpi-value { font-size: 21px; font-weight: 750; font-variant-numeric: tabular-nums; line-height: 1.15; }
.wlf-chips { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 10px; }
.wlf-chip { font-size: 10.5px; color: var(--wlf-muted); background: var(--wlf-card2); border: 1px solid var(--wlf-border);
  border-radius: 999px; padding: 2px 8px; }
.wlf-chip b { color: var(--wlf-ink); }
.wlf-note { font-size: 10.5px; color: var(--wlf-muted); line-height: 1.45; }
.wlf-note-strong { font-size: 10.5px; color: var(--wlf-clay); font-weight: 700; }
.wlf-legend { display: grid; grid-template-columns: 1fr 1fr; gap: 4px 10px; font-size: 10.5px; color: var(--wlf-ink); }
.wlf-leg { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.wlf-activity { margin-top: 11px; border-top: 1px dashed var(--wlf-border); padding-top: 8px; }
.wlf-act-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 5px;
  font-size: 11px; font-weight: 700; letter-spacing: .02em; color: var(--wlf-ink); }
.wlf-mode { display: inline-flex; align-items: center; gap: 4px; margin-left: 9px; font-size: 10.5px; font-weight: 500; color: var(--wlf-muted); }
.wlf-mode i { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
.wlf-mode b { color: var(--wlf-ink); }
.wlf-minis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; }
.wlf-mini { background: var(--wlf-card2); border: 1px solid var(--wlf-border); border-radius: 7px; padding: 5px 8px; min-width: 0; }
.wlf-mini-label { font-size: 9.5px; color: var(--wlf-muted); text-transform: uppercase; letter-spacing: .04em; white-space: normal; line-height: 1.1; min-height: 20px; }
.wlf-mini-value { font-size: 16px; font-weight: 700; line-height: 1.2; font-variant-numeric: tabular-nums; }
.wlf-mini-sub { font-size: 9.5px; color: var(--wlf-muted); white-space: normal; line-height: 1.1; }
.wlf-read { margin-top: 10px; border-top: 1px dashed var(--wlf-border); padding-top: 7px; }
.wlf-read-title { font-size: 11px; font-weight: 700; letter-spacing: .02em; margin-bottom: 3px; }
.wlf-read ul { margin: 0; padding-left: 15px; columns: 2; column-gap: 16px; }
.wlf-read li { font-size: 10px; line-height: 1.4; color: var(--wlf-muted); margin-bottom: 2px; break-inside: avoid; }
.wlf-read b { color: var(--wlf-ink); }
.wlf-rail-title { font-family: var(--wlf-serif); font-size: 12px; font-weight: 700; margin: 0 0 2px; color: var(--wlf-ink); }
.wlf-compass { margin-top: 4px; color: var(--wlf-muted); }
.wlf-scale { font-size: 9.5px; color: var(--wlf-muted); display: flex; align-items: center; gap: 6px; margin-top: 2px; }
.wlf-scale span { display: inline-block; height: 2px; background: var(--wlf-muted); position: relative; }
.wlf-scale span::before, .wlf-scale span::after { content: ""; position: absolute; top: -3px; width: 2px; height: 8px; background: var(--wlf-muted); }
.wlf-scale span::before { left: 0; } .wlf-scale span::after { right: 0; }
.wlf-mapcard { display: inline-block; }
.wlf-map { position: relative; background-color: #26452a; border-radius: 6px; overflow: hidden;
  box-shadow: 0 0 0 2px #2b2b22, 0 4px 12px rgba(0,0,0,.28); }
[data-testid="stAppDeployButton"] { display: none !important; }
@media (max-width: 900px) {
  .wlf-kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .wlf-legend { grid-template-columns: 1fr; }
}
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


def _overlay_controls(prefix: str, columns: int = 3) -> OverlayFlags:
    """Five real Streamlit checkboxes (so they work while the fragment is auto-refreshing)."""
    st.markdown('<div class="wlf-rail-title">Overlays</div>', unsafe_allow_html=True)
    cols = st.columns(max(1, columns), gap="small")
    for i, key in enumerate(OVERLAY_KEYS):
        with cols[i % len(cols)]:
            st.checkbox(OVERLAY_LABELS[key], key=f"{prefix}_ov_{key}")
    return _overlay_flags(prefix)


def _playback_controls(prefix: str, model, on_reset):
    """Play / pause, one tick, reset. Returns the (possibly rebuilt) model.

    Reset rebuilds the model, so the terrain CSS outside the fragment is stale: ask for a full app rerun,
    which re-emits the static background once for the new park.
    """
    playing = bool(st.session_state.get(f"{prefix}_playing", False))
    c1, c2, c3, c4 = st.columns([1.05, 0.8, 0.8, 2.35])
    if c1.button("❚❚ Pause" if playing else "▶ Play", key=f"{prefix}_play",
                 type="primary" if not playing else "secondary", use_container_width=True):
        st.session_state[f"{prefix}_playing"] = not playing
    if c2.button("Step", key=f"{prefix}_step", use_container_width=True):
        st.session_state[f"{prefix}_playing"] = False
        if getattr(model, "running", True):
            model.step()
    if c3.button("Reset", key=f"{prefix}_reset", use_container_width=True):
        st.session_state[f"{prefix}_playing"] = False
        on_reset()
        st.rerun(scope="app")
    c4.caption(f"tick {getattr(model, 'steps', 0)} · {getattr(model.params, 'policy', '')} · "
               f"seed {getattr(model, 'seed', 0)} · parameters apply on Reset")
    return model


def _advance(model, prefix: str) -> None:
    if not st.session_state.get(f"{prefix}_playing", False):
        return
    n = int(st.session_state.get(f"{prefix}_ticks", 1))
    for _ in range(max(1, n)):
        if not getattr(model, "running", True):
            st.session_state[f"{prefix}_playing"] = False
            break
        model.step()
    if not getattr(model, "running", True):
        st.session_state[f"{prefix}_playing"] = False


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


def _apply_query_params() -> None:
    """Optional deep link: ?policy=hot&seed=3&advance=400 sets the initial run. Only applied once, when the
    session has no model yet; later sidebar edits and Reset behave normally."""
    qp = st.query_params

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
    for key, lo, hi, cast in (("n_teams", 0, 6, int), ("p_detect", 0.0, 1.0, float),
                              ("p_arrival", 0.0, 0.2, float), ("max_poachers", 1, 10, int),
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


def _init_live() -> None:
    d = default_controls()
    defaults = {
        "live_policy": d["policy"], "live_learning": d["learning"], "live_n_teams": d["n_teams"],
        "live_seed": 0, "live_p_detect": d["p_detect"], "live_p_arrival": d["p_arrival"],
        "live_max_poachers": d["max_poachers"], "live_tau": d["tau"], "live_ticks": 1,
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


def _live_sidebar() -> None:
    d = default_controls()
    with st.sidebar:
        st.header("Run parameters")
        st.selectbox("Patrol policy (ran / fix / hot / ada)", list(POLICIES), key="live_policy")
        st.checkbox(f"Poacher learning ON (lambda = {build_params(BASE_OVERRIDES).lam:g}; OFF = 0)", key="live_learning")
        st.slider("Ranger teams n_teams", 0, max(6, int(d["n_teams"])), step=1, key="live_n_teams")
        st.number_input("Seed (integer >= 0)", min_value=0, step=1, key="live_seed")
        st.slider("Detection probability p_detect", 0.0, 1.0, step=0.05, key="live_p_detect")
        st.slider("Arrival probability p_arrival", 0.0, 0.2, step=0.005, key="live_p_arrival")
        st.slider("Max simultaneous poachers", 1, max(10, int(d["max_poachers"])), step=1, key="live_max_poachers")
        st.slider("Adaptive softmax temperature tau (ada only)", 0.25, 4.0, step=0.25, key="live_tau")
        st.slider("Ticks per frame", 1, 25, step=1, key="live_ticks")
        if st.button("Apply & reset run", use_container_width=True):
            _reset_live()
            st.rerun()
        st.caption(SOURCE_NOTE)


@st.fragment(run_every=LIVE_INTERVAL_S)
def _live_fragment() -> None:
    model = st.session_state.live_model
    model = _playback_controls("live", model, _reset_live)
    _advance(model, "live")
    flags = _overlay_flags("live")

    left, right = st.columns([1.28, 1.0], gap="medium")
    with left:
        st.markdown(map_html(model, flags), unsafe_allow_html=True)
        _overlay_controls("live", columns=3)
        st.markdown(_compass_html()
                    + '<div class="wlf-note" style="margin-top:6px">Scenery: rock, trails, stream, cottages. '
                      'Hover markers for detail.</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="wlf-card">' + render_counters_html(
            state.counters(model), model.params, model.seed, state.snapshot(model)) + '</div>',
            unsafe_allow_html=True)

    st.markdown('<div class="wlf-card" style="margin-top:10px">' + render_series_html(
        [("", state.history(model), None)], model.params) + '</div>', unsafe_allow_html=True)
    st.markdown('<div class="wlf-card" style="margin-top:10px">'
                '<div class="wlf-head"><div><span class="wlf-title">Legend &amp; notes</span> '
                '<span class="wlf-sub">what the map is showing</span></div></div>'
                + legend_html()
                + '<div class="wlf-note" style="margin-top:8px">'
                f'<b>Defaults:</b> {SOURCE_NOTE}. Forest, meadow and golden fields are the habitat grid; '
                'rock, trails, the stream and the cottages are scenery. The map origin (0, 0) is the lower-left corner.'
                '<br><br><b>Speed:</b> raise <b>Ticks per frame</b> to run faster; the timer refreshes about 6.7 times '
                'per second.</div></div>', unsafe_allow_html=True)


def _live_page() -> None:
    _init_live()
    _live_sidebar()
    model = st.session_state.live_model
    uri = terrain.terrain_uri(model.habitat, model.params.station, model.params.entry_points, model.seed)
    st.markdown(terrain_style(uri), unsafe_allow_html=True)      # once per park, outside the fragment
    _live_fragment()


# ------------------------------------------------------------------------------------ the page
def main() -> None:
    st.set_page_config(page_title="Poachers vs ranger patrols", page_icon="🦌", layout="wide",
                       initial_sidebar_state="expanded")
    _inject_css()
    default_page = 1 if str(st.query_params.get("page", "")).lower() in ("compare", "1") else 0
    page = st.sidebar.radio("View", ("Live", "Compare"), key="view_page", horizontal=True, index=default_page)
    if page == "Compare":
        from wildlife.viz import compare
        compare.render_page()
    else:
        _live_page()


if __name__ == "__main__":
    main()
