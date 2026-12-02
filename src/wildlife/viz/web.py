"""Live visualisation of ParkModel as a Solara web app on Mesa's SolaraViz.

    pip install -e ".[viz]"
    solara run src/wildlife/viz/web.py

The app only OBSERVES the model: SolaraViz calls ``model.step()``; every number drawn here comes from
``wildlife.viz.state``. This is the only module (besides ``compare.py``) that imports ``solara`` or
``mesa.visualization``.

Why custom components? Mesa 3.5.4's ``make_space_component`` is deprecated (FutureWarning, removed in
Mesa 4.0), ``SpaceRenderer`` cannot draw NumPy overlays, agent modes or team-target lines, and
``make_plot_component`` draws every column on ONE y-axis (N ~ 200 hides poachers ~ 3) and rebuilds a
DataFrame plus a matplotlib figure each step. So the map, the counters and the time-series are plain
``model -> Solara element`` functions.

Look and cost of one frame (the pixel-art painting itself is in ``terrain.py``):
  * the park terrain is a PNG painted once per park and sent once (an unchanged element is never re-sent);
  * each frame sends only a small transparent PNG (animals, overlays) plus an SVG layer (markers, lines);
  * every panel has a FIXED height (SolaraViz's default grid cell is 390 px tall) and a fluid width, so
    nothing is clipped on a wide or a narrow window.
"""
from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

try:                                   # normal case: `pip install -e .`
    import wildlife  # noqa: F401
except ImportError:                    # source checkout without installing: src/ is two levels up
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import solara
from mesa.visualization import SolaraViz

try:                                   # Solara's documented theme setting (env: SOLARA_THEME_SHOW_BANNER): no "runs on Solara" badge
    from solara.server import settings as _solara_settings
    _solara_settings.theme.show_banner = False
except Exception:                      # noqa: BLE001  (cosmetic only; never block the app)
    pass

from wildlife import ParkModel
from wildlife.params import POLICIES, Params
from wildlife.runner import build_params
from wildlife.viz import state, terrain
from wildlife.viz.terrain import PALETTE, OverlayFlags

REPO_ROOT = Path(__file__).resolve().parents[3]
CALIBRATED_JSON = REPO_ROOT / "experiments" / "calibrated_params.json"

PLAY_INTERVAL_MS = 50          # SolaraViz "Play Interval (ms)" slider, initial value
RENDER_INTERVAL = 1            # SolaraViz "Render Interval (steps)" slider, initial value
MAP_PX = terrain.SCALE * 40    # the map is shown 1:1 (360 px) so every painted pixel is a whole screen pixel
CELL_MAX_PX = 372              # usable height of SolaraViz's default 6 x 10 grid cell (390 px): panels stay below it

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
    ("dot", PALETTE["animal"], "animal (a sprite each, up to 8 per cell)"),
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


# ------------------------------------------------------------------------------------ overlay toggles
class Overlays:
    """The five overlay toggles as Solara reactives, shared by every map component in this process."""

    def __init__(self):
        d = OverlayFlags()
        self.risk = solara.reactive(d.risk)
        self.threat = solara.reactive(d.threat)
        self.detection = solara.reactive(d.detection)
        self.visits = solara.reactive(d.visits)
        self.kills = solara.reactive(d.kills)

    def flags(self) -> OverlayFlags:
        # reading .value inside a component render subscribes that component to the toggle
        return OverlayFlags(self.risk.value, self.threat.value, self.detection.value,
                            self.visits.value, self.kills.value)


OVERLAYS = Overlays()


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
    """The static painted terrain. ``lru_cache`` returns the SAME string object every frame, so the widget
    sees an unchanged value and nothing is re-sent to the browser."""
    return (f'<img alt="" src="{uri}" style="position:absolute;inset:0;width:100%;height:100%;'
            f'image-rendering:pixelated;display:block"/>')


def render_dynamic_html(snap: state.Snapshot, flags: OverlayFlags) -> str:
    """Per-frame layer: transparent PNG (animals + enabled overlays) and the SVG markers."""
    uri = terrain.dynamic_uri(snap.layers, flags)
    return (f'<img alt="park map" src="{uri}" style="position:absolute;inset:0;width:100%;height:100%;'
            f'image-rendering:pixelated;display:block"/>' + map_svg_layer(snap, flags))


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
        f'<div style="max-height:{CELL_MAX_PX}px;overflow:auto">'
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
                svg.append(f'<polygon points="0,100 {pts} 1000,100" fill="{col}" fill-opacity=".10"/>')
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


# ------------------------------------------------------------------------------------ components
@solara.component
def OverlayToggles():
    """The five overlay switches (kernel-scoped reactives shared with the map components)."""
    with solara.Column(gap="0px", classes=["wlf-overlays"]):
        solara.HTML(tag="div", unsafe_innerHTML='<div class="wlf-rail-title">Overlays</div>')
        for label, rx in (("risk R", OVERLAYS.risk), ("threat T", OVERLAYS.threat),
                          ("detection", OVERLAYS.detection), ("occupancy", OVERLAYS.visits),
                          ("kills", OVERLAYS.kills)):
            solara.Checkbox(label=label, value=rx, style="margin:0;max-height:28px")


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


def map_component(model, title: str | None = None, size_px: int = MAP_PX):
    """Park map: painted terrain (sent once) + animals and the optional R / T / occupancy / kill-site
    overlays (one small transparent PNG per frame) + SVG markers: poachers by mode, teams, target lines,
    evidence, detection regions. The overlay switches sit in the map's right-hand rail."""
    p = model.params
    snap = state.snapshot(model)
    base = _terrain_html(terrain.terrain_uri(model.habitat, p.station, p.entry_points, getattr(model, "seed", 0)))
    dyn = render_dynamic_html(snap, OVERLAYS.flags())
    frame = (f"position:relative;width:{size_px}px;height:{size_px}px;flex:0 0 {size_px}px;background:#26452a;"
             f"border-radius:6px;overflow:hidden;box-shadow:0 0 0 2px #2b2b22,0 4px 12px rgba(0,0,0,.28)")
    with solara.Column(gap="0px", style={"padding": "4px 10px", "height": "100%", "box-sizing": "border-box"}) as col:
        solara.HTML(tag="div", unsafe_innerHTML=(title or _map_header(model)))
        with solara.Row(gap="12px", style={"flex-wrap": "nowrap", "align-items": "flex-start"}):
            with solara.Div(style=frame):
                solara.HTML(tag="div", unsafe_innerHTML=base, style="position:absolute;inset:0")
                solara.HTML(tag="div", unsafe_innerHTML=dyn, style="position:absolute;inset:0")
            with solara.Column(gap="0px", style={"width": "150px", "min-width": "150px", "height": f"{size_px}px"}):
                OverlayToggles()
                solara.HTML(tag="div", unsafe_innerHTML=_compass_html())
                solara.HTML(tag="div", unsafe_innerHTML=(
                    '<div class="wlf-note" style="margin-top:6px">Scenery: rock, trails,<br>stream, cottages.<br>'
                    'Hover markers for detail.</div>'))
    return col


def park_map(model):
    return map_component(model)


def counters_panel(model):
    return solara.HTML(tag="div", classes=["wlf-card"], unsafe_innerHTML=render_counters_html(
        state.counters(model), model.params, model.seed, state.snapshot(model)))


def time_series(model):
    return solara.HTML(tag="div", classes=["wlf-card"], unsafe_innerHTML=render_series_html(
        [("", state.history(model), None)], model.params))


def legend_card(model=None):
    """Colour legend, scenery note and the speed hint: the fourth grid cell."""
    with solara.Column(gap="4px", classes=["wlf-card"], style={"padding": "12px 14px"}) as col:
        solara.HTML(tag="div", unsafe_innerHTML=(
            '<div class="wlf-head"><div><span class="wlf-title">Legend &amp; notes</span> '
            '<span class="wlf-sub">what the map is showing</span></div></div>'))
        solara.HTML(tag="div", unsafe_innerHTML=legend_html())
        solara.HTML(tag="div", unsafe_innerHTML=(
            '<div class="wlf-note" style="margin-top:8px">'
            f'<b>Defaults:</b> {SOURCE_NOTE}. Forest, meadow and golden fields are the habitat grid; '
            'rock, trails, the stream and the cottages are scenery. The map origin (0, 0) is the lower-left corner.<br><br>'
            '<b>Faster playback:</b> raise <b>Render Interval</b> (ticks per frame). Play Interval below ~50 ms with '
            'Render Interval 1 can trigger Solara\'s “too many renders” error.</div>'))
    return col


COMPONENTS = [(park_map, 0), (counters_panel, 0), (time_series, 0), (legend_card, 0)]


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
    """ParkModel with a flat-keyword constructor, which is what SolaraViz's Reset calls.

    SolaraViz re-creates the model as ``type(model)(**flat_model_params)``; ParkModel takes a frozen
    ``Params`` instead, so this thin subclass builds it (``make_params``) and delegates. It adds no random
    draw and does not touch any stream. The signature has explicit keyword arguments and NO ``**kwargs``:
    with ``**kwargs`` SolaraViz would also inject ``scenario=<Scenario>``. ``seed`` is a named argument
    (SolaraViz accepts ``seed``/``rng`` without checking them against the signature) and goes to
    ``ParkModel(seed=...)`` exactly as in the experiments.

    The only behaviour added is ``running = False`` once tick B+T is reached (the horizon of every
    experiment), which makes SolaraViz grey out Play/Step until Reset. Set ``stop_at_horizon = False`` to
    let the park run on.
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


def model_params(base: dict | None = None) -> dict:
    """SolaraViz ``model_params``: dicts understood by ``UserInputs`` (SliderInt, SliderFloat, Select,
    Checkbox, InputText). Applied on Reset only (SolaraViz stores them and re-creates the model)."""
    d = default_controls(base)
    lam = build_params(BASE_OVERRIDES if base is None else base).lam

    def fslider(label, key, lo, hi, step):
        return {"type": "SliderFloat", "label": label, "value": d[key], "min": min(lo, d[key]), "max": max(hi, d[key]), "step": step}

    return {
        "policy": {"type": "Select", "label": "Patrol policy (ran / fix / hot / ada)", "value": d["policy"], "values": list(POLICIES)},
        "learning": {"type": "Checkbox", "label": f"Poacher learning ON (lambda = {lam:g}; OFF = 0)", "value": d["learning"]},
        "n_teams": {"type": "SliderInt", "label": "Ranger teams n_teams", "value": d["n_teams"], "min": 0, "max": max(6, d["n_teams"]), "step": 1},
        "seed": {"type": "InputText", "label": "Seed (integer >= 0)", "value": 0},
        "p_detect": fslider("Detection probability p_detect", "p_detect", 0.0, 1.0, 0.05),
        "p_arrival": fslider("Arrival probability p_arrival", "p_arrival", 0.0, 0.2, 0.005),
        "max_poachers": {"type": "SliderInt", "label": "Max simultaneous poachers", "value": d["max_poachers"],
                         "min": 1, "max": max(10, d["max_poachers"]), "step": 1},
        "tau": fslider("Adaptive softmax temperature tau (ada only)", "tau", 0.25, 4.0, 0.25),
    }


# ------------------------------------------------------------------------------------ the page
APP_CSS = """
:root {
  --wlf-bg: #f3eee2; --wlf-card: #fffdf7; --wlf-card2: #f8f3e7;
  --wlf-ink: #2c2a21; --wlf-muted: #6d6657; --wlf-border: #d9cdb5;
  --wlf-green: #3f6b3a; --wlf-green2: #5c8a4c; --wlf-gold: #b98a2e;
  --wlf-clay: #a9553a; --wlf-blue: #3d6f9e;
  --wlf-shadow: 0 2px 10px rgba(60,45,25,.10);
  --wlf-serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
}
.v-theme--dark, body:has(.v-card.v-theme--dark) {
  --wlf-bg: #141a13; --wlf-card: #1d261b; --wlf-card2: #232e20;
  --wlf-ink: #f1ead8; --wlf-muted: #b7b09d; --wlf-border: #3a4634;
  --wlf-green: #8fbf72; --wlf-green2: #6f9f58; --wlf-gold: #d4b25a;
  --wlf-clay: #d07a5a; --wlf-blue: #7fb0d8;
  --wlf-shadow: 0 2px 12px rgba(0,0,0,.35);
}
body, .v-application { background: var(--wlf-bg) !important; color: var(--wlf-ink) !important; }
.v-navigation-drawer.solara-content-main { background: var(--wlf-bg) !important; border-right: 1px solid var(--wlf-border) !important; }
.v-card { background: var(--wlf-card) !important; color: var(--wlf-ink) !important;
  border: 1px solid var(--wlf-border) !important; border-radius: 12px !important; box-shadow: var(--wlf-shadow) !important; }
.v-card-title { font-family: var(--wlf-serif) !important; font-size: 1.02rem !important; font-weight: 700 !important;
  letter-spacing: .01em; color: var(--wlf-ink) !important; }
.v-btn { text-transform: none !important; letter-spacing: .01em !important; border-radius: 9px !important; font-weight: 600 !important; }
.v-btn.bg-primary { background: var(--wlf-green) !important; color: #fff !important; }
.v-btn.bg-primary:hover { background: var(--wlf-green2) !important; }
.v-slider .v-slider-track__fill { background: var(--wlf-green) !important; }
.v-slider .v-slider-thumb__surface { background: var(--wlf-green) !important; }
.v-checkbox .v-selection-control__input > .v-icon { color: var(--wlf-green) !important; }
.v-field { border-radius: 9px !important; }
.v-tabs { display: none !important; }
.vgl-layout { background: transparent !important; }
.vgl-item__resizer { opacity: 0 !important; }
header.v-app-bar { background: var(--wlf-green) !important; }
header.v-app-bar .v-toolbar-title { color: #fff !important; font-family: var(--wlf-serif) !important; letter-spacing: .02em; }
header.v-app-bar .v-btn { color: #fff !important; }
.wlf-card { background: var(--wlf-card) !important; color: var(--wlf-ink) !important;
  border: 1px solid var(--wlf-border); border-radius: 12px; box-shadow: var(--wlf-shadow);
  padding: 12px 14px; height: 100%; box-sizing: border-box; overflow: hidden; }
.wlf-head { display: flex; align-items: baseline; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }
.wlf-title { font-family: var(--wlf-serif); font-size: 15px; font-weight: 700; color: var(--wlf-ink); }
.wlf-sub { font-size: 11px; color: var(--wlf-muted); }
.wlf-pill { color: #fff; border-radius: 999px; padding: 1px 9px; font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; }
.wlf-progress { height: 6px; background: color-mix(in srgb, var(--wlf-border) 55%, transparent); border-radius: 999px; margin: 5px 0 5px; overflow: hidden; }
.wlf-progress > div { height: 6px; border-radius: 999px; }
.wlf-kpis { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 7px; margin-top: 2px; }
.wlf-kpi { background: var(--wlf-card2); border: 1px solid var(--wlf-border); border-top: 3px solid var(--wlf-green);
  border-radius: 8px; padding: 6px 8px; min-width: 0; }
.wlf-kpi-label { font-size: 10px; color: var(--wlf-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.wlf-kpi-value { font-size: 22px; font-weight: 750; font-variant-numeric: tabular-nums; line-height: 1.15; }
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
.wlf-mini-label { font-size: 9.5px; color: var(--wlf-muted); text-transform: uppercase; letter-spacing: .04em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.wlf-mini-value { font-size: 16px; font-weight: 700; line-height: 1.2; font-variant-numeric: tabular-nums; }
.wlf-mini-sub { font-size: 9.5px; color: var(--wlf-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.wlf-read { margin-top: 10px; border-top: 1px dashed var(--wlf-border); padding-top: 7px; }
.wlf-read-title { font-size: 11px; font-weight: 700; letter-spacing: .02em; margin-bottom: 3px; }
.wlf-read ul { margin: 0; padding-left: 15px; columns: 2; column-gap: 16px; }
.wlf-read li { font-size: 10px; line-height: 1.4; color: var(--wlf-muted); margin-bottom: 2px; break-inside: avoid; }
.wlf-read b { color: var(--wlf-ink); }
.wlf-rail-title { font-family: var(--wlf-serif); font-size: 12px; font-weight: 700; margin: 0 0 2px; color: var(--wlf-ink); }
.wlf-overlays .v-input { margin: 0 !important; }
.wlf-overlays .v-selection-control { min-height: 27px !important; }
.wlf-overlays .v-label { font-size: 11.5px !important; opacity: .92; }
.wlf-compass { margin-top: 10px; color: var(--wlf-muted); }
.wlf-scale { font-size: 9.5px; color: var(--wlf-muted); display: flex; align-items: center; gap: 6px; margin-top: 2px; }
.wlf-scale span { display: inline-block; height: 2px; background: var(--wlf-muted); position: relative; }
.wlf-scale span::before, .wlf-scale span::after { content: ""; position: absolute; top: -3px; width: 2px; height: 8px; background: var(--wlf-muted); }
.wlf-scale span::before { left: 0; } .wlf-scale span::after { right: 0; }
@media (max-width: 900px) {
  .wlf-kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .wlf-legend { grid-template-columns: 1fr; }
}
"""


def apply_theme(force_light: bool = False) -> None:
    """Earthy app colours (forest green, field gold) through Solara's documented ``solara.lab.theme``.
    The theme object belongs to the browser session, so this runs when the page renders, not at import.
    Light is the default (the reference landscape is daylight); the app-bar toggle still switches to dark.
    ``force_light`` is only used once per session (see ``Page``), so the toggle is not overridden on every
    re-render."""
    try:
        from solara.lab import theme
        if force_light:
            theme.dark = False
        light = {"primary": "#3f6b3a", "secondary": "#b98a2e", "background": "#f3eee2", "surface": "#fffdf7",
                 "error": "#a9553a", "info": "#3f7f86", "success": "#4f7a3a", "warning": "#c98a2e"}
        dark = {"primary": "#8fbf72", "secondary": "#d4b25a", "background": "#141a13", "surface": "#1d261b",
                "error": "#d07a5a", "info": "#7fb0d8", "success": "#8fbf72", "warning": "#d4b25a"}
        for variant, colours in ((theme.themes.light, light), (theme.themes.dark, dark)):
            for key, value in colours.items():
                setattr(variant, key, value)
    except Exception:                  # noqa: BLE001  (cosmetic only; never block the app)
        pass


@solara.component
def Page():
    apply_theme()                                      # palette every render (cheap, idempotent)
    solara.use_effect(lambda: apply_theme(force_light=True), [])   # open in daylight, once per session
    solara.Style(APP_CSS)
    # one model per browser session (a module-level model instance would be shared between sessions)
    model = solara.use_memo(lambda: VizParkModel(), [])
    solara.Title("Poachers vs ranger patrols")
    SolaraViz(model, components=list(COMPONENTS), model_params=model_params(),
              name="Poachers vs ranger patrols", play_interval=PLAY_INTERVAL_MS, render_interval=RENDER_INTERVAL)


page = Page          # Solara looks for `Page` first, then `page` / `app` (solara/autorouting.py)
