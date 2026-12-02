"""Compare mode: two ParkModels with the SAME seed, different patrol policies, stepped in lockstep.

    pip install -e ".[viz]"
    solara run src/wildlife/viz/compare.py

Shows the common-random-numbers design of plan section 4.3: same habitat and hotspots, same initial
animals, same animal trajectory during burn-in (no ranger exists yet) and the same *proposed* arrival
schedule, so any difference after tick B+1 is caused by the policy. Neither inner model is modified:
``CompareModel`` just owns two ``ParkModel`` instances and calls ``step()`` on both.
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    import wildlife  # noqa: F401
except ImportError:                    # source checkout without installing
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import solara
from mesa import Model
from mesa.visualization import SolaraViz

from wildlife import ParkModel
from wildlife.viz import state
from wildlife.viz.web import (APP_CSS, CELL_MAX_PX, COLOURS, apply_theme, coerce_seed, legend_card, make_params, map_component,
                              model_params, render_series_html)

POLICY_A, POLICY_B = "ran", "hot"


class CompareModel(Model):
    """Two ParkModels, same seed, one per policy; ``step()`` steps both.

    Explicit keyword arguments and no ``**kwargs``, because SolaraViz's Reset calls
    ``type(model)(**flat_params)`` (and would inject ``scenario=`` otherwise). ``seed`` seeds both inner
    models identically; the wrapper's own Mesa rng is seeded with it as well but is never drawn from.
    """

    stop_at_horizon = True

    def __init__(self, policy_a=POLICY_A, policy_b=POLICY_B, learning=None, n_teams=None, seed=0,
                 p_detect=None, p_arrival=None, max_poachers=None, tau=None):
        seed = coerce_seed(seed)
        super().__init__(rng=seed)
        flat = dict(learning=learning, n_teams=n_teams, p_detect=p_detect, p_arrival=p_arrival,
                    max_poachers=max_poachers, tau=tau)
        self.seed = seed
        self.a = ParkModel(make_params({**flat, "policy": policy_a}), seed=seed)
        self.b = ParkModel(make_params({**flat, "policy": policy_b}), seed=seed)
        self.params = self.a.params

    def step(self):
        self.a.step()
        self.b.step()
        if self.stop_at_horizon and self.steps >= self.params.n_steps:
            self.running = False


# ------------------------------------------------------------------------------------ components
def _title(label: str, policy: str, colour: str) -> str:
    return (f'<div class="wlf-head" style="margin:0 0 3px"><div>'
            f'<span class="wlf-title" style="color:{colour}">Model {label}</span> '
            f'<span class="wlf-sub">policy <b>{policy}</b> · same seed</span>'
            f'</div><span class="wlf-sub" style="margin-left:auto">origin (0,0) lower-left</span></div>')


def map_a(model):
    return map_component(model.a, title=_title("A", model.a.params.policy, COLOURS["model_a"]))


def map_b(model):
    return map_component(model.b, title=_title("B", model.b.params.policy, COLOURS["model_b"]))


def series(model):
    items = [(f"A {model.a.params.policy}", state.history(model.a), COLOURS["model_a"]),
             (f"B {model.b.params.policy}", state.history(model.b), COLOURS["model_b"])]
    return solara.HTML(tag="div", classes=["wlf-card"], unsafe_innerHTML=render_series_html(items, model.params))


def _tick(ok: bool | None) -> str:
    if ok is None:
        return '<span style="opacity:.5">–</span>'
    return ('<b style="color:var(--wlf-green)">✓ identical</b>' if ok
            else '<b style="color:var(--wlf-clay)">✗ differ</b>')


def render_compare_html(a, b, crn: state.CRNCheck) -> str:
    ca, cb = state.counters(a), state.counters(b)

    def row(label, va, vb):
        return (f'<tr><td style="opacity:.75;padding-right:10px">{label}</td>'
                f'<td style="text-align:right;padding:0 10px;color:{COLOURS["model_a"]};font-weight:600">{va}</td>'
                f'<td style="text-align:right;padding:0 10px;color:{COLOURS["model_b"]};font-weight:600">{vb}</td></tr>')

    def crn_row(label, value):
        return f'<tr><td style="padding-right:10px">{label}</td><td>{value}</td></tr>'

    div = "never (yet)" if crn.first_animal_divergence is None else f"tick {crn.first_animal_divergence}"
    badge = "#7b7464" if ca.phase == state.BURN_IN else "#3f6b3a"
    return (
        f'<div style="font:12.5px/1.35 system-ui,sans-serif;padding:2px 4px;max-height:{CELL_MAX_PX}px;overflow:auto">'
        f'<div class="wlf-head" style="margin-bottom:2px"><div><span class="wlf-title">Compare</span> '
        f'<span class="wlf-sub">tick {ca.tick}</span></div>'
        f'<span class="wlf-pill" style="background:{badge}">{ca.phase}</span></div>'
        '<table style="border-collapse:collapse;margin:3px 0 5px">'
        f'<tr><td></td><td style="text-align:right;padding:0 10px;color:{COLOURS["model_a"]}">A: {a.params.policy}</td>'
        f'<td style="text-align:right;padding:0 10px;color:{COLOURS["model_b"]}">B: {b.params.policy}</td></tr>'
        + row("animals N", ca.n_animals, cb.n_animals) + row("kills P", ca.kills, cb.kills)
        + row("arrests A", ca.arrests, cb.arrests) + row("active poachers", ca.n_poachers, cb.n_poachers)
        + row("detections", ca.detections, cb.detections) + '</table>'
        '<div style="font-weight:700;margin-top:2px">Common random numbers (seed '
        f'{a.seed}, learning {"ON" if a.params.learning else "OFF"}, {a.params.n_teams} teams)</div>'
        '<table style="border-collapse:collapse">'
        + crn_row("same park (habitat, hotspot centres)", _tick(crn.habitat_equal))
        + crn_row("same initial animals", _tick(crn.initial_animals_equal))
        + crn_row(f"same animals during burn-in (ticks 1–{a.params.B})", _tick(crn.burn_in_animals_equal))
        + crn_row(f"same proposed arrivals ({crn.ticks_compared} ticks)", _tick(crn.arrivals_equal))
        + crn_row("animal counts N first differ", f"<b>{div}</b>") + '</table></div>')


def panel(model):
    return solara.HTML(tag="div", unsafe_innerHTML=render_compare_html(model.a, model.b, state.crn_check(model.a, model.b)))


COMPONENTS = [(map_a, 0), (map_b, 0), (series, 0), (panel, 0), (legend_card, 0)]


def compare_params() -> dict:
    """The single-model controls, with the one ``policy`` select replaced by one per model."""
    params = model_params()
    pol = params.pop("policy")
    out = {"policy_a": {**pol, "label": "Policy A (blue)", "value": POLICY_A},
           "policy_b": {**pol, "label": "Policy B (orange)", "value": POLICY_B}}
    out.update(params)
    return out


@solara.component
def Page():
    apply_theme()
    solara.use_effect(lambda: apply_theme(force_light=True), [])
    solara.Style(APP_CSS)
    model = solara.use_memo(lambda: CompareModel(), [])          # one per browser session
    solara.Title("Compare: same seed, two patrol policies")
    SolaraViz(model, components=list(COMPONENTS), model_params=compare_params(),
              name="Compare: same seed, two patrol policies", play_interval=50, render_interval=1)


page = Page

__all__ = ["CompareModel", "COMPONENTS", "Page", "page"]
