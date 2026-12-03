"""Compare mode (Streamlit): two ParkModels with the SAME seed, different patrol policies, stepped in lockstep.

    pip install -e ".[viz]"
    streamlit run src/wildlife/viz/web.py      # then pick "Compare" in the sidebar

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

import streamlit as st
from mesa import Model

from wildlife import ParkModel
from wildlife.viz import state, web

POLICY_A, POLICY_B = "ran", "hot"


class CompareModel(Model):
    """Two ParkModels, same seed, one per policy; ``step()`` steps both.

    Explicit keyword arguments and no ``**kwargs``; ``seed`` seeds both inner models identically. The
    wrapper's own Mesa rng is seeded with it as well but is never drawn from. Mesa increments
    ``self.steps`` around the user step, so the wrapper reports the common tick.
    """

    stop_at_horizon = True

    def __init__(self, policy_a=POLICY_A, policy_b=POLICY_B, learning=None, n_teams=None, seed=0,
                 p_detect=None, p_arrival=None, max_poachers=None, tau=None):
        seed = web.coerce_seed(seed)
        super().__init__(rng=seed)
        flat = dict(learning=learning, n_teams=n_teams, p_detect=p_detect, p_arrival=p_arrival,
                    max_poachers=max_poachers, tau=tau)
        self.seed = seed
        self.a = ParkModel(web.make_params({**flat, "policy": policy_a}), seed=seed)
        self.b = ParkModel(web.make_params({**flat, "policy": policy_b}), seed=seed)
        self.params = self.a.params

    def step(self):
        self.a.step()
        self.b.step()
        if self.stop_at_horizon and self.steps >= self.params.n_steps:
            self.running = False


# ------------------------------------------------------------------------------------ pure renderers
def title_html(label: str, policy: str, colour: str) -> str:
    return (f'<div class="wlf-head" style="margin:0 0 3px"><div>'
            f'<span class="wlf-title" style="color:{colour}">Model {label}</span> '
            f'<span class="wlf-sub">policy <b>{policy}</b> · same seed</span>'
            f'</div><span class="wlf-sub" style="margin-left:auto">origin (0,0) lower-left</span></div>')


def _tick(ok: bool | None) -> str:
    if ok is None:
        return '<span style="opacity:.5">–</span>'
    return ('<b style="color:var(--wlf-green)">✓ identical</b>' if ok
            else '<b style="color:var(--wlf-clay)">✗ differ</b>')


def render_compare_html(a, b, crn: state.CRNCheck) -> str:
    ca, cb = state.counters(a), state.counters(b)

    def row(label, va, vb):
        return (f'<tr><td style="opacity:.75;padding-right:10px">{label}</td>'
                f'<td style="text-align:right;padding:0 10px;color:{web.COLOURS["model_a"]};font-weight:600">{va}</td>'
                f'<td style="text-align:right;padding:0 10px;color:{web.COLOURS["model_b"]};font-weight:600">{vb}</td></tr>')

    def crn_row(label, value):
        return f'<tr><td style="padding-right:10px">{label}</td><td>{value}</td></tr>'

    div = "never (yet)" if crn.first_animal_divergence is None else f"tick {crn.first_animal_divergence}"
    badge = "#7b7464" if ca.phase == state.BURN_IN else "#3f6b3a"
    return (
        f'<div style="font:12.5px/1.35 system-ui,sans-serif;padding:2px 4px;max-height:{web.CELL_MAX_PX}px;overflow:auto">'
        f'<div class="wlf-head" style="margin-bottom:2px"><div><span class="wlf-title">Compare</span> '
        f'<span class="wlf-sub">tick {ca.tick}</span></div>'
        f'<span class="wlf-pill" style="background:{badge}">{ca.phase}</span></div>'
        '<table style="border-collapse:collapse;margin:3px 0 5px">'
        f'<tr><td></td><td style="text-align:right;padding:0 10px;color:{web.COLOURS["model_a"]}">A: {a.params.policy}</td>'
        f'<td style="text-align:right;padding:0 10px;color:{web.COLOURS["model_b"]}">B: {b.params.policy}</td></tr>'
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


def render_series_html(model: CompareModel) -> str:
    items = [(f"A {model.a.params.policy}", state.history(model.a), web.COLOURS["model_a"]),
             (f"B {model.b.params.policy}", state.history(model.b), web.COLOURS["model_b"])]
    return web.render_series_html(items, model.params)


# ------------------------------------------------------------------------------------ Streamlit page
def _defaults() -> dict:
    d = web.default_controls()
    return {
        "cmp_policy_a": POLICY_A, "cmp_policy_b": POLICY_B, "cmp_learning": d["learning"],
        "cmp_n_teams": d["n_teams"], "cmp_seed": 0, "cmp_p_detect": d["p_detect"],
        "cmp_p_arrival": d["p_arrival"], "cmp_max_poachers": d["max_poachers"], "cmp_tau": d["tau"],
        "cmp_ticks": 1,
    }


def _config() -> dict:
    return {
        "policy_a": st.session_state["cmp_policy_a"], "policy_b": st.session_state["cmp_policy_b"],
        "learning": bool(st.session_state["cmp_learning"]), "n_teams": int(st.session_state["cmp_n_teams"]),
        "seed": web.coerce_seed(st.session_state["cmp_seed"]),
        "p_detect": float(st.session_state["cmp_p_detect"]), "p_arrival": float(st.session_state["cmp_p_arrival"]),
        "max_poachers": int(st.session_state["cmp_max_poachers"]), "tau": float(st.session_state["cmp_tau"]),
    }


def _reset_compare() -> None:
    st.session_state.cmp_model = CompareModel(**_config())


def _init_compare() -> None:
    for key, value in _defaults().items():
        web._default_state(key, value)
    if "cmp_model" not in st.session_state:
        _reset_compare()
    web._default_state("cmp_playing", False)
    web._overlay_flags("cmp")


def _sidebar() -> None:
    d = web.default_controls()
    with st.sidebar:
        st.header("Compare parameters")
        st.selectbox("Policy A (blue)", list(web.POLICIES), key="cmp_policy_a")
        st.selectbox("Policy B (orange)", list(web.POLICIES), key="cmp_policy_b")
        st.checkbox("Poacher learning ON", key="cmp_learning")
        st.slider("Ranger teams n_teams", 0, max(6, int(d["n_teams"])), step=1, key="cmp_n_teams")
        st.number_input("Seed (integer >= 0)", min_value=0, step=1, key="cmp_seed")
        st.slider("Detection probability p_detect", 0.0, 1.0, step=0.05, key="cmp_p_detect")
        st.slider("Arrival probability p_arrival", 0.0, 0.2, step=0.005, key="cmp_p_arrival")
        st.slider("Max simultaneous poachers", 1, max(10, int(d["max_poachers"])), step=1, key="cmp_max_poachers")
        st.slider("Adaptive softmax temperature tau (ada only)", 0.25, 4.0, step=0.25, key="cmp_tau")
        st.slider("Ticks per frame", 1, 25, step=1, key="cmp_ticks")
        if st.button("Apply & reset both", use_container_width=True):
            _reset_compare()
            st.rerun()
        st.caption(web.SOURCE_NOTE)


@st.fragment(run_every=web.LIVE_INTERVAL_S)
def _fragment() -> None:
    model = st.session_state.cmp_model
    model = web._playback_controls("cmp", model, _reset_compare)
    web._advance(model, "cmp")
    flags = web._overlay_flags("cmp")

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown(web.map_html(model.a, flags, title=title_html("A", model.a.params.policy, web.COLOURS["model_a"])),
                    unsafe_allow_html=True)
    with right:
        st.markdown(web.map_html(model.b, flags, title=title_html("B", model.b.params.policy, web.COLOURS["model_b"])),
                    unsafe_allow_html=True)

    web._overlay_controls("cmp", columns=5)
    st.markdown(web._compass_html(), unsafe_allow_html=True)
    st.markdown('<div class="wlf-card" title="" style="margin-top:10px">' + render_series_html(model) + '</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="wlf-card" title="" style="margin-top:10px">' + render_compare_html(
        model.a, model.b, state.crn_check(model.a, model.b)) + '</div>', unsafe_allow_html=True)
    st.markdown('<div class="wlf-card wlf-legend-card" title="" style="margin-top:10px">'
                '<div class="wlf-head"><div><span class="wlf-title">Legend</span> '
                '<span class="wlf-sub">both maps use the same symbols at 2x scale</span></div></div>'
                + web.legend_html(flags)
                + '<div class="wlf-note" style="margin-top:8px">Policy A is blue, policy B orange. '
                'The audit above checks the common-random-numbers design: same park, same initial animals, '
                'same animals during burn-in and the same proposed arrivals.</div></div>',
                unsafe_allow_html=True)


def render_page() -> None:
    _init_compare()
    _sidebar()
    model = st.session_state.cmp_model
    for inner in (model.a, model.b):
        uri = web.terrain.terrain_uri(inner.habitat, inner.params.station, inner.params.entry_points, inner.seed)
        st.markdown(web.terrain_style(uri), unsafe_allow_html=True)   # once per park, outside the fragment
    _fragment()


__all__ = ["CompareModel", "POLICY_A", "POLICY_B", "render_compare_html", "render_page", "render_series_html",
           "title_html"]
