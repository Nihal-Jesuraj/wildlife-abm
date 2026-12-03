"""Compare mode (Streamlit): two ParkModels with the SAME seed, different patrol policies, stepped in lockstep."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:
    import wildlife  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from mesa import Model

from wildlife import ParkModel
from wildlife.viz import state, web

POLICY_A, POLICY_B = "ran", "hot"
CMP_MAP_SIZES = {"Standard (360 px)": web.MAP_PX, "Compact (280 px)": 280}


class CompareModel(Model):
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
            f'<span class="wlf-title" style="color:{colour}">Model {label} · {web.policy_label(policy)}</span> '
            f'<span class="wlf-sub">same seed</span>'
            f'</div><span class="wlf-sub" style="margin-left:auto">origin (0,0) lower-left</span></div>')


def _tick(ok: bool | None) -> str:
    if ok is None:
        return '<span style="opacity:.5">–</span>'
    return ('<b style="color:var(--wlf-green)">✓ identical</b>' if ok
            else '<b style="color:var(--wlf-clay)">✗ differ</b>')


def _delta_badge(label: str, diff: int, higher_is_better: bool = True) -> str:
    if diff == 0:
        col, sign = "var(--wlf-muted)", ""
    elif (diff > 0 and higher_is_better) or (diff < 0 and not higher_is_better):
        col, sign = "var(--wlf-green)", "+" if diff > 0 else ""
    else:
        col, sign = "var(--wlf-clay)", "+" if diff > 0 else ""
    return (f'<div class="wlf-delta"><div class="wlf-delta-lbl">{label}</div>'
            f'<div class="wlf-delta-val" style="color:{col}">{sign}{diff}</div></div>')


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
    deltas = (
        '<div class="wlf-deltas">'
        + _delta_badge("Δ Animals N (B − A)", cb.n_animals - ca.n_animals, higher_is_better=True)
        + _delta_badge("Δ Kills P (B − A)", cb.kills - ca.kills, higher_is_better=False)
        + _delta_badge("Δ Arrests A (B − A)", cb.arrests - ca.arrests, higher_is_better=True)
        + '</div>'
    )
    return (
        f'<div style="font:12.5px/1.35 system-ui,sans-serif;padding:2px 4px;max-height:{web.CELL_MAX_PX}px;overflow:auto">'
        f'<div class="wlf-head" style="margin-bottom:4px"><div><span class="wlf-title">Policy Outcome Comparison</span> '
        f'<span class="wlf-sub">Tick {ca.tick} · Counterfactual Delta (B − A)</span></div>'
        f'<span class="wlf-pill" style="background:{badge}">{ca.phase}</span></div>'
        f'{deltas}'
        '<table style="border-collapse:collapse;margin:3px 0 8px">'
        f'<tr><td></td><td style="text-align:right;padding:0 10px;color:{web.COLOURS["model_a"]};font-weight:700">A: {web.policy_label(a.params.policy)}</td>'
        f'<td style="text-align:right;padding:0 10px;color:{web.COLOURS["model_b"]};font-weight:700">B: {web.policy_label(b.params.policy)}</td></tr>'
        + row("Animals N", ca.n_animals, cb.n_animals) + row("Cumulative Kills P", ca.kills, cb.kills)
        + row("Poacher Arrests A", ca.arrests, cb.arrests) + row("Active Poachers", ca.n_poachers, cb.n_poachers)
        + row("Detections", ca.detections, cb.detections) + '</table>'
        '<div style="font-weight:700;margin-top:4px">Common Random Numbers (CRN) Audit '
        f'<span class="wlf-sub">(seed {a.seed}, learning {"ON" if a.params.learning else "OFF"}, {a.params.n_teams} teams)</span></div>'
        '<table style="border-collapse:collapse;margin-top:3px">'
        + crn_row("same park (habitat, hotspot centres)", _tick(crn.habitat_equal))
        + crn_row("same initial animals", _tick(crn.initial_animals_equal))
        + crn_row(f"same animals during burn-in (ticks 1–{a.params.B})", _tick(crn.burn_in_animals_equal))
        + crn_row(f"same proposed arrivals ({crn.ticks_compared} ticks)", _tick(crn.arrivals_equal))
        + crn_row("animal counts N first differ", f"<b>{div}</b>") + '</table></div>')


def render_series_html(model: CompareModel) -> str:
    items = [(f"A {model.a.params.policy}", state.history(model.a), web.COLOURS["model_a"]),
             (f"B {model.b.params.policy}", state.history(model.b), web.COLOURS["model_b"])]
    return web.render_series_html(items, model.params)


def _policy_diff_svg(a, b) -> str:
    va = np.asarray(a.visits, dtype=float)
    vb = np.asarray(b.visits, dtype=float)
    diff = vb - va
    peak = float(np.abs(diff).max())
    if peak <= 0.0:
        return ""
    H = va.shape[1]
    rects: list[str] = []
    for x in range(va.shape[0]):
        for y in range(H):
            d = diff[x, y]
            if abs(d) < 0.25 * peak:
                continue
            col = web.COLOURS["model_b"] if d > 0 else web.COLOURS["model_a"]
            alpha = min(0.45, 0.16 + 0.28 * (abs(d) / peak))
            rects.append(f'<rect x="{x}" y="{H - y - 1}" width="1" height="1" fill="{col}" fill-opacity="{alpha:.2f}"/>')
    return "".join(rects)


def _compare_csv(model: CompareModel) -> str:
    ha, hb = state.history(model.a), state.history(model.b)
    n = min(len(ha), len(hb))
    lines = ["tick,phase,N_A,N_B,P_A,P_B,A_A,A_B,poachers_A,poachers_B"]
    for i in range(n):
        t = int(ha.ticks[i])
        ph = state.phase_of(t, model.params.B)
        lines.append(
            f"{t},{ph},{int(ha.N[i])},{int(hb.N[i])},{int(ha.P[i])},{int(hb.P[i])},"
            f"{int(ha.A[i])},{int(hb.A[i])},{int(ha.poachers[i])},{int(hb.poachers[i])}"
        )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------ Streamlit page
def _defaults() -> dict:
    d = web.default_controls()
    return {
        "cmp_policy_a": POLICY_A, "cmp_policy_b": POLICY_B, "cmp_learning": d["learning"],
        "cmp_n_teams": d["n_teams"], "cmp_seed": 0, "cmp_p_detect": d["p_detect"],
        "cmp_p_arrival": d["p_arrival"], "cmp_max_poachers": d["max_poachers"], "cmp_tau": d["tau"],
        "cmp_ticks": 1, "cmp_map_size": "Standard (360 px)", "cmp_show_diff": False,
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


def _apply_query_params() -> None:
    qp = st.query_params
    d = web.default_controls()

    def text(key):
        v = qp.get(key)
        return None if v is None else str(v).strip()

    for qp_key, state_key in (("policy_a", "cmp_policy_a"), ("policy_b", "cmp_policy_b")):
        pol = text(qp_key)
        if pol in web.POLICIES:
            st.session_state[state_key] = pol
    seed = text("seed")
    if seed is not None:
        st.session_state["cmp_seed"] = web.coerce_seed(seed, default=st.session_state["cmp_seed"])
    learning = text("learning")
    if learning is not None:
        st.session_state["cmp_learning"] = learning.lower() in ("1", "true", "yes", "on")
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
        st.session_state[f"cmp_{key}"] = min(max(value, lo), hi)


def _init_compare() -> None:
    for key, value in _defaults().items():
        web._default_state(key, value)
    if "cmp_model" not in st.session_state:
        _apply_query_params()
        _reset_compare()
    web._default_state("cmp_playing", False)
    web._overlay_flags("cmp")


def _sidebar() -> None:
    d = web.default_controls()
    with st.sidebar:
        web._render_presets("cmp", _reset_compare)
        st.markdown('<div class="wlf-sb-sec">Paired Patrol Policies</div>', unsafe_allow_html=True)
        st.selectbox("Policy A (blue)", list(web.POLICIES), format_func=web.policy_label, key="cmp_policy_a")
        st.selectbox("Policy B (orange)", list(web.POLICIES), format_func=web.policy_label, key="cmp_policy_b")
        st.checkbox(f"Poacher learning ON (λ = {web.build_params(web.BASE_OVERRIDES).lam:g}; OFF = 0)",
                    key="cmp_learning")
        st.slider("Adaptive exploration temperature (τ)", 0.25, 4.0, step=0.25, key="cmp_tau")

        st.markdown('<div class="wlf-sb-sec">Shared Park &amp; Poacher Dynamics</div>', unsafe_allow_html=True)
        st.slider("Ranger patrol teams", 0, max(6, int(d["n_teams"])), step=1, key="cmp_n_teams")
        st.slider("Ranger detection probability", 0.0, 1.0, step=0.05, key="cmp_p_detect")
        st.slider("Poacher arrival rate", 0.0, 0.2, step=0.005, key="cmp_p_arrival")
        st.slider("Max simultaneous poachers", 1, max(10, int(d["max_poachers"])), step=1, key="cmp_max_poachers")

        st.markdown('<div class="wlf-sb-sec">Shared Seed &amp; Playback</div>', unsafe_allow_html=True)
        st.number_input("Random seed (integer ≥ 0)", min_value=0, step=1, key="cmp_seed")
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

    bar1, bar2 = st.columns([1.3, 1.2], gap="small")
    with bar1:
        st.radio("Map size", list(CMP_MAP_SIZES.keys()), key="cmp_map_size", horizontal=True)
    with bar2:
        st.checkbox("Highlight patrol visit difference (B vs A)", key="cmp_show_diff")

    size_px = CMP_MAP_SIZES.get(st.session_state.get("cmp_map_size", "Standard (360 px)"), web.MAP_PX)
    diff_svg = _policy_diff_svg(model.a, model.b) if st.session_state.get("cmp_show_diff", False) else ""

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown(web.map_html(model.a, flags, title=title_html("A", model.a.params.policy, web.COLOURS["model_a"]),
                                 size_px=size_px), unsafe_allow_html=True)
    with right:
        st.markdown(web.map_html(model.b, flags, title=title_html("B", model.b.params.policy, web.COLOURS["model_b"]),
                                 size_px=size_px, extra_svg=diff_svg), unsafe_allow_html=True)

    web._overlay_controls("cmp", columns=5)
    st.markdown(web._compass_html(show_jump=True), unsafe_allow_html=True)
    st.markdown('<div class="wlf-card" title="" style="margin-top:10px">' + render_series_html(model) + '</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="wlf-card" title="" style="margin-top:10px">' + render_compare_html(
        model.a, model.b, state.crn_check(model.a, model.b)) + '</div>', unsafe_allow_html=True)
    if len(state.history(model.a)):
        st.download_button(
            "Download paired comparison history (CSV)",
            data=_compare_csv(model),
            file_name=f"wildlife_abm_compare_{model.a.params.policy}_vs_{model.b.params.policy}_seed{model.seed}.csv",
            mime="text/csv",
            key="cmp_download_csv",
        )
    st.markdown('<div id="map-key" class="wlf-card wlf-legend-card" title="" style="margin-top:10px">'
                '<div class="wlf-head"><div><span class="wlf-title">Map Key &amp; Symbology</span> '
                '<span class="wlf-sub">both maps share identical terrain &amp; 2× symbols</span></div></div>'
                + web.legend_html(flags)
                + '<div class="wlf-note" style="margin-top:8px">Policy A is blue, policy B orange. '
                'The audit above checks the common-random-numbers design: same park, same initial animals, '
                'same animals during burn-in and the same proposed arrivals.</div></div>',
                unsafe_allow_html=True)


def render_page() -> None:
    _init_compare()
    _sidebar()
    st.markdown(web.masthead_html(), unsafe_allow_html=True)
    model = st.session_state.cmp_model
    for inner in (model.a, model.b):
        uri = web.terrain.terrain_uri(inner.habitat, inner.params.station, inner.params.entry_points, inner.seed)
        st.markdown(web.terrain_style(uri), unsafe_allow_html=True)
    _fragment()


__all__ = ["CompareModel", "POLICY_A", "POLICY_B", "render_compare_html", "render_page", "render_series_html",
           "title_html"]
