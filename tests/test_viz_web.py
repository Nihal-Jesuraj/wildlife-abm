"""Tests of the Streamlit layer (wildlife.viz.web / compare). Skipped cleanly when the `viz` extra is absent.

Most tests exercise the pure HTML/string renderers directly; two smoke tests run the real app script
headlessly with ``streamlit.testing.v1.AppTest`` (no browser needed). A real-browser run is documented in
the README, not part of pytest.
"""
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("wildlife.viz.web")            # src/wildlife/viz/ deleted -> skip, do not fail

from streamlit.testing.v1 import AppTest  # noqa: E402

from wildlife import Params, ParkModel  # noqa: E402
from wildlife.viz import compare, state, terrain, web  # noqa: E402

SVG_NS = "{http://www.w3.org/2000/svg}"
BUSY = dict(p_arrival=0.2, max_poachers=6)


# ------------------------------------------------------------------------------------ helpers
def series_of(m: ParkModel, n: int) -> dict:
    h = state.history(m)
    assert len(h) == n
    return {k: h.series(k).tolist() for k in ("N", "P", "A", "kills_t", "poachers")}


def app_test(path: Path | str = web.__file__) -> AppTest:
    return AppTest.from_file(str(Path(path)), default_timeout=60).run()


def html_of(at: AppTest) -> str:
    """Every raw HTML block the app emitted (all panels use st.markdown with unsafe HTML)."""
    return "\n".join(m.value for m in at.markdown)


@pytest.fixture(scope="module")
def stepped():
    m = web.VizParkModel(policy="hot", seed=3, **BUSY)
    state.advance(m, 260)
    return m


# ------------------------------------------------------------------------------------ the factory
FLATS = [
    dict(policy="hot", learning=False, n_teams=2, seed=7, p_detect=0.7, p_arrival=0.12, max_poachers=6, tau=2.0),
    dict(policy="ada", learning=True, n_teams=4, seed=0, p_detect=0.4, p_arrival=0.2, max_poachers=3, tau=0.5),
]


@pytest.mark.parametrize("flat", FLATS)
def test_factory_matches_directly_built_model(flat, monkeypatch):
    monkeypatch.setattr(web, "BASE_OVERRIDES", {})
    via_factory = web.VizParkModel(**flat)
    direct = ParkModel(Params(**{k: v for k, v in flat.items() if k != "seed"}), seed=flat["seed"])
    assert via_factory.params == direct.params and via_factory.seed == direct.seed
    n = 220                                                  # 100 burn-in ticks + 120 with teams and poachers
    for _ in range(n):
        via_factory.step()
        direct.step()
    assert series_of(via_factory, n) == series_of(direct, n)
    assert np.array_equal(via_factory.risk, direct.risk) and np.array_equal(via_factory.kill_map, direct.kill_map)
    assert via_factory.arrival_proposals == direct.arrival_proposals


def test_factory_defaults_calibrated_base_and_controls_precedence(monkeypatch):
    monkeypatch.setattr(web, "BASE_OVERRIDES", {})
    assert web.default_controls() == {k: getattr(Params(), k) for k in web.CONTROL_KEYS}
    assert web.VizParkModel().params == Params()
    monkeypatch.setattr(web, "BASE_OVERRIDES", {"max_poachers": 8, "p_kill": 0.4})
    m = web.VizParkModel(policy="fix")
    assert m.params.p_kill == 0.4 and m.params.max_poachers == 8 and m.params.policy == "fix"   # base carried through
    assert web.VizParkModel(max_poachers=4).params.max_poachers == 4                            # control beats base
    assert web.default_controls()["max_poachers"] == 8


@pytest.mark.parametrize("raw, expected", [(7, 7), ("12", 12), (" 3 ", 3), (4.0, 4), ("4.5", 0), ("", 0),
                                           ("abc", 0), (-1, 0), (None, 0), ("1e3", 1000), (float("nan"), 0)])
def test_seed_coercion_never_raises(raw, expected):
    assert web.coerce_seed(raw) == expected


def test_stops_at_horizon_and_plain_model_unchanged():
    m = web.VizParkModel(seed=1)
    for _ in range(1099):
        m.step()
    assert m.running is True
    m.step()
    assert m.steps == 1100 and m.running is False
    plain = ParkModel(Params(), seed=1)
    assert plain.run().steps == 1100 and plain.running is True         # ParkModel itself never touches `running`


def test_control_defaults_fit_the_slider_bounds(monkeypatch):
    monkeypatch.setattr(web, "BASE_OVERRIDES", {"max_poachers": 14, "p_arrival": 0.2, "n_teams": 9})
    d = web.default_controls()
    assert 0 <= d["n_teams"] <= max(6, d["n_teams"])
    assert 1 <= d["max_poachers"] <= max(10, d["max_poachers"])
    assert 0.0 <= d["p_detect"] <= 1.0 and 0.0 <= d["p_arrival"] <= 0.2
    assert 0.25 <= d["tau"] <= 4.0 and d["policy"] in web.POLICIES


# ------------------------------------------------------------------------------------ pure renderers
def test_map_svg_layer_is_well_formed_and_matches_the_model(stepped):
    snap = state.snapshot(stepped)
    svg = web.map_svg_layer(snap, web.OverlayFlags())
    root = ET.fromstring(svg)                                          # well-formed XML
    titles = lambda el: (el.find(f"{SVG_NS}title").text if el.find(f"{SVG_NS}title") is not None else "")
    circles = [c for c in root.iter(f"{SVG_NS}circle") if titles(c).startswith("poacher")]
    assert len(circles) == len(snap.poachers) == stepped.n_poachers > 0
    for c, pm in zip(circles, snap.poachers):
        assert float(c.get("cx")) == pm.x + 0.5 and float(c.get("cy")) == 40 - pm.y - 0.5      # y flipped: origin lower-left
        assert c.get("fill") == web.COLOURS[pm.mode]
    teams = [r for r in root.iter(f"{SVG_NS}rect") if titles(r).startswith("team")]
    assert len(teams) == len(snap.teams) == 3
    with_target = [t for t in snap.teams if t.target is not None and t.target != (t.x, t.y)]
    dashed = [ln for ln in root.iter(f"{SVG_NS}line") if ln.get("stroke-dasharray")]
    assert len(dashed) == len(with_target)
    for ln, t in zip(dashed, with_target):
        assert (float(ln.get("x1")), float(ln.get("y2"))) == (t.x + 0.5, 40 - t.target[1] - 0.5)
    hover = [titles(r) for r in root.iter(f"{SVG_NS}rect")]
    assert hover.count("ranger station (20, 20)") == 1 and sum(t.startswith("entry gate") for t in hover) == 4
    diamonds = [p for p in root.iter(f"{SVG_NS}path") if titles(p).startswith("evidence")]
    assert len(diamonds) == len(snap.evidence)
    boxes = [r for r in root.iter(f"{SVG_NS}rect") if titles(r).startswith("detection")]
    assert len(boxes) == 3
    off = ET.fromstring(web.map_svg_layer(snap, web.OverlayFlags(detection=False)))
    assert not [r for r in off.iter(f"{SVG_NS}rect") if titles(r).startswith("detection")]


def test_map_is_static_css_background_once_and_a_light_frame_layer(stepped):
    uri = terrain.terrain_uri(stepped.habitat, stepped.params.station, stepped.params.entry_points, stepped.seed)
    cls = web.terrain_class(uri)
    style = web.terrain_style(uri, cls)
    assert style.startswith("<style>") and "data:image/png;base64," in style and f".{cls}" in style
    assert "image-rendering:pixelated" in style and "background-size:100% 100%" in style
    assert web.terrain_class(uri) == cls                               # stable: same park -> same class
    html = web.map_html(stepped, web.OverlayFlags(), terrain_cls=cls)
    assert html.count("<img") == 1 and 'alt="park map"' in html and "<svg" in html
    assert cls in html and uri not in html                             # the big terrain PNG is NOT in the frame payload
    assert html.count("data:image/png;base64,") == 1                   # only the small dynamic layer
    assert len(html) < 40_000 and "image-rendering:pixelated" in html  # per-frame payload is the small one
    dyn = web.render_dynamic_html(state.snapshot(stepped), web.OverlayFlags())
    assert dyn.count("<img") == 1 and "data:image/png;base64," in dyn and "<svg" in dyn


def test_series_html_is_fixed_height_fluid_width_and_has_four_panels_and_the_boundary(stepped):
    h = state.history(stepped)
    html = web.render_series_html([("", h, None)], stepped.params)
    root = ET.fromstring(html)                                         # well-formed
    polylines = list(root.iter(f"{SVG_NS}polyline"))
    assert len(polylines) == 4
    assert "B+1 = 101" in html and "burn-in" in html
    # FIXED height, fluid width: no pixel width anywhere, every panel is 72 px tall and stretched with "none"
    assert html.count("height:72px") == 4 and html.count('preserveAspectRatio="none"') == 4
    assert f"max-height:{web.CELL_MAX_PX}px" in html and " width=\"" not in html.split("<svg")[0]
    dashed = [ln for ln in root.iter(f"{SVG_NS}line") if ln.get("stroke-dasharray")]
    assert len(dashed) == 4                                            # one boundary line per panel, at tick B+1
    assert all(float(ln.get("x1")) == pytest.approx(1000 * 101 / 1100, abs=0.06) for ln in dashed)
    assert all(ln.get("vector-effect") == "non-scaling-stroke" for ln in dashed + polylines)
    for pl in polylines:
        pts = [tuple(map(float, q.split(","))) for q in pl.get("points").split()]
        assert len(pts) == len(h)
        assert pts[-1][0] == pytest.approx(1000 * len(h) / 1100, abs=0.06)
    poach = polylines[3]                                               # poachers panel: y axis 0..max_poachers
    y_last = float(poach.get("points").split()[-1].split(",")[1])
    assert y_last == pytest.approx(100 * (1 - stepped.n_poachers / stepped.params.max_poachers), abs=0.06)
    assert f"Animals N = {stepped.n_animals}" in html
    two = ET.fromstring(web.render_series_html([("A", h, "#111111"), ("B", h, "#222222")], stepped.params))
    assert len(list(two.iter(f"{SVG_NS}polyline"))) == 8
    empty = web.render_series_html([("", state.history(web.VizParkModel()), None)], stepped.params)
    assert ET.fromstring(empty) is not None and "= –" in empty         # before the first tick


def test_counters_html_shows_phase_and_finish(stepped):
    c = state.counters(stepped)
    snap = state.snapshot(stepped)
    hist = state.history(stepped)
    html = web.render_counters_html(c, stepped.params, stepped.seed, snap, hist)
    for token in (f"tick {c.tick}", "evaluation", f">{c.n_animals}<", f">{c.kills}<", f">{c.arrests}<",
                  f">{c.n_poachers}<", f">{c.detections}<", "policy <b>hot</b>", "seed <b>3</b>",
                  "At a glance", "occupied cells", "team coverage", "evidence", "last kill:", "kills in the last 50 ticks"):
        assert token in html, token
    assert web.COLOURS["kill"] in html
    early = web.render_counters_html(replace(c, tick=40, phase=state.BURN_IN), stepped.params, 3)
    assert "burn-in" in early and "finished" not in early
    done = web.render_counters_html(replace(c, tick=1100), stepped.params, 3)
    assert "finished at tick 1100" in done


def test_legend_is_wellformed_grouped_complete_and_swatches_equal_map_sprites():
    import base64, io
    import matplotlib.image as mpimg
    from wildlife.viz import symbols

    html = web.legend_html(web.OverlayFlags(risk=False, threat=True, detection=False, visits=False, kills=True))
    root = ET.fromstring(f"<root>{html}</root>")
    headings = [el.text for el in root.iter("div") if el.get("class") == "wlf-leg-head"]
    assert headings == ["Habitat", "Scenery", "Animals and people", "Places", "Marks", "Overlays"]
    imgs = list(root.iter("img"))
    svgs = list(root.iter(f"{SVG_NS}svg"))
    assert len(imgs) + len(svgs) == len(web.LEGEND) == 24
    # Raster swatches match the canonical 2x sprite arrays pixel-for-pixel
    for im in imgs:
        kind = im.get("alt")
        src = im.get("src")
        assert src.startswith("data:image/png;base64,")
        raw = base64.b64decode(src.split(",", 1)[1])
        arr = np.rint(mpimg.imread(io.BytesIO(raw), format="png") * 255).astype(np.uint8)
        expected = np.repeat(np.repeat(symbols.swatch_rgba(kind), 2, axis=0), 2, axis=1)
        assert np.array_equal(arr, expected), kind
    # SVG swatches use the exact same SVG primitives/colours as map_svg_layer
    assert len(svgs) == 7
    assert symbols.poacher_svg_elements(1.0, 1.0, "HUNT") in ET.tostring(svgs[1], encoding="unicode") or symbols.SVG_COLOURS["HUNT"] in html
    assert symbols.SVG_COLOURS["ring_dark"] in html and symbols.SVG_COLOURS["ring_cream"] in html
    off_items = [el for el in root.iter("span") if "wlf-leg-off" in (el.get("class") or "")]
    assert len(off_items) == 3                                       # risk, detection, visits are off
    assert "6 x 5" not in html and "Defaults:" not in html and "Speed:" not in html
    # Raster deer sprite in paint_dynamic matches symbols.swatch_rgba('deer')
    L = {"habitat": np.zeros((40, 40)), "animals": np.zeros((40, 40), np.int64), "risk": np.zeros((40, 40)),
         "threat": np.zeros((40, 40)), "visits": np.zeros((40, 40), np.int64), "kills": np.zeros((40, 40), np.int64)}
    L["animals"][2, 2] = 1                                           # hash2(2,2,41) < 0.5 -> right-facing
    dyn = terrain.paint_dynamic(L, terrain.OverlayFlags(False, False, False, False, False))
    r, c = np.nonzero(dyn[..., 3] == 255)
    deer_box = dyn[r.min():r.max() + 1, c.min():c.max() + 1]
    sw_deer = symbols.swatch_rgba("deer")
    assert deer_box.shape == sw_deer.shape
    op = deer_box[..., 3] == 255
    assert np.array_equal(deer_box[op], sw_deer[sw_deer[..., 3] == 255]) or np.array_equal(deer_box[op], sw_deer[:, ::-1][sw_deer[:, ::-1, 3] == 255])


# ------------------------------------------------------------------------------------ Streamlit app, headless
def test_live_app_renders_every_panel_and_the_sidebar():
    at = app_test()
    assert not at.exception
    html = html_of(at)
    for token in ("Park map", "Live counters", "Population &amp; enforcement", "wlf-legend",
                  "data:image/png;base64,", "background-size:100% 100%"):
        assert token in html, token
    labels = {b.label for b in at.button}
    assert {"▶ Play", "Step", "Reset"} <= labels
    assert {s.label for s in at.sidebar.selectbox} >= {"Patrol policy (ran / fix / hot / ada)"}
    assert {c.label for c in at.checkbox} >= {"risk R", "threat T", "detection", "occupancy", "kill sites"}


def test_live_app_step_and_overlay_change_the_frame_without_touching_the_terrain():
    at = app_test()
    m = web.VizParkModel(policy="hot", seed=3, **BUSY)
    state.advance(m, 260)                                              # poachers/teams exist, risk is non-zero
    at.session_state["live_model"] = m
    at.run()
    before = html_of(at)
    tick_before = int(re.search(r"tick (\d+) ·", before).group(1))
    assert tick_before == 260
    at.button(key="live_step").click().run()
    after = html_of(at)
    assert int(re.search(r"tick (\d+) ·", after).group(1)) == tick_before + 1
    at.checkbox(key="live_ov_risk").set_value(True).run()
    risk = html_of(at)
    assert 'alt="park map"' in risk and risk != after
    # the static terrain style is emitted outside the fragment, so the map class is unchanged
    cls = re.search(r"\.wlf-t-[0-9a-f]{12}\{background-image", risk)
    assert cls is not None


def test_query_parameters_set_the_initial_run():
    at = AppTest.from_file(web.__file__, default_timeout=60)
    at.query_params["policy"] = "hot"
    at.query_params["seed"] = "3"
    at.query_params["advance"] = "120"
    at.run()
    assert not at.exception
    html = html_of(at)
    assert "tick 120 · evaluation" in html
    assert "policy <b>hot</b>" in html and "seed <b>3</b>" in html


def test_compare_app_renders_two_maps_and_the_crn_audit():
    at = app_test()
    at.sidebar.radio[0].set_value("Compare").run()
    assert not at.exception
    html = html_of(at)
    assert html.count('alt="park map"') == 2
    assert "Common random numbers" in html and "same park (habitat, hotspot centres)" in html
    assert "policy <b>ran</b>" in html and "policy <b>hot</b>" in html
    assert "wlf-legend" in html


# ------------------------------------------------------------------------------------ calibrated defaults
def test_load_calibrated_fail_soft(tmp_path, monkeypatch):
    base, note = web.load_calibrated(tmp_path / "absent.json")
    assert base == {} and "no experiments/calibrated_params.json" in note
    good = tmp_path / "cal.json"
    good.write_text('{"max_poachers": 8, "p_kill": 0.4}')
    base, note = web.load_calibrated(good)
    assert base == {"max_poachers": 8, "p_kill": 0.4} and "2 overrides" in note
    bad = tmp_path / "bad.json"
    bad.write_text('{"not_a_parameter": 1}')
    base, note = web.load_calibrated(bad)
    assert base == {} and "TypeError" in note
    monkeypatch.setitem(sys.modules, "experiments.configs", None)       # simulate: package not importable
    base, note = web.load_calibrated(good)
    assert base == {} and "calibrated_params.json not used" in note and "Error" in note


# ------------------------------------------------------------------------------------ compare mode
def test_compare_models_share_park_animals_and_arrivals():
    m = compare.CompareModel(policy_a="ran", policy_b="hot", seed=3)
    assert (m.a.params.policy, m.b.params.policy) == ("ran", "hot")
    for _ in range(100):
        m.step()
    a, b = m.a, m.b
    assert m.steps == a.steps == b.steps == 100
    assert np.array_equal(a.habitat, b.habitat) and list(a.centres) == list(b.centres)
    assert a.initial_animal_cells == b.initial_animal_cells
    assert np.array_equal(a.animal_count, b.animal_count) and a.n_animals == b.n_animals     # identical burn-in
    assert a.datacollector.model_vars["N"] == b.datacollector.model_vars["N"]
    for _ in range(120):
        m.step()
    assert a.arrival_proposals == b.arrival_proposals and len(a.arrival_proposals) == 220
    assert a.teams and b.teams and a.params.policy != b.params.policy
    c = state.crn_check(a, b)
    assert c.habitat_equal and c.initial_animals_equal and c.burn_in_animals_equal and c.arrivals_equal


def test_compare_inner_models_are_untouched_plain_parkmodels():
    m = compare.CompareModel(policy_a="fix", policy_b="ada", seed=2, **BUSY)
    for _ in range(220):
        m.step()
    for inner, pol in ((m.a, "fix"), (m.b, "ada")):
        ref = ParkModel(Params(policy=pol, **BUSY), seed=2).run(220)
        assert type(inner) is ParkModel and series_of(inner, 220) == series_of(ref, 220)


def test_compare_renderers():
    m = compare.CompareModel(seed=1)
    for _ in range(140):
        m.step()
    panel = compare.render_compare_html(m.a, m.b, state.crn_check(m.a, m.b))
    for token in ("Common random numbers", "same park (habitat, hotspot centres)", "same initial animals",
                  "same proposed arrivals", "animal counts N first differ"):
        assert token in panel, token
    series = compare.render_series_html(m)
    root = ET.fromstring(series)
    assert len(list(root.iter(f"{SVG_NS}polyline"))) == 8
    assert "A ran" in series and "B hot" in series
    assert "Model A" in compare.title_html("A", "ran", "#111111")
