"""Tests of the Solara layer (wildlife.viz.web / compare). Skipped cleanly when the `viz` extra is absent.

Nothing here needs a browser: components are rendered headlessly with reacton and the HTML that would be
sent to the browser is inspected. (A real-browser run is documented in the README, not part of pytest.)
"""
import re
import sys
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest

solara = pytest.importorskip("solara")
pytest.importorskip("mesa.visualization")          # needs altair + networkx too: skip if the extra is incomplete
pytest.importorskip("wildlife.viz.web")            # src/wildlife/viz/ deleted -> skip, do not fail

import ipywidgets  # noqa: E402
import reacton.core  # noqa: E402
from mesa.visualization import SolaraViz  # noqa: E402
from mesa.visualization.solara_viz import (_build_model_init_kwargs, _check_model_params,  # noqa: E402
                                            _validate_model_params)
from mesa.visualization.utils import force_update  # noqa: E402

from wildlife import Params, ParkModel  # noqa: E402
from wildlife.viz import compare, state, terrain, web  # noqa: E402

SVG_NS = "{http://www.w3.org/2000/svg}"
BUSY = dict(p_arrival=0.2, max_poachers=6)


# ------------------------------------------------------------------------------------ helpers
def _walk(w, out=None):
    out = [] if out is None else out
    out.append(w)
    for c in list(getattr(w, "children", []) or []) + list(getattr(w, "items", []) or []):
        if isinstance(c, ipywidgets.Widget):
            _walk(c, out)
    return out


def html_strings(box) -> list[str]:
    return [w.unsafe_innerHTML for w in _walk(box) if type(w).__name__ == "HTML" and getattr(w, "unsafe_innerHTML", None)]


@contextmanager
def rendered(element):
    box, rc = solara.render(element, handle_error=False)
    try:
        yield box
    finally:
        rc.close()


def host(fn, model):
    @solara.component
    def Host():
        return fn(model)
    return Host()


def series_of(m: ParkModel, n: int) -> dict:
    h = state.history(m)
    assert len(h) == n
    return {k: h.series(k).tolist() for k in ("N", "P", "A", "kills_t", "poachers")}


@pytest.fixture(scope="module")
def stepped():
    m = web.VizParkModel(policy="hot", seed=3, **BUSY)
    state.advance(m, 260)
    return m


@pytest.fixture(autouse=True)
def _reset_overlays():
    yield
    d = web.OverlayFlags()
    for name in ("risk", "threat", "detection", "visits", "kills"):
        getattr(web.OVERLAYS, name).value = getattr(d, name)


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


# ------------------------------------------------------------------------------------ SolaraViz contract
def test_model_params_are_accepted_by_solaraviz_and_reset_rebuilds_the_model():
    specs = web.model_params()
    _validate_model_params(specs)
    assert {s["type"] for s in specs.values()} <= {"SliderInt", "SliderFloat", "Select", "Checkbox", "InputText"}
    model = web.VizParkModel()
    _check_model_params(model, specs)                                  # raises on unknown / missing names
    assert {"policy", "learning", "n_teams", "seed", "p_detect", "p_arrival", "max_poachers", "tau"} == set(specs)
    seeded = {k: s["value"] for k, s in specs.items()}                 # what ModelCreator stores initially
    kw = _build_model_init_kwargs(model, seeded, add_scenario_when_empty=True, require_model_accepts_scenario=True)
    assert kw == seeded                                                # no injected `scenario=` (no **kwargs)
    assert type(model)(**kw).params == model.params
    kw.update(policy="ada", learning=False, n_teams=5, seed="9", tau=2.5, p_detect=0.35)   # slider / text inputs
    new = type(model)(**kw)
    assert (new.params.policy, new.params.learning, new.params.n_teams, new.seed) == ("ada", False, 5, 9)
    assert (new.params.tau, new.params.p_detect) == (2.5, 0.35)


def test_slider_ranges_contain_their_defaults(monkeypatch):
    monkeypatch.setattr(web, "BASE_OVERRIDES", {"max_poachers": 14, "p_arrival": 0.5, "n_teams": 9})
    specs = web.model_params()
    for key in ("max_poachers", "p_arrival", "n_teams", "tau", "p_detect"):
        s = specs[key]
        assert s["min"] <= s["value"] <= s["max"], key


def test_solara_finds_the_page_objects():
    assert isinstance(web.page, reacton.core.ComponentFunction) and web.page is web.Page     # solara: Page, then page/app
    assert compare.page is compare.Page
    with rendered(web.Page()) as box:
        strings = html_strings(box)
        # static terrain, dynamic map layer, map header, rail, counters, series, legend + notes
        assert len(strings) >= 6
        assert any("Park map" in s for s in strings)
        assert any("Live counters" in s for s in strings)
        assert any("Population &amp; enforcement" in s for s in strings)
        assert any("wlf-legend" in s for s in strings)


def test_banner_off_and_earthy_theme():
    from solara.lab import theme
    from solara.server import settings
    assert settings.theme.show_banner is False                        # no "This website runs on Solara" badge
    web.apply_theme()
    assert theme.themes.light.primary == "#3f6b3a" and theme.themes.light.background == "#f3eee2"
    assert "header.v-app-bar" in web.APP_CSS


# ------------------------------------------------------------------------------------ components
@pytest.mark.parametrize("fn", [web.park_map, web.counters_panel, web.time_series, web.legend_card])
def test_every_component_function_runs_against_a_stepped_model(stepped, fn):
    with rendered(host(fn, stepped)) as box:
        out = html_strings(box)
    assert out and all(isinstance(s, str) and s for s in out)
    assert any(len(s) > 100 for s in out)


def test_components_on_a_fresh_model_and_with_no_teams():
    for m in (web.VizParkModel(seed=0), web.VizParkModel(seed=0, n_teams=0)):
        for fn in (web.park_map, web.counters_panel, web.time_series, web.legend_card):
            with rendered(host(fn, m)):
                pass
        state.advance(m, 130)
        for fn in (web.park_map, web.counters_panel, web.time_series, web.legend_card):
            with rendered(host(fn, m)):
                pass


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


def test_map_is_two_layers_static_terrain_once_and_a_light_frame_layer(stepped):
    snap = state.snapshot(stepped)
    uri = terrain.terrain_uri(stepped.habitat, stepped.params.station, stepped.params.entry_points, stepped.seed)
    static = web._terrain_html(uri)
    assert web._terrain_html(uri) is static                           # the same string object every frame: never re-sent
    dyn = web.render_dynamic_html(snap, web.OverlayFlags())
    assert dyn.count("<img") == 1 and "data:image/png;base64," in dyn and "<svg" in dyn
    assert len(dyn) < 40_000 and len(static) > 60_000                 # per-frame payload is the small one
    assert "image-rendering:pixelated" in static and "image-rendering:pixelated" in dyn


def test_series_html_is_fixed_height_fluid_width_and_has_four_panels_and_the_boundary(stepped):
    h = state.history(stepped)
    html = web.render_series_html([("", h, None)], stepped.params)
    root = ET.fromstring(html)                                         # well-formed
    polylines = list(root.iter(f"{SVG_NS}polyline"))
    assert len(polylines) == 4
    assert "B+1 = 101" in html and "burn-in" in html
    # FIXED height, fluid width: no pixel width anywhere, every panel is 72 px tall and stretched with "none"
    assert html.count("height:72px") == 4 and html.count('preserveAspectRatio="none"') == 4
    assert "max-height:372px" in html and " width=\"" not in html.split("<svg")[0]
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
    html = web.render_counters_html(c, stepped.params, stepped.seed, snap)
    for token in (f"tick {c.tick}", "evaluation", f">{c.n_animals}<", f">{c.kills}<", f">{c.arrests}<",
                  f">{c.n_poachers}<", f">{c.detections}<", "policy <b>hot</b>", "seed <b>3</b>", "max-height:372px",
                  "At a glance", "occupied cells", "team coverage", "evidence", "kill sites"):
        assert token in html, token
    early = web.render_counters_html(replace(c, tick=40, phase=state.BURN_IN), stepped.params, 3)
    assert "burn-in" in early and "finished" not in early
    done = web.render_counters_html(replace(c, tick=1100), stepped.params, 3)
    assert "finished at tick 1100" in done


def test_legend_is_wellformed_complete_and_uses_the_painted_colours():
    root = ET.fromstring(f"<root>{web.legend_html()}</root>")
    assert len(list(root.iter("svg"))) == len(web.LEGEND) == 19
    assert all(re.fullmatch(r"#[0-9a-f]{6}", c) for _, c, _ in web.LEGEND)
    labels = " ".join(label for _, _, label in web.LEGEND)
    for word in ("forest", "meadow", "golden fields", "animal", "SEARCH", "HUNT", "FLEE", "ranger team",
                 "evidence", "station", "gate", "risk map R", "threat map T", "occupancy", "kill sites"):
        assert word in labels, word


# ------------------------------------------------------------------------------------ SolaraViz, headless
def test_solaraviz_constructs_updates_and_overlays_react(stepped):
    m = web.VizParkModel(policy="hot", seed=3, **BUSY)
    state.advance(m, 260)

    @solara.component
    def App():
        SolaraViz(m, components=list(web.COMPONENTS), model_params=web.model_params(), name="test")

    def pick(strings):
        return {
            "terrain": next(s for s in strings if s.startswith('<img alt=""')),
            "map": next(s for s in strings if 'alt="park map"' in s),
            "counters": next(s for s in strings if "Live counters" in s),
            "series": next(s for s in strings if "<polyline" in s),
            "legend": next(s for s in strings if "wlf-legend" in s),
        }

    with rendered(App()) as box:
        before = pick(html_strings(box))
        assert "tick 260" in before["counters"]
        # overlay switch while "paused": the dynamic map layer changes, everything else does not
        assert m.risk.max() > 0
        web.OVERLAYS.risk.value = True
        after = pick(html_strings(box))
        assert after["map"] != before["map"] and after["counters"] == before["counters"]
        assert after["terrain"] is before["terrain"]
        web.OVERLAYS.risk.value = False
        # what ModelController does after stepping: step the model, force_update()
        for _ in range(5):
            m.step()
        force_update()
        later = pick(html_strings(box))
        assert "tick 265" in later["counters"] and later["series"] != before["series"]
        assert later["terrain"] is before["terrain"] and later["legend"] == before["legend"]
        assert later["map"] != before["map"]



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


def test_compare_params_reset_and_components_render():
    m = compare.CompareModel(seed=1)
    specs = compare.compare_params()
    _validate_model_params(specs)
    _check_model_params(m, specs)
    kw = _build_model_init_kwargs(m, {k: s["value"] for k, s in specs.items()},
                                  add_scenario_when_empty=True, require_model_accepts_scenario=True)
    assert "scenario" not in kw and type(m)(**kw).params == m.params
    for _ in range(140):
        m.step()
    for fn in (compare.map_a, compare.map_b, compare.series, compare.panel):
        with rendered(host(fn, m)):
            pass
    with rendered(compare.Page()) as box:
        strings = html_strings(box)
    assert sum('alt="park map"' in s for s in strings) == 2            # one dynamic layer per model
    assert sum(s.startswith('<img alt=""') for s in strings) == 2      # and one static terrain each
    assert any("Common random numbers" in s for s in strings)
    assert any("policy <b>ran</b>" in s for s in strings) and any("policy <b>hot</b>" in s for s in strings)
    assert any("wlf-legend" in s for s in strings)
