"""Regression tests for fixes: CLI parsing, arbitrary-n t quantiles, Params validation,
underflow-safe search, evidence TTL, adaptive exclusion, partial contrasts, parcel areas, and UI HTML.
"""
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from experiments.calibrate import _parse_sets, _pilot_dir
from experiments.contrasts import Cells, all_contrasts
from experiments.stats import t_interval, t_quantile
from wildlife import Params, ParkModel
from wildlife.agents import Poacher
from conftest import make


def test_parse_sets_handles_case_insensitive_booleans_and_rejects_empty():
    parsed = _parse_sets(["learning=False", "ada_excl=TRUE", "policy=ada", "p_arrival=0.05", "evidence_ttl=none"])
    assert parsed == {
        "learning": False,
        "ada_excl": True,
        "policy": "ada",
        "p_arrival": 0.05,
        "evidence_ttl": None,
    }
    with pytest.raises(ValueError):
        _parse_sets(["learning="])
    with pytest.raises(ValueError):
        _parse_sets(["bad_token"])


def test_pilot_dir_defaults_and_collision_safety(tmp_path):
    assert _pilot_dir(tmp_path, {}) == tmp_path / "defaults"
    long_a = {f"p{i}": i for i in range(20)}
    long_b = {**long_a, "p19": 999}
    assert _pilot_dir(tmp_path, long_a) != _pilot_dir(tmp_path, long_b)


def test_t_quantile_works_for_arbitrary_sample_sizes():
    prev = t_quantile(5)
    for n in (10, 17, 30, 49, 150):
        q95 = t_quantile(n)
        qbonf = t_quantile(n, bonferroni=True)
        assert 1.9 < q95 < prev
        assert qbonf > q95
        prev = q95
    m, lo, hi = t_interval(np.arange(10, dtype=float))
    assert lo < m < hi
    with pytest.raises(ValueError):
        t_quantile(1)


@pytest.mark.parametrize("bad_kw", [
    {"learning": "False"},
    {"ada_excl": 1},
    {"p_detect": 1.2},
    {"delta_R": -0.1},
    {"n_teams": -1},
    {"t_hunt": 0},
    {"evidence_ttl": 0},
    {"evidence_ttl": True},
    {"station": (40, 20)},
])
def test_params_validation_rejects_invalid_values(bad_kw):
    with pytest.raises((TypeError, ValueError)):
        Params(**bad_kw)


def test_poacher_search_does_not_collapse_under_extreme_risk():
    m = make(seed=4, n_teams=0, p_arrival=0.0, N0=1)
    for a in list(m.agents):
        m.animal_count[a.cell.coordinate] -= 1
        m.n_animals -= 1
        a.remove()
    m.risk[:] = 1000.0
    pc = Poacher(m, m.cells[20][20])
    m.n_poachers += 1
    m.arrivals += 1
    seen = set()
    for _ in range(120):
        pc.cell = m.cells[20][20]
        pc.a = 0
        pc.step()
        seen.add(pc.cell.coordinate)
    assert len(seen) > 4


def test_evidence_ttl_expires_old_kill_sites():
    m = make(seed=1, n_teams=0, p_arrival=0.0, evidence_ttl=5)
    m.step()
    m.add_evidence(10, 10)
    assert m.evidence == [(10, 10)]
    for _ in range(5):
        m.step()
    assert m.evidence == [(10, 10)]
    m.step()
    assert m.evidence == []


def test_adaptive_policy_with_exclusion_separates_teams():
    m = make(seed=2, policy="ada", n_teams=2, r_excl=4, ada_excl=True)
    m.run(m.params.B + 1)
    m.threat[:] = 0.0
    m.threat[30, 30] = 50.0
    a, b = sorted(m.teams, key=lambda t: t.index)
    a.target = (30, 30)
    for _ in range(25):
        tb = b.policy.choose(b, m)
        assert max(abs(tb[0] - 30), abs(tb[1] - 30)) > 4


def test_all_contrasts_handles_missing_e1():
    df = pd.DataFrame([{"cell": "B0", "seed": 0, "P": 10}])
    assert all_contrasts(Cells(df)) == {}


def test_parcel_areas_excludes_zeros():
    terrain = pytest.importorskip("wildlife.viz.terrain")
    m = make(seed=0)
    areas = terrain.parcel_areas(m.habitat, 0, m.params.station)
    assert (areas > 0).all()


def test_render_series_html_compare_badges_valid_xml_without_nested_absolute():
    pytest.importorskip("streamlit")
    web = pytest.importorskip("wildlife.viz.web")
    state = pytest.importorskip("wildlife.viz.state")
    m = ParkModel(seed=0).run(10)
    h = state.history(m)
    html = web.render_series_html([("A", h, "#111111"), ("B", h, "#222222")], m.params)
    assert ET.fromstring(html) is not None
    assert html.count("position:absolute;right:6px;top:2px") == 0
