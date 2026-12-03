"""Tests of wildlife.viz.state, the pure extraction layer. They need neither Streamlit nor Mesa's visualisation.

The run-through test is the important one: driving a model through the state layer (step + extract on
EVERY tick) must leave every random stream and every output exactly where a plain ``ParkModel.run()`` does.
"""
import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("wildlife.viz.state")      # src/wildlife/viz/ deleted -> skip, do not fail

from conftest import make
from wildlife import Params, ParkModel
from wildlife.agents import FLEE, HUNT, SEARCH, Animal, Poacher, RangerTeam
from wildlife.viz import state

SRC = Path(__file__).resolve().parents[1] / "src" / "wildlife"
BUSY = dict(p_arrival=0.2, max_poachers=8)        # plenty of poachers in a few hundred ticks


# ------------------------------------------------------------------------------------ isolation
def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module)
    return out


def test_core_package_never_imports_streamlit_or_mesa_visualization():
    offenders = []
    for f in SRC.rglob("*.py"):
        rel = f.relative_to(SRC)
        if rel.parts[0] == "viz" and rel.name in ("web.py", "compare.py"):
            continue                                   # the two Streamlit pages, by design
        for name in _imports(f):
            if name.split(".")[0] in ("streamlit", "solara", "reacton", "altair") or name.startswith("mesa.visualization"):
                offenders.append((str(rel), name))
    assert offenders == []


def test_importing_state_does_not_load_streamlit():
    code = ("import sys, wildlife.viz.state, wildlife.viz.terrain;"
            "bad=[m for m in sys.modules if m.split('.')[0] in ('streamlit','solara','reacton','altair')"
            " or m.startswith('mesa.visualization')];"
            "assert not bad, bad")
    env = {**os.environ, "PYTHONPATH": str(SRC.parent)}
    r = subprocess.run([sys.executable, "-W", "error", "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ------------------------------------------------------------------------------------ the run-through
@pytest.mark.parametrize("policy", ["ran", "fix", "hot", "ada"])
def test_driven_run_equals_plain_run_for_300_ticks(policy):
    params = Params(policy=policy, **BUSY)
    driven = ParkModel(params, seed=11)
    for _ in range(300):
        state.advance(driven, 1)                       # model.step() + a full extraction, every tick
    plain = ParkModel(params, seed=11).run(300)

    h = state.history(driven)
    ref = plain.datacollector.get_model_vars_dataframe()
    for name in ("N", "kills_t", "poachers", "P", "A"):
        assert np.array_equal(h.series(name), ref[name].to_numpy()), name
    assert len(h) == 300 and h.ticks[0] == 1 and h.ticks[-1] == 300

    # extraction is read-only: every array and counter ends exactly where the plain run does
    for attr in ("habitat", "animal_count", "risk", "threat", "visits", "kill_map", "target_counts", "last_visit"):
        assert np.array_equal(getattr(driven, attr), getattr(plain, attr)), attr
    assert driven.evidence == plain.evidence
    assert driven.arrival_proposals == plain.arrival_proposals
    assert (driven.kills, driven.arrests, driven.detections, driven.arrivals) == \
           (plain.kills, plain.arrests, plain.detections, plain.arrivals)
    # the streams themselves are in the same position: next draws agree
    for name in ("env", "animal", "arrival", "poacher", "ranger"):
        assert getattr(driven.streams, name).random() == getattr(plain.streams, name).random(), name
    assert plain.arrivals > 0 and plain.detections > 0          # the compared run is not trivially empty


# ------------------------------------------------------------------------------------ extraction
@pytest.fixture(scope="module")
def mid_model():
    m = make(seed=5, policy="hot", **BUSY)
    state.advance(m, 260)
    return m


def test_counters_match_model_and_phase_boundary(mid_model):
    m = mid_model
    c = state.counters(m)
    assert (c.tick, c.n_animals, c.kills, c.arrests, c.n_poachers, c.detections) == \
           (m.steps, m.n_animals, m.kills, m.arrests, m.n_poachers, m.detections)
    assert c.phase == state.EVALUATION and c.burn_in == 100 and c.horizon == 1100
    assert [state.phase_of(t, 100) for t in (0, 1, 100, 101, 1100)] == \
           [state.BURN_IN, state.BURN_IN, state.BURN_IN, state.EVALUATION, state.EVALUATION]


def test_layers_shapes_values_and_copies(mid_model):
    m = mid_model
    L = state.layers(m)
    assert tuple(L) == state.LAYER_NAMES
    for name, src in (("habitat", m.habitat), ("animals", m.animal_count), ("risk", m.risk),
                      ("threat", m.threat), ("visits", m.visits), ("kills", m.kill_map)):
        assert L[name].shape == (40, 40)
        assert np.array_equal(L[name], src)
        assert L[name] is not src and not np.shares_memory(L[name], src)
    assert L["animals"].sum() == m.n_animals
    assert L["risk"].max() > 0 and L["visits"].sum() > 0       # the mid-run model has really moved


def test_snapshot_is_frozen_in_time():
    m = make(seed=5, policy="hot", **BUSY)
    state.advance(m, 150)
    snap = state.snapshot(m)
    frozen = {k: v.copy() for k, v in snap.layers.items()}
    marks = list(snap.poachers)
    state.advance(m, 40)
    assert not np.array_equal(snap.layers["animals"], m.animal_count)         # the model moved on ...
    assert all(np.array_equal(snap.layers[k], frozen[k]) for k in frozen)     # ... the snapshot did not
    assert snap.poachers == marks and snap.counters.tick == 150


def test_to_display_orientation():
    a = np.arange(40 * 40).reshape(40, 40)               # a[x, y]
    low = state.to_display(a)
    assert low.shape == (40, 40) and low[7, 3] == a[3, 7]                   # [row=y, col=x], rows run upwards
    top = state.to_display(a, top_origin=True)
    assert top[40 - 1 - 7, 3] == a[3, 7] and top[39, 0] == a[0, 0]          # cell (0, 0) = bottom-left pixel
    rgb = np.zeros((40, 40, 3))
    rgb[0, 0] = (1, 2, 3)
    assert tuple(state.to_display(rgb, top_origin=True)[39, 0]) == (1, 2, 3)


def test_poacher_marks_match_agents_every_tick_and_all_modes_occur():
    m = make(seed=5, policy="hot", **BUSY)
    seen = set()
    for _ in range(320):
        m.step()
        marks = state.poacher_marks(m)
        direct = sorted((a.unique_id, a.cell.coordinate, a.mode, a.k) for a in m.agents if isinstance(a, Poacher))
        assert [(k.uid, (k.x, k.y), k.mode, k.kills) for k in marks] == direct
        assert len(marks) == m.n_poachers
        seen |= {k.mode for k in marks}
    assert seen == {SEARCH, HUNT, FLEE} == set(state.MODES)


def test_team_marks_targets_evidence_and_detection_boxes(mid_model):
    m = mid_model
    teams = state.team_marks(m)
    assert [t.index for t in teams] == [0, 1, 2]
    for tm, t in zip(teams, m.teams):
        assert (tm.x, tm.y) == t.cell.coordinate
        assert tm.target == t.target and tm.target is not None
    assert state.evidence_points(m) == [tuple(e) for e in m.evidence]
    assert state.evidence_points(m) is not m.evidence
    boxes = state.detection_boxes(m)
    r = m.params.r_detect
    assert len(boxes) == 3
    for (x0, y0, x1, y1), t in zip(boxes, m.teams):
        x, y = t.cell.coordinate
        assert (x0, y0, x1, y1) == (max(-0.5, x - r - 0.5), max(-0.5, y - r - 0.5),
                                    min(39.5, x + r + 0.5), min(39.5, y + r + 0.5))


def test_no_teams_before_burn_in_ends_and_target_may_be_none():
    m = make(seed=2, policy="ran")
    state.advance(m, 100)
    assert state.team_marks(m) == [] and state.detection_boxes(m) == [] and state.evidence_points(m) == []
    assert state.poacher_marks(m) == []
    # a team that has not been (re)targeted yet is reported with target None
    t = RangerTeam(m, m.cells[0][0], 7, policy=None)
    assert state.team_marks(m) == []                  # model.teams (the list the app reads) is still empty
    m.teams.append(t)
    marks = state.team_marks(m)
    assert marks[0].target is None and (marks[0].x, marks[0].y) == (0, 0)
    assert state.detection_boxes(m)[0] == (-0.5, -0.5, 2.5, 2.5)         # clipped at the corner


def test_snapshot_static_parts_and_history_columns(mid_model):
    m = mid_model
    s = state.snapshot(m)
    assert s.station == (20, 20) and s.entry_points == [(20, 0), (39, 20), (20, 39), (0, 20)]
    assert (s.width, s.height) == (40, 40)
    assert [p.uid for p in s.poachers] == [p.uid for p in state.poacher_marks(m)]
    h = state.history(m)
    df = m.datacollector.get_model_vars_dataframe()
    assert h.boundary == 101 and len(h) == len(df) == 260
    for name in ("N", "P", "A", "kills_t", "poachers"):
        assert np.array_equal(h.series(name), df[name].to_numpy())
    # row i is tick i + 1: the first row is the state after tick 1 (animals only, N within 1 of N0)
    assert h.ticks[0] == 1 and abs(int(h.N[0]) - 200) <= 5
    assert h.N[-1] == m.n_animals and h.P[-1] == m.kills and h.A[-1] == m.arrests
    assert np.array_equal(np.cumsum(h.kills_t), h.P)


def test_history_empty_before_first_step():
    h = state.history(make(seed=0))
    assert len(h) == 0 and h.boundary == 101


def test_downsample_and_nice_ceil():
    x = np.arange(1, 1101)
    xs, ys = state.downsample(x, x * 2, max_points=600)
    assert len(xs) <= 601 and xs[0] == 1 and xs[-1] == 1100 and np.array_equal(ys, xs * 2)
    xs2, _ = state.downsample(x[:50], x[:50], max_points=600)
    assert len(xs2) == 50
    assert state.nice_ceil(1) == 1 and state.nice_ceil(3, floor=10) == 10 and state.nice_ceil(11) == 20
    assert state.nice_ceil(220) == 250 and state.nice_ceil(401) == 500 and state.nice_ceil(0.2) == 1


# ------------------------------------------------------------------------------------ compare helpers
def test_crn_check_same_seed_vs_different_seed():
    a, b = make(seed=4, policy="ran"), make(seed=4, policy="hot")
    state.advance(a, 140)
    state.advance(b, 140)
    c = state.crn_check(a, b)
    assert c.habitat_equal and c.initial_animals_equal and c.burn_in_animals_equal and c.arrivals_equal
    assert c.ticks_compared == 140
    assert c.first_animal_divergence is None or c.first_animal_divergence > 100
    other = make(seed=5, policy="hot")
    state.advance(other, 140)
    c2 = state.crn_check(a, other)
    assert not c2.habitat_equal and not c2.initial_animals_equal and not c2.arrivals_equal
    assert state.crn_check(make(seed=4), make(seed=4)).burn_in_animals_equal is None       # before tick 1
