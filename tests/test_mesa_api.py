"""M0 smoke test: every API behaviour the plan relies on (plan 6.3), run with warnings as errors."""
import warnings

import pytest
import mesa
from mesa import DataCollector, Model
from mesa.discrete_space import CellAgent, OrthogonalMooreGrid


def test_pinned_version():
    assert mesa.__version__ == "3.5.4"


def test_seed_kw_warns_and_rng_int_seeds_reproducibly():
    with pytest.warns(FutureWarning):
        Model(seed=1)
    a, b = Model(rng=7), Model(rng=7)
    assert a.random.random() == b.random.random()
    assert a.rng.random() == b.rng.random()


def test_steps_is_one_based_inside_step():
    seen = []

    class M(Model):
        def step(self):
            seen.append(self.steps)

    m = M(rng=0)
    for _ in range(3):
        m.step()
    assert seen == [1, 2, 3] and m.steps == 3


def test_grid_cells_agents_and_neighbourhoods():
    m = Model(rng=0)
    g = OrthogonalMooreGrid((40, 40), torus=False, capacity=None, random=m.random)
    cells = {c.coordinate: c for c in g.all_cells}
    assert len(cells) == 1600

    class A(CellAgent):
        def __init__(self, model, cell):
            super().__init__(model)
            self.cell = cell

    a1, a2 = A(m, cells[(5, 5)]), A(m, cells[(5, 5)])      # capacity=None: two agents, one cell
    assert len(cells[(5, 5)].agents) == 2
    a1.remove()
    assert a1.cell is None and len(cells[(5, 5)].agents) == 1
    corner, inner = cells[(0, 0)], cells[(20, 20)]
    assert len(corner.get_neighborhood(radius=1).cells) == 3
    assert len(corner.get_neighborhood(radius=2).cells) == 8
    assert len(corner.get_neighborhood(radius=2, include_center=True).cells) == 9
    assert len(inner.get_neighborhood(radius=2).cells) == 24
    assert len(inner.neighborhood) == 8


def test_agentset_select_shuffle_and_agents_by_type():
    class A(CellAgent):
        def step(self): pass

    m = Model(rng=0)
    g = OrthogonalMooreGrid((3, 3), torus=False, random=m.random)
    c = next(iter(g.all_cells))
    for _ in range(4):
        a = A(m); a.cell = c
    assert len(m.agents_by_type[A]) == 4
    assert len(m.agents.select(at_most=2)) == 2
    m.agents_by_type[A].shuffle_do("step")


def test_datacollector_model_reporters():
    m = Model(rng=0)
    dc = DataCollector(model_reporters={"s": lambda mm: mm.steps})
    dc.collect(m)
    assert list(dc.get_model_vars_dataframe()["s"]) == [0]
