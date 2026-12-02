"""Deposit and decay, habitat, entropy (plan 5.1)."""
import numpy as np

from wildlife import Params
from wildlife.fields import (chebyshev, deposit, draw_hotspot_centres, entropy,
                             make_habitat)
from wildlife.streams import make_streams
from conftest import make


def test_deposit_touches_25_cells_interior_and_9_at_corner():
    a = np.zeros((40, 40))
    deposit(a, 20, 20, 2)
    assert (a > 0).sum() == 25
    b = np.zeros((40, 40))
    deposit(b, 0, 0, 2)
    assert (b > 0).sum() == 9
    c = np.zeros((40, 40))
    deposit(c, 39, 39, 2)
    assert (c > 0).sum() == 9


def test_decay_multiplies_by_delta_each_tick_and_never_negative():
    m = make(check=True)
    m.risk[10, 10] = 1.0
    m.threat[10, 10] = 2.0
    p = m.params
    m.step()   # phase 1 decays once
    assert np.isclose(m.risk[10, 10], p.delta_R)
    assert np.isclose(m.threat[10, 10], 2.0 * p.delta_T)
    m.run(50)
    assert (m.risk >= 0).all() and (m.threat >= 0).all()


def test_habitat_bounded_and_layout_constraints_for_1000_seeds():
    p = Params()
    for s in range(1000):
        centres = draw_hotspot_centres(p, make_streams(s).env)
        assert len(centres) == p.n_h
        for c in centres:
            assert chebyshev(c, p.station) >= p.min_d_station
            assert all(chebyshev(c, e) >= p.min_d_entry for e in p.entry_points)
        for i in range(len(centres)):
            for j in range(i + 1, len(centres)):
                assert chebyshev(centres[i], centres[j]) >= p.min_d_pair
        if s < 50:
            H = make_habitat(p, centres)
            assert H.max() <= 1.0 and H.min() >= 0.0


def test_same_seed_same_layout():
    a, b = make(seed=5), make(seed=5)
    assert a.centres == b.centres
    assert np.array_equal(a.habitat, b.habitat)
    assert make(seed=6).centres != a.centres


def test_entropy_limits():
    one = np.zeros((40, 40)); one[3, 3] = 17
    assert entropy(one) == 0.0
    assert np.isclose(entropy(np.ones((40, 40))), 1.0)
    assert entropy(np.zeros((40, 40))) == 0.0


def test_fixed_route_target_entropy_is_ln12_over_lnM():
    t = np.zeros((40, 40))
    from wildlife.policies import WAYPOINTS
    for w in WAYPOINTS:
        t[w] += 10
    assert np.isclose(entropy(t), np.log(12) / np.log(1600))
    assert round(entropy(t), 2) == 0.34
