"""The four policies (plan 5.1)."""
import numpy as np

from wildlife.policies import (WAYPOINTS, AdaptiveRandomizedPolicy, ROUTE_ORDER)
from wildlife.agents import RangerTeam
from conftest import make


def _start(policy, n_teams=3, seed=0, **kw):
    m = make(seed=seed, policy=policy, n_teams=n_teams, **kw)
    m.run(m.params.B + 1)          # phase 0 has created the teams
    return m


def test_waypoints_follow_the_stated_order():
    assert len(WAYPOINTS) == 12
    assert WAYPOINTS[0] == (5, 7) and WAYPOINTS[3] == (35, 7) and WAYPOINTS[4] == (35, 20)
    assert WAYPOINTS[8] == (15, 20) and WAYPOINTS[11] == (5, 20)
    assert len(ROUTE_ORDER) == len(set(ROUTE_ORDER)) == 12


def test_random_targets_in_bounds():
    m = _start("ran")
    team = m.teams[0]
    for _ in range(2000):
        x, y = team.policy.choose(team, m)
        assert 0 <= x < 40 and 0 <= y < 40


def test_fixed_route_cycles_with_offsets():
    m = _start("fix", n_teams=3)
    # initial waypoint index floor(12 j / n_teams) was assigned at the first choose()
    assert [t.wp_idx for t in sorted(m.teams, key=lambda t: t.index)] == [0, 4, 8]
    team = m.teams[0]
    start = team.wp_idx
    seen = []
    for _ in range(24):
        seen.append(team.policy.choose(team, m))
    assert seen[:12] == [WAYPOINTS[(start + 1 + i) % 12] for i in range(12)]
    assert seen[:12] == seen[12:]


def test_hotspot_returns_argmax_and_breaks_ties_uniformly():
    m = _start("hot", n_teams=1, r_excl=4)
    team = m.teams[0]
    m.threat[:] = 0
    m.threat[7, 31] = 5.0
    assert team.policy.choose(team, m) == (7, 31)
    m.threat[:] = 0                                    # all-zero map: uniform over all cells
    seen = {team.policy.choose(team, m) for _ in range(400)}
    assert len(seen) > 100


def test_hotspot_exclusion_keeps_teams_apart_and_r_excl_zero_lets_them_coincide():
    m = _start("hot", n_teams=2, r_excl=4)
    m.threat[:] = 0
    m.threat[30, 30] = 5.0
    a, b = sorted(m.teams, key=lambda t: t.index)
    a.target = a.policy.choose(a, m)
    assert a.target == (30, 30)
    for _ in range(50):
        tb = b.policy.choose(b, m)
        assert max(abs(tb[0] - 30), abs(tb[1] - 30)) > 4
    m0 = _start("hot", n_teams=2, r_excl=0)
    m0.threat[:] = 0
    m0.threat[30, 30] = 5.0
    a, b = m0.teams
    a.target = a.policy.choose(a, m0)
    assert b.policy.choose(b, m0) == (30, 30)


def test_adaptive_probabilities_sum_to_one_and_limits():
    rng = np.random.default_rng(0)
    T = rng.random((40, 40)) * 3
    T[10, 10] = 6.0                      # a clear maximum, no near-ties
    ell = np.zeros((40, 40))
    P = AdaptiveRandomizedPolicy.probabilities
    p1 = P(T, ell, 50, 1.0, 100, 1.0)
    assert np.isclose(p1.sum(), 1.0)
    cold = P(T, ell, 50, 0.0, 100, 0.01)
    assert cold.argmax() == T.ravel().argmax() and cold.max() > 0.99     # tau -> 0: argmax
    hot = P(T, ell, 50, 0.0, 100, 1e6)
    assert np.allclose(hot, 1 / 1600, atol=1e-5)                          # tau -> inf: uniform


def test_adaptive_recency_term_saturates_at_delta():
    P = AdaptiveRandomizedPolicy.probabilities
    T = np.zeros((40, 40))
    ell = np.full((40, 40), 0.0)
    ell[5, 5] = 190.0          # just visited at t = 200: recency 10/100
    p = P(T, ell, 200, 1.0, 100, 1.0).reshape(40, 40)
    assert p[5, 5] < p[6, 6]   # visited cell is less attractive than a long-unvisited one
