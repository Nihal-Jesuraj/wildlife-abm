"""Limiting cases (plan 5.1) and common-random-number identity tests T-CRN1..3 (plan 4.3)."""
import numpy as np
import pytest

from wildlife import Params
from wildlife.metrics import series, summarise
from conftest import make

POLICIES = ("ran", "fix", "hot", "ada")


def run(seed=0, **kw):
    return make(seed=seed, **kw).run()


def _fingerprint(m):
    s = series(m)
    return (tuple(s["N"]), tuple(s["kills_t"]), tuple(s["poachers"]), m.arrests, m.escapes,
            m.completed_trips, m.completed_kills, m.arrivals, m.arrivals_blocked)


# ------------------------------------------------------------------ limiting cases
def test_no_arrivals_means_no_kills_and_animal_series_independent_of_rangers():
    base = run(seed=2, p_arrival=0.0, n_teams=0)
    assert base.kills == 0 and base.arrivals == 0
    n0 = tuple(series(base)["N"])
    for pol in POLICIES:
        for teams in (1, 3):
            m = run(seed=2, p_arrival=0.0, n_teams=teams, policy=pol)
            assert m.kills == 0 and tuple(series(m)["N"]) == n0      # equals B0 exactly


def test_poached_run_equals_B0_until_the_first_kill():
    b0 = series(run(seed=4, p_arrival=0.0))["N"]
    m = run(seed=4)
    s = series(m)
    first_kill = int(np.argmax(s["kills_t"] > 0))
    assert s["kills_t"].sum() > 0 and first_kill > 100
    assert np.array_equal(s["N"][:first_kill], b0[:first_kill])         # identical before the kill
    assert s["N"][first_kill] == b0[first_kill] - 1                      # then exactly one animal fewer


def test_quota_zero_means_no_kills():
    assert run(seed=1, quota=0).kills == 0


def test_no_teams_means_no_detections_or_arrests():
    m = run(seed=1, n_teams=0)
    assert m.detections == 0 and m.arrests == 0 and m.kills > 0


def test_zero_ranger_run_has_zero_risk_map_deposits():
    m = run(seed=1, n_teams=0)
    assert m.risk.sum() == 0 and m.threat.sum() == 0


# ------------------------------------------------------------------ CRN tests
def test_T_CRN1_shared_environment_burn_in_and_arrival_schedule():
    a, b = make(seed=9, policy="ran"), make(seed=9, policy="hot")
    assert a.centres == b.centres and np.array_equal(a.habitat, b.habitat)
    assert a.initial_animal_cells == b.initial_animal_cells
    a.run(); b.run()
    B = a.params.B
    assert tuple(series(a)["N"][:B]) == tuple(series(b)["N"][:B])          # burn-in animal counts
    assert a.arrival_proposals == b.arrival_proposals                      # proposed schedule
    assert len(a.arrival_proposals) == a.params.n_steps


def test_T_CRN2_p_detect_zero_gives_identical_outcomes_across_all_policies():
    prints = {pol: _fingerprint(run(seed=11, p_detect=0.0, policy=pol)) for pol in POLICIES}
    ref = prints["ran"]
    assert ref[3] == 0                                    # no arrests with p_detect = 0
    assert sum(ref[1]) > 0                                # and the poachers really did kill
    for pol in POLICIES[1:]:
        assert prints[pol] == ref, f"{pol} differs from ran under p_detect = 0"


def test_T_CRN3_p_detect_zero_gives_identical_outcomes_learning_on_and_off():
    on = _fingerprint(run(seed=12, p_detect=0.0, learning=True))
    off = _fingerprint(run(seed=12, p_detect=0.0, learning=False))
    assert on == off


def test_policies_do_differ_when_detection_is_on():
    prints = {pol: _fingerprint(run(seed=13, policy=pol)) for pol in POLICIES}
    assert len(set(prints.values())) > 1


# ------------------------------------------------------------------ reproducibility
def test_same_seed_identical_different_seed_different():
    a, b, c = run(seed=21), run(seed=21), run(seed=22)
    assert _fingerprint(a) == _fingerprint(b)
    assert _fingerprint(a) != _fingerprint(c)
    assert np.array_equal(a.visits, b.visits) and np.array_equal(a.target_counts, b.target_counts)


def test_single_process_equals_multiprocessing_pool():
    import multiprocessing as mp
    from wildlife.runner import run_series
    jobs = [({"policy": "ada"}, 31), ({"policy": "hot", "learning": False}, 32)]
    local = [run_series(o, s) for o, s in jobs]
    with mp.get_context("spawn").Pool(2) as pool:
        remote = pool.starmap(run_series, jobs)
    assert local == remote


# ------------------------------------------------------------------ invariants over whole runs
@pytest.mark.parametrize("pol", POLICIES)
def test_invariants_hold_every_tick_of_a_full_run(pol):
    m = make(seed=5, policy=pol, check=True)
    last = None
    for _ in range(m.params.n_steps):
        m.step()
        cur = (m.kills, m.arrests, m.arrivals, m.escapes, m.births, m.deaths, m.detections)
        if last is not None:                              # counters never decrease
            assert all(c >= l for c, l in zip(cur, last))
        last = cur


def test_summary_is_consistent():
    s = summarise(run(seed=6))
    assert s["P"] >= 0 and 0 <= s["H_target"] <= 1 and 0 <= s["H_visit"] <= 1
    assert s["completed_trips"] == s["escapes"] + s["A"]
    assert 0 <= s["cap_hit_fraction"] <= 1


# ------------------------------------------------------------------ equilibrium (no poachers)
@pytest.mark.parametrize("n0", [50, 200, 350])
def test_animals_only_equilibrium(n0):
    p = Params()
    means = []
    for s in range(25):
        m = make(seed=100 + s, N0=n0, p_arrival=0.0, n_teams=0)
        m.run()
        N = series(m)["N"]
        assert N.min() > 0 and N.max() <= p.K
        means.append(N[-300:].mean())
    assert abs(np.mean(means) - p.n_star) / p.n_star < 0.10
