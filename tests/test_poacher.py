"""Poacher state machine: scripted scenarios hit every transition (plan 5.1)."""
import numpy as np

from wildlife.agents import FLEE, HUNT, SEARCH, Animal, Poacher
from conftest import make


def _empty_model(**kw):
    """A model with no animals and no teams, so scripted scenarios are fully controlled."""
    m = make(seed=3, check=True, n_teams=0, p_arrival=0.0, N0=1, **kw)
    for a in list(m.agents_by_type[Animal]):
        m.animal_count[a.cell.coordinate] -= 1
        m.n_animals -= 1
        a.remove()
    m.N0_override = 0
    return m


def _poacher(m, xy, **attrs):
    pc = Poacher(m, m.cells[xy[0]][xy[1]])
    m.n_poachers += 1
    m.arrivals += 1
    for k, v in attrs.items():
        setattr(pc, k, v)
    return pc


def test_search_to_flee_when_quota_reached_then_escape_counts_once():
    m = _empty_model()
    pc = _poacher(m, (20, 5), k=m.params.quota)
    pc.step()
    assert pc.mode == FLEE
    for _ in range(30):
        if pc.cell is None:
            break
        pc.step()
    assert pc.cell is None
    assert (m.escapes, m.arrests, m.completed_trips, m.n_poachers) == (1, 0, 1, 0)
    assert m.escapes_k1 == 1 and m.completed_trips_k1 == 1


def test_search_to_flee_when_trip_time_exceeded_and_zero_kill_escape_is_not_success():
    m = _empty_model()
    pc = _poacher(m, (20, 5), a=m.params.t_max - 1)
    pc.step()
    assert pc.mode == FLEE
    for _ in range(30):
        if pc.cell is None:
            break
        pc.step()
    assert m.escapes == 1 and m.escapes_k1 == 0


def test_flee_heads_for_the_nearest_entry_ties_lowest_index():
    m = _empty_model()
    # From (19, 19): d_inf to (20,0) and (0,20) is 19 (tie), to (39,20) and (20,39) it is 20.
    pc = _poacher(m, (19, 19), mode=FLEE)
    pc.step()
    assert pc.cell.coordinate == (20, 18)       # lowest index (20, 0): dx=+1, dy=-1


def test_search_to_hunt_to_kill_creates_evidence_and_returns_to_search():
    m = _empty_model(p_kill=1.0, t_hunt=2)
    m.spawn_animal(21, 20)
    pc = _poacher(m, (20, 20))
    pc.step()
    assert pc.mode == HUNT and pc.hunt_left == 2 and pc.cell.coordinate == (20, 20)
    pc.step(); assert pc.mode == HUNT
    pc.step()
    assert pc.mode == SEARCH and pc.k == 1 and m.kills == 1 and m.n_animals == 0
    assert m.evidence == [(20, 20)]
    m.check_invariants()


def test_hunt_without_animal_left_returns_to_search_with_no_kill():
    m = _empty_model(p_kill=1.0, t_hunt=1)
    m.spawn_animal(21, 20)
    pc = _poacher(m, (20, 20))
    pc.step()
    assert pc.mode == HUNT
    for a in list(m.agents_by_type[Animal]):          # the animal wandered off
        m.animal_count[a.cell.coordinate] -= 1; m.n_animals -= 1; a.remove()
    pc.step()
    assert pc.mode == SEARCH and pc.k == 0 and m.kills == 0


def test_search_moves_toward_a_visible_animal_much_more_often_than_away():
    m = _empty_model()
    m.spawn_animal(23, 20)                            # d_inf = 3 = r_see, to the east
    pc = _poacher(m, (20, 20))
    east = 0
    n = 400
    for _ in range(n):
        pc.cell = m.cells[20][20]
        pc.mode = SEARCH
        pc.a = 0                                   # keep age below t_max
        pc.step()
        east += pc.cell.coordinate[0] == 21
    # neighbours that reduce d_inf: (21,19),(21,20),(21,21) have weight 4 each -> 12 of 12+5 = 71%
    assert 0.6 < east / n < 0.82


def test_learning_on_avoids_risky_cells_learning_off_ignores_them():
    for learning, lo, hi in ((True, 0.0, 0.03), (False, 0.08, 0.17)):
        m = _empty_model(learning=learning)
        m.risk[21, 20] = 5.0                          # exp(-3*5) ~ 3e-7 when learning
        pc = _poacher(m, (20, 20))
        hit = 0
        n = 600
        for _ in range(n):
            pc.cell = m.cells[20][20]
            pc.mode = SEARCH
            pc.a = 0                               # keep age below t_max
            pc.step()
            hit += pc.cell.coordinate == (21, 20)
        assert lo <= hit / n <= hi


def test_detection_arrest_removes_poacher_and_counts_once():
    m = make(seed=3, check=True, n_teams=1, p_arrival=0.0, p_detect=1.0, p_arrest=1.0, policy="ran")
    m.run(m.params.B + 1)
    team = m.teams[0]
    x, y = team.cell.coordinate
    pc = Poacher(m, m.cells[x][y]); m.n_poachers += 1; m.arrivals += 1
    team._perceive()
    assert pc.cell is None
    assert (m.arrests, m.completed_trips, m.n_poachers) == (1, 1, 0)
    assert m.risk[x, y] > 0 and m.threat[x, y] > 0          # a detection deposits on both maps


def test_detection_outside_arrest_range_switches_to_flee_and_deposits():
    m = make(seed=3, check=True, n_teams=1, p_arrival=0.0, p_detect=1.0, p_arrest=1.0, policy="ran")
    m.run(m.params.B + 1)
    team = m.teams[0]
    x, y = team.cell.coordinate
    pc = Poacher(m, m.cells[x + 2][y]); m.n_poachers += 1; m.arrivals += 1   # d_inf = 2 > r_arrest
    team._perceive()
    assert pc.cell is not None and pc.mode == FLEE and m.arrests == 0
    assert m.risk[x + 2, y] > 0


def test_evidence_found_within_r_detect_deposits_on_threat_only_and_is_removed():
    m = make(seed=3, n_teams=1, p_arrival=0.0, policy="ran")
    m.run(m.params.B + 1)
    team = m.teams[0]
    x, y = team.cell.coordinate
    m.evidence = [(x + 1, y), (x + 15, y)]
    before = m.risk.sum()
    team._perceive()
    assert m.evidence == [(x + 15, y)] and m.evidence_found == 1
    assert m.threat[x + 1, y] > 0 and m.risk.sum() == before
