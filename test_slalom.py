"""Checks of the simulator and of best.py. Run them with: python -m pytest -q"""
import numpy as np
import pytest

from best import best
from slalom import DT, GATES, GRIP, SIDESTEP, SPACINGS, STRIDE, VIEWS, Slalom, course, shortest_gap
from train import unseen_courses

STRAIGHT = [(0.0, 2.0)] * (GATES + 2)                                   # every gate straight below the last
LEFT = [(0.0, 2.0), (-4.0, 2.2)] + [(0.0, 2.0)] * GATES                 # gate 2 is 4 m to the left
RIGHT = [(0.0, 2.0), (3.0, 1.9)] + [(0.0, 2.0)] * GATES                 # gate 2 is 3 m to the right


def run(gates, spacing, steer):
    """Holds one steer for a whole descent. Returns the reward earned, the number of decisions and how it ended."""
    env = Slalom("A")
    env.reset(options=(gates, spacing))
    total, decisions, missed, finished = 0.0, 0, False, False
    while not (missed or finished):
        _, reward, missed, finished, _ = env.step([steer])
        total, decisions = total + reward, decisions + 1
    return total, decisions, missed, finished


def test_worked_examples_of_the_plan():
    assert [round(float(shortest_gap(u, 3.0)), 1) for u in (3, 0, -3)] == [7.8, 10.9, 15.2]


def test_simulator_follows_the_formula():
    env = Slalom("A")
    env.reset(options=(STRAIGHT, 24.0))
    for _ in range(6):
        env.step([1.0])
    assert env.x == pytest.approx(GRIP * (6 * DT) ** 2 / 2)              # d = at^2/2 from a straight run
    assert shortest_gap(0.0, env.x) == pytest.approx(6 * STRIDE)         # and the formula gives the distance back


def test_what_each_agent_sees_of_the_next_gate():
    changed = {}
    for view in VIEWS:
        left, right = (Slalom(view).reset(options=(gates, 12.0))[0] for gates in (LEFT, RIGHT))
        changed[view] = list(np.flatnonzero(left != right))
    assert changed == {"A": [], "B": [4], "C": [4, 5, 7]}                # nothing, direction, direction and exact position


def test_agents_share_everything_else():
    a, b, c = (Slalom(view).reset(options=(LEFT, 12.0))[0] for view in VIEWS)
    assert (a[:4] == b[:4]).all() and (a[:4] == c[:4]).all() and not a[4:].any() and not b[5:].any()


def test_reward_counts_the_gates_cleared():
    assert run(STRAIGHT, 12.0, 0.0) == (10.0, 80, False, True)           # ten gates, eight decisions each
    assert run(LEFT, 12.0, 0.0) == (1.0, 16, True, False)                # clears gate 1, misses gate 2


def test_every_gate_falls_on_a_decision():
    assert (SPACINGS % STRIDE == 0).all() and (SPACINGS[0], SPACINGS[-1]) == (9, 24)


def test_courses():
    rng = np.random.default_rng(0)
    steps = np.array([np.diff([x for x, _ in course(rng)]) for _ in range(2000)])
    assert abs((steps > 0).mean() - 0.5) < 0.02                          # left and right are a fair coin
    assert SIDESTEP[0] <= np.abs(steps).min() and np.abs(steps).max() <= SIDESTEP[1]


def test_unseen_courses_are_fixed_and_separate():
    main, pilot = unseen_courses("main"), unseen_courses("pilot")
    assert main == unseen_courses("main") and len(main) == 400
    assert not any(gates in main for gates in pilot)


def test_perfect_skier_can_only_guess_at_9_m():
    assert best("A", 9.0) == pytest.approx(100 / 2 ** 9)                # nine gates to guess, each with a chance of 1/2
