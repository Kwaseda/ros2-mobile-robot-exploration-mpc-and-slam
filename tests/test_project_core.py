"""Project controller: body geometry, what the MPC is told, and the first solve."""
import math

import numpy as np
import pytest

from r7021e_project import mpc_core as mc


@pytest.mark.parametrize('n', [1, 3])
def test_disc_chain_covers_the_whole_plank(n):
    offsets, radius = mc.disc_chain(n)
    for x in np.linspace(-mc.PLANK_LENGTH / 2, mc.PLANK_LENGTH / 2, 101):
        for y in np.linspace(-mc.PLANK_WIDTH / 2, mc.PLANK_WIDTH / 2, 41):
            assert min(math.hypot(x - d, y) for d in offsets) <= radius + 1e-9


@pytest.mark.parametrize('pose, obstacle, expected', [
    ((0, 0, 0), (0.50, 0.0, 0.10), 0.15),               # ahead: 0.50 - 0.25 - 0.10
    ((0, 0, math.pi / 2), (0.50, 0.0, 0.10), 0.30),     # turned: 0.50 - 0.10 - 0.10
    ((0, 0, 0), (0.35, 0.0, 0.10), 0.0),                # just touching
    ((0, 0, 0), (0.30, 0.0, 0.10), -0.05),              # overlapping
])
def test_rectangle_clearance(pose, obstacle, expected):
    assert mc.rectangle_clearance(*pose, *obstacle) == pytest.approx(expected, abs=1e-12)


def test_future_follows_the_line_and_now_stays_put():
    future = mc.predict_mover((1.0, 1.2), (0.0, -0.3), 20, 0.1, 1, 'future')
    assert len(future) == 21
    assert future[0] == pytest.approx((1.0, 1.17))      # one tick of delay
    assert future[-1] == pytest.approx((1.0, 0.57))
    assert set(mc.predict_mover((1.0, 1.2), (0.0, -0.3), 20, 0.1, 1, 'now')) == {(1.0, 1.2)}


def test_goal_fit_recovers_a_constant_velocity():
    t = [0.1 * i for i in range(10)]
    seen = [(1.0 + 0.05 * s, -1.0 + 0.2 * s) for s in t]
    fit = mc.estimate_goal(t, seen, 5, 0.1, 1, 'fit')
    assert fit[0] == pytest.approx((1.05, -0.8))        # the line at 0.9 s + one tick
    assert fit[5] == pytest.approx((1.075, -0.7))
    assert mc.estimate_goal(t, seen, 5, 0.1, 1, 'hold') == [seen[-1]] * 6
    assert mc.estimate_goal(t[:2], seen[:2], 5, 0.1, 1, 'fit') == [seen[1]] * 6    # too few to fit


def test_paths_start_where_they_should():
    assert mc.path_point('circle', 0.0) == pytest.approx((0.8, 0.0))
    assert mc.path_point('figure8', 0.0) == pytest.approx((0.0, 0.0))


def test_smoke_scenarios_all_solve(capsys):
    mc.smoke_test()
    lines = capsys.readouterr().out.splitlines()
    solved = [line for line in lines if 'success=True' in line]
    assert len(solved) == 5
