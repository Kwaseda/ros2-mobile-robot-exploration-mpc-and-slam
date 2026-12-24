"""Lab 2 controller: the solver builds, and its plan respects the limits.

The box and the keep-out hold for every planned step except the last: do-mpc leaves the terminal
state free unless use_terminal_bounds is set. Only the first command is ever driven, so the
checks below leave that last step out.
"""
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from r7021e_lab2 import mpc_controller as lab2

N, V_MAX, W_MAX = 20, 0.22, 0.8


def solve(task, start, goal):
    cfg = lab2.TASKS[task]
    mpc, tvp = lab2.build_TBmpc(lab2.build_TBmodel(), 0.1, N, 0.0, V_MAX, W_MAX, cfg['bound'],
                                cfg['obstacles'], cfg['soft'], 1e4, 1.0, 1.0, 0.01)
    for k in range(N + 1):
        tvp['_tvp', k, 'xdes'], tvp['_tvp', k, 'ydes'] = goal
    state = np.array(start, dtype=float).reshape(3, 1)
    mpc.x0 = state
    mpc.set_initial_guess()
    mpc.make_step(state)
    plan = {name: np.ravel(mpc.data.prediction((kind, name)))
            for kind, name in (('_x', 'x'), ('_x', 'y'), ('_u', 'vx'), ('_u', 'vt'))}
    return mpc.solver_stats['success'], plan, cfg


@pytest.mark.parametrize('task', sorted(lab2.TASKS))
def test_every_task_solves_inside_the_input_limits(task):
    success, plan, _ = solve(task, (0.0, 0.0, 0.0), (1.0, 0.3))
    assert success
    assert plan['vx'].min() >= -1e-6 and plan['vx'].max() <= V_MAX + 1e-6
    assert np.abs(plan['vt']).max() <= W_MAX + 1e-6


def test_plan_stops_at_the_boundary_when_the_goal_is_outside():
    success, plan, cfg = solve(1, (0.9, 0.0, 0.0), (3.0, 0.0))
    assert success
    x = plan['x'][:-1]
    assert x.max() <= cfg['bound'] + 1e-6
    assert x.max() > cfg['bound'] - 0.02      # it does drive up to it


def test_plan_keeps_out_of_the_obstacle():
    ox, oy, r = lab2.TASKS[3]['obstacles'][0]
    keep_out = r + lab2.ROBOT_INFLATION
    success, plan, _ = solve(3, (ox - keep_out - 0.10, oy, 0.0), (1.8, 0.0))
    assert success
    assert np.hypot(plan['x'] - ox, plan['y'] - oy)[:-1].min() >= keep_out - 1e-3


def test_circle_reference_waits_then_walks_the_circle():
    c = lab2.CIRCLE
    assert lab2.circle_point(0.0) == pytest.approx((c['radius'], 0.0))
    quarter = lab2.circle_point(c['start_delay'] + c['lap_period'] / 4)
    assert quarter == pytest.approx((0.0, c['radius']), abs=1e-9)
    assert math.hypot(*lab2.circle_point(1e6)) == pytest.approx(c['radius'])


def test_the_desk_simulation_script_runs(tmp_path):
    # It imports the node with its own stand-ins for ROS, so a new ROS import in the node can break it.
    script = pathlib.Path(__file__).resolve().parents[1] / 'lab2' / 'plots' / 'sim_task.py'
    out = tmp_path / 'run.png'
    run = subprocess.run([sys.executable, str(script), '--task', '3', '--goal', '1.8,0.0', '--seconds', '1',
                          '-o', str(out)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert out.exists()
