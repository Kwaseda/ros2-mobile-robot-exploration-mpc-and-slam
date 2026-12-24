#!/usr/bin/env python3
"""The parts of the controller that need no ROS: the robot body, the scenarios, what the
controller is told about moving things, and the MPC itself.

mpc_node.py wraps this in a ROS 2 node. sim/run.py closes the loop around it without ROS. Both
import the same functions, so there is one copy of the controller.

Smoke test, no ROS needed:

    python3 mpc_core.py
"""

import math
import time
import warnings

# do-mpc warns about optional extras (ONNX, OPC UA, approximate MPC) it does not ship.
with warnings.catch_warnings():
    warnings.simplefilter('ignore', UserWarning)
    import do_mpc

import casadi as ca
import numpy as np


# ---------------------------------------------------------------- robot body

PLANK_LENGTH = 0.50     # m, along the heading
PLANK_WIDTH = 0.20      # m
BURGER_RADIUS = 0.105   # m, Lab 2's single disc for the bare robot

# Added to every keep-out radius. With no margin the three-disc plank grazed the obstacle in s1a
# (-2.1 mm from ground truth), because the controller steers from odometry.
SAFETY_MARGIN = 0.02   # m

# Extra keep-out for a moving obstacle. With its future known the controller plans along the
# edge of its keep-out, so the margins are the clearance it keeps.
MOVER_MARGIN = 0.03    # m

# Radius of the circle the plank sweeps when the robot turns on the spot: half its diagonal.
PLANK_SWEEP = math.hypot(PLANK_LENGTH / 2, PLANK_WIDTH / 2)   # 0.269 m


def disc_chain(n):
    """n equal discs covering the plank, centred on the axle.

    Cut the plank into n slices along its length. Each slice is (L/n) x W and its covering
    disc has half the slice's diagonal as radius. The centres sit on the body x-axis.
    """
    radius = math.hypot(PLANK_LENGTH / (2 * n), PLANK_WIDTH / 2)

    slice_length = PLANK_LENGTH / n
    offsets = tuple(-PLANK_LENGTH / 2 + slice_length * (i + 0.5) for i in range(n))

    return offsets, radius


# offsets: disc centres along the body x-axis [m].  radius: every disc's radius [m].
# sweep: what the soft box is shrunk by, the real body's turn-on-the-spot radius.
FOOTPRINTS = {
    'burger': dict(offsets=(0.0,), radius=BURGER_RADIUS, sweep=BURGER_RADIUS),
    'one': dict(offsets=disc_chain(1)[0], radius=disc_chain(1)[1], sweep=PLANK_SWEEP),
    'three': dict(offsets=disc_chain(3)[0], radius=disc_chain(3)[1], sweep=PLANK_SWEEP),
}


def rectangle_clearance(x, y, th, ox, oy, r_obs):
    """Distance from the real plank rectangle to an obstacle circle's edge. <= 0 is contact.
    Not used by the controller, which only knows discs. plot_run.py and sim/run.py use it to
    grade a run against the true shape.
    """
    # Obstacle centre in the plank's own frame: undo the translation, then the rotation.
    dx = ox - x
    dy = oy - y
    px = math.cos(th) * dx + math.sin(th) * dy
    py = -math.sin(th) * dx + math.cos(th) * dy

    # Nearest point of the rectangle to that centre.
    qx = max(-PLANK_LENGTH / 2, min(PLANK_LENGTH / 2, px))
    qy = max(-PLANK_WIDTH / 2, min(PLANK_WIDTH / 2, py))

    return math.hypot(px - qx, py - qy) - r_obs


# ---------------------------------------------------------------- the scenarios

POST_RADIUS = 0.10                                 # m, scenario 2 posts
GAPS = (0.60, 0.50, 0.40, 0.34, 0.30, 0.28)        # m, between post surfaces

# box: (x_min, x_max, y_min, y_max) the body must stay inside, soft.
# obstacles: (x, y, radius) circles.  walls: |y| of the scenario 2 corridor walls, or None.
# goals: 'topic' (/new_position), 'circle', 'figure8', or a fixed (x, y).
SCENARIOS = {
    # Lab 2's tasks, kept so the controller could be checked against Lab 2
    'lab2_t3': dict(box=(-2.0, 2.0, -2.0, 2.0), walls=None, goal='topic',
                    obstacles=[(0.70, 0.15, 0.15), (1.30, -0.15, 0.15)]),   # lab 2 task 3, two obstacles
    'lab2_t4': dict(box=(-2.5, 2.5, -2.5, 2.5), walls=None, goal='circle', 
                    obstacles=[(0.00, 0.62, 0.12)]),                        # lab 2 task 4, one obstacle

    # Scenario 1: known goal path, an obstacle the footprint has to go round.
    's1a': dict(box=(-2.0, 2.0, -2.0, 2.0), walls=None, goal='circle',
                obstacles=[(0.00, 0.62, 0.12)]),
    's1b': dict(box=(-2.0, 2.0, -2.0, 2.0), walls=None, goal='figure8',
                obstacles=[(0.00, 0.36, 0.08)]),
}

# Scenario 2: a corridor with two posts touching the walls, the gap between them on the axis.
for _gap in GAPS:
    _post_y = _gap / 2 + POST_RADIUS
    _wall_y = _gap / 2 + 2 * POST_RADIUS

    SCENARIOS['s2_%03d' % round(_gap * 100)] = dict(
        box=(-0.5, 2.5, -_wall_y, _wall_y), walls=_wall_y, goal=(2.0, 0.0), gap=_gap,
        obstacles=[(1.0, _post_y, POST_RADIUS), (1.0, -_post_y, POST_RADIUS)])

# Scenario 3: a cylinder crosses the robot's path on a straight line at constant speed.
# movers: start (x0, y0), velocity (vx, vy) and radius r. The robot just drives to a fixed goal
SCENARIOS['s3'] = dict(box=(-0.5, 2.5, -1.3, 1.3), walls=None, goal=(2.0, 0.0), obstacles=[],
                       movers=[dict(x0=1.0, y0=1.2, vx=0.0, vy=-0.30, r=0.10)])

# Scenario 4: the goal moves at constant velocity and the node only sees noisy positions of it.
SCENARIOS['s4'] = dict(box=(-0.5, 3.5, -2.5, 2.5), walls=None, goal='target', obstacles=[],
                       target=dict(x0=1.2, y0=-1.2, vx=0.05, vy=0.20))

CIRCLE = dict(radius=0.8, centre_x=0.0, centre_y=0.0,
              lap_period=60.0, laps=1, start_delay=8.0)

FIGURE8 = dict(size=0.8, lap_period=45.0, laps=1, start_delay=2.0)


def path_point(shape, elapsed):
    """Reference on a known path. Holds the start point during start_delay, walks the path,
    then holds the final point."""
    c = CIRCLE if shape == 'circle' else FIGURE8

    span = c['laps'] * c['lap_period']
    running = min(max(elapsed - c['start_delay'], 0.0), span)
    phase = 2.0 * math.pi * running / c['lap_period']

    if shape == 'circle':
        return (c['centre_x'] + c['radius'] * math.cos(phase),
                c['centre_y'] + c['radius'] * math.sin(phase))

    # Crossing itself at the origin to draw 8
    return (c['size'] * math.sin(phase),
            c['size'] * math.sin(phase) * math.cos(phase))


def predict_mover(pos, vel, steps, t_step, delay_steps, mode):
    """Obstacle centre for each of the steps + 1 horizon steps.

    'future' follows the known straight line. 'now' holds the position seen now, 
    which is what a controller only told where the obstacle is uses.
    """
    if mode == 'now':
        return [(pos[0], pos[1])] * (steps + 1)

    # future
    return [(pos[0] + vel[0] * (delay_steps + k) * t_step,
             pos[1] + vel[1] * (delay_steps + k) * t_step) for k in range(steps + 1)]


def estimate_goal(times, points, steps, t_step, delay_steps, mode):
    """Goal for each horizon step, from the last observed goal positions.
    
    'hold' repeats the latest observation. 'fit' fits a constant velocity to all of them by
    least squares, one line per axis, and extends it across the horizon.
    """
    if mode == 'hold' or len(points) < 3:
        return [tuple(points[-1])] * (steps + 1)

    t = np.asarray(times, dtype=float) - times[-1]
    p = np.asarray(points, dtype=float)
    tc = t - t.mean()

    v = (tc[:, None] * (p - p.mean(axis=0))).sum(axis=0) / (tc ** 2).sum()
    now = p.mean(axis=0) - v * t.mean()      # the fitted line at the latest sample time

    return [tuple(now + v * (delay_steps + k) * t_step) for k in range(steps + 1)]


# ---------------------------------------------------------------- the MPC

def build_TBmodel(n_movers=0):
    """The unicycle model, with the setpoint as a time-varying parameter.

    States (_x):  x, y, th        Inputs (_u):  vx, vt
    TVP (_tvp):   xdes, ydes

    The setpoint is a _tvp rather than a constant so the goal can change
    without rebuilding the solver, which takes seconds.
    """
    model = do_mpc.model.Model('continuous')

    model.set_variable(var_type='_x', var_name='x')
    model.set_variable(var_type='_x', var_name='y')
    th = model.set_variable(var_type='_x', var_name='th')

    vx = model.set_variable(var_type='_u', var_name='vx')
    vt = model.set_variable(var_type='_u', var_name='vt')

    model.set_variable(var_type='_tvp', var_name='xdes')
    model.set_variable(var_type='_tvp', var_name='ydes')

    # One centre per moving obstacle, so each horizon step can hold where it will be.
    for j in range(1, n_movers + 1):
        model.set_variable(var_type='_tvp', var_name='ox%d' % j)
        model.set_variable(var_type='_tvp', var_name='oy%d' % j)

    # ca.cos, not math.cos: th = CasADi symbol
    model.set_rhs('x', vx * ca.cos(th))
    model.set_rhs('y', vx * ca.sin(th))
    model.set_rhs('th', vt)

    model.setup()
    return model


def build_TBmpc(model, t_step, n_horizon, min_v, max_v, max_w, box, sweep,
                obstacles, offsets, disc_radius, penalty, q_position, q_terminal, r_input,
                margin=SAFETY_MARGIN, mover_radii=(), ccw_bias=0.0):
    """The controller. Everything here must happen before mpc.setup().

    Returns (mpc, tvp_template). Write the goal into tvp_template each tick;
    do-mpc reads it on every make_step.
    """
    mpc = do_mpc.controller.MPC(model)

    mpc.set_param(
        n_horizon=n_horizon,
        t_step=t_step,
        n_robust=0,
        store_full_solution=True,
        nlpsol_opts={'ipopt.print_level': 0, 'ipopt.sb': 'yes', 'print_time': 0},
    )

    x = model.x['x']
    y = model.x['y']
    th = model.x['th']

    error = (x - model.tvp['xdes']) ** 2 + (y - model.tvp['ydes']) ** 2

    lterm = q_position * error

    # Experiment for scenario 3, off by default: a cost on clockwise heading
    # (th < 0) while the moving obstacle is still above the robot, so the solver prefers to
    # turn the plank counter-clockwise. Once the obstacle is below, the gate closes and the
    # robot may head down again to the goal line. tanh makes the gate smooth for IPOPT.
    if ccw_bias > 0.0:
        gate = 1.0
        if mover_radii:
            gate = 0.5 * (1.0 + ca.tanh((model.tvp['oy1'] - y) / 0.05))
        lterm = lterm + ccw_bias * gate * ca.fmin(th, 0.0) ** 2

    # lterm is summed over the horizon, mterm applies to the last step only.
    mpc.set_objective(lterm=lterm, mterm=q_terminal * error)
    # set_rterm penalises changes in the inputs, not their size: smoothness.
    mpc.set_rterm(vx=r_input, vt=r_input)

    # Input constraints: actuator limits.
    mpc.bounds['lower', '_u', 'vx'] = min_v
    mpc.bounds['upper', '_u', 'vx'] = max_v
    mpc.bounds['lower', '_u', 'vt'] = -max_w
    mpc.bounds['upper', '_u', 'vt'] = max_w

    # Every soft constraint below costs penalty * slack; slack is zero whenever it can be.
    soft = dict(ub=0.0, soft_constraint=True, penalty_term_cons=penalty)

    # Boundary box constraints = soft. Hard bounds on x, y made taking measurements outside 
    # the box difficult in Lab 2. Shrunk by the body's sweep so it fits at any heading.
    x_min, x_max, y_min, y_max = box
    mpc.set_nl_cons('box_x_max', x - (x_max - sweep), **soft)
    mpc.set_nl_cons('box_x_min', (x_min + sweep) - x, **soft)
    mpc.set_nl_cons('box_y_max', y - (y_max - sweep), **soft)
    mpc.set_nl_cons('box_y_min', (y_min + sweep) - y, **soft)

    # Keep-out: one constraint per obstacle per disc. Each disc centre turns with the heading.
    # Squared on both sides, so no square root.  
    # r^2 - d^2 <= 0  means outside
    for j, (ox, oy, r_obs) in enumerate(obstacles, start=1):
        keep_out = r_obs + disc_radius + margin

        for i, d in enumerate(offsets, start=1):
            cx = x + d * ca.cos(th)
            cy = y + d * ca.sin(th)

            mpc.set_nl_cons('obs%d_disc%d' % (j, i),
                            keep_out ** 2 - ((cx - ox) ** 2 + (cy - oy) ** 2),
                            **soft)

    # Moving obstacles: the same keep-out, against a centre that is a TVP.
    for j, r_obs in enumerate(mover_radii, start=1):
        keep_out = r_obs + disc_radius + margin
        ox = model.tvp['ox%d' % j]
        oy = model.tvp['oy%d' % j]

        for i, d in enumerate(offsets, start=1):
            cx = x + d * ca.cos(th)
            cy = y + d * ca.sin(th)

            mpc.set_nl_cons('mov%d_disc%d' % (j, i),
                            keep_out ** 2 - ((cx - ox) ** 2 + (cy - oy) ** 2),
                            **soft)

    tvp_template = mpc.get_tvp_template()
    mpc.set_tvp_fun(lambda t_now: tvp_template)

    mpc.setup()
    return mpc, tvp_template


N_SMOKE = 20   # same as the node's n_horizon default


def smoke_test():
    """Build the solver for a few scenarios and solve once. If this prints OK, setup is ok."""
    for name, footprint in (('lab2_t3', 'burger'), ('s1a', 'one'), ('s2_030', 'three'),
                            ('s3', 'three'), ('s4', 'three')):
        cfg = SCENARIOS[name]
        fp = FOOTPRINTS[footprint]

        started = time.perf_counter()
        movers = cfg.get('movers', [])
        model = build_TBmodel(len(movers))
        mpc, tvp = build_TBmpc(model, 0.1, N_SMOKE, 0.0, 0.22, 0.8, cfg['box'], fp['sweep'],
                               cfg['obstacles'], fp['offsets'], fp['radius'],
                               1e4, 1.0, 1.0, 0.01, mover_radii=[m['r'] for m in movers])

        for k in range(N_SMOKE + 1):
            tvp['_tvp', k, 'xdes'] = 1.0
            tvp['_tvp', k, 'ydes'] = 0.0
            for j in range(1, len(movers) + 1):
                tvp['_tvp', k, 'ox%d' % j] = 1.0
                tvp['_tvp', k, 'oy%d' % j] = 0.5

        state = np.array([[0.0], [0.0], [0.0]])
        mpc.x0 = state
        mpc.set_initial_guess()
        u = mpc.make_step(state)

        print('%-8s %-6s built+solved in %5.2f s | success=%s | v=%6.3f omega=%6.3f'
              % (name, footprint, time.perf_counter() - started,
                 mpc.solver_stats['success'], float(u[0, 0]), float(u[1, 0])))


if __name__ == '__main__':
    smoke_test()
