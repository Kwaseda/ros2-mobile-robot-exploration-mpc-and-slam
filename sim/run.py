#!/usr/bin/env python3
"""Desk simulation: the project's MPC in closed loop, without ROS or Gazebo.

It imports the same controller the ROS node runs (mpc_core.py) and moves a simple robot model:
a unicycle whose forward speed changes by at most 1.0 m/s^2 and which carries out each command
one control tick after it was computed. No wheel slip, no odometry error, no contact forces, so
a run ends at the first contact.

    python sim/run.py --scenario s3 --prediction future
    python sim/run.py --scenario s3 --prediction now
    python sim/run.py --scenario s3 --prediction now -o s3_now.gif

--prediction sets what the controller is told about the moving obstacle:
    future   its known path over the horizon
    now      only its current position
The picture goes to sim/out/ unless -o says otherwise. A name ending in .gif gives an animation.
"""

import argparse
import math
import pathlib
import sys
import time
import warnings

import matplotlib
matplotlib.use('Agg')          # no display needed; write straight to a file
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
# casadi 3.8 prints a long notice about numpy calls inside do-mpc.
warnings.filterwarnings('ignore', category=FutureWarning, module='casadi')

sys.path.insert(0, str(HERE.parent / 'project/ros2_ws/src/r7021e_project'))

from r7021e_project import mpc_core as mc  # noqa: E402  (needs the path above)

# The node's default parameters.
T_STEP = 0.1            # s
N_HORIZON = 20
V_MIN, V_MAX, W_MAX = 0.0, 0.22, 0.8
PENALTY = 1e4
Q_POSITION, Q_TERMINAL, R_INPUT = 1.0, 1.0, 0.01
GOAL_TOLERANCE = 0.05   # m
GOAL_NOISE = 0.02       # m, scenario 4
FIT_TICKS = 10          # 1.0 s of goal positions, scenario 4
HOLD_TICKS = 3          # failed solves to coast through

# The robot model.
ACCEL_MAX = 1.0         # m/s^2, max_linear_acceleration in worlds/burger_plank.sdf
SUBSTEPS = 10           # integration steps per control tick

TARGET_SECONDS = 15.5   # the scenario 4 window used to grade the Gazebo runs


def move(pose, speed, command):
    """Drive the robot for one control tick. Returns its new pose and forward speed."""
    x, y, th = pose
    v_cmd, omega = command
    dt = T_STEP / SUBSTEPS

    for _ in range(SUBSTEPS):
        speed += max(-ACCEL_MAX * dt, min(ACCEL_MAX * dt, v_cmd - speed))
        x += dt * speed * math.cos(th)
        y += dt * speed * math.sin(th)
        th += dt * omega

    return (x, y, th), speed


def on_line(thing, t):
    """Where a moving obstacle or goal is at time t: a straight line at constant speed."""
    return thing['x0'] + thing['vx'] * t, thing['y0'] + thing['vy'] * t


def clearance(cfg, pose, movers, footprint='three'):
    """Smallest gap between the real plank and any obstacle. <= 0 is contact, None is no obstacle."""
    circles = list(cfg['obstacles'])
    circles += [(x, y, m['r']) for (x, y), m in zip(movers, cfg.get('movers', []))]

    if footprint == 'burger':               # no plank, the robot's own disc
        return min((math.dist(pose[:2], c[:2]) - c[2] - mc.BURGER_RADIUS for c in circles), default=None)
    return min((mc.rectangle_clearance(*pose, *c) for c in circles), default=None)


def run_time(cfg):
    if cfg['goal'] in ('circle', 'figure8'):
        c = mc.CIRCLE if cfg['goal'] == 'circle' else mc.FIGURE8
        return c['start_delay'] + c['laps'] * c['lap_period']
    return TARGET_SECONDS if cfg['goal'] == 'target' else 30.0


def simulate(scenario, prediction='future', footprint='three', estimate='fit', seconds=None,
             goal=(1.8, 0.0), seed=1):
    """One closed-loop run. Returns the trajectory and the numbers as a dict."""
    cfg = mc.SCENARIOS[scenario]
    fp = mc.FOOTPRINTS[footprint]
    movers = cfg.get('movers', [])
    fixed_goal = cfg['goal'] if isinstance(cfg['goal'], tuple) else goal
    seconds = seconds or run_time(cfg)

    mpc, tvp = mc.build_TBmpc(
        mc.build_TBmodel(len(movers)), T_STEP, N_HORIZON, V_MIN, V_MAX, W_MAX,
        cfg['box'], fp['sweep'], cfg['obstacles'], fp['offsets'], fp['radius'],
        PENALTY, Q_POSITION, Q_TERMINAL, R_INPUT,
        mover_radii=[m['r'] + mc.MOVER_MARGIN for m in movers])

    rng = np.random.default_rng(seed)
    pose, speed, command = (0.0, 0.0, 0.0), 0.0, (0.0, 0.0)
    warm, held = False, 0
    seen_t, seen_p = [], []
    log = dict(t=[], pose=[], movers=[], goal=[], plan=[], clearance=[], solve=[])
    failures, reached, contact = 0, None, None

    for i in range(round(seconds / T_STEP) + 1):
        t = i * T_STEP
        mover_now = [on_line(m, t) for m in movers]

        # What the goal does over the horizon
        if cfg['goal'] == 'target':
            goal_now = on_line(cfg['target'], t)
            seen_t.append(t)
            seen_p.append(tuple(np.asarray(goal_now) + rng.normal(0.0, GOAL_NOISE, 2)))
            goals = mc.estimate_goal(seen_t[-FIT_TICKS:], seen_p[-FIT_TICKS:], N_HORIZON, T_STEP,
                                     1, estimate)
        elif cfg['goal'] in ('circle', 'figure8'):
            goal_now = mc.path_point(cfg['goal'], t)
            goals = [mc.path_point(cfg['goal'], t + k * T_STEP) for k in range(N_HORIZON + 1)]
        else:
            goal_now = fixed_goal
            goals = [fixed_goal] * (N_HORIZON + 1)

        gap = clearance(cfg, pose, mover_now, footprint)
        for key, value in (('t', t), ('pose', pose), ('movers', mover_now), ('goal', goal_now),
                           ('clearance', gap)):
            log[key].append(value)

        if gap is not None and gap <= 0.0:
            contact = t
            break
        if cfg['goal'] == 'topic' or isinstance(cfg['goal'], tuple):
            if math.dist(pose[:2], fixed_goal) <= GOAL_TOLERANCE:
                reached = t
                break

        # What the controller is told
        for k, (gx, gy) in enumerate(goals):
            tvp['_tvp', k, 'xdes'], tvp['_tvp', k, 'ydes'] = gx, gy
        for j, (m, now) in enumerate(zip(movers, mover_now), start=1):
            told = mc.predict_mover(now, (m['vx'], m['vy']), N_HORIZON, T_STEP, 1, prediction)
            for k, (ox, oy) in enumerate(told):
                tvp['_tvp', k, 'ox%d' % j], tvp['_tvp', k, 'oy%d' % j] = ox, oy

        # The command computed now is carried out one tick from now, so solve from where the
        # robot will be by then. Same step as the node.
        x, y, th = pose
        v0, w0 = command
        state = np.array([[x + T_STEP * v0 * math.cos(th)], [y + T_STEP * v0 * math.sin(th)],
                          [th + T_STEP * w0]])
        if not warm:
            mpc.x0 = state
            mpc.set_initial_guess()
            warm = True

        started = time.perf_counter()
        u = mpc.make_step(state)
        log['solve'].append(time.perf_counter() - started)
        log['plan'].append(np.column_stack([np.ravel(mpc.data.prediction(('_x', 'x'))),
                                            np.ravel(mpc.data.prediction(('_x', 'y')))]))

        if mpc.solver_stats['success']:
            held = 0
            new_command = (max(V_MIN, min(V_MAX, float(u[0, 0]))),
                           max(-W_MAX, min(W_MAX, float(u[1, 0]))))
        else:                               # coast for a few ticks, then stop, as the node does
            failures += 1
            warm = False
            new_command = command if held < HOLD_TICKS else (0.0, 0.0)
            held += 1

        pose, speed = move(pose, speed, command)
        command = new_command

    gaps = [g for g in log['clearance'] if g is not None]
    return dict(scenario=scenario, prediction=prediction, footprint=footprint, estimate=estimate,
                cfg=cfg, log=log, failures=failures, reached=reached, contact=contact,
                clearance=min(gaps) if gaps else None,
                clearance_t=log['t'][log['clearance'].index(min(gaps))] if gaps else None)


def told_text(res):
    """What this run told the controller, for the report and the titles."""
    if res['cfg'].get('movers'):
        return {'future': 'given the obstacle path', 'now': 'given only its position now'}[res['prediction']]
    if res['cfg']['goal'] == 'target':
        return {'fit': 'goal velocity fitted', 'hold': 'last goal position held'}[res['estimate']]
    return 'footprint ' + res['footprint']


def report(res):
    log = res['log']
    print('desk simulation | %s | %s' % (res['scenario'], told_text(res)))
    print('solver           %d solves, %d failed, median %.0f ms'
          % (len(log['solve']), res['failures'], 1e3 * np.median(log['solve'])))

    if res['contact'] is not None:
        print('CONTACT          at %.1f s, the run ends there' % res['contact'])
    elif res['clearance'] is not None:
        print('min clearance    %+.3f m at %.1f s' % (res['clearance'], res['clearance_t']))

    distance = [math.dist(p[:2], g) for p, g in zip(log['pose'], log['goal'])]
    if res['reached'] is not None:
        print('goal             reached in %.1f s' % res['reached'])
    elif res['cfg']['goal'] == 'target':
        print('goal             %.3f m away on average over the last 5 s' % np.mean(distance[-50:]))
    elif res['cfg']['goal'] in ('circle', 'figure8'):
        print('reference        %.3f m away on average' % np.mean(distance))
    else:
        print('goal             not reached, %.2f m away' % distance[-1])


def plank_outline(pose):
    x, y, th = pose
    a, b = mc.PLANK_LENGTH / 2, mc.PLANK_WIDTH / 2
    corners = np.array([(a, b), (-a, b), (-a, -b), (a, -b), (a, b)])
    turn = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    return corners @ turn + (x, y)


def draw(ax, res, i):
    """The scene at tick i: path so far, plank, obstacles, goal and the current plan."""
    cfg, log = res['cfg'], res['log']
    x0, x1, y0, y1 = cfg['box']
    path = np.array(log['pose'][:i + 1])

    ax.clear()
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], '--', color='0.6', lw=1)
    for x, y, r in cfg['obstacles']:
        ax.add_patch(plt.Circle((x, y), r, color='0.35'))
    for j, m in enumerate(cfg.get('movers', [])):
        ax.plot(*zip(*[p[j] for p in log['movers'][:i + 1]]), color='tab:orange', lw=1, alpha=0.5)
        ax.add_patch(plt.Circle(log['movers'][i][j], m['r'], color='tab:orange'))
    ax.plot(*log['goal'][i], 'o', color='tab:green', ms=9)
    if log['plan']:
        ax.plot(*log['plan'][min(i, len(log['plan']) - 1)].T, color='tab:purple', lw=1.5)
    ax.plot(path[:, 0], path[:, 1], color='tab:blue', lw=1.5)

    hit = res['contact'] is not None and i == len(log['t']) - 1
    colour = 'tab:red' if hit else 'tab:blue'
    if res['footprint'] == 'burger':
        ax.add_patch(plt.Circle(log['pose'][i][:2], mc.BURGER_RADIUS, color=colour, alpha=0.6))
    else:
        ax.fill(*plank_outline(log['pose'][i]).T, color=colour, alpha=0.6)
    ax.set(aspect='equal', xlim=(x0 - 0.05, x1 + 0.05), ylim=(y0 - 0.05, y1 + 0.05),
           xlabel='x [m]', ylabel='y [m]')
    ax.set_title('Desk simulation, %s: %s\nt = %.1f s%s' % (
        res['scenario'], told_text(res), log['t'][i], ', CONTACT' if hit else ''), fontsize=10)


def save_picture(res, out):
    """A .gif is an animation at real speed. Anything else is one picture of the closest moment."""
    fig, ax = plt.subplots(figsize=(6, 5.4))
    log = res['log']
    last = len(log['t']) - 1

    if out.suffix == '.gif':
        frames = list(range(0, last, 2)) + [last] * 8     # every 0.2 s, then hold the end
        FuncAnimation(fig, lambda i: draw(ax, res, i), frames=frames).save(
            out, writer=PillowWriter(fps=5), dpi=80)
    else:
        i = log['t'].index(res['clearance_t']) if res['cfg'].get('movers') else last
        draw(ax, res, i)
        whole = np.array(log['pose'])
        ax.plot(whole[:, 0], whole[:, 1], ':', color='tab:blue', lw=1)
        fig.tight_layout()
        fig.savefig(out, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', required=True, choices=sorted(mc.SCENARIOS))
    ap.add_argument('--prediction', default='future', choices=('future', 'now'))
    ap.add_argument('--footprint', default='three', choices=sorted(mc.FOOTPRINTS))
    ap.add_argument('--estimate', default='fit', choices=('fit', 'hold'),
                    help='scenario 4: how the moving goal is extended over the horizon')
    ap.add_argument('--seconds', type=float, help='longest run, default depends on the scenario')
    ap.add_argument('--goal', type=float, nargs=2, metavar=('X', 'Y'),
                    help='only for lab2_t3, which has no goal of its own (default 1.8 0)')
    ap.add_argument('-o', '--out', type=pathlib.Path, help='.png or .gif')
    ap.add_argument('--no-plot', action='store_true')
    a = ap.parse_args(argv)

    if a.seconds is not None and not T_STEP <= a.seconds <= 600:
        ap.error('--seconds must be between %.1f and 600' % T_STEP)
    if a.out and a.out.suffix not in ('.png', '.gif'):
        ap.error('-o must end in .png or .gif')
    if a.goal and mc.SCENARIOS[a.scenario]['goal'] != 'topic':
        ap.error('--goal only works with lab2_t3, the other scenarios have their own goal')
    if a.out and not a.out.resolve().parent.is_dir():
        ap.error('folder does not exist: %s' % a.out.parent)

    res = simulate(a.scenario, a.prediction, a.footprint, a.estimate, a.seconds,
                   tuple(a.goal or (1.8, 0.0)))
    report(res)

    if not a.no_plot:
        out = a.out
        if out is None:
            (HERE / 'out').mkdir(exist_ok=True)
            out = HERE / 'out' / ('%s_%s_%s.png' % (a.scenario, a.prediction, a.footprint))
        save_picture(res, out)
        print('wrote', out)


if __name__ == '__main__':
    main()
