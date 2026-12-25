#!/usr/bin/env python3
"""R7021E project: nonlinear MPC for a TurtleBot3 Burger carrying a plank, built with do-mpc.

Built on the lab 2 controller. What is new:

  - the body is a chain of discs along the plank, chosen by the footprint parameter
  - the boundary box is four soft constraints instead of hard state bounds
  - a moving obstacle (scenario 3): its centre is a time-varying parameter, written for every
    horizon step, either along its known path (prediction:=future) or frozen at its position
    now (prediction:=now)
  - a moving goal (scenario 4): a constant velocity fitted to the last observed positions
    (goal_estimate:=fit), or the last position held (goal_estimate:=hold)
  - one SCENARIOS table in mpc_core.py, read by this node, the launch file, the analysis and
    the desk simulator

    ros2 run r7021e_project mpc_node --ros-args -p scenario:=s2_030 -p footprint:=three -p use_sim_time:=true
    ros2 run r7021e_project mpc_node --ros-args -p scenario:=s3 -p prediction:=now -p use_sim_time:=true

Smoke test, no ROS needed:

    python3 mpc_core.py
"""

import json
import math
import signal
import time

import numpy as np

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Point, Pose, PoseStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Float64
import std_msgs.msg   # String for /mpc_stats
from visualization_msgs.msg import Marker, MarkerArray

from r7021e_project.mpc_core import (
    FOOTPRINTS, MOVER_MARGIN, PLANK_LENGTH, PLANK_WIDTH, SAFETY_MARGIN, SCENARIOS,
    build_TBmodel, build_TBmpc, estimate_goal, path_point, predict_mover)


# ---------------------------------------------------------------- the node

class MpcNode(Node):

    def __init__(self):
        super().__init__('mpc_node')

        # Runs
        self.declare_parameter('scenario', 's1a')        # a key of SCENARIOS
        self.declare_parameter('footprint', 'three')     # burger | one | three

        # Solver
        self.declare_parameter('t_step', 0.1)            # s, control period = prediction step
        self.declare_parameter('n_horizon', 20)          # steps; reach 20 x 0.1 x 0.22 = 0.44 m. solve fits the 0.1 s tick
        self.declare_parameter('q_position', 1.0)        # stage cost on position error
        self.declare_parameter('q_terminal', 1.0)        # terminal cost on position error
        self.declare_parameter('r_input', 0.01)          # cost on input changes: smoothness
        self.declare_parameter('obstacle_penalty', 10000.0)   # cost per unit of soft slack
        self.declare_parameter('safety_margin', SAFETY_MARGIN)  # m added to every keep-out, see SAFETY_MARGIN

        # Robot limits
        self.declare_parameter('max_linear_velocity', 0.22)   # m/s, the turtlebot's real max speed
        self.declare_parameter('max_angular_velocity', 0.8)   # rad/s, Lab 2 value
        self.declare_parameter('min_linear_velocity', 0.0)    # m/s, no reversing

        # Behaviour
        self.declare_parameter('goal_tolerance', 0.05)   # m, stop inside this of a fixed goal
        self.declare_parameter('odom_timeout', 0.5)      # s, stop if odometry is older
        self.declare_parameter('hold_ticks', 3)          # failed solves to coast through
        self.declare_parameter('delay_steps', 1)         # ticks of actuation delay to predict over

        # Scenarios 3 and 4: what the controller is told about moving things
        self.declare_parameter('prediction', 'future')   # future | now: where a moving obstacle will be
        self.declare_parameter('goal_estimate', 'fit')   # fit | hold: how a moving goal is extended
        self.declare_parameter('goal_noise', 0.02)       # m, standard deviation added to the seen goal
        self.declare_parameter('fit_window', 1.0)        # s of observed goal positions to fit
        self.declare_parameter('noise_seed', 1)          # same noise in both runs of a pair
        self.declare_parameter('mover_margin', MOVER_MARGIN)   # m added to a moving obstacle's radius

        # Experiment. 0.0 leaves the default cost unchanged.
        self.declare_parameter('ccw_bias', 0.0)          # cost on clockwise heading, see build_TBmpc

        p = lambda name: self.get_parameter(name).value

        self.scenario = str(p('scenario'))
        self.footprint = str(p('footprint'))
        self.t_step = float(p('t_step'))
        self.n_horizon = int(p('n_horizon'))
        self.max_v = float(p('max_linear_velocity'))
        self.max_w = float(p('max_angular_velocity'))
        self.min_v = float(p('min_linear_velocity'))
        self.goal_tolerance = float(p('goal_tolerance'))
        self.odom_timeout = float(p('odom_timeout'))
        self.margin = float(p('safety_margin'))
        self.hold_ticks = int(p('hold_ticks'))
        self.delay_steps = int(p('delay_steps'))
        self.prediction = str(p('prediction'))
        self.goal_estimate = str(p('goal_estimate'))
        self.goal_noise = float(p('goal_noise'))
        self.fit_ticks = max(3, round(float(p('fit_window')) / self.t_step))
        self.rng = np.random.default_rng(int(p('noise_seed')))
        self.mover_margin = float(p('mover_margin'))

        if self.scenario not in SCENARIOS:
            raise ValueError('scenario must be one of %s' % sorted(SCENARIOS))
        if self.footprint not in FOOTPRINTS:
            raise ValueError('footprint must be one of %s' % sorted(FOOTPRINTS))
        if self.prediction not in ('future', 'now'):
            raise ValueError("prediction must be 'future' or 'now'")
        if self.goal_estimate not in ('fit', 'hold'):
            raise ValueError("goal_estimate must be 'fit' or 'hold'")

        cfg = SCENARIOS[self.scenario]
        fp = FOOTPRINTS[self.footprint]

        self.box = cfg['box']
        self.obstacles = cfg['obstacles']
        self.goal_source = cfg['goal']
        self.offsets = fp['offsets']
        self.disc_radius = fp['radius']
        self.sweep = fp['sweep']

        # The solver, built once
        self.movers = [dict(pos=None, vel=(m['vx'], m['vy']), r=m['r'], centres=[])
                       for m in cfg.get('movers', [])]
        self.target = cfg.get('target')

        self.model = build_TBmodel(len(self.movers))
        self.mpc, self.tvp = build_TBmpc(
            self.model, self.t_step, self.n_horizon,
            self.min_v, self.max_v, self.max_w, self.box, fp['sweep'],
            self.obstacles, self.offsets, self.disc_radius,
            float(p('obstacle_penalty')),
            float(p('q_position')), float(p('q_terminal')), float(p('r_input')),
            self.margin, mover_radii=[m['r'] + self.mover_margin for m in self.movers],
            ccw_bias=float(p('ccw_bias')))

        # Publishers
        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.prediction_pub = self.create_publisher(Path, '/mpc_prediction', 10)
        self.obstacle_pub = self.create_publisher(MarkerArray, '/mpc_obstacles', 10)
        self.footprint_pub = self.create_publisher(MarkerArray, '/mpc_footprint', 10)
        self.solve_time_pub = self.create_publisher(Float64, '/mpc_solve_time', 10)
        self.ghost_pub = self.create_publisher(MarkerArray, '/mpc_ghosts', 10)
        self.stats_pub = self.create_publisher(std_msgs.msg.String, '/mpc_stats', 10)
        self.mover_pubs = [self.create_publisher(Twist, '/mover_%d/cmd_vel' % j, 10)
                           for j in range(1, len(self.movers) + 1)]
        self.target_pub = self.create_publisher(Twist, '/target/cmd_vel', 10) if self.target else None

        # Subscriptions
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Pose, '/new_position', self.on_goal, 10)
        for j in range(1, len(self.movers) + 1):
            self.create_subscription(PoseStamped, '/mover_%d/pose' % j,
                                     lambda msg, j=j: self.on_mover(j, msg), 10)
        if self.target:
            self.create_subscription(PoseStamped, '/target/pose', self.on_target, 10)

        # Timers
        self.create_timer(1.0, self.publish_obstacles)
        self.create_timer(self.t_step, self._tick)

        # States
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.goal = cfg['goal'] if isinstance(cfg['goal'], tuple) else None
        self.last_odom = None
        self.warm = False
        self.t0 = None
        self.checked = False
        self.held = 0
        self.last_cmd = (0.0, 0.0)
        self.reach = self.n_horizon * self.t_step * self.max_v
        self.target_seen = None     # latest true goal position, from Gazebo
        self.obs_t = []             # times and positions of the goal as the controller sees it
        self.obs_p = []
        self.stats_prev = None      # sim and wall time of the last solve, for tick lateness

        self.get_logger().info(
            'scenario %s | footprint %s: %d disc(s) of r=%.3f | margin %.3f | horizon %d x %.2f s | reach %.2f m'
            % (self.scenario, self.footprint, len(self.offsets), self.disc_radius, self.margin,
               self.n_horizon, self.t_step, self.reach))
        for i, (ox, oy, radius) in enumerate(self.obstacles, start=1):
            self.get_logger().info(
                'obstacle %d at (%.3f, %.3f) r=%.3f, keep-out %.3f m'
                % (i, ox, oy, radius, radius + self.disc_radius + self.margin))
        for j, m in enumerate(self.movers, start=1):
            self.get_logger().info(
                'moving obstacle %d: r=%.3f, velocity (%.3f, %.3f) m/s, keep-out %.3f m, prediction: %s'
                % (j, m['r'], m['vel'][0], m['vel'][1],
                   m['r'] + self.mover_margin + self.disc_radius + self.margin, self.prediction))
        if self.target:
            self.get_logger().info('moving goal: velocity (%.3f, %.3f) m/s, estimate: %s, noise %.3f m'
                                   % (self.target['vx'], self.target['vy'], self.goal_estimate,
                                      self.goal_noise))

    # ------------------------------------------------------------ callbacks: store only

    def on_odom(self, msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                              1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        self.last_odom = self.get_clock().now()

    def on_goal(self, msg):
        if self.goal_source != 'topic':
            self.get_logger().warn('scenario %s has its own goal, /new_position ignored'
                                   % self.scenario)
            return

        # Clip into the box the axle may actually use: the box shrunk by the body's sweep.
        x_min, x_max, y_min, y_max = self.box
        gx = max(x_min + self.sweep, min(x_max - self.sweep, msg.position.x))
        gy = max(y_min + self.sweep, min(y_max - self.sweep, msg.position.y))

        self.goal = self.push_out(gx, gy)
        self.warm = False
        self.get_logger().info('NEW GOAL x=%.3f y=%.3f' % self.goal)

    def on_mover(self, j, msg):
        self.movers[j - 1]['pos'] = (msg.pose.position.x, msg.pose.position.y)

    def on_target(self, msg):
        self.target_seen = (msg.pose.position.x, msg.pose.position.y)

    # ------------------------------------------------------------ helper functions

    def push_out(self, gx, gy):
        """Move a goal that sits inside an inflated obstacle to the nearest point outside it."""
        for ox, oy, radius in self.obstacles:
            keep_out = radius + self.disc_radius + self.margin + 0.02
            d = math.hypot(gx - ox, gy - oy)

            if d < keep_out:
                if d < 1e-6:
                    gx, gy = ox + keep_out, oy
                else:
                    gx = ox + (gx - ox) / d * keep_out
                    gy = oy + (gy - oy) / d * keep_out

                self.get_logger().warn(
                    'goal was inside an obstacle, moved to x=%.3f y=%.3f' % (gx, gy))

        return (gx, gy)

    def check_start(self):
        """Log anything that will make the first solve hard, once, at startup."""
        for i, (ox, oy, radius) in enumerate(self.obstacles, start=1):
            keep_out = radius + self.disc_radius + self.margin
            d = math.hypot(self.x - ox, self.y - oy)

            if d < keep_out:
                self.get_logger().warn(
                    'obstacle %d: robot is %.3f m from its centre, inside the %.3f m keep-out. '
                    'Soft constraint will drive it out.' % (i, d, keep_out))

            # Going round an obstacle can need up to its keep-out diameter of sideways travel.
            # If that is more than the horizon reaches, one plan does not show the whole way round.
            # The robot can still get past, because it plans again every tick.
            if 2.0 * keep_out > self.reach:
                self.get_logger().warn(
                    'obstacle %d: going round it can need %.2f m, the horizon reaches %.2f m. '
                    'This is often fine. If the robot gets stuck, look for failed solves first.'
                    % (i, 2.0 * keep_out, self.reach))

    def horizon_points(self):
        """(x, y) reference for each of the N+1 horizon steps, or None to hold still."""
        if self.goal_source == 'target':
            return estimate_goal(self.obs_t, self.obs_p, self.n_horizon, self.t_step,
                                 self.delay_steps, self.goal_estimate)

        if self.goal_source in ('circle', 'figure8'):
            if self.t0 is None:
                self.t0 = self.get_clock().now()

            elapsed = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
            return [path_point(self.goal_source, elapsed + k * self.t_step)
                    for k in range(self.n_horizon + 1)]

        if self.goal is None:
            return None
        if math.hypot(self.goal[0] - self.x, self.goal[1] - self.y) <= self.goal_tolerance:
            return None

        return [self.goal] * (self.n_horizon + 1)

    # ------------------------------------------------------------ control algorithm

    def _tick(self):
        now = self.get_clock().now()

        if self.last_odom is None:
            return
        if (now - self.last_odom).nanoseconds * 1e-9 > self.odom_timeout:
            self.get_logger().warn('odometry is stale, stopping', throttle_duration_sec=2.0)
            self.stop()
            return

        if not self.world_ready():
            return

        if not self.checked:
            self.checked = True
            self.check_start()

        self.publish_footprint(now)
        self.drive_world(now)

        for m in self.movers:
            m['centres'] = predict_mover(m['pos'], m['vel'], self.n_horizon, self.t_step,
                                         self.delay_steps, self.prediction)

        points = self.horizon_points()
        self.publish_ghosts(now, points)
        if points is None:
            self.stop()
            return

        for k, (gx, gy) in enumerate(points):
            self.tvp['_tvp', k, 'xdes'] = gx
            self.tvp['_tvp', k, 'ydes'] = gy

        for j, m in enumerate(self.movers, start=1):
            for k, (ox, oy) in enumerate(m['centres']):
                self.tvp['_tvp', k, 'ox%d' % j] = ox
                self.tvp['_tvp', k, 'oy%d' % j] = oy

        # The command decided now is executed delay_steps ticks from now, so solve from
        # where the robot will be by then, not where it was measured.
        px, py, pyaw = self.x, self.y, self.yaw
        v0, w0 = self.last_cmd
        for _ in range(self.delay_steps):
            px += self.t_step * v0 * math.cos(pyaw)
            py += self.t_step * v0 * math.sin(pyaw)
            pyaw += self.t_step * w0

        state = np.array([[px], [py], [pyaw]])
        if not self.warm:
            self.mpc.x0 = state
            self.mpc.set_initial_guess()
            self.warm = True

        started = time.perf_counter()
        try:
            u = self.mpc.make_step(state)
        except Exception as error:
            self.get_logger().error('solver raised: %s' % error)
            self.stop()
            return
        self.solve_time_pub.publish(Float64(data=time.perf_counter() - started))
        self.publish_stats(now, started)

        if not self.mpc.solver_stats['success']:
            self.get_logger().warn('solver failed: %s' % self.mpc.solver_stats['return_status'],
                                   throttle_duration_sec=1.0)
            self.warm = False

            if self.held < self.hold_ticks:
                self.held += 1
                self.publish_cmd(now, *self.last_cmd)
            else:
                self.stop()
            return

        v = max(self.min_v, min(self.max_v, float(u[0, 0])))
        omega = max(-self.max_w, min(self.max_w, float(u[1, 0])))

        self.held = 0
        self.last_cmd = (v, omega)
        self.publish_cmd(now, v, omega)
        self.publish_prediction(now)

    # ------------------------------------------------------------ publishing

    def publish_cmd(self, now, v, omega):
        cmd = TwistStamped()
        cmd.header.stamp = now.to_msg()
        cmd.header.frame_id = 'base_link'
        cmd.twist.linear.x = float(v)
        cmd.twist.angular.z = float(omega)
        self.cmd_pub.publish(cmd)

    def marker(self, ns, mid, kind, stamp):
        """A Marker with the four fields that fail silently already filled in."""
        m = Marker()
        m.header.frame_id = 'odom'
        m.header.stamp = stamp
        m.ns = ns
        m.id = mid                    # unique within ns, or markers overwrite each other
        m.type = kind
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0    # zero quaternion is invalid and RViz drops it
        m.color.a = 1.0               # alpha 0 is invisible
        return m

    def publish_obstacles(self):
        """Each obstacle and its keep-out ring for this footprint, and the box."""
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        for i, (ox, oy, radius) in enumerate(self.obstacles):
            for j, (r, alpha) in enumerate(((radius, 0.8), (radius + self.disc_radius + self.margin, 0.25))):
                m = self.marker('obstacles', i * 2 + j, Marker.CYLINDER, stamp)
                m.pose.position.x = float(ox)
                m.pose.position.y = float(oy)
                m.pose.position.z = 0.05
                m.scale.x = m.scale.y = float(2.0 * r)   # diameter, not radius
                m.scale.z = 0.1
                m.color.r, m.color.g, m.color.b, m.color.a = 0.9, 0.3, 0.1, alpha
                arr.markers.append(m)

        x_min, x_max, y_min, y_max = self.box
        m = self.marker('box', 0, Marker.LINE_STRIP, stamp)
        m.scale.x = 0.02
        m.color.r, m.color.g, m.color.b = 0.8, 0.1, 0.1
        for bx, by in ((x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max), (x_min, y_min)):
            m.points.append(Point(x=float(bx), y=float(by), z=0.0))
        arr.markers.append(m)

        self.obstacle_pub.publish(arr)

    def publish_footprint(self, now):
        """The plank and the discs the controller believes in, at the measured pose."""
        arr = MarkerArray()
        stamp = now.to_msg()
        half_yaw = self.yaw / 2.0

        plank = self.marker('footprint', 0, Marker.CUBE, stamp)
        plank.pose.position.x = self.x
        plank.pose.position.y = self.y
        plank.pose.position.z = 0.21
        plank.pose.orientation.z = math.sin(half_yaw)
        plank.pose.orientation.w = math.cos(half_yaw)
        plank.scale.x = PLANK_LENGTH
        plank.scale.y = PLANK_WIDTH
        plank.scale.z = 0.01
        plank.color.r, plank.color.g, plank.color.b, plank.color.a = 0.85, 0.55, 0.2, 0.9
        arr.markers.append(plank)

        for i, d in enumerate(self.offsets, start=1):
            m = self.marker('footprint', i, Marker.CYLINDER, stamp)
            m.pose.position.x = self.x + d * math.cos(self.yaw)
            m.pose.position.y = self.y + d * math.sin(self.yaw)
            m.pose.position.z = 0.22
            m.scale.x = m.scale.y = 2.0 * self.disc_radius
            m.scale.z = 0.005
            m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.3, 0.9, 0.35
            arr.markers.append(m)

        self.footprint_pub.publish(arr)

    def publish_prediction(self, now):
        try:
            xs = self.mpc.data.prediction(('_x', 'x'))[0, :, 0]
            ys = self.mpc.data.prediction(('_x', 'y'))[0, :, 0]
        except Exception:
            return

        path = Path()
        path.header.stamp = now.to_msg()
        path.header.frame_id = 'odom'

        for px, py in zip(xs, ys):
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(px)
            pose.pose.position.y = float(py)
            path.poses.append(pose)

        self.prediction_pub.publish(path)

    def publish_stats(self, now, started):
        """Solver statistics for this tick, as one JSON line. 

        late_sim and late_wall: time since the previous solve minus t_step. Above zero means
        the tick came late and the robot ran on the previous command for longer.
        """
        wall = time.perf_counter()
        stats = self.mpc.solver_stats
        # Every slack of every soft constraint at every horizon step, from the flat solution.
        eps = np.asarray(self.mpc.opt_x_num_unscaled.master).ravel()[self.mpc._opt_x.f['_eps']]
        objective = stats.get('iterations', {}).get('obj', [float('nan')])[-1]

        late_sim = late_wall = None
        if self.stats_prev is not None:
            late_sim = (now - self.stats_prev[0]).nanoseconds * 1e-9 - self.t_step
            late_wall = started - self.stats_prev[1] - self.t_step
        self.stats_prev = (now, started)

        self.stats_pub.publish(std_msgs.msg.String(data=json.dumps(dict(
            t=now.nanoseconds * 1e-9, solve=wall - started, iter=int(stats.get('iter_count', -1)),
            status=str(stats.get('return_status', '')), success=bool(stats.get('success', False)),
            objective=float(objective), max_slack=float(eps.max()) if eps.size else 0.0,
            late_sim=late_sim, late_wall=late_wall))))

    # ------------------------------------------------------------ moving things

    def world_ready(self):
        """True once the poses of everything that moves have arrived."""
        waiting = any(m['pos'] is None for m in self.movers) or (self.target and self.target_seen is None)
        if waiting:
            self.get_logger().warn('waiting for the poses of the moving obstacle or goal',
                                   throttle_duration_sec=2.0)
        return not waiting

    def drive_world(self, now):
        """Keep the moving obstacles and the goal moving, and note where the goal is seen.

        The first call starts them, so both runs of a pair start them with the robot.
        """
        for pub, m in zip(self.mover_pubs, self.movers):
            cmd = Twist()
            cmd.linear.x, cmd.linear.y = float(m['vel'][0]), float(m['vel'][1])
            pub.publish(cmd)

        if self.target:
            cmd = Twist()
            cmd.linear.x, cmd.linear.y = float(self.target['vx']), float(self.target['vy'])
            self.target_pub.publish(cmd)

            seen = np.asarray(self.target_seen) + self.rng.normal(0.0, self.goal_noise, 2)
            self.obs_t.append(now.nanoseconds * 1e-9)
            self.obs_p.append((float(seen[0]), float(seen[1])))
            del self.obs_t[:-self.fit_ticks], self.obs_p[:-self.fit_ticks]

    def release(self):
        """Stop the moving obstacles and the goal when the node ends."""
        for pub in self.mover_pubs + ([self.target_pub] if self.target_pub else []):
            try:
                pub.publish(Twist())
            except Exception:
                pass

    def publish_ghosts(self, now, points):
        """Where the controller believes each moving obstacle will be, and the goal it chases.

        With its future the obstacle ghosts run along its path. Held at where it is now, they all
        sit on one spot.
        """
        arr = MarkerArray()
        stamp = now.to_msg()
        ks = [k for k in (0, 5, 10, 15, 20) if k <= self.n_horizon]
        mid = 0

        for m in self.movers:
            for k in ks:
                cx, cy = m['centres'][k]
                c = self.marker('ghosts', mid, Marker.CYLINDER, stamp)
                mid += 1
                c.pose.position.x, c.pose.position.y, c.pose.position.z = float(cx), float(cy), 0.05
                c.scale.x = c.scale.y = float(2.0 * m['r'])
                c.scale.z = 0.1
                c.color.r, c.color.g, c.color.b = 0.85, 0.15, 0.1
                c.color.a = 0.85 if k == 0 else max(0.15, 0.5 - 0.02 * k)
                arr.markers.append(c)

            ring = self.marker('ghosts', mid, Marker.CYLINDER, stamp)
            mid += 1
            ring.pose.position.x, ring.pose.position.y, ring.pose.position.z = (
                float(m['centres'][0][0]), float(m['centres'][0][1]), 0.02)
            ring.scale.x = ring.scale.y = float(2.0 * (m['r'] + self.mover_margin + self.disc_radius
                                                      + self.margin))
            ring.scale.z = 0.05
            ring.color.r, ring.color.g, ring.color.b, ring.color.a = 0.9, 0.3, 0.1, 0.18
            arr.markers.append(ring)

        if self.target and points:
            for k in ks:
                g = self.marker('ghosts', mid, Marker.SPHERE, stamp)
                mid += 1
                g.pose.position.x, g.pose.position.y, g.pose.position.z = (
                    float(points[k][0]), float(points[k][1]), 0.05)
                g.scale.x = g.scale.y = g.scale.z = 0.08
                g.color.r, g.color.g, g.color.b = 0.1, 0.65, 0.25
                g.color.a = 0.9 if k == 0 else max(0.2, 0.7 - 0.03 * k)
                arr.markers.append(g)

            if self.obs_p:
                seen = self.marker('ghosts', mid, Marker.SPHERE, stamp)
                seen.pose.position.x, seen.pose.position.y, seen.pose.position.z = (
                    self.obs_p[-1][0], self.obs_p[-1][1], 0.05)
                seen.scale.x = seen.scale.y = seen.scale.z = 0.06
                seen.color.r, seen.color.g, seen.color.b, seen.color.a = 0.9, 0.1, 0.1, 0.9
                arr.markers.append(seen)

        self.ghost_pub.publish(arr)

    def stop(self):
        # The robot is now told to stand still, so that is what delay compensation must assume.
        self.last_cmd = (0.0, 0.0)

        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = 'base_link'
        self.cmd_pub.publish(cmd)


# ---------------------------------------------------------------- main

def main():
    # Ctrl-C only sets a flag. An exception could land inside the solver or the stop command,
    # and rclpy's own handler closes ROS before the stop command is sent.
    stopping = []
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stopping.append(True))
    node = MpcNode()

    try:
        while rclpy.ok() and not stopping:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.stop()
        node.release()
        # The message is lost if the node closes before the subscribers have it.
        if not node.cmd_pub.wait_for_all_acked(Duration(seconds=1.0)):
            node.get_logger().warn('stop command not confirmed by every subscriber')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
