#!/usr/bin/env python3
"""Run one scenario headless in Gazebo, record it to a bag, and check the bag is readable.

    source /opt/ros/jazzy/setup.bash
    source ../ros2_ws/install/setup.bash     # from this folder, after colcon build
    python3 run_headless.py s3 three s3_now 17 -p prediction:=now
    python3 run_headless.py s4 three s4_fit_2 17 -p goal_estimate:=fit -p noise_seed:=2
    python3 run_headless.py --outdir ../bags/demo s1a one s1a_one 76

Options such as --outdir go BEFORE the scenario. Everything after the seconds is passed to the node.

Arguments: scenario, footprint, bag name, seconds the node runs, then any extra node parameters.
It refuses to touch a bag that already exists, unless --overwrite is given.
The bag goes to project/bags/<bag name> and the logs to project/bags/logs/. It uses ROS domain 99,
unless --domain is given, and its own Gazebo partition, so it does not touch anything else that is running, and it stops only what it started.

It is the same as typing the four terminals of a normal Gazebo run, with the GUI off. Interrupts are reset
for the children, so Ctrl-C reaches the recorder even when this runs in the background. Without
that the recorder dies before it writes metadata.yaml and the bag cannot be read.
"""

import argparse
import os
import pathlib
import signal
import subprocess
import sys
import time

PROJECT = pathlib.Path(__file__).resolve().parents[1]
TOPICS = ['/odom', '/ground_truth', '/cmd_vel', '/mpc_prediction', '/mpc_solve_time',
          '/mpc_footprint', '/mpc_obstacles', '/mpc_ghosts', '/mover_1/pose', '/target/pose',
          '/tf', '/tf_static']


def start(cmd, env, log):
    """A child in its own process group, with interrupts enabled again."""
    return subprocess.Popen(cmd, env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                            start_new_session=True,
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))


def stop(proc, wait):
    """Interrupt the whole group and give it time to finish, then kill what is left."""
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def kill_partition(partition):
    """Anything of this run that is still alive carries its Gazebo partition in its environment."""
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            env = open('/proc/%s/environ' % pid, 'rb').read().split(b'\0')
        except OSError:
            continue
        if ('GZ_PARTITION=%s' % partition).encode() in env:
            try:
                os.kill(int(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scenario')
    ap.add_argument('footprint')
    ap.add_argument('name')
    ap.add_argument('seconds', type=float)
    ap.add_argument('node_args', nargs=argparse.REMAINDER)
    ap.add_argument('--domain', default='99')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--outdir', default=str(PROJECT / 'bags'))
    a = ap.parse_args()

    partition = 'headless_%d' % os.getpid()
    env = dict(os.environ, ROS_DOMAIN_ID=a.domain, GZ_PARTITION=partition, GZ_IP='127.0.0.1',
               TURTLEBOT3_MODEL='burger')
    outdir = pathlib.Path(a.outdir)
    logs = outdir / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    bag = outdir / a.name

    stray = [x for x in a.node_args if x.startswith(('--outdir', '--domain', '--overwrite'))]
    if stray:
        sys.exit('%s came after the scenario and would go to the node. Put options before it.' % stray[0])
    if bag.exists():
        if not a.overwrite:
            sys.exit('%s already exists. Choose another name, or add --overwrite.' % bag)
        subprocess.run(['rm', '-rf', str(bag)], check=True)

    launch = start(['ros2', 'launch', 'r7021e_project', 'project_sim.launch.py',
                    'scenario:=' + a.scenario, 'gui:=false'], env, logs / (a.name + '.launch.log'))
    recorder = node = None
    try:
        time.sleep(14)
        recorder = start(['ros2', 'bag', 'record', '-o', str(bag)] + TOPICS, env,
                         logs / (a.name + '.bag.log'))
        time.sleep(3)
        node = start(['ros2', 'run', 'r7021e_project', 'mpc_node', '--ros-args',
                      '-p', 'scenario:=' + a.scenario, '-p', 'footprint:=' + a.footprint,
                      '-p', 'use_sim_time:=true'] + [x for x in a.node_args if x != '--'], env,
                     logs / (a.name + '.node.log'))
        time.sleep(a.seconds)
    finally:
        if node:
            stop(node, 8)
        if recorder:
            stop(recorder, 20)
        stop(launch, 10)
        kill_partition(partition)

    ok = (bag / 'metadata.yaml').exists()
    print('%s: %s' % (a.name, 'bag ok' if ok else 'NO metadata.yaml, the bag is unusable'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
