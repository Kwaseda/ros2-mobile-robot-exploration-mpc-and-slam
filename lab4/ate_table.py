#!/usr/bin/env python3
"""Position error of the SLAM estimate against the number of particles, from the run logs.

    python lab4/ate_table.py

Reads results/lab4/runs/. Every run replays the same Gazebo drive with a different seed. The error
is the RMSE of the estimated position against Gazebo's true pose.
"""

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'ros2_ws/src/r7021e_fast_slam'))

from r7021e_fast_slam.evaluation import absolute_trajectory_error, load_run  # noqa: E402

RUNS = HERE.parent / 'results/lab4/runs'


def errors(version, n):
    runs = [load_run(p) for p in sorted(RUNS.glob('fs%d_n%d_s*.npz' % (version, n)))]
    return [absolute_trajectory_error(r['est'], r['gt'])['rmse'] for r in runs]


print('particles   FastSLAM 1.0             FastSLAM 2.0             (mean, min to max, metres)')
for n in (1, 5, 10, 20, 50):
    cells = ['%.3f (%.3f to %.3f)' % (np.mean(e), min(e), max(e)) for e in (errors(1, n), errors(2, n))]
    print('%9d   %-24s %s' % (n, *cells))
