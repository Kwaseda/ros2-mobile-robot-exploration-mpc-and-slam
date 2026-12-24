"""Lab 4: short checks with answers worked out by hand."""
import math

import numpy as np
import pytest

from r7021e_fast_slam.measurement_model import measurement_log_likelihood
from r7021e_fast_slam.motion_model import sample_motion_model_odometry
from r7021e_fast_slam.resampling import effective_sample_size, systematic_resample
from slam_world import mapped_grid, simulate_scan


def test_quarter_turn_then_one_metre():
    pose = sample_motion_model_odometry([math.pi / 2, 1.0, 0.0], np.zeros((1, 3)), np.zeros(3),
                                        np.random.default_rng(0))
    assert pose[0] == pytest.approx((0.0, 1.0, math.pi / 2))


@pytest.mark.parametrize('weights, n_eff', [([0.25] * 4, 4), ([1, 0, 0, 0], 1), ([0.5, 0.5, 0, 0], 2)])
def test_effective_sample_size(weights, n_eff):
    assert effective_sample_size(weights) == pytest.approx(n_eff)


def test_systematic_resampling_copies_in_proportion():
    rng = np.random.default_rng(0)
    for _ in range(100):
        counts = np.bincount(systematic_resample([0.5, 0.25, 0.25, 0.0], rng), minlength=4)
        assert counts.tolist() == [2, 1, 1, 0]


def test_true_pose_scores_best_against_a_mapped_room(cfg):
    grid = mapped_grid(cfg, [np.zeros(3)])
    endpoints, _ = simulate_scan(np.zeros(3))
    poses = np.array([[d, 0.0, 0.0] for d in (0.0, 0.05, 0.10, 0.20)])
    assert np.all(np.diff(measurement_log_likelihood(poses, endpoints, grid, cfg)) < 0)
