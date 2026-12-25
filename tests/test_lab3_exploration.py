"""Lab 3: RRT* on small grids, wall padding, and frontier cells."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r7021e_exploration import navigation_node as nav
from r7021e_exploration.frontier_detector_node import FrontierDetector

RES = 0.05


def map_msg(cells):
    """An OccupancyGrid look-alike with its corner at the origin."""
    h, w = cells.shape
    origin = NS(position=NS(x=0.0, y=0.0))
    return NS(header=None, data=cells.ravel().tolist(),
              info=NS(resolution=RES, origin=origin, height=h, width=w))


def room(gap):
    """A 2 m room with a wall across x = 1 m. gap is the opening at the top, in cells."""
    cells = np.zeros((40, 40), dtype=int)
    cells[0], cells[-1], cells[:, 0], cells[:, -1] = 100, 100, 100, 100
    cells[:39 - gap, 20] = 100
    return nav.Grid(map_msg(cells))


def grow(grid, start, seed=0):
    prm = dict(nav.DEFAULTS, max_iterations=nav.DEFAULTS['iterations'])
    mask = nav.free_mask(grid, prm['inflation_radius'])
    nodes, parent, cost = nav.rrt_star(mask, grid, start, prm, np.random.default_rng(seed),
                                       lambda n, p: True)
    return mask, nodes, parent, cost


@pytest.mark.parametrize('seed', range(3))
def test_path_through_the_gap_is_collision_free(seed):
    grid, goal = room(gap=12), (1.5, 0.4)
    mask, nodes, parent, cost = grow(grid, (0.4, 0.4), seed)
    to_goal = np.hypot(nodes[:, 0] - goal[0], nodes[:, 1] - goal[1])
    best = int(np.argmin(to_goal))
    assert to_goal[best] < 0.15

    path = nav.branch(nodes, parent, best)
    assert path[0] == pytest.approx((0.4, 0.4))
    assert all(nav.segment_free(mask, grid, a, b) for a, b in zip(path, path[1:]))
    assert max(y for _, y in path) > 39 * RES - 12 * RES        # it went round by the gap

    lengths = [sum(math.dist(a, b) for a, b in zip(p, p[1:]))
               for p in (nav.branch(nodes, parent, i) for i in range(len(nodes)))]
    assert cost == pytest.approx(lengths)                       # also after rewiring


def test_no_path_when_the_goal_is_sealed_off():
    _, nodes, _, _ = grow(room(gap=0), (0.4, 0.4))
    assert nodes[:, 0].max() < 1.0


def test_free_mask_keeps_the_radius_and_treats_unknown_as_blocked():
    cells = np.zeros((21, 21), dtype=int)
    cells[10, 10], cells[0, 0] = 100, -1
    mask = nav.free_mask(nav.Grid(map_msg(cells)), 0.15)        # 3 cells
    assert not mask[10, 13] and mask[10, 14]
    assert not mask[0, 0]


def test_segment_through_a_wall_is_not_free():
    grid = room(gap=12)
    mask = nav.free_mask(grid, 0.0)
    assert not nav.segment_free(mask, grid, (0.5, 0.5), (1.5, 0.5))
    assert nav.segment_free(mask, grid, (0.5, 0.5), (0.5, 1.5))


def test_yaw_from_quaternion():
    half = math.pi / 4
    assert nav.yaw_of(NS(x=0.0, y=0.0, z=math.sin(half), w=math.cos(half))) == pytest.approx(math.pi / 2)


def frontiers(cells):
    sent = []
    FrontierDetector.map_callback(NS(map_pub=NS(publish=sent.append)), map_msg(cells))
    return np.array(sent[0].data).reshape(cells.shape)


def test_frontier_is_the_free_edge_of_the_unknown():
    cells = np.zeros((5, 6), dtype=int)
    cells[:, 4:] = -1            # unknown on the right
    cells[0, 3] = 100            # a wall cell on the edge is not a frontier
    expected = np.zeros_like(cells)
    expected[1:, 3] = 100
    np.testing.assert_array_equal(frontiers(cells), expected)


def test_no_frontier_in_a_fully_known_map():
    assert not frontiers(np.zeros((5, 5), dtype=int)).any()
