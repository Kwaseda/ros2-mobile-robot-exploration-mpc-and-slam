"""Puts the five packages on the path, and stands in for ROS when it is not installed.

The tests only call plain functions, never a running node. The modules still import rclpy and
the message packages at the top, so without ROS those imports get empty placeholder classes.
"""
import importlib.util
import pathlib
import sys
import types

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]

for package in ('lab1/ros2_ws/src/r7021e_control', 'lab2/ros2_ws/src/r7021e_lab2',
                'lab3/ros2_ws/src/r7021e_exploration', 'lab4/ros2_ws/src/r7021e_fast_slam',
                'project/ros2_ws/src/r7021e_project', 'sim'):
    sys.path.insert(0, str(REPO / package))

ROS_MODULES = ('rclpy', 'rclpy.node', 'rclpy.qos', 'rclpy.signals', 'rclpy.duration', 'rclpy.time',
               'tf2_ros', 'rcl_interfaces', 'rcl_interfaces.msg', 'geometry_msgs', 'geometry_msgs.msg',
               'nav_msgs', 'nav_msgs.msg', 'std_msgs', 'std_msgs.msg',
               'visualization_msgs', 'visualization_msgs.msg')


class Placeholder(types.ModuleType):
    """A module where every name is an empty class."""

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return type(name, (), {})


if importlib.util.find_spec('rclpy') is None:
    for name in ROS_MODULES:
        sys.modules[name] = Placeholder(name)

from slam_world import config_from_yaml  # noqa: E402  (needs the path set above)


@pytest.fixture
def cfg():
    """Lab 4 params.yaml values on a 6 m map, which keeps the tests fast."""
    return config_from_yaml(map_size_m=6.0)


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
