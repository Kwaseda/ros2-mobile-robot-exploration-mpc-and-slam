# Credits and third-party code

This work was done in the course R7021E at Luleå University of Technology, 2026. Some packages
started from course code. The license in `LICENSE` covers the rest.

## Lab 3, `r7021e_exploration`

Started from the course template, whose `package.xml` states the MIT license.

| File | Origin |
|---|---|
| `frontier_detector_node.py` | course code, unchanged |
| `navigation_node.py`, `path_follower_node.py` | course template, largely rewritten |
| `exploration.launch.py`, `slam_config.yaml`, `exploration.rviz`, `setup.py`, `package.xml` | course template, changed |
| `task1_baseline.py` | new |

## Lab 4, `r7021e_fast_slam`

The course's teaching package, maintained by Nikolaos Stathoulopoulos, MIT license. The files
completed or changed here are `measurement_model.py`, `motion_model.py`, `proposal.py`, `rbpf.py`,
`resampling.py`, `plot_results.py` and `config/params.yaml`. In `evaluation.py` and
`grid_slam_node.py`, saving the run log on Ctrl-C was changed, and some comments. The other files are
the course's, unchanged. Where their comments mention the lab, the notebook or the student's modules,
they mean course material that is not in this repo.

## Lab 2, `plots/plot_rosbag.py`

The animation is adapted from the course's do-mpc notebook.

## Lab 3 maze worlds

`lab3_maze.world` and `lab3_maze_small.world` are output of the course's maze generator, a fork of
[gzb_maze_gen](https://github.com/minutiaes/gzb_maze_gen). The generator is not included.
`lab3_maze_blind_a.world` and `lab3_maze_blind_b.world` were made with a small script in the same
style, and `lab3_maze_narrow.world` is a variant for tight corridors.

## Project robot models

`burger_plank.sdf` and `burger_bare.sdf` are modified from the TurtleBot3 Burger model in
[turtlebot3_simulations](https://github.com/ROBOTIS-GIT/turtlebot3_simulations), copyright ROBOTIS
CO., LTD., Apache License 2.0. The license text is in `LICENSES/Apache-2.0.txt`. Each file says what
was changed.
