# ROS 2 mobile robot: exploration, MPC and SLAM

A TurtleBot3 Burger carries a 0.50 x 0.20 m plank to a goal while a cylinder crosses its path. The
controller is a nonlinear MPC. It is either given the obstacle's path, or only its current position.

![Two Gazebo runs side by side. Left: contact. Right: the robot turns the plank and passes.](results/project/s3_now_vs_future_gazebo.gif)

| The controller is given | Runs in Gazebo | Result |
|---|---|---|
| the obstacle's path | 13 | 13 reached the goal without contact, smallest clearance 0.037 to 0.071 m |
| only its position now | 10 | 10 made contact |

This holds at the default settings, where the robot turns at up to 0.8 rad/s. With the limit raised
to 1.2 or 2.0 rad/s, none of the 8 runs given only the position made contact, though the closest one
had 0.003 m to spare, and 6 of them reached the goal. Of the 8 runs given the path at those limits, 6
reached the goal and 2 stopped short of it, both at 2.0 rad/s, also without contact.

The path is an input. The controller does not estimate where the obstacle is going, so a real robot
would need something else to supply it.

## Try it without ROS

`sim/run.py` runs the same controller against a simple robot model. It only needs Python, and was
tested on Windows with 3.12 and 3.14, and on Ubuntu 24.04 with 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Linux and macOS
# .venv\Scripts\activate           # Windows, PowerShell
# source .venv/Scripts/activate    # Windows, Git Bash
pip install -r requirements.txt

python sim/run.py --scenario s3 --prediction future
python sim/run.py --scenario s3 --prediction now
```

Scenario `s3` is the crossing cylinder. Each run prints its result and saves a picture in `sim/out/`. Add
`-o run.gif` to get an animation like these:

| Given the path | Given only the position now |
|---|---|
| ![Desk simulation, the robot passes](results/desk/s3_future.gif) | ![Desk simulation, contact](results/desk/s3_now.gif) |

These two are desk simulation, not Gazebo. In the model, each command takes effect one control step
(0.1 s) late and the speed changes by at most 1.0 m/s². It has no wheel slip, odometry error or contact
forces, so a run ends at first contact.

The other scenarios are `s1a` and `s1b`, a circle and a figure eight past an obstacle, `s2_028` to
`s2_060`, a gap of 0.28 to 0.60 m between two posts in a corridor, and `s4`, a moving goal.

## How the controller works

Every 0.1 s it plans 20 steps (2 s) ahead with a unicycle model, sends the first command and plans
again. The code is in
[mpc_core.py](project/ros2_ws/src/r7021e_project/r7021e_project/mpc_core.py), and both the ROS node
and the simulator import it.

- Three discs along the plank stand in for its shape. One disc big enough to cover it would have a
  radius of 0.27 m and block gaps the plank fits through. Three need 0.13 m each.
- Every distance limit is soft, with a high cost for breaking it. In lab 2 the limits on the robot's
  own position were hard, and once a measurement landed outside them no plan was valid and the robot
  stopped for good.
- A command takes effect about one control step after it is computed, so the plan starts from where the
  robot will be by then.
- Runs are graded with Gazebo's true pose and the exact plank rectangle. The controller gets
  odometry, not the true pose, but it does get the obstacle's exact position from Gazebo.

## The labs

The project builds on four labs. Each has its own ROS 2 workspace.

| Part | What it does | Result |
|---|---|---|
| [lab1](lab1) | Go to a point, drive a figure eight, follow a wall | [figure eight on the robot](results/lab1/lab1_task2.png), [wall following in Gazebo](results/lab1/lab1_task4_sim.png) |
| [lab2](lab2) | MPC with static obstacles and a circle to track | [two obstacles on the robot](results/lab2/task3-final_task3.png), [desk simulation](results/lab2/task3_simulation.png) |
| [lab3](lab3) | Explore an unknown maze: grow a tree of possible paths (RRT*) and drive to the end point with the best trade between a short drive and the unexplored edge of the map near it | [map from Gazebo](results/lab3/sim-small-maze-map.png), [map from the robot](results/lab3/robot-maze-map.png), [the same run as video, 10x](results/lab3/robot-maze.mp4) |
| [lab4](lab4) | Grid-FastSLAM 2.0: many guesses of where the robot is (particles), each with its own map | [error against particles, Gazebo](results/lab4/ate_vs_particles.png), [maps from the robot](results/lab4/hall_maps.png) |

Lab 4 compares FastSLAM 1.0, which moves particles by odometry alone, with 2.0, which also uses the
laser scan. Gazebo's odometry is nearly perfect, so noise was added to it. Position error against
Gazebo's true pose, mean of three seeds:

| Particles | FastSLAM 1.0 | FastSLAM 2.0 |
|---|---|---|
| 1 | 1.081 m | 0.387 m |
| 5 | 0.342 m | 0.239 m |
| 10 | 0.210 m | 0.130 m |
| 20 | 0.175 m | 0.161 m |
| 50 | 0.101 m | 0.142 m |

With one particle, 2.0 was better for every seed. From 5 up the spread between seeds overlaps, so
three seeds do not separate them.

What did not work on the robot:

- Lab 1: following a small block, about 0.25 m wide, as the wall. The robot made loops and never got
  around it. The [desk simulation](results/lab1/lab1_task4_sim_block.png) does the same.
- Lab 2: with one large obstacle the robot stopped 0.2 m inside the keep-out zone. The limit was hard
  in that run, so no valid plan was left. In the code here it is soft. The circle with an obstacle on
  it was only finished in desk simulation.
- Lab 2, the robot picture linked above: the goal was sent as (1.8, 0.5) instead of (1.8, 0.0), so
  the robot went around both obstacles and not between them.
- Lab 3: in an earlier run SLAM drifted, so the map came out rotated with some walls doubled. The run
  shown above did not stop by itself. It was stopped by hand after 272 s.
- Lab 4: the third of the [maps from the robot](results/lab4/hall_maps.png) is a test with the wheels
  in the air. The robot stood still, the filter believed the wheels, and the map smeared.

## Run it in ROS 2

You need ROS 2 Jazzy with the TurtleBot3 Gazebo packages, and `do-mpc` and `casadi` from
`requirements.txt`.

```bash
cd project/ros2_ws
colcon build
source install/setup.bash
export TURTLEBOT3_MODEL=burger

ros2 launch r7021e_project project_sim.launch.py scenario:=s3 gui:=true rviz:=true
```

In a second terminal, sourced the same way:

```bash
ros2 run r7021e_project mpc_node --ros-args -p scenario:=s3 -p prediction:=future -p use_sim_time:=true
```

Ctrl-C makes the driving nodes of lab 1, lab 2 and the project send a zero command and wait up to 1 s
for it to arrive before they exit. This was tested in Gazebo, not on the robot. Lab 3's path follower
does the same. That was tested in ROS 2 with a stand-in for the robot, not in Gazebo.

To record a run without windows, source the workspace as above and use
[run_headless.py](project/analysis/run_headless.py). `three` is the number of discs and 17 is how many
seconds the controller runs. Then grade the recording:

```bash
cd project/analysis
python3 run_headless.py s3 three s3_future 17 -p prediction:=future
python3 plot_run.py ../bags/s3_future --scenario s3 --footprint three --line
```

The 13 and 10 Gazebo runs in the table at the top were recorded before the controller was moved out
of the node into `mpc_core.py`. Two later changes were each followed by new s3 runs in Gazebo at the
default settings. These runs are not counted in the table at the top:

| The controller is given | After the move to `mpc_core.py` | After the change to how the node stops |
|---|---|---|
| the obstacle's path | 6 of 6 reached the goal without contact, smallest clearance 0.042 to 0.052 m | 4 of 4 reached the goal without contact, 0.049 to 0.053 m |
| only its position now | 3 of 3 made contact | 4 of 4 made contact |

All of these runs used do-mpc 5.1.1 and casadi 3.7.2, both older than the
versions in `requirements.txt`.

## Tests

```bash
python -m pytest
```

186 tests, no ROS needed. They cover the control laws, planner, filter and MPC, and check that the
two simulator runs above still end the way they do here.

## Where the numbers come from

| Claim | Source | Check it with |
|---|---|---|
| 13 of 13 passed, 10 of 10 contact | [s3_default_runs.csv](results/project/s3_default_runs.csv), one row per run, graded from the recordings by [plot_run.py](project/analysis/plot_run.py) | open the file. The recordings are not in the repo |
| Nine more runs after the move to `mpc_core.py`: 6 of 6 passed, 3 of 3 contact | [s3_after_split_runs.csv](results/project/s3_after_split_runs.csv), graded the same way | open the file. The recordings are not in the repo |
| Eight more runs after the stop change: 4 of 4 passed, 4 of 4 contact | [s3_after_stop_fix_runs.csv](results/project/s3_after_stop_fix_runs.csv), graded the same way | open the file. The recordings are not in the repo |
| Higher turn rate: 8 runs each way, no contact, 6 reached the goal | [wp3_s3.csv](project/experiments/wp3_s3.csv), [wp3c_s3.csv](project/experiments/wp3c_s3.csv) | `python project/experiments/summarise.py wp3`, rows `max_angular_velocity`. `clear` is the smallest clearance in m, and `FAIL` also covers runs that stopped short. It redraws `fig_wp3_tuning.png` |
| Desk simulation passes with the path and hits without it | [run.py](sim/run.py) | `python -m pytest tests/test_sim.py` |
| Lab 4 position error | run logs in [results/lab4/runs](results/lab4/runs) | `python lab4/ate_table.py` |

## Limits

- One obstacle, moving in a straight line at constant speed, with its path known exactly.
- The plank and moving obstacle were only run in simulation. The labs also ran on a real
  robot, with the failures listed above.
- At 0.22 m/s the plan reaches 0.44 m ahead. A detour longer than that is out of its sight.
- In Gazebo some solves take longer than the 0.1 s tick.
- The lab 3 runs were recorded before a fix in the RRT* planner. Until then, some path costs stayed
  slightly too high after the tree was rewired. The paths themselves were valid.

## Credits

Course R7021E, Luleå University of Technology. Labs 3 and 4 started from course code, and
[NOTICE.md](NOTICE.md) lists which files. MIT license, apart from the parts named there.
