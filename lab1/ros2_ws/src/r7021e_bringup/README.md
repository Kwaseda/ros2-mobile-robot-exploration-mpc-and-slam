# r7021e_bringup

Launch file, parameters and RViz configuration for lab 1. The nodes are in `r7021e_control`.

`config/robot.yaml` holds the physical limits and is loaded first for every node, followed by that
node's own file.

## Run it in Gazebo

Go to a point:

```bash
ros2 launch r7021e_bringup lab1.launch.py sim:=true rviz:=true
ros2 topic pub --once /new_position geometry_msgs/Pose "{position: {x: 1.0, y: 0.5}}"
```

Figure eight, with the closest wall point published alongside it:

```bash
ros2 launch r7021e_bringup lab1.launch.py sim:=true trajectory:=true rviz:=true
```

Wall following, until the loop closes:

```bash
ros2 launch r7021e_bringup lab1.launch.py sim:=true mode:=wall_following rviz:=true
```

`mode` picks which node drives `/cmd_vel`. Two publishers on one topic do not give an error, their
commands interleave.

## On a robot

Leave out `sim:=true`, and set the robot's domain:

```bash
ros2 launch r7021e_bringup lab1.launch.py use_sim_time:=false domain_id:=34
```

If the robot does not move, check the message type on both ends with
`ros2 topic info /cmd_vel -v`. A `Twist` publisher and a `TwistStamped` subscriber never connect,
and nothing logs it.

## Leftover Gazebo processes

Ctrl-C can leave the `gz sim` server running. It keeps publishing `/tf` and `/odom` on its own
clock, and the next run then shows a robot that jumps between positions. Check before each launch:

```bash
ps aux | grep -E "[g]z sim"
```
