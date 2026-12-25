# agilex_piper_mujoco

MuJoCo simulation package for the Agilex Piper robotic arm with `ros2_control` integration.

## Overview

This package provides a complete simulation environment for the Agilex Piper 6-DOF robotic arm with gripper in MuJoCo physics engine. It integrates with ROS2 control framework to enable development and testing of various control strategies.

## Features

- MuJoCo physics simulation with ros2_control integration
- Multiple control modes:
  - Joint position control
  - Joint trajectory control
  - Cartesian motion control (end-effector space)
- Independent gripper control
- Robot state publishing for visualization

## Usage

### Joint Position Control

Launch simulation:
```bash
ros2 launch agilex_piper_mujoco bringup_mujoco_joint_position_controller.launch.py
```

Control arm joints:
```bash
# Home position
ros2 topic pub --once /agilex_piper_joint_position_controller/commands \
  std_msgs/msg/Float64MultiArray "{data: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}"

# Move joint1
ros2 topic pub --once /agilex_piper_joint_position_controller/commands \
  std_msgs/msg/Float64MultiArray "{data: [0.785, 0.0, 0.0, 0.0, 0.0, 0.0]}"
```

Control gripper:
```bash
# Open gripper
ros2 topic pub --once /agilex_piper_gripper_position_controller/commands \
  std_msgs/msg/Float64MultiArray "{data: [0.035, -0.035]}"

# Close gripper
ros2 topic pub --once /agilex_piper_gripper_position_controller/commands \
  std_msgs/msg/Float64MultiArray "{data: [0.0, 0.0]}"
```

### Joint Trajectory Control

Launch simulation:
```bash
ros2 launch agilex_piper_mujoco bringup_mujoco_joint_trajectory_controller.launch.py
```

Send trajectory via action:
```bash
ros2 action send_goal /agilex_piper_joint_trajectory_controller/follow_joint_trajectory \
  control_msgs/action/FollowJointTrajectory -f <trajectory_file.yaml>
```

### Cartesian Motion Control

Launch simulation:
```bash
ros2 launch agilex_piper_mujoco bringup_mujoco_cartesian_motion_controller.launch.py
```

Send Cartesian pose:
```bash
ros2 topic pub --once /agilex_piper_cartesian_motion_controller/target_frame \
  geometry_msgs/msg/PoseStamped "{
    header: {frame_id: 'base_link'},
    pose: {
      position: {x: 0.2, y: 0.0, z: 0.2},
      orientation: {x: 0.0, y: 1.0, z: 0.0, w: 0.0}
    }
  }"
```

Monitor state:
```bash
ros2 topic echo /agilex_piper_cartesian_motion_controller/current_pose
```

## Project Structure

* **`agilex_nero_mujoco/`**
  * `models/nero/nero.xml` & `scene.xml` — MuJoCo robot and scene models (`d405` wrist camera, `gravcomp="1"` links, and wrist/gripper `<exclude>` self-collision tags)[cite: 3, 4]
  * `urdf/nero.urdf` — Robot description with `ros2_control` (`mujoco_ros2_control/MujocoSystemInterface`), `grasp_frame`, and `d405_optical_frame`[cite: 3]
  * `scripts/get_wire_frame.py` — Runs YOLO11-seg (OpenVINO) on D405 RGB/Depth, skeletonizes wires, broadcasts static TFs under `base_link`, saves `/tmp/wire_detection_debug.png`, and executes `pre-grasp -> grasp -> gripper` via MoveIt 2
* **`nero_moveit_config/`**
  * `config/moveit_controllers.yaml` — `MoveItSimpleControllerManager` config for `arm_controller` and top-level `trajectory_execution` tolerances
  * `config/joint_limits.yaml` — Velocity scaling and joint velocity limits for `joint1`–`joint7`[cite: 2]

---

## Setup

Add the MuJoCo launch alias to your shell (or `~/.bashrc`):

```bash
alias nero_mujoco_launch="LD_PRELOAD=/opt/ros/humble/opt/mujoco_vendor/bin/mujoco_plugin/libelasticity.so ros2 launch agilex_nero_mujoco nero_mujoco.launch.py"
```

> Note: This alias is for getting the elasiticity plugin loaded, since for mujoco_ros2_control binary for humble that is not done.

When rebuilding after config changes:

```bash
cd ~/nero_ws
colcon build --packages-select agilex_nero_mujoco nero_moveit_config
source install/setup.bash

```

---

## Running the Pipeline

Open three separate terminals (make sure `source ~/nero_ws/install/setup.bash` is run in each):

### 1. Launch MuJoCo Simulation

```bash
nero_mujoco_launch

```

### 2. Launch MoveIt 2 (`move_group` + RViz)

```bash
ros2 launch nero_moveit_config <moveit_launch_file>.launch.py

```

*(Replace `<moveit_launch_file>.launch.py` with your MoveIt launch filename, e.g., `demo.launch.py` or `move_group.launch.py`.)*

### 3. Run Wire Detection & Pick

```bash
cd ~/nero_ws/src/agilex_nero_mujoco/scripts
python3 get_wire_frame.py --ros-args -p use_sim_time:=true

```

---

## Quick Configuration (`get_wire_frame.py`)

Edit the constants at the top of `scripts/get_wire_frame.py`:

* **`TARGET_WIRE` / `TARGET_CLASS_NAME`**: Pick a specific wire class (e.g., `"red_wire"`, `"green_wire"`, `"blue_cable"`) or instance (e.g., `"yellow_wire_3"`), or `None` for the first detected wire.
* **`WHICH_END`**: `"closest"` (nearest `base_link`), `"end_a"`, or `"end_b"`.
* **`EXECUTE_MOTION`**: Set to `False` for a dry run (broadcasts TFs and saves `/tmp/wire_detection_debug.png` without moving the arm).
* **`GRIPPER_OPEN_POS` / `GRIPPER_CLOSE_POS`**: Slide positions within `gripper_joint1` range (`0.0`–`0.05`).

---

## Useful Debug Commands

```bash
# Check /clock rate
ros2 topic hz /clock

# Verify sim time on key nodes
for n in /move_group /controller_manager /arm_controller /gripper_controller /mujoco_ros2_control_node /wire_detector_node; do
  echo -n "$n: "
  ros2 param get "$n" use_sim_time 2>&1
done

# Inspect joint tracking error if a motion stalls
ros2 topic echo /arm_controller/controller_state --once

# Verify MoveIt trajectory execution params are loaded (not nested)
ros2 param get /move_group trajectory_execution.allowed_execution_duration_scaling
ros2 param get /move_group trajectory_execution.allowed_goal_duration_margin

```

```

```