#!/usr/bin/env python3
import time
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, Quaternion
from control_msgs.action import GripperCommand
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    BoundingVolume,
    Constraints,
    OrientationConstraint,
    PositionConstraint,
    JointConstraint
)
from shape_msgs.msg import SolidPrimitive


# --- Configuration ---
PLANNING_GROUP = "arm"
PLANNING_FRAME = "world"
END_EFFECTOR_LINK = "grasp_frame"
GRIPPER_ACTION = "/gripper_controller/gripper_cmd"

# # Actual ready pose (from your tf2_echo base_link -> grasp_frame)
# READY_POS = (-0.169, 0.000, 0.449)
# READY_QUAT = Quaternion(x=0.035, y=0.709, z=-0.703, w=0.035)
READY_JOINTS = {
    "joint1": 0.0,
    "joint2": -0.8748,
    "joint3": 0.0,
    "joint4": 1.9486,
    "joint5": 0.0,
    "joint6": 0.0,
    "joint7": 0.5815,
}


# Target wire: wire1_root (green cable at table center)
# Table surface is z=0.040, wire center is z=0.045
WIRE_X = -0.45
WIRE_Y = 0.02
PRE_GRASP_Z = 0.25   # hover above wire
GRASP_Z = 0.05      # close to wire center

# Downward grasp orientation (separate from READY_QUAT)
# DOWN_QUAT = Quaternion(x=0.415, y=0.575, z=-0.570, w=0.414)
# DOWN_QUAT = Quaternion(x=0.0, y=0.7071068, z=0.0, w=0.7071068)
DOWN_QUAT = Quaternion(x=0.0, y=0.6088, z=0.0, w=0.7934)


class PickWireTester(Node):
    def __init__(self):
        super().__init__("pick_wire_tester")
        self._move_client = ActionClient(self, MoveGroup, "/move_action")
        self._gripper_client = ActionClient(self, GripperCommand, GRIPPER_ACTION)

        self.get_logger().info("Waiting for /move_action server...")
        self._move_client.wait_for_server()
        self.get_logger().info(f"Waiting for {GRIPPER_ACTION} server...")
        self._gripper_client.wait_for_server()
        self.get_logger().info("Both action servers ready!")

    def move_to_pose(
        self,
        x: float,
        y: float,
        z: float,
        quat: Quaternion,
        label: str,
        pos_tol: float = 0.02,
        ori_xy_tol: float = 0.25,
        ori_z_tol: float = 0.5,
    ) -> bool:
        self.get_logger().info(f"Moving to {label}: ({x:.3f}, {y:.3f}, {z:.3f})")

        goal = MoveGroup.Goal()
        req = goal.request
        req.group_name = PLANNING_GROUP
        req.num_planning_attempts = 10
        req.allowed_planning_time = 5.0
        req.max_velocity_scaling_factor = 0.3
        req.max_acceleration_scaling_factor = 0.3

        # Position constraint
        pos_con = PositionConstraint()
        pos_con.header.frame_id = PLANNING_FRAME
        pos_con.link_name = END_EFFECTOR_LINK
        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = [pos_tol, pos_tol, pos_tol]
        bv = BoundingVolume()
        bv.primitives.append(box)
        pose = PoseStamped()
        pose.header.frame_id = PLANNING_FRAME
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = z
        bv.primitive_poses.append(pose.pose)
        pos_con.constraint_region = bv
        pos_con.weight = 1.0

        # Orientation constraint
        ori_con = OrientationConstraint()
        ori_con.header.frame_id = PLANNING_FRAME
        ori_con.link_name = END_EFFECTOR_LINK
        ori_con.orientation = quat
        ori_con.absolute_x_axis_tolerance = ori_xy_tol
        ori_con.absolute_y_axis_tolerance = ori_xy_tol
        ori_con.absolute_z_axis_tolerance = ori_z_tol
        ori_con.weight = 1.0

        constraints = Constraints()
        constraints.position_constraints.append(pos_con)
        constraints.orientation_constraints.append(ori_con)
        req.goal_constraints.append(constraints)

        goal.planning_options.plan_only = False
        goal.planning_options.replan = True
        goal.planning_options.replan_attempts = 2

        return self._send_move_goal(goal, label)

    def _send_move_goal(self, goal: MoveGroup.Goal, label: str) -> bool:
        send_future = self._move_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()

        if not goal_handle.accepted:
            self.get_logger().error(f"{label} goal REJECTED by move_group")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result

        if result.error_code.val == 1:  # MoveItErrorCodes.SUCCESS
            self.get_logger().info(f"{label} SUCCEEDED")
            return True
        self.get_logger().error(f"{label} FAILED with MoveIt error code: {result.error_code.val}")
        return False

    def set_gripper(self, position: float, max_effort: float = 15.0) -> bool:
        state = "CLOSE" if position <= 0.005 else "OPEN"
        self.get_logger().info(f"Gripper {state} -> position={position}")

        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = float(max_effort)

        send_future = self._gripper_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()

        if not goal_handle.accepted:
            self.get_logger().error("Gripper goal REJECTED")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        self.get_logger().info(f"Gripper {state} done")
        return True

    def move_to_joints(self, joint_dict: dict, label: str) -> bool:
        self.get_logger().info(f"Moving to joint target: {label}")

        goal = MoveGroup.Goal()
        req = goal.request
        req.group_name = PLANNING_GROUP
        req.num_planning_attempts = 5
        req.allowed_planning_time = 5.0
        req.max_velocity_scaling_factor = 0.3
        req.max_acceleration_scaling_factor = 0.3

        constraints = Constraints()
        for name, value in joint_dict.items():
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = float(value)
            jc.tolerance_above = 0.02
            jc.tolerance_below = 0.02
            jc.weight = 1.0
            constraints.joint_constraints.append(jc)
        req.goal_constraints.append(constraints)

        goal.planning_options.plan_only = False
        return self._send_move_goal(goal, label)


def main():
    rclpy.init()
    node = PickWireTester()

    try:
        # 1. Move to actual ready pose
        if not node.move_to_joints(READY_JOINTS, "ready (start)"):
            return

        # 2. Open gripper
        node.set_gripper(0.035)
        time.sleep(0.5)

        # 3. Move above the green wire (gripper pointing down)
        if not node.move_to_pose(WIRE_X, WIRE_Y, PRE_GRASP_Z, DOWN_QUAT, "pre-grasp"):
            return

        # 4. Descend onto the wire
        if not node.move_to_pose(WIRE_X, WIRE_Y, GRASP_Z, DOWN_QUAT, "grasp"):
            return

        # 5. Close gripper
        node.set_gripper(0.0, max_effort=20.0)
        time.sleep(1.0)

        # 6. Lift the wire straight up
        if not node.move_to_pose(WIRE_X, WIRE_Y, PRE_GRASP_Z + 0.08, DOWN_QUAT, "lift"):
            return

        # 7. Return to actual ready pose
        node.move_to_joints(READY_JOINTS, "ready (return)")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()