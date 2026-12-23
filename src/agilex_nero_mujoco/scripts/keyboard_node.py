#!/usr/bin/env python3
import sys
import select
import termios
import tty
import threading
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from rclpy.action import ActionClient
from control_msgs.action import GripperCommand

HELP_MSG = """
---------------------------------------------------
MoveIt Servo Keyboard Teleop (NERO Arm + Gripper)
---------------------------------------------------
Translation (base_link frame):
   W / S : +X / -X (Forward / Backward)
   A / D : +Y / -Y (Left / Right)
   E / Q : +Z / -Z (Up / Down)

Rotation (optional):
   I / K : Pitch (+Y / -Y)
   J / L : Yaw   (+Z / -Z)
   U / O : Roll  (+X / -X)

Gripper:
   Z     : Open gripper
   X     : Close gripper

Speed & Stop:
   + / - : Increase / decrease linear speed
   Space : Immediate stop (zero velocity)
   Ctrl-C: Quit
---------------------------------------------------
"""

MOVE_BINDINGS = {
    # (lx, ly, lz, ax, ay, az)
    "w": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "s": (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "a": (0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "d": (0.0, -1.0, 0.0, 0.0, 0.0, 0.0),
    "e": (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    "q": (0.0, 0.0, -1.0, 0.0, 0.0, 0.0),
    "i": (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    "k": (0.0, 0.0, 0.0, 0.0, -1.0, 0.0),
    "j": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    "l": (0.0, 0.0, 0.0, 0.0, 0.0, -1.0),
    "u": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "o": (0.0, 0.0, 0.0, -1.0, 0.0, 0.0),
}


class ServoKeyboardTeleop(Node):
    def __init__(self):
        super().__init__("servo_keyboard_teleop")

        # --- Arm (MoveIt Servo) ---
        self.twist_pub = self.create_publisher(
            TwistStamped, "/servo_node/delta_twist_cmds", 10
        )
        self.frame_id = "base_link"
        self.linear_speed = 0.08   # m/s
        self.angular_speed = 0.35  # rad/s

        # --- Gripper (GripperActionController) ---
        self.gripper_client = ActionClient(
            self, GripperCommand, "/gripper_controller/gripper_cmd"
        )
        self.gripper_open_pos = 0.04   # adjust to your gripper's max opening (e.g., 0.04 m or 0.08 m)
        self.gripper_close_pos = 0.0   # adjust if closed is negative/smaller
        self.gripper_max_effort = 10.0

        # Shared state
        self.current_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.last_key_time = 0.0
        self.key_hold_timeout = 0.20  # stop moving if no key repeat for 200 ms

        # Publish at 20 Hz so MoveIt Servo doesn't time out
        self.timer = self.create_timer(0.05, self.publish_twist)

    def publish_twist(self):
        now = time.monotonic()
        if (now - self.last_key_time) > self.key_hold_timeout:
            lx = ly = lz = ax = ay = az = 0.0
        else:
            lx, ly, lz, ax, ay, az = self.current_twist

        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.twist.linear.x = lx * self.linear_speed
        msg.twist.linear.y = ly * self.linear_speed
        msg.twist.linear.z = lz * self.linear_speed
        msg.twist.angular.x = ax * self.angular_speed
        msg.twist.angular.y = ay * self.angular_speed
        msg.twist.angular.z = az * self.angular_speed
        self.twist_pub.publish(msg)

    def send_gripper(self, position):
        if not self.gripper_client.wait_for_server(timeout_sec=0.5):
            self.get_logger().warn("Gripper action server /gripper_controller/gripper_cmd not available")
            return
        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = self.gripper_max_effort
        self.gripper_client.send_goal_async(goal)


def get_key(settings, timeout=0.05):
    tty.setraw(sys.stdin.fileno())
    rlist, _, _ = select.select([sys.stdin], [], [], timeout)
    key = sys.stdin.read(1) if rlist else ""
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key


def main():
    settings = termios.tcgetattr(sys.stdin)
    rclpy.init()
    node = ServoKeyboardTeleop()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    print(HELP_MSG)

    try:
        while rclpy.ok():
            key = get_key(settings).lower()
            if key == "\x03":  # Ctrl-C
                break
            elif key in MOVE_BINDINGS:
                node.current_twist = MOVE_BINDINGS[key]
                node.last_key_time = time.monotonic()
            elif key == " ":
                node.current_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                node.last_key_time = 0.0
            elif key == "z":
                node.send_gripper(node.gripper_open_pos)
                print("Gripper: OPEN")
            elif key == "x":
                node.send_gripper(node.gripper_close_pos)
                print("Gripper: CLOSE")
            elif key in ("+", "="):
                node.linear_speed = min(node.linear_speed + 0.02, 0.75)
                print(f"Linear speed: {node.linear_speed:.3f} m/s")
            elif key == "-":
                node.linear_speed = max(node.linear_speed - 0.02, 0.02)
                print(f"Linear speed: {node.linear_speed:.3f} m/s")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        node.current_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        node.publish_twist()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()