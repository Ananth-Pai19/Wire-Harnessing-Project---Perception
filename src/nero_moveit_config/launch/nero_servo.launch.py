import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def load_yaml(package_name, file_path):
    full_path = os.path.join(get_package_share_directory(package_name), file_path)
    with open(full_path, "r") as f:
        return yaml.safe_load(f)


def generate_launch_description():
    urdf_path = os.path.join(
        get_package_share_directory("agilex_nero_mujoco"),
        "urdf",
        "nero.urdf",  # change to your exact filename (e.g., nero.urdf)
    )
    moveit_config = (
        MoveItConfigsBuilder("nero", package_name="nero_moveit_config")
        .robot_description(file_path=urdf_path)
        .robot_description_semantic(file_path="config/nero.srdf")
        .to_moveit_configs()
    )

    servo_yaml = load_yaml("nero_moveit_config", "config/nero_servo_config.yaml")
    servo_params = {"moveit_servo": servo_yaml["moveit_servo"]}

    servo_node = Node(
        package="moveit_servo",
        executable="servo_node_main",
        parameters=[
            servo_params,
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
        ],
        output="screen",
    )

    return LaunchDescription([servo_node])