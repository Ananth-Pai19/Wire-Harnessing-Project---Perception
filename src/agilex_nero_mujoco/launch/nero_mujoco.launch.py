#!/usr/bin/env python3

import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import RegisterEventHandler
from launch.event_handlers import OnProcessExit, OnProcessStart
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _write_cartesian_controller_robot_description_file(
    controller_name,
    robot_description_xml,
):
    param_file = tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        prefix=f'{controller_name}_',
        suffix='_robot_description.yaml',
        delete=False,
    )

    param_file.write(f'{controller_name}:\n')
    param_file.write('  ros__parameters:\n')
    param_file.write('    robot_description: |\n')
    for line in robot_description_xml.splitlines():
        param_file.write(f'      {line}\n')

    param_file.close()
    return param_file.name


def generate_launch_description():
    pkg_share = get_package_share_directory('agilex_nero_mujoco')

    urdf_file = os.path.join(pkg_share, 'urdf', 'nero.urdf')
    with open(urdf_file, 'r', encoding='utf-8') as f:
        robot_description_xml = f.read()
    robot_description = {'robot_description': robot_description_xml}

    config_file = PathJoinSubstitution([
        FindPackageShare('agilex_nero_mujoco'),
        'config',
        'agilex_nero_mujoco_controller.yaml',
    ])

    mujoco_model_file = os.path.join(pkg_share, 'models', 'nero', 'scene.xml')

    cartesian_controller_name = 'agilex_nero_cartesian_motion_controller'
    cartesian_controller_robot_description_file = (
        _write_cartesian_controller_robot_description_file(
            cartesian_controller_name,
            robot_description_xml,
        )
    )

    # 1. Standard ros2_control_node (loads MuJoCo Simulate via MujocoSystemInterface)
    control_node = Node(
        package='mujoco_ros2_control',
        executable='ros2_control_node',
        output='screen',
        parameters=[
            robot_description,
            config_file,
            {'mujoco_model_path': mujoco_model_file},
            {'use_sim_time': True},
            {
                "mujoco_plugins.mujoco_camera_plugin.d405.frame_name": "d405_optical_frame",
            },
        ],
    )

    gripper_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["gripper_controller", "--controller-manager", "/controller_manager"],
        output="screen",
    )

    # 2. Publish TF and /robot_description
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[
            robot_description,
            {'use_sim_time': True},
        ],
    )

    # 3. Spawn joint_state_broadcaster first
    joint_state_broadcaster = Node(
        package='controller_manager',
        executable='spawner',
        name='joint_state_broadcaster_spawner',
        output='screen',
        arguments=[
            'joint_state_broadcaster',
            '--controller-manager', '/controller_manager',
            '--controller-manager-timeout', '60',
            '--param-file', config_file,
        ],
    )

    # 4. Spawn JointTrajectoryController (for MoveIt / joint trajectories)
    arm_controller = Node(
        package='controller_manager',
        executable='spawner',
        name='arm_controller_spawner',
        output='screen',
        arguments=[
            'arm_controller',
            '--param-file', config_file,
            '--controller-manager', '/controller_manager',
            '--controller-manager-timeout', '60',
        ],
    )

    return LaunchDescription([
        control_node,
        robot_state_publisher,
        gripper_controller_spawner,
        RegisterEventHandler(
            event_handler=OnProcessStart(
                target_action=control_node,
                on_start=[joint_state_broadcaster],
            )
        ),
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=joint_state_broadcaster,
                on_exit=[arm_controller],
            )
        ),
        # RegisterEventHandler(
        #     event_handler=OnProcessExit(
        #         target_action=arm_controller,
        #         on_exit=[cartesian_motion_controller],
        #     )
        # ),
    ])