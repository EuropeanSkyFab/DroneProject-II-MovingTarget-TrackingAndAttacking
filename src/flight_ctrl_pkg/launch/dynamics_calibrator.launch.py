# -*- coding: utf-8 -*-
"""动力学阶跃响应标定启动文件。"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    drone_id = LaunchConfiguration('drone_id')
    px4_ns = LaunchConfiguration('px4_ns')
    cruise_alt = LaunchConfiguration('cruise_alt')
    step_dist = LaunchConfiguration('step_dist')
    vehicle_profile = LaunchConfiguration('vehicle_profile')
    track_target_speed = LaunchConfiguration('track_target_speed')
    intercept_target_speed = LaunchConfiguration('intercept_target_speed')
    attack_target_speed = LaunchConfiguration('attack_target_speed')

    return LaunchDescription([
        DeclareLaunchArgument('drone_id', default_value='drone_1'),
        DeclareLaunchArgument('px4_ns', default_value=''),
        DeclareLaunchArgument('cruise_alt', default_value='8.0'),
        DeclareLaunchArgument('step_dist', default_value='45.0'),
        DeclareLaunchArgument('vehicle_profile', default_value='blackbird'),
        DeclareLaunchArgument('track_target_speed', default_value='30.0'),
        DeclareLaunchArgument('intercept_target_speed', default_value='100.0'),
        DeclareLaunchArgument('attack_target_speed', default_value='200.0'),
        Node(
            package='flight_ctrl_pkg',
            executable='dynamics_calibrator',
            name='dynamics_calibrator',
            output='screen',
            parameters=[{
                'drone_id': drone_id,
                'px4_ns': px4_ns,
                'cruise_alt': cruise_alt,
                'step_dist': step_dist,
                'vehicle_profile': vehicle_profile,
                'track_target_speed': track_target_speed,
                'intercept_target_speed': intercept_target_speed,
                'attack_target_speed': attack_target_speed,
            }],
        ),
    ])
