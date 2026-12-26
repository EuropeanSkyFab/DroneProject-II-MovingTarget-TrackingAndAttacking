# -*- coding: utf-8 -*-
"""单机模式启动文件：启动 drone_1 的 uXRCE-DDS 桥接与多路相机转发节点（支持 v2_tri_cam 与 v1_legacy）。"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    enable_camera = LaunchConfiguration('enable_camera')
    enable_gimbal = LaunchConfiguration('enable_gimbal')
    min_track_alt = LaunchConfiguration('min_track_alt')
    target_ref_alt = LaunchConfiguration('target_ref_alt')
    use_vel_feedforward = LaunchConfiguration('use_vel_feedforward')
    use_acc_feedforward = LaunchConfiguration('use_acc_feedforward')
    control_hz = LaunchConfiguration('control_hz')
    camera_profile = LaunchConfiguration('camera_profile')
    qos_reliability = LaunchConfiguration('qos_reliability')
    gz_model_prefix = LaunchConfiguration('gz_model_prefix')
    vehicle_profile = LaunchConfiguration('vehicle_profile')

    v2_cam_cond = IfCondition(
        PythonExpression(["'", enable_camera, "' == 'true' and '", camera_profile, "' != 'v1_legacy'"])
    )
    v1_cam_cond = IfCondition(
        PythonExpression(["'", enable_camera, "' == 'true' and '", camera_profile, "' == 'v1_legacy'"])
    )
    gz_model_expr = [
        PythonExpression([
            "'", gz_model_prefix, "' if '", gz_model_prefix, "' != 'auto' else "
            "('x500_down_cam' if '", camera_profile, "' == 'v1_legacy' else '", vehicle_profile, "')"
        ]),
        '_0',
    ]

    return LaunchDescription([
        DeclareLaunchArgument('enable_camera', default_value='true'),
        DeclareLaunchArgument('enable_gimbal', default_value='true'),
        DeclareLaunchArgument('min_track_alt', default_value='0.0'),
        DeclareLaunchArgument('target_ref_alt', default_value='5.5'),
        DeclareLaunchArgument('use_vel_feedforward', default_value='true'),
        DeclareLaunchArgument('use_acc_feedforward', default_value='true'),
        DeclareLaunchArgument('control_hz', default_value='100.0'),
        DeclareLaunchArgument('camera_profile', default_value='v2_tri_cam'),
        DeclareLaunchArgument('qos_reliability', default_value='best_effort'),
        DeclareLaunchArgument('gz_model_prefix', default_value='auto'),
        DeclareLaunchArgument('vehicle_profile', default_value='blackbird'),
        Node(
            package='flight_ctrl_pkg',
            executable='px4_bridge_node',
            name='px4_bridge_drone_1',
            output='screen',
            parameters=[{
                'drone_id': 'drone_1',
                'px4_ns': '',
                'target_system_id': 1,
                'offset_x': 0.0,
                'offset_y': 0.0,
                'control_hz': ParameterValue(control_hz, value_type=float),
                'vehicle_profile': vehicle_profile,
                'gz_world': 'moving_target_arena',
                'gz_model': gz_model_expr,
                'enable_gimbal_cmd': enable_gimbal,
                'min_track_alt': ParameterValue(min_track_alt, value_type=float),
                'target_ref_alt': target_ref_alt,
                'use_vel_feedforward': use_vel_feedforward,
                'use_acc_feedforward': use_acc_feedforward,
            }],
        ),
        # ---- 第二版视觉三路相机（omni_0 / omni_1 / camera_high）----
        Node(
            package='flight_ctrl_pkg',
            executable='camera_relay_node',
            name='omni_0_relay_drone_1',
            output='screen',
            condition=v2_cam_cond,
            parameters=[{
                'drone_id': 'drone_1',
                'source_mode': 'gz_transport',
                'gz_world': 'moving_target_arena',
                'gz_model': gz_model_expr,
                'gz_link': 'omni_0_link',
                'gz_sensor': 'omni_0',
                'out_namespace': 'omni_0',
                'qos_reliability': qos_reliability,
                'distortion_model': 'equidistant',
                'override_equidistant_intrinsics': True,
                'horizontal_fov_rad': 3.14159265,
                'restamp_to_wall_clock': True,
            }],
        ),
        Node(
            package='flight_ctrl_pkg',
            executable='camera_relay_node',
            name='omni_1_relay_drone_1',
            output='screen',
            condition=v2_cam_cond,
            parameters=[{
                'drone_id': 'drone_1',
                'source_mode': 'gz_transport',
                'gz_world': 'moving_target_arena',
                'gz_model': gz_model_expr,
                'gz_link': 'omni_1_link',
                'gz_sensor': 'omni_1',
                'out_namespace': 'omni_1',
                'qos_reliability': qos_reliability,
                'distortion_model': 'equidistant',
                'override_equidistant_intrinsics': True,
                'horizontal_fov_rad': 3.14159265,
                'restamp_to_wall_clock': True,
            }],
        ),
        Node(
            package='flight_ctrl_pkg',
            executable='camera_relay_node',
            name='high_cam_relay_drone_1',
            output='screen',
            condition=v2_cam_cond,
            parameters=[{
                'drone_id': 'drone_1',
                'source_mode': 'gz_transport',
                'gz_world': 'moving_target_arena',
                'gz_model': gz_model_expr,
                'gz_link': 'gimbal_pitch_link',
                'gz_sensor': 'camera_high',
                'out_namespace': 'camera_high',
                'qos_reliability': qos_reliability,
                'distortion_model': 'plumb_bob',
                'override_equidistant_intrinsics': False,
                'restamp_to_wall_clock': True,
            }],
        ),
        # ---- 第一版兼容两路相机（camera_profile:=v1_legacy）----
        Node(
            package='flight_ctrl_pkg',
            executable='camera_relay_node',
            name='camera_relay_drone_1',
            output='screen',
            condition=v1_cam_cond,
            parameters=[{
                'drone_id': 'drone_1',
                'source_mode': 'gz_transport',
                'gz_world': 'moving_target_arena',
                'gz_model': gz_model_expr,
                'gz_link': 'down_cam_link',
                'gz_sensor': 'down_cam',
                'out_namespace': 'camera',
                'qos_reliability': qos_reliability,
                'restamp_to_wall_clock': True,
            }],
        ),
        Node(
            package='flight_ctrl_pkg',
            executable='camera_relay_node',
            name='gimbal_relay_drone_1',
            output='screen',
            condition=v1_cam_cond,
            parameters=[{
                'drone_id': 'drone_1',
                'source_mode': 'gz_transport',
                'gz_world': 'moving_target_arena',
                'gz_model': gz_model_expr,
                'gz_link': 'gimbal_pitch_link',
                'gz_sensor': 'gimbal_cam',
                'out_namespace': 'gimbal_cam',
                'qos_reliability': qos_reliability,
                'restamp_to_wall_clock': True,
            }],
        ),
    ])
