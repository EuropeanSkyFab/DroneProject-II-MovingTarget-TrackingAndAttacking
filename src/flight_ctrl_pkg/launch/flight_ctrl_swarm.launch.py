# -*- coding: utf-8 -*-
"""三机协同模式启动文件：同时启动 drone_1 / drone_2 / drone_3 的 uXRCE-DDS 桥接与多路相机转发。"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    enable_gimbal_cam_relay = LaunchConfiguration('enable_gimbal_cam_relay')
    camera_profile = LaunchConfiguration('camera_profile')
    qos_reliability = LaunchConfiguration('qos_reliability')
    gz_model_prefix = LaunchConfiguration('gz_model_prefix')
    vehicle_profile = LaunchConfiguration('vehicle_profile')
    control_hz = LaunchConfiguration('control_hz')

    v2_cam_cond = IfCondition(PythonExpression(["'", camera_profile, "' != 'v1_legacy'"]))
    v1_down_cond = IfCondition(PythonExpression(["'", camera_profile, "' == 'v1_legacy'"]))
    v1_gimbal_cond = IfCondition(
        PythonExpression(["'", camera_profile, "' == 'v1_legacy' and '", enable_gimbal_cam_relay, "' == 'true'"])
    )

    fleet = [
        {
            'drone_id': 'drone_1',
            'px4_ns': '',
            'sys_id': 1,
            'ox': 0.0,
            'oy_arg': 'offset_y_drone_1',
            'oy_default': '0.0',
            'idx': 0,
        },
        {
            'drone_id': 'drone_2',
            'px4_ns': 'px4_1',
            'sys_id': 2,
            'ox': 0.0,
            'oy_arg': 'offset_y_drone_2',
            'oy_default': '3.0',
            'idx': 1,
        },
        {
            'drone_id': 'drone_3',
            'px4_ns': 'px4_2',
            'sys_id': 3,
            'ox': 0.0,
            'oy_arg': 'offset_y_drone_3',
            'oy_default': '6.0',
            'idx': 2,
        },
    ]

    nodes = [
        DeclareLaunchArgument('enable_gimbal_cam_relay', default_value='false'),
        DeclareLaunchArgument('min_track_alt', default_value='0.0'),
        DeclareLaunchArgument('camera_profile', default_value='v2_tri_cam'),
        DeclareLaunchArgument('qos_reliability', default_value='best_effort'),
        DeclareLaunchArgument('gz_model_prefix', default_value='auto'),
        DeclareLaunchArgument('vehicle_profile', default_value='blackbird'),
        DeclareLaunchArgument('control_hz', default_value='100.0'),
    ]
    for cfg in fleet:
        nodes.append(
            DeclareLaunchArgument(cfg['oy_arg'], default_value=cfg['oy_default'])
        )
    for cfg in fleet:
        d_id = cfg['drone_id']
        gz_model_expr = [
            PythonExpression([
                "'", gz_model_prefix, "' if '", gz_model_prefix, "' != 'auto' else "
                "('x500_down_cam' if '", camera_profile, "' == 'v1_legacy' else '", vehicle_profile, "')"
            ]),
            f"_{cfg['idx']}",
        ]
        nodes.append(
            Node(
                package='flight_ctrl_pkg',
                executable='px4_bridge_node',
                name=f'px4_bridge_{d_id}',
                output='screen',
                parameters=[{
                    'drone_id': d_id,
                    'px4_ns': cfg['px4_ns'],
                    'target_system_id': cfg['sys_id'],
                    'offset_x': cfg['ox'],
                    'offset_y': ParameterValue(
                        LaunchConfiguration(cfg['oy_arg']),
                        value_type=float,
                    ),
                    'control_hz': ParameterValue(control_hz, value_type=float),
                    'vehicle_profile': vehicle_profile,
                    'gz_world': 'moving_target_arena',
                    'gz_model': gz_model_expr,
                    'enable_gimbal_cmd': True,
                    'min_track_alt': ParameterValue(LaunchConfiguration('min_track_alt'), value_type=float),
                    'target_ref_alt': 5.5,
                    'use_vel_feedforward': True,
                    'use_acc_feedforward': True,
                }],
            )
        )
        # ---- 第二版三路相机中继 ----
        for out_ns, link_name, sensor_name in [
            ('omni_0', 'omni_0_link', 'omni_0'),
            ('omni_1', 'omni_1_link', 'omni_1'),
        ]:
            nodes.append(
                Node(
                    package='flight_ctrl_pkg',
                    executable='camera_relay_node',
                    name=f'{out_ns}_relay_{d_id}',
                    output='screen',
                    condition=v2_cam_cond,
                    parameters=[{
                        'drone_id': d_id,
                        'source_mode': 'gz_transport',
                        'gz_world': 'moving_target_arena',
                        'gz_model': gz_model_expr,
                        'gz_link': link_name,
                        'gz_sensor': sensor_name,
                        'out_namespace': out_ns,
                        'qos_reliability': qos_reliability,
                        'distortion_model': 'equidistant',
                        'override_equidistant_intrinsics': True,
                        'horizontal_fov_rad': 3.14159265,
                        'restamp_to_wall_clock': True,
                    }],
                )
            )
        nodes.append(
            Node(
                package='flight_ctrl_pkg',
                executable='camera_relay_node',
                name=f'high_cam_relay_{d_id}',
                output='screen',
                condition=v2_cam_cond,
                parameters=[{
                    'drone_id': d_id,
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
            )
        )
        # ---- 第一版兼容两路相机 ----
        nodes.append(
            Node(
                package='flight_ctrl_pkg',
                executable='camera_relay_node',
                name=f'camera_relay_{d_id}',
                output='screen',
                condition=v1_down_cond,
                parameters=[{
                    'drone_id': d_id,
                    'source_mode': 'gz_transport',
                    'gz_world': 'moving_target_arena',
                    'gz_model': gz_model_expr,
                    'gz_link': 'down_cam_link',
                    'gz_sensor': 'down_cam',
                    'out_namespace': 'camera',
                    'qos_reliability': qos_reliability,
                    'restamp_to_wall_clock': True,
                }],
            )
        )
        nodes.append(
            Node(
                package='flight_ctrl_pkg',
                executable='camera_relay_node',
                name=f'gimbal_relay_{d_id}',
                output='screen',
                condition=v1_gimbal_cond,
                parameters=[{
                    'drone_id': d_id,
                    'source_mode': 'gz_transport',
                    'gz_world': 'moving_target_arena',
                    'gz_model': gz_model_expr,
                    'gz_link': 'gimbal_pitch_link',
                    'gz_sensor': 'gimbal_cam',
                    'out_namespace': 'gimbal_cam',
                    'qos_reliability': qos_reliability,
                    'restamp_to_wall_clock': True,
                }],
            )
        )

    return LaunchDescription(nodes)
