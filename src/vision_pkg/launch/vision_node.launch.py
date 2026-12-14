# 机载视觉节点一键启动
# 启动命令（严禁 ros2 run）：ros2 launch vision_pkg vision_node.launch.py
#
# 参数传递（P1 修复）：所有关键标量参数均已做成 launch 参数，可直接在命令行覆盖：
#   ros2 launch vision_pkg vision_node.launch.py detector_type:=yolo target_real_width:=0.5
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        # ---- 检测后端 ----
        DeclareLaunchArgument('detector_type', default_value='color'),     # 'color' / 'yolo'
        DeclareLaunchArgument('yolo_model_path', default_value='yolov8n.pt'),
        DeclareLaunchArgument('yolo_conf', default_value='0.4'),
        DeclareLaunchArgument('yolo_target_class', default_value='-1'),    # -1 不限类别
        # ---- 测距模式 ----
        DeclareLaunchArgument('distance_mode', default_value='auto'),      # auto / ground / size
        DeclareLaunchArgument('target_real_width', default_value='0.0'),   # 目标真实宽度(米)
        DeclareLaunchArgument('ground_z', default_value='0.0'),            # 目标所在平面高度
        # ---- 颜色检测阈值 ----
        DeclareLaunchArgument('min_area', default_value='200'),
        DeclareLaunchArgument('min_box_px', default_value='8'),            # 尺寸估距最小框宽
        # ---- 多机与算力 ----
        DeclareLaunchArgument('process_mode', default_value='round_robin'),  # round_robin / parallel
        DeclareLaunchArgument('per_stream_hz', default_value='10.0'),
        DeclareLaunchArgument('process_every_n_frames', default_value='1'),

        Node(
            package='vision_pkg',
            executable='vision_node',
            name='vision_node',
            output='screen',
            parameters=[{
                'detector_type': LaunchConfiguration('detector_type'),
                'yolo_model_path': LaunchConfiguration('yolo_model_path'),
                'yolo_conf': LaunchConfiguration('yolo_conf'),
                'yolo_target_class': LaunchConfiguration('yolo_target_class'),
                'distance_mode': LaunchConfiguration('distance_mode'),
                'target_real_width': LaunchConfiguration('target_real_width'),
                'ground_z': LaunchConfiguration('ground_z'),
                'min_area': LaunchConfiguration('min_area'),
                'min_box_px': LaunchConfiguration('min_box_px'),
                'process_mode': LaunchConfiguration('process_mode'),
                'per_stream_hz': LaunchConfiguration('per_stream_hz'),
                'process_every_n_frames': LaunchConfiguration('process_every_n_frames'),
                # 注：use_sim_time 当前全系统禁用（WSL 时钟兼容问题），不要加！
                # 列表类参数（drone_ids / hsv_* / camera_mount_rpy）保持节点内默认值，
                # 如需修改请在 launch 里追加，例如：
                # 'drone_ids': ['drone_1', 'drone_2', 'drone_3'],
            }]
        )
    ])
