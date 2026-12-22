# 机载视觉节点一键启动
# 启动命令（严禁 ros2 run）：ros2 launch vision_pkg vision_node.launch.py
#
# 所有关键标量参数均已做成 launch 参数，可直接在命令行覆盖，例如：
#   ros2 launch vision_pkg vision_node.launch.py distance_mode:=ground target_real_width:=1.39
#   ros2 launch vision_pkg vision_node.launch.py camera_mount_roll:=0.95993109 camera_mount_yaw:=-1.57079633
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
        # 空中目标是本项目常态场景，默认走尺寸估距 size；贴地目标用 ground
        DeclareLaunchArgument('distance_mode', default_value='size'),      # size / ground / auto
        DeclareLaunchArgument('target_real_width', default_value='1.39'),  # 红靶固定翼翼展(米)
        DeclareLaunchArgument('ground_z', default_value='0.0'),            # 目标所在平面高度
        # ---- 相机安装外参（弧度，ZYX 欧拉角）----
        # 默认对齐仿真 x500_down_cam：前斜下视（光轴从垂直朝下前倾 35°，即 roll≈55°）
        DeclareLaunchArgument('camera_mount_roll', default_value='0.95993109'),
        DeclareLaunchArgument('camera_mount_pitch', default_value='0.0'),
        DeclareLaunchArgument('camera_mount_yaw', default_value='-1.57079633'),
        # ---- 颜色检测阈值 ----
        DeclareLaunchArgument('min_area', default_value='50'),              # 需 < 另一侧机翼面积(~110px)以保留两侧机翼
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
                'camera_mount_roll': LaunchConfiguration('camera_mount_roll'),
                'camera_mount_pitch': LaunchConfiguration('camera_mount_pitch'),
                'camera_mount_yaw': LaunchConfiguration('camera_mount_yaw'),
                'min_area': LaunchConfiguration('min_area'),
                'min_box_px': LaunchConfiguration('min_box_px'),
                'process_mode': LaunchConfiguration('process_mode'),
                'per_stream_hz': LaunchConfiguration('per_stream_hz'),
                'process_every_n_frames': LaunchConfiguration('process_every_n_frames'),
                # 注：use_sim_time 当前全系统禁用（WSL 时钟兼容问题），不要加！
                # 列表类参数（drone_ids / hsv_*）保持节点内默认值，如需修改在 launch 里追加：
                # 'drone_ids': ['drone_1', 'drone_2', 'drone_3'],
            }]
        )
    ])
