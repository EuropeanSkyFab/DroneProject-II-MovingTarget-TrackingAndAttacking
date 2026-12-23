# 机载视觉节点一键启动（第二版：双摄两级）
# 启动命令（严禁 ros2 run）：ros2 launch vision_pkg vision_node.launch.py
#
# 覆盖示例：
#   ros2 launch vision_pkg vision_node.launch.py model_path:=/path/uav_cls.pt conf_thres:=0.5
#   ros2 launch vision_pkg vision_node.launch.py gimbal_enabled:=false
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        # ---- 外形识别模型 ----
        DeclareLaunchArgument('model_path', default_value='uav_cls.pt'),
        DeclareLaunchArgument('conf_thres', default_value='0.4'),
        # ---- 尺寸估距（按类别典型宽度，见方案 §3）----
        DeclareLaunchArgument('fixed_wing_width', default_value='1.39'),  # 敌方固定翼翼展(m)
        DeclareLaunchArgument('multirotor_width', default_value='0.4'),   # 敌方多旋翼轴距(m)
        DeclareLaunchArgument('max_distance', default_value='200.0'),
        # ---- 高精相机安装外参（弧度，ZYX）----
        DeclareLaunchArgument('camera_high_roll', default_value='0.95993109'),
        DeclareLaunchArgument('camera_high_pitch', default_value='0.0'),
        DeclareLaunchArgument('camera_high_yaw', default_value='-1.57079633'),
        # ---- 全向鱼眼 0/1 安装外参（视觉组定死：omni_0 前视 / omni_1 后视，yaw 相差 π）----
        DeclareLaunchArgument('omni_0_roll', default_value='0.0'),
        DeclareLaunchArgument('omni_0_pitch', default_value='0.0'),
        DeclareLaunchArgument('omni_0_yaw', default_value='0.0'),
        DeclareLaunchArgument('omni_1_roll', default_value='0.0'),
        DeclareLaunchArgument('omni_1_pitch', default_value='0.0'),
        DeclareLaunchArgument('omni_1_yaw', default_value='3.14159265'),
        # ---- 敌我 IFF ----
        DeclareLaunchArgument('iff_radius_px', default_value='30.0'),
        # ---- 光流 ----
        DeclareLaunchArgument('flow_thresh', default_value='2.0'),
        DeclareLaunchArgument('cluster_eps', default_value='35.0'),
        DeclareLaunchArgument('min_cluster_pts', default_value='4'),
        # ---- 云台（视觉组接）----
        DeclareLaunchArgument('gimbal_enabled', default_value='true'),
        DeclareLaunchArgument('gimbal_topic', default_value='/fmu/in/gimbal_setpoint'),

        Node(
            package='vision_pkg',
            executable='vision_node',
            name='vision_node',
            output='screen',
            parameters=[{
                'drone_ids': ['drone_1', 'drone_2', 'drone_3'],
                'model_path': LaunchConfiguration('model_path'),
                'conf_thres': LaunchConfiguration('conf_thres'),
                'fixed_wing_width': LaunchConfiguration('fixed_wing_width'),
                'multirotor_width': LaunchConfiguration('multirotor_width'),
                'max_distance': LaunchConfiguration('max_distance'),
                'camera_high_roll': LaunchConfiguration('camera_high_roll'),
                'camera_high_pitch': LaunchConfiguration('camera_high_pitch'),
                'camera_high_yaw': LaunchConfiguration('camera_high_yaw'),
                'omni_0_roll': LaunchConfiguration('omni_0_roll'),
                'omni_0_pitch': LaunchConfiguration('omni_0_pitch'),
                'omni_0_yaw': LaunchConfiguration('omni_0_yaw'),
                'omni_1_roll': LaunchConfiguration('omni_1_roll'),
                'omni_1_pitch': LaunchConfiguration('omni_1_pitch'),
                'omni_1_yaw': LaunchConfiguration('omni_1_yaw'),
                'iff_radius_px': LaunchConfiguration('iff_radius_px'),
                'flow_thresh': LaunchConfiguration('flow_thresh'),
                'cluster_eps': LaunchConfiguration('cluster_eps'),
                'min_cluster_pts': LaunchConfiguration('min_cluster_pts'),
                'gimbal_enabled': LaunchConfiguration('gimbal_enabled'),
                'gimbal_topic': LaunchConfiguration('gimbal_topic'),
                # 注：use_sim_time 全系统禁用（WSL 时钟兼容问题），不要加！
            }]
        )
    ])
