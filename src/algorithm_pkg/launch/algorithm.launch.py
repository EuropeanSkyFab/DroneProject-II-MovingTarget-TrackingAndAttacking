# 规划算法节点一键启动
# 启动命令：ros2 launch algorithm_pkg algorithm.launch.py
#
# 注意：本 launch 只负责规划节点；中枢、视觉、桥接分别由
# center_node_pkg / vision_pkg / mock_nodes 启动。联调顺序见 README。
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='algorithm_pkg',
            executable='algorithm_node',
            name='algorithm_node',
            output='screen',
            parameters=[
                # 与 center_node.py 的 swarm_config 保持一致；
                # 三机不一致时算法会接受指令但不发对应飞机的点。
                {'drone_ids': ['drone_1', 'drone_2', 'drone_3']},

                # 规划定时器频率；中枢定时器已改为 50 Hz（0.02 s），两者对齐。
                {'publish_rate_hz': 50.0},

                # ! 本机实测口径：按 x500_down_cam 实测能力配置（新机型 200 m/s 重标定前沿用）。
                # ! 取值 14.69 / 9.79 / 172.4 来自理论注入后的复测；最终参数复测峰值
                # ! 15.19 / 10.01 / 174.2，这里取偏保守的值。
                # ! 学长理论值 23.59 / 10.82 / 185.2 只作参考，本仿真不可达，不要当验收目标。
                # ! 改动前先看 docs/算法测试基本方法.md 第 8 章。
                {'v_max': 4.50},            # V_cruise：理论 4.50，实测 5.49，保守取 4.50
                {'v_max_intercept': 7.60},  # INTERCEPT 档：等效 0.152×50 = 7.60
                {'v_max_attack': 12.40},    # ATTACK 档：等效 0.248×50 = 12.40
                # ! a_max 保持 9.79：飞控在当前 PX4 v1.17 (MPC_ACC_HOR_MAX=10.5) 下
                # ! 实测 INTERCEPT ax/ay 第 95 百分位为 9.72 m/s²、瞬时峰值 11.50 m/s²，
                # ! 证明 10.5 上限可达。风险：9.79 略高于 95% 持续值 9.72，若个别转弯
                # ! 仅发挥 MPC_ACC_HOR=8.0，R_min 会偏小约 18%，边缘拦截点可能先判可达再转不过来。
                {'a_max': 9.79},            # 本机实测 a_max（对比 P95=9.72）
                {'yaw_rate_max': 3.009324816594666},  # 172.4 deg/s，本机实测（峰值 174.4）
                {'t_go_max': 8.0},

                # P1 目标估计窗口；视觉 10Hz 时 1s 内通常有 5~10 帧。
                {'max_age': 1.0},
                # P2 发点门限：0.5 s 边界在实测里会抖进 L1；取 0.45 s 留余量。
                {'max_pred_age': 0.45},
                {'max_speed': 15.0},

                # 目标过近不输出点；INTERCEPT 不可达时尾随距离。
                {'min_distance': 0.5},
                {'d_tail': 4.0},

                # 与中枢 plan_callback / send_single_target 的边界一致。
                {'min_alt': 3.0},
                {'safe_alt': 5.0},
                {'max_alt': 50.0},
                {'max_xy': 1000.0},

                # ! 50 Hz 下单帧最大跳变按动作分档（原 20 Hz 步长 ÷ 2.5，保持速度上限不变）：
                # ! TRACK 0.09（4.5 m/s×0.02）、INTERCEPT 0.152、ATTACK 0.248。
                # ! max_step 只作兜底；参数来源见 README 参数表。
                {'max_step': 0.12},
                {'max_step_track': 0.09},
                {'max_step_intercept': 0.152},
                {'max_step_attack': 0.248},
                {'target_timeout': 0.5},
                {'history_sec': 3.0},

                # 视觉接口 A（第二版）：/vision/targets (TargetArray) 过滤门限。
                {'vision_topic': '/vision/targets'},
                {'vision_max_var': 100.0},       # 米²；大于它视为位置不可信
                {'vision_min_z': -1e-3},         # 地面目标允许 z=0，1 mm 容差吸收负零
                {'vision_min_confidence': 0.0},  # [0, 1] 最低置信度门槛

                # 没收到 /strategy/cmd 前的默认模式；HOVER 最安全。
                {'default_action': 'HOVER'},

                # ---------------- P3 异常降级参数（50 Hz 换算，保持原时间窗） ----------------
                # 目标 0.5s 内正常、0.5~1.0s 外推、超过 1.0s 保持。
                {'t_extrap_max': 1.0},
                # 50Hz 下 n_enter=5 → 0.10s、n_exit=3 → ≈0.06s、
                # n_recover=8 → ≈0.16s、n_recover_step=13 → ≈0.26s。
                {'n_enter': 5},
                {'n_exit': 3},
                {'n_recover': 8},
                {'max_step_recover': 0.08},
                {'n_recover_step': 13},
                {'freq_anomaly_enabled': False},
                {'freq_anomaly_threshold': 0.5},
                {'freq_window_size': 20},
                {'hold_point_source': 'last_valid'},
                {'ego_timeout': 1.0},
                {'target_min_alt': 0.0},

                # ---------------- TRACK 重捕获引导参数 ----------------
                # ? track_lead_sec=0.5：可见期沿目标速度前向引导 0.5 s，
                # ? 视觉丢失瞬间规划点已在目标运动前方；静止或单帧目标不生效。
                # ? track_recapture_sec=5.0：需覆盖中枢 VISION_EXPIRE=2.0 s 切换窗
                # ? 并留出 3.0 s 追击裕量，超时后落回 L2 固定锚点。
                {'track_lead_sec': 0.5},
                {'track_recapture_sec': 5.0},

                # ---------------- ATTACK 末段物理撞击穿越参数 ----------------
                # ? 水平距离 <= 20.0 m 时切入穿越点 P_cmd = P_target + u * 10.0
                # ? （L >= 1.2 * 刹车距离，12.4 m/s 下约 7.85~9.61 m）。
                {'attack_pass_distance': 20.0},
                {'attack_pass_lead': 10.0},
            ],
        )
    ])
