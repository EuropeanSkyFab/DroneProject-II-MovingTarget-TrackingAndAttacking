"""ROS 2 适配层：只搬运消息、调用 P1/P2/P3，不在节点里写算法逻辑。

订阅：

- ``/vision/targets``（``vision_pkg_interfaces/msg/TargetArray``）：视觉第二版多目标数组，
  只过滤并消费 ``source=HIGH (1)`` 且敌方类别 ``class_id in {0, 1}`` 的目标；
- ``/external/target_detected``（``geometry_msgs/PoseStamped``）：视觉不新鲜时兜底；
- ``/strategy/cmd``（``std_msgs/String`` JSON）：``drone_id`` + ``action``；
- ``/drone_<id>/state``（``nav_msgs/Odometry``）：己方 ENU 位置与源时间戳。

发布：

- ``/planning/target_pose``（``std_msgs/String`` JSON）：``drone_id``、``stamp``、
  ``x``、``y``、``z``、``action``（以及有来源时附 ``source_stamp``）；``stamp`` 是严格单调递增的发布时刻，``source_stamp`` 是该帧规划所用数据（目标采样或己方状态）的源头时刻。

ROS 参数（launch 里的默认值）：

====================================  =============  ==========================================
参数                                  默认值          说明
====================================  =============  ==========================================
``drone_ids``                         drone_1..3     必须与中枢 ``swarm_config`` 一致
``publish_rate_hz``                   50.0           规划定时器频率，Hz（50 Hz 试点）
# ! 下面是节点兜底默认值；launch 使用当前运行值：
# ! 4.50 / 7.60 / 12.40 m/s、9.79 m/s²、3.009 rad/s（172.4°/s）。
# ! 速度与 50 Hz 单帧位移已按桥接档位对齐；参数来源见 README 参数表。
``v_max``                             6.0            兜底；launch 用 4.50
``v_max_intercept``                   6.0            兜底；launch 用 7.60
``v_max_attack``                      6.0            兜底；launch 用 12.40
``a_max``                             2.0            兜底；launch 用 9.79
``yaw_rate_max``                      1.5708         兜底；launch 用 3.009
``t_go_max``                          8.0            最大拦截时间，s
``max_age``                           1.0            目标采样最大年龄，s
``max_pred_age``                      0.5            预测点最大年龄，s；launch 用 0.45
``max_speed``                         15.0           目标估计速度上限，m/s
``min_distance``                      0.5            与目标最小距离，m
``d_tail``                            4.0            INTERCEPT 尾随距离，m
``min_alt``                           3.0            ATTACK 最低高度，m
``safe_alt``                          5.0            TRACK/INTERCEPT 最低高度，m
``max_alt``                           50.0           最高高度，m
``max_xy``                            1000.0         水平边界，m
``max_step``                          0.12           50 Hz 单帧最大跳变兜底，m
``max_step_track``                    0.09           50 Hz 下 TRACK 单帧最大跳变，m（4.5 m/s）
``max_step_intercept``                0.152          50 Hz 下 INTERCEPT 单帧最大跳变，m（7.6 m/s）
``max_step_attack``                   0.248          50 Hz 下 ATTACK 单帧最大跳变，m（12.4 m/s）
``track_lead_sec``                    0.5            TRACK 可见期前向引导时间，s
``track_recapture_sec``               5.0            TRACK 丢失重捕获外推上限，s
``attack_pass_distance``              20.0           ATTACK 末段穿越点启用水平距离，m
``attack_pass_lead``                  10.0           ATTACK 末段穿越点延伸距离 L，m
``target_timeout``                    0.5            视觉/外部源切换阈值，s
``vision_topic``                      /vision/targets 视觉第二版多目标话题名
``vision_max_var``                    100.0          允许的最大位置方差，m²
``vision_min_z``                      -1e-3          目标最低高度，m；1 mm 容差吸收地面负零
``vision_min_confidence``             0.0            HIGH 敌方目标最低置信度，[0, 1]
``history_sec``                       3.0            目标采样窗口，s
``default_action``                    HOVER          未收到战术指令时的模式
``t_extrap_max``                      1.0            P3 外推上限，s
``n_enter``                           5              50 Hz 下 P3 进入更差级别所需帧数（0.10 s）
``n_exit``                            3              50 Hz 下 P3 L3→L2 所需帧数（≈0.06 s）
``n_recover``                         8              50 Hz 下 P3 回 NORMAL 所需帧数（≈0.16 s）
``max_step_recover``                  0.08           50 Hz 下恢复第一帧跳变上限，m
``n_recover_step``                    13             50 Hz 下恢复期放开帧数（≈0.26 s）
``freq_anomaly_enabled``              false          是否启用丢帧率诊断
``freq_anomaly_threshold``            0.5            丢帧率阈值
``freq_window_size``                  20             丢帧率窗口
``hold_point_source``                 last_valid     L2 保持点来源
``ego_timeout``                       1.0            己方状态最大年龄，s
``target_min_alt``                    0.0            目标输入最低高度，m
====================================  =============  ==========================================
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite
from typing import Dict, Optional

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String
from vision_pkg_interfaces.msg import TargetArray

from algorithm_pkg.adapter_core import (
    DroneRuntime,
    TargetBuffer,
    VisionTargetFeed,
    choose_target,
    level_transition,
    payload,
    plan_drone,
    should_publish,
)
from algorithm_pkg.plan_params import PlanParams
from algorithm_pkg.plan_types import (
    DEPRECATED_REPLACEMENTS,
    PLAN_ACTIONS,
    mode_after_command,
)
from algorithm_pkg.validators import CmdCode, validate_cmd
from algorithm_pkg.vision_gate import VisionTargetCandidate


@dataclass(frozen=True)
class StateSnapshot:
    """一帧己方状态。

    Attributes:
        position: ENU 位置，米。
        stamp: 状态源时间戳，秒；无 header.stamp 时用接收时刻。
        received_at: 本地接收时刻，秒；仅用于日志排查。
        velocity: ENU 速度，米/秒；取接口 E 的 ``twist.linear``。
            含非有限值时置 None。速度接近 0 时仍保留原值，
            由 P1 用 ``_MIN_TURN_SPEED`` 判断“没有可信朝向”后跳过判定。
    """

    position: tuple[float, float, float]
    stamp: float
    received_at: float
    velocity: Optional[tuple[float, float, float]] = None


class AlgorithmNode(Node):
    """规划适配节点：订阅 A/B/D/E，发布 C。"""

    def __init__(self) -> None:
        super().__init__("algorithm_node")

        self._drone_ids = [
            str(item) for item in self.declare_parameter(
                "drone_ids",
                ["drone_1", "drone_2", "drone_3"],
            ).value
        ]
        self._publish_rate_hz = float(
            self.declare_parameter("publish_rate_hz", 50.0).value
        )
        self._max_age = float(self.declare_parameter("max_age", 1.0).value)
        self._max_speed = float(self.declare_parameter("max_speed", 15.0).value)
        self._target_timeout = float(
            self.declare_parameter("target_timeout", 0.5).value
        )
        self._history_sec = float(
            self.declare_parameter("history_sec", 3.0).value
        )
        self._default_action = str(
            self.declare_parameter("default_action", "HOVER").value
        ).strip().upper()

        # 视觉第二版接口 A：/vision/targets (vision_pkg_interfaces/TargetArray)。
        self._vision_topic = str(
            self.declare_parameter("vision_topic", "/vision/targets").value
        )
        self._vision_max_var = float(
            self.declare_parameter("vision_max_var", 100.0).value
        )
        self._vision_min_z = float(
            self.declare_parameter("vision_min_z", -1e-3).value
        )
        self._vision_min_confidence = float(
            self.declare_parameter("vision_min_confidence", 0.0).value
        )

        # ! max_step 默认 0.12 = 50 Hz 等效（原 20 Hz 0.30 ÷ 2.5）。
        # ! 0 仍保留为“不限幅”的兼容入口；联调/交付不要用 0。
        max_step_value = float(self.declare_parameter("max_step", 0.12).value)
        max_step = max_step_value if max_step_value > 0.0 else None

        # 按动作分档的 50 Hz 单帧位移上限；0 仍表示不限幅。
        # TRACK 与桥接常规档 4.5 m/s（0.09 × 50 Hz）对齐。
        step_track = float(
            self.declare_parameter("max_step_track", 0.09).value
        )
        step_intercept = float(
            self.declare_parameter("max_step_intercept", 0.152).value
        )
        step_attack = float(
            self.declare_parameter("max_step_attack", 0.248).value
        )
        max_step_track = step_track if step_track > 0.0 else None
        max_step_intercept = step_intercept if step_intercept > 0.0 else None
        max_step_attack = step_attack if step_attack > 0.0 else None

        # ! launch 会覆盖成当前实测口径（4.50/7.60/12.40、9.79、172.4°/s）；
        # ! 这里沿用 PlanParams 宪章兜底值，避免未加载 launch 时隐式改变纯函数默认值。
        self._params = PlanParams(
            v_max=float(self.declare_parameter("v_max", 6.0).value),
            v_max_intercept=float(
                self.declare_parameter("v_max_intercept", 6.0).value
            ),
            v_max_attack=float(
                self.declare_parameter("v_max_attack", 6.0).value
            ),
            a_max=float(self.declare_parameter("a_max", 2.0).value),
            yaw_rate_max=float(
                self.declare_parameter("yaw_rate_max", 1.5707963267948966).value
            ),
            t_go_max=float(self.declare_parameter("t_go_max", 8.0).value),
            min_distance=float(
                self.declare_parameter("min_distance", 0.5).value
            ),
            d_tail=float(self.declare_parameter("d_tail", 4.0).value),
            min_alt=float(self.declare_parameter("min_alt", 3.0).value),
            safe_alt=float(self.declare_parameter("safe_alt", 5.0).value),
            max_alt=float(self.declare_parameter("max_alt", 50.0).value),
            max_xy=float(self.declare_parameter("max_xy", 1000.0).value),
            max_step=max_step,
            max_step_track=max_step_track,
            max_step_intercept=max_step_intercept,
            max_step_attack=max_step_attack,
            max_pred_age=float(
                self.declare_parameter("max_pred_age", 0.5).value
            ),
            t_extrap_max=float(
                self.declare_parameter("t_extrap_max", 1.0).value
            ),
            n_enter=int(self.declare_parameter("n_enter", 5).value),
            n_exit=int(self.declare_parameter("n_exit", 3).value),
            n_recover=int(self.declare_parameter("n_recover", 8).value),
            max_step_recover=float(
                self.declare_parameter("max_step_recover", 0.08).value
            ),
            n_recover_step=int(
                self.declare_parameter("n_recover_step", 13).value
            ),
            freq_anomaly_enabled=bool(
                self.declare_parameter("freq_anomaly_enabled", False).value
            ),
            freq_anomaly_threshold=float(
                self.declare_parameter("freq_anomaly_threshold", 0.5).value
            ),
            freq_window_size=int(
                self.declare_parameter("freq_window_size", 20).value
            ),
            hold_point_source=str(
                self.declare_parameter("hold_point_source", "last_valid").value
            ),
            ego_timeout=float(
                self.declare_parameter("ego_timeout", 1.0).value
            ),
            target_min_alt=float(
                self.declare_parameter("target_min_alt", 0.0).value
            ),
            track_lead_sec=float(
                self.declare_parameter("track_lead_sec", 0.5).value
            ),
            track_recapture_sec=float(
                self.declare_parameter("track_recapture_sec", 5.0).value
            ),
            attack_pass_distance=float(
                self.declare_parameter("attack_pass_distance", 20.0).value
            ),
            attack_pass_lead=float(
                self.declare_parameter("attack_pass_lead", 10.0).value
            ),
        )

        self._vision = TargetBuffer(history_sec=self._history_sec)
        self._vision_feed = VisionTargetFeed(
            buffer=self._vision,
            max_var=self._vision_max_var,
            min_z=self._vision_min_z,
            max_z=self._params.max_alt,
            min_confidence=self._vision_min_confidence,
        )
        self._external = TargetBuffer(history_sec=self._history_sec)
        self._states: Dict[str, StateSnapshot] = {}
        self._modes: Dict[str, str] = {
            drone_id: self._default_action for drone_id in self._drone_ids
        }
        self._runtimes: Dict[str, DroneRuntime] = {
            drone_id: DroneRuntime.create(self._params)
            for drone_id in self._drone_ids
        }
        self._plan_pubs: Dict[str, object] = {}

        self.create_subscription(
            TargetArray,
            self._vision_topic,
            self._on_vision_targets,
            10,
        )
        self.create_subscription(
            PoseStamped,
            "/external/target_detected",
            self._on_external,
            10,
        )
        self.create_subscription(
            String,
            "/strategy/cmd",
            self._on_strategy,
            10,
        )

        for drone_id in self._drone_ids:
            self.create_subscription(
                Odometry,
                f"/{drone_id}/state",
                lambda msg, drone_id=drone_id: self._on_state(drone_id, msg),
                10,
            )
            self._plan_pubs[drone_id] = self.create_publisher(
                String,
                "/planning/target_pose",
                10,
            )

        self.create_timer(1.0 / self._publish_rate_hz, self._tick)

        self.get_logger().info(
            "algorithm_node 已启动：drone_ids=%s, max_step=%s, rate=%.1fHz"
            % (self._drone_ids, self._params.max_step, self._publish_rate_hz)
        )

    # ------------------------------------------------------------------
    # 订阅回调：只做消息→纯 Python 输入的搬运
    # ------------------------------------------------------------------
    def _on_vision_targets(self, msg: TargetArray) -> None:
        """接收 ``/vision/targets`` 多目标数组；仅消费高精确认的敌方目标。"""
        now = self._now()
        candidates = [
            VisionTargetCandidate(
                target_id=int(item.id),
                class_id=int(item.class_id),
                source=int(item.source),
                position=(
                    float(item.position.x),
                    float(item.position.y),
                    float(item.position.z),
                ),
                velocity=(
                    float(item.velocity.x),
                    float(item.velocity.y),
                    float(item.velocity.z),
                ),
                covariance=item.covariance,
                confidence=float(item.confidence),
                stamp=self._time_to_sec(item.stamp),
            )
            for item in msg.targets
        ]
        selected, problem, reject_counts = self._vision_feed.ingest(
            candidates, now
        )
        self._vision = self._vision_feed.buffer

        if selected is None:
            anomaly_reasons = {
                key: count
                for key, count in reject_counts.items()
                if key not in ("not_high_source", "own_uav_ignored", "not_enemy")
            }
            if anomaly_reasons:
                self.get_logger().warn(
                    f"丢弃视觉目标候选：{anomaly_reasons}",
                    throttle_duration_sec=1.0,
                )
            return

        if problem is not None:
            self.get_logger().warn(
                f"丢弃视觉目标帧：{problem} (id={selected.target_id})",
                throttle_duration_sec=1.0,
            )

    def _on_external(self, msg: PoseStamped) -> None:
        """接收外部引导目标；规则与视觉一致。"""
        now = self._now()
        point = (
            float(msg.pose.position.x),
            float(msg.pose.position.y),
            float(msg.pose.position.z),
        )
        problem = self._external.offer(self._stamp_of(msg), point, now)
        if problem is not None:
            self.get_logger().warn(
                f"丢弃外部目标帧：{problem}",
                throttle_duration_sec=1.0,
            )

    def _on_state(self, drone_id: str, msg: Odometry) -> None:
        """接收己方状态。

        # ! 不在回调里拒绝“时间戳倒退”的状态：把原始 stamp 交给 P3 的
        # ! validate_ego 分类，才能走 P3 的 frame_discarded_time_reversed
        # ! 分支，并保证该帧不参与降级计数（P3 降级策略 §3）。
        # ! 只有 stamp 缺失（0）时才退回接收时刻，否则 E/F 回灌的旧帧
        # ! 会把己方状态一直“保活”。
        """
        now = self._now()
        stamp = self._stamp_of(msg)
        if stamp <= 0.0:
            stamp = now
            self.get_logger().warn(
                f"{drone_id} 的 state 没有 header.stamp，改用接收时刻判新鲜",
                throttle_duration_sec=5.0,
            )
        position = msg.pose.pose.position
        self._states[drone_id] = StateSnapshot(
            position=(
                float(position.x),
                float(position.y),
                float(position.z),
            ),
            stamp=stamp,
            received_at=now,
            velocity=self._velocity_of(msg),
        )

    @staticmethod
    def _velocity_of(msg: Odometry) -> Optional[tuple[float, float, float]]:
        """从接口 E 取 ENU 速度；含 NaN/Inf 时返回 None。

        桥接已按 ``ned_to_enu_vel`` 转成 ENU，单位米/秒，不需要再换坐标。
        速度接近 0 时不在这里拦截，交给 P1 的 ``_MIN_TURN_SPEED``。
        """
        linear = msg.twist.twist.linear
        velocity = (float(linear.x), float(linear.y), float(linear.z))
        if not all(isfinite(component) for component in velocity):
            return None
        return velocity

    def _on_strategy(self, msg: String) -> None:
        """接收课题三战术指令；非法 JSON/未知或已废弃动作一律拒绝，不改当前模式。"""
        status = validate_cmd(msg.data)
        if status.code is not CmdCode.FRESH:
            replacement = DEPRECATED_REPLACEMENTS.get(status.action)
            if (
                status.reason == "cmd_deprecated_action"
                and replacement is not None
            ):
                self.get_logger().warn(
                    f"拒绝执行 {status.drone_id} 的 {status.action}（已废弃），"
                    f"请改用 {replacement}",
                    throttle_duration_sec=2.0,
                )
            else:
                self.get_logger().warn(
                    f"忽略非法指令：{status.reason}",
                    throttle_duration_sec=2.0,
                )
            return

        drone_id = status.drone_id
        if drone_id not in self._modes:
            self.get_logger().warn(
                f"忽略未知无人机的指令：{drone_id}",
                throttle_duration_sec=2.0,
            )
            return

        previous = self._modes[drone_id]
        new_mode = mode_after_command(previous, status.action)
        if new_mode == previous and status.action != new_mode:
            self.get_logger().warn(
                f"{drone_id} 收到 {status.action}（未定动作，暂无实现），"
                f"保持当前模式 {previous}",
                throttle_duration_sec=2.0,
            )
            return
        self._modes[drone_id] = new_mode
        self.get_logger().info(
            f"{drone_id} 模式切换：{previous}->{new_mode}"
        )

    # ------------------------------------------------------------------
    # 定时器：一帧规划
    # ------------------------------------------------------------------
    def _tick(self) -> None:
        """对所有飞机各跑一帧 P3，按需发布接口 C。"""
        now = self._now()
        target = choose_target(
            self._vision,
            self._external,
            now,
            self._target_timeout,
            self._max_age,
            self._max_speed,
        )
        if target is None and any(
            action in PLAN_ACTIONS for action in self._modes.values()
        ):
            self.get_logger().warn(
                "没有可用目标：视觉/外部都没有有效采样",
                throttle_duration_sec=2.0,
            )

        for drone_id in self._drone_ids:
            action = self._modes.get(drone_id, self._default_action)
            snapshot = self._states.get(drone_id)
            own = snapshot.position if snapshot is not None else None
            ego_stamp = snapshot.stamp if snapshot is not None else None

            runtime = self._runtimes[drone_id]
            result = plan_drone(
                runtime,
                action,
                own,
                target,
                ego_stamp,
                now,
                self._params,
                ego_velocity=snapshot.velocity if snapshot is not None else None,
            )

            # ! 中枢动作（TAKEOFF/HOVER/RETURN/PATROL）由 P3 透传，
            # ! 不驱动 FSM；它们的 level 固定 NORMAL，不能拿来做级别变化
            # ! 日志，否则会误报“HOLDING->NORMAL”。
            if action in PLAN_ACTIONS:
                transition = level_transition(runtime.last_level, result)
                if transition is not None:
                    self.get_logger().info(
                        f"{drone_id} 降级级别变化：{transition}",
                        # ! 级别变化本身很少，但恢复期可能 0.15s 内两级；
                        # ! 1.0s 节流会吞掉 HOLDING->NORMAL，用 0.1s。
                        throttle_duration_sec=0.1,
                    )
                runtime.last_level = result.level

            if not should_publish(result):
                # 中枢动作（TAKEOFF/HOVER/RETURN/PATROL）本来就不发点，不刷日志。
                if action in PLAN_ACTIONS:
                    self.get_logger().warn(
                        f"{drone_id} 本帧不发点：level={result.level} "
                        f"reason={result.reason}",
                        throttle_duration_sec=1.0,
                    )
                continue

            if result.guard_notes:
                self.get_logger().debug(
                    f"{drone_id} 护栏裁剪：{'; '.join(result.guard_notes)}",
                    throttle_duration_sec=5.0,
                )

            self._publish_plan(drone_id, now, result)

    def _publish_plan(self, drone_id: str, now: float, result) -> None:
        """发布接口 C；``stamp`` 用发布时刻，``source_stamp`` 用数据源头时刻。"""
        data = payload(drone_id, now, result)
        self._plan_pubs[drone_id].publish(
            String(data=json.dumps(data, ensure_ascii=False))
        )

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    @staticmethod
    def _time_to_sec(stamp_msg) -> float:
        """把 ROS ``builtin_interfaces/Time`` 转成秒。"""
        return float(stamp_msg.sec) + float(stamp_msg.nanosec) * 1e-9

    @classmethod
    def _stamp_of(cls, msg) -> float:
        """把 ROS 消息头时间戳转成秒。"""
        return cls._time_to_sec(msg.header.stamp)

    def _now(self) -> float:
        """当前 ROS 时钟，秒。"""
        return self.get_clock().now().nanoseconds * 1e-9


def main(args: Optional[list[str]] = None) -> None:
    """节点入口。"""
    rclpy.init(args=args)
    node = AlgorithmNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
