# -*- coding: utf-8 -*-
"""
px4_bridge_node.py —— 课题二飞控调试与 PX4 uXRCE-DDS 高阶桥接主节点

严格遵守《课题二内部接口规范 V3.0》与《中枢节点接口协议》：
  【订阅中枢输出】
    - /{drone_id}/fmu/in/trajectory_setpoint  (geometry_msgs/PoseStamped, 全局 ENU)
    - /{drone_id}/action                      (std_msgs/String, 动作标签限幅)
    - /{drone_id}/heartbeat                   (std_msgs/Empty, 中枢心跳看门狗)
    - /{drone_id}/fmu/in/gimbal_setpoint      (vision_pkg_interfaces/GimbalSetpoint, ENU 视线)
  【订阅 PX4 uXRCE-DDS 状态】
    - {px4_ns}/fmu/out/vehicle_local_position (px4_msgs/VehicleLocalPosition)
    - {px4_ns}/fmu/out/vehicle_attitude       (px4_msgs/VehicleAttitude)
    - {px4_ns}/fmu/out/vehicle_odometry       (px4_msgs/VehicleOdometry)
    - {px4_ns}/fmu/out/vehicle_status         (px4_msgs/VehicleStatus)
    - {px4_ns}/fmu/out/battery_status         (px4_msgs/BatteryStatus)
    - {px4_ns}/fmu/out/vehicle_command_ack    (px4_msgs/VehicleCommandAck)
    - {px4_ns}/fmu/out/failsafe_flags         (px4_msgs/FailsafeFlags)
    - {px4_ns}/fmu/out/estimator_status_flags (px4_msgs/EstimatorStatusFlags)
  【发布】
    - /{drone_id}/state                       (nav_msgs/Odometry, 全局 ENU + FLU 四元数)
    - /{drone_id}/fmu/out/battery_raw         (sensor_msgs/BatteryState, 6S 真实电量)
    - /{drone_id}/fmu/out/fc_status           (diagnostic_msgs/DiagnosticStatus, PX4 健康诊断)
    - {px4_ns}/fmu/in/offboard_control_mode       (px4_msgs/OffboardControlMode, 位置/姿态切换)
    - {px4_ns}/fmu/in/trajectory_setpoint         (px4_msgs/TrajectorySetpoint, NED 位置速度前馈)
    - {px4_ns}/fmu/in/vehicle_attitude_setpoint   (px4_msgs/VehicleAttitudeSetpoint, 黑鸟气动 SO(3) 姿态+推力)
    - {px4_ns}/fmu/in/vehicle_command             (px4_msgs/VehicleCommand, 含云台指令)
"""

import copy
import math
import time
from typing import Optional

from diagnostic_msgs.msg import DiagnosticStatus, KeyValue
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from px4_msgs.msg import (
    BatteryStatus,
    EstimatorStatusFlags,
    FailsafeFlags,
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleAttitude,
    VehicleAttitudeSetpoint,
    VehicleCommand,
    VehicleCommandAck,
    VehicleLocalPosition,
    VehicleOdometry,
    VehicleStatus,
)
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import BatteryState
from std_msgs.msg import Empty, String
try:
    from vision_pkg_interfaces.msg import GimbalSetpoint
except ImportError:  # pragma: no cover
    GimbalSetpoint = None

from flight_ctrl_pkg.coord_utils import (
    angvel_px4_hover_frd_to_fuselage_flu,
    compute_blackbird_gimbal_joints,
    compute_blackbird_so3_command,
    compute_gimbal_pitch_ned,
    enu_los_to_ned_pitch_yaw,
    compute_shadow_ff_accel,
    compute_yawspeed_ned,
    enu_to_ned_pos,
    ned_to_enu_pos,
    ned_to_enu_vel,
    quat_frd_ned_to_flu_enu,
    quat_px4_hover_to_fuselage_flu_enu,
    regulate_regular_horizontal,
    slew_yaw_ned,
    versioned_px4_topic,
    yaw_ned_to_enu,
)


_REF_STEP_HZ = 20.0
_GIMBAL_FLAGS_WORLD_LOCK = 4.0 + 8.0 + 16.0  # ROLL_LOCK | PITCH_LOCK | YAW_LOCK
_GIMBAL_FLAGS_HORIZON_LOCK = 4.0 + 8.0       # ROLL_LOCK | PITCH_LOCK (body-relative yaw)
_VALID_ACTIONS = frozenset({
    'TAKEOFF',
    'HOVER',
    'RETURN',
    'TRACK',
    'INTERCEPT',
    'ATTACK',
    'PATROL',
})


class Px4BridgeNode(Node):
    """基于 uXRCE-DDS 的 PX4 多机高机动飞控桥接节点。"""

    def __init__(self) -> None:
        super().__init__('px4_bridge_node')

        # -------------------- 参数声明 --------------------
        self.declare_parameter('drone_id', 'drone_1')
        self.declare_parameter('px4_ns', '')
        self.declare_parameter('target_system_id', 1)
        self.declare_parameter('offset_x', 0.0)
        self.declare_parameter('offset_y', 0.0)
        self.declare_parameter('control_hz', 100.0)
        self.declare_parameter('vehicle_profile', 'blackbird')
        self.declare_parameter('gz_world', 'moving_target_arena')
        self.declare_parameter('gz_model', '')
        # 保留 max_step_* 为 20Hz 等效参考步长，对应常规 30 / INTERCEPT 100 / ATTACK 200 m/s
        self.declare_parameter('max_step_default', 1.5)
        self.declare_parameter('max_step_intercept', 5.0)
        self.declare_parameter('max_step_attack', 10.0)
        self.declare_parameter('heartbeat_timeout', 1.5)
        self.declare_parameter('high_speed_heartbeat_timeout', 0.5)
        self.declare_parameter('high_speed_threshold_mps', 100.0)
        self.declare_parameter('failsafe_decel_handoff_speed_mps', 18.0)
        self.declare_parameter('aero_takeoff_handoff_alt_m', 1.5)
        self.declare_parameter('target_fresh_timeout', 2.0)
        self.declare_parameter('target_max_vel_hor', 220.0)
        self.declare_parameter('target_max_vel_vert', 35.0)
        self.declare_parameter('target_max_jump_m', 40.0)
        self.declare_parameter('land_d_threshold', -0.25)
        self.declare_parameter('prestream_ticks', 25)
        self.declare_parameter('align_yaw', True)
        self.declare_parameter('enable_gimbal_cmd', True)
        self.declare_parameter('require_gimbal_msg', False)
        self.declare_parameter('gimbal_timeout_s', 1.0)
        self.declare_parameter('gimbal_min_pitch_deg', -52.0)
        self.declare_parameter('gimbal_max_pitch_deg', 15.0)
        self.declare_parameter('min_track_alt', 0.0)
        self.declare_parameter('target_ref_alt', 5.5)
        self.declare_parameter('use_vel_feedforward', True)
        self.declare_parameter('use_acc_feedforward', True)
        self.declare_parameter('max_yaw_rate_deg', 240.0)

        p = self.get_parameter
        self.drone_id: str = p('drone_id').value
        raw_ns: str = str(p('px4_ns').value).strip().strip('/')
        self.px4_prefix: str = f'/{raw_ns}' if raw_ns else ''
        self.target_system_id: int = int(p('target_system_id').value)
        self.offset_x: float = float(p('offset_x').value)
        self.offset_y: float = float(p('offset_y').value)
        self.control_hz: float = max(float(p('control_hz').value), 10.0)
        self.dt: float = 1.0 / self.control_hz
        self.vehicle_profile: str = str(p('vehicle_profile').value).strip().lower() or 'blackbird'
        self.gz_world: str = str(p('gz_world').value).strip()
        self.gz_model: str = str(p('gz_model').value).strip()
        self.max_step_default: float = float(p('max_step_default').value)
        self.max_step_intercept: float = float(p('max_step_intercept').value)
        self.max_step_attack: float = float(p('max_step_attack').value)
        self.heartbeat_timeout: float = float(p('heartbeat_timeout').value)
        self.high_speed_heartbeat_timeout: float = float(p('high_speed_heartbeat_timeout').value)
        self.high_speed_threshold_mps: float = float(p('high_speed_threshold_mps').value)
        self.failsafe_decel_handoff_speed_mps: float = float(p('failsafe_decel_handoff_speed_mps').value)
        self.aero_takeoff_handoff_alt_m: float = float(p('aero_takeoff_handoff_alt_m').value)
        self.target_fresh_timeout: float = float(p('target_fresh_timeout').value)
        self.target_max_vel_hor: float = max(5.0, float(p('target_max_vel_hor').value))
        self.target_max_vel_vert: float = max(2.5, float(p('target_max_vel_vert').value))
        self.target_max_jump_m: float = max(1.8, float(p('target_max_jump_m').value))
        self.land_d_threshold: float = float(p('land_d_threshold').value)
        self.prestream_ticks: int = int(p('prestream_ticks').value)
        self.align_yaw: bool = bool(p('align_yaw').value)
        self.enable_gimbal_cmd: bool = bool(p('enable_gimbal_cmd').value)
        self.require_gimbal_msg: bool = bool(p('require_gimbal_msg').value)
        self.gimbal_timeout_s: float = max(float(p('gimbal_timeout_s').value), 0.1)
        self.gimbal_min_pitch_deg: float = float(p('gimbal_min_pitch_deg').value)
        self.gimbal_max_pitch_deg: float = max(self.gimbal_min_pitch_deg, float(p('gimbal_max_pitch_deg').value))
        self.min_track_alt: float = float(p('min_track_alt').value)
        self.target_ref_alt: float = float(p('target_ref_alt').value)
        self.use_vel_feedforward: bool = bool(p('use_vel_feedforward').value)
        self.use_acc_feedforward: bool = bool(p('use_acc_feedforward').value)
        self.max_yaw_rate_rad: float = math.radians(max(float(p('max_yaw_rate_deg').value), 10.0))
        self.add_on_set_parameters_callback(self._on_params_changed)

        # -------------------- PX4 DDS QoS --------------------
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # -------------------- 订阅中枢接口 --------------------
        self.create_subscription(
            PoseStamped,
            f'/{self.drone_id}/fmu/in/trajectory_setpoint',
            self._target_callback,
            10,
        )
        self.create_subscription(
            String,
            f'/{self.drone_id}/action',
            self._action_callback,
            10,
        )
        self.create_subscription(
            Empty,
            f'/{self.drone_id}/heartbeat',
            self._heartbeat_callback,
            10,
        )
        self.gimbal_sub = None
        if GimbalSetpoint is None:
            warn_msg = f'[{self.drone_id}] 未找到 vision_pkg_interfaces/msg/GimbalSetpoint，已禁用云台设定点订阅'
            if self.require_gimbal_msg:
                self.get_logger().error(warn_msg)
                raise ImportError(warn_msg)
            if self.enable_gimbal_cmd:
                self.get_logger().warn(warn_msg)
        else:
            self.gimbal_sub = self.create_subscription(
                GimbalSetpoint,
                f'/{self.drone_id}/fmu/in/gimbal_setpoint',
                self._gimbal_callback,
                10,
            )

        # -------------------- 订阅 PX4 状态与诊断话题 --------------------
        self.create_subscription(
            VehicleLocalPosition,
            versioned_px4_topic(self.px4_prefix, '/fmu/out/vehicle_local_position', VehicleLocalPosition),
            self._local_pos_callback,
            px4_qos,
        )
        self.create_subscription(
            VehicleAttitude,
            versioned_px4_topic(self.px4_prefix, '/fmu/out/vehicle_attitude', VehicleAttitude),
            self._attitude_callback,
            px4_qos,
        )
        self.create_subscription(
            VehicleOdometry,
            versioned_px4_topic(self.px4_prefix, '/fmu/out/vehicle_odometry', VehicleOdometry),
            self._odometry_callback,
            px4_qos,
        )
        self.create_subscription(
            VehicleStatus,
            versioned_px4_topic(self.px4_prefix, '/fmu/out/vehicle_status', VehicleStatus),
            self._status_callback,
            px4_qos,
        )
        self.create_subscription(
            BatteryStatus,
            versioned_px4_topic(self.px4_prefix, '/fmu/out/battery_status', BatteryStatus),
            self._battery_callback,
            px4_qos,
        )
        self.create_subscription(
            VehicleCommandAck,
            versioned_px4_topic(self.px4_prefix, '/fmu/out/vehicle_command_ack', VehicleCommandAck),
            self._command_ack_callback,
            px4_qos,
        )
        self.create_subscription(
            FailsafeFlags,
            versioned_px4_topic(self.px4_prefix, '/fmu/out/failsafe_flags', FailsafeFlags),
            self._failsafe_flags_callback,
            px4_qos,
        )
        self.create_subscription(
            EstimatorStatusFlags,
            versioned_px4_topic(self.px4_prefix, '/fmu/out/estimator_status_flags', EstimatorStatusFlags),
            self._estimator_flags_callback,
            px4_qos,
        )

        # -------------------- 发布器 --------------------
        self.state_pub = self.create_publisher(Odometry, f'/{self.drone_id}/state', 10)
        self.battery_pub = self.create_publisher(
            BatteryState, f'/{self.drone_id}/fmu/out/battery_raw', 10
        )
        self.fc_status_pub = self.create_publisher(
            DiagnosticStatus, f'/{self.drone_id}/fmu/out/fc_status', 10
        )

        self.offboard_mode_pub = self.create_publisher(
            OffboardControlMode,
            versioned_px4_topic(self.px4_prefix, '/fmu/in/offboard_control_mode', OffboardControlMode),
            px4_qos,
        )
        self.traj_pub = self.create_publisher(
            TrajectorySetpoint,
            versioned_px4_topic(self.px4_prefix, '/fmu/in/trajectory_setpoint', TrajectorySetpoint),
            px4_qos,
        )
        self.att_sp_pub = self.create_publisher(
            VehicleAttitudeSetpoint,
            versioned_px4_topic(self.px4_prefix, '/fmu/in/vehicle_attitude_setpoint', VehicleAttitudeSetpoint),
            px4_qos,
        )
        self.cmd_pub = self.create_publisher(
            VehicleCommand,
            versioned_px4_topic(self.px4_prefix, '/fmu/in/vehicle_command', VehicleCommand),
            px4_qos,
        )

        # -------------------- 运行时状态 --------------------
        self.local_pos: Optional[VehicleLocalPosition] = None
        self.attitude: Optional[VehicleAttitude] = None
        self.px4_odom: Optional[VehicleOdometry] = None
        self.vehicle_status: Optional[VehicleStatus] = None
        self.failsafe_flags: Optional[FailsafeFlags] = None
        self.estimator_flags: Optional[EstimatorStatusFlags] = None

        self.latest_target: Optional[PoseStamped] = None
        self.last_target_time: float = 0.0
        self.prev_tgt_ned: Optional[tuple] = None
        self.prev_tgt_time: float = 0.0
        self.tgt_vel_ned: tuple = (0.0, 0.0, 0.0)
        self.prev_vel_cmd_ned: tuple = (0.0, 0.0, 0.0)
        self.prev_acc_cmd_ned: tuple = (0.0, 0.0, 0.0)
        self._reg_vel_ned_xy: tuple = (0.0, 0.0)
        self._blackbird_flare_latched: bool = False

        self.current_action: str = 'HOVER'
        self.last_heartbeat_time: float = 0.0
        self.last_gimbal_recv_time: float = 0.0
        self.last_gimbal_sent_time: float = 0.0
        self.last_gimbal_cfg_try: float = 0.0
        self.gimbal_configured: bool = False
        self.gimbal_target_yaw_ned: Optional[float] = None
        self.gimbal_target_pitch_rad: float = -0.35
        self.land_brake_start: Optional[float] = None
        self.last_diag_pub_time: float = 0.0
        self._vz_int: float = 0.0
        self._gz_gimbal_node = None
        self._gz_gimbal_pubs = None
        self._gz_gimbal_init_failed: bool = False

        # 状态机: GROUND -> ARMING -> AIRBORNE -> (FAILSAFE_DECEL -> FAILSAFE_RTL) -> LANDING -> GROUND
        self.flight_phase: str = 'GROUND'
        self.arm_tick_count: int = 0
        self.last_cmd_retry_time: float = 0.0
        self._terminal_enter_time: float = 0.0

        # 局部 NED 真实位置与影子平滑位置
        self.real_n: float = 0.0
        self.real_e: float = 0.0
        self.real_d: float = 0.0
        self.home_d_offset: Optional[float] = None
        self.shadow_n: float = 0.0
        self.shadow_e: float = 0.0
        self.shadow_d: float = 0.0
        self.desired_yaw_ned: float = 0.0

        self.timer = self.create_timer(self.dt, self._control_loop)
        self.get_logger().info(
            f'[{self.drone_id}] uXRCE-DDS 高阶桥接已启动({self.control_hz:.0f}Hz, profile={self.vehicle_profile}): '
            f'px4_ns="{self.px4_prefix or "/"}", sys_id={self.target_system_id}, '
            f'gimbal={self.enable_gimbal_cmd}, acc_ff={self.use_acc_feedforward}'
        )

    # -------------------- 内部时间戳工具 --------------------
    def _px4_timestamp_us(self) -> int:
        return int(self.get_clock().now().nanoseconds / 1000)

    def _on_params_changed(self, params) -> SetParametersResult:
        for param in params:
            if param.name == 'min_track_alt':
                if isinstance(param.value, bool):
                    return SetParametersResult(successful=False, reason='min_track_alt 必须为数值')
                try:
                    val = float(param.value)
                except (TypeError, ValueError):
                    return SetParametersResult(successful=False, reason='min_track_alt 必须为数值')
                if not math.isfinite(val) or val < 0.0:
                    return SetParametersResult(
                        successful=False, reason='min_track_alt 必须为非负有限数值'
                    )
                self.min_track_alt = val
        return SetParametersResult(successful=True)

    # -------------------- 中枢输入回调 --------------------
    def _target_callback(self, msg: PoseStamped) -> None:
        tx = float(msg.pose.position.x)
        ty = float(msg.pose.position.y)
        tz = float(msg.pose.position.z)
        if not (math.isfinite(tx) and math.isfinite(ty) and math.isfinite(tz)):
            self.get_logger().warn(
                f'[{self.drone_id}] 收到非有限期望坐标，已忽略',
                throttle_duration_sec=1.0,
            )
            return
        now = time.time()
        self.latest_target = copy.deepcopy(msg)
        self.last_target_time = now
        tn, te, td = enu_to_ned_pos(tx, ty, tz, self.offset_x, self.offset_y)
        if self.prev_tgt_ned is not None:
            dt = now - self.prev_tgt_time
            jump = math.sqrt(
                (tn - self.prev_tgt_ned[0]) ** 2
                + (te - self.prev_tgt_ned[1]) ** 2
                + (td - self.prev_tgt_ned[2]) ** 2
            )
            if 0.02 <= dt <= 0.5 and jump < self.target_max_jump_m:
                vx = (tn - self.prev_tgt_ned[0]) / dt
                vy = (te - self.prev_tgt_ned[1]) / dt
                vz = (td - self.prev_tgt_ned[2]) / dt
                a = 0.35
                nvx = (1.0 - a) * self.tgt_vel_ned[0] + a * vx
                nvy = (1.0 - a) * self.tgt_vel_ned[1] + a * vy
                nvz = (1.0 - a) * self.tgt_vel_ned[2] + a * vz
                h = math.hypot(nvx, nvy)
                if h > self.target_max_vel_hor:
                    nvx *= self.target_max_vel_hor / h
                    nvy *= self.target_max_vel_hor / h
                nvz = max(-self.target_max_vel_vert, min(self.target_max_vel_vert, nvz))
                self.tgt_vel_ned = (nvx, nvy, nvz)
            elif dt > 0.5 or jump >= self.target_max_jump_m:
                self.tgt_vel_ned = (0.0, 0.0, 0.0)
        self.prev_tgt_ned = (tn, te, td)
        self.prev_tgt_time = now

    def _action_callback(self, msg: String) -> None:
        action = msg.data
        if action not in _VALID_ACTIONS:
            self.get_logger().warn(
                f'[{self.drone_id}] 收到未知动作 {action!r}，已忽略并保持当前动作 {self.current_action!r}',
                throttle_duration_sec=1.0,
            )
            return
        if action != self.current_action:
            prev_action = self.current_action
            self.current_action = action
            self.tgt_vel_ned = (0.0, 0.0, 0.0)
            self.prev_acc_cmd_ned = (0.0, 0.0, 0.0)
            if prev_action in ('ATTACK', 'INTERCEPT') and action not in ('ATTACK', 'INTERCEPT'):
                self.shadow_n = self.real_n
                self.shadow_e = self.real_e
                if self.local_pos is not None:
                    rvn_raw, rve_raw = float(self.local_pos.vx), float(self.local_pos.vy)
                    rvn = rvn_raw if math.isfinite(rvn_raw) else 0.0
                    rve = rve_raw if math.isfinite(rve_raw) else 0.0
                    r_spd = math.hypot(rvn, rve)
                    v_cap = self.max_step_default * _REF_STEP_HZ * 0.975
                    if r_spd > v_cap and r_spd > 1e-9:
                        sc = v_cap / r_spd
                        self._reg_vel_ned_xy = (rvn * sc, rve * sc)
                    else:
                        self._reg_vel_ned_xy = (rvn, rve)
                else:
                    self._reg_vel_ned_xy = (0.0, 0.0)
            self.get_logger().info(f'[{self.drone_id}] 动作切换 -> {self.current_action}')

    def _heartbeat_callback(self, _msg: Empty) -> None:
        self.last_heartbeat_time = time.time()

    def _gimbal_callback(self, msg) -> None:
        az = float(msg.azimuth)
        el = float(msg.elevation)
        if not (math.isfinite(az) and math.isfinite(el)):
            self.get_logger().warn(
                f'[{self.drone_id}] 收到非有限云台视线指令，已忽略',
                throttle_duration_sec=1.0,
            )
            return
        self.gimbal_target_az_enu = az
        self.gimbal_target_el_enu = max(-math.pi / 2.0 + 1e-3, min(math.pi / 2.0 - 1e-3, el))
        prev_yaw = (
            self.gimbal_target_yaw_ned
            if self.gimbal_target_yaw_ned is not None
            else self.desired_yaw_ned
        )
        pitch_deg, yaw_deg = enu_los_to_ned_pitch_yaw(
            az,
            el,
            prev_yaw_ned_rad=prev_yaw,
            min_pitch_deg=self.gimbal_min_pitch_deg,
            max_pitch_deg=self.gimbal_max_pitch_deg,
        )
        self.gimbal_target_pitch_rad = math.radians(pitch_deg)
        self.gimbal_target_yaw_ned = math.radians(yaw_deg)
        self.last_gimbal_recv_time = time.time()

    # -------------------- PX4 状态与诊断回调 --------------------
    def _local_pos_callback(self, msg: VehicleLocalPosition) -> None:
        self.local_pos = msg
        if self.home_d_offset is None and self.vehicle_status is not None:
            if (
                msg.z_valid
                and self.flight_phase == 'GROUND'
                and self.vehicle_status.arming_state == VehicleStatus.ARMING_STATE_DISARMED
            ):
                self.home_d_offset = float(msg.z)
                self.get_logger().info(
                    f'[{self.drone_id}] 地面高度基准校准: home_d_offset={self.home_d_offset:.3f}m'
                )
            elif self.vehicle_status.arming_state != VehicleStatus.ARMING_STATE_DISARMED:
                self.home_d_offset = 0.0

        if self.home_d_offset is None:
            return

        offset_d = self.home_d_offset
        self.real_n = float(msg.x)
        self.real_e = float(msg.y)
        self.real_d = float(msg.z) - offset_d
        if self.flight_phase == 'GROUND':
            self.shadow_n = self.real_n
            self.shadow_e = self.real_e
            self.shadow_d = self.real_d
            if math.isfinite(msg.heading):
                self.desired_yaw_ned = float(msg.heading)
        self._publish_enu_odometry()

    def _attitude_callback(self, msg: VehicleAttitude) -> None:
        self.attitude = msg

    def _odometry_callback(self, msg: VehicleOdometry) -> None:
        self.px4_odom = msg

    def _status_callback(self, msg: VehicleStatus) -> None:
        self.vehicle_status = msg

    def _failsafe_flags_callback(self, msg: FailsafeFlags) -> None:
        self.failsafe_flags = msg

    def _estimator_flags_callback(self, msg: EstimatorStatusFlags) -> None:
        self.estimator_flags = msg

    def _command_ack_callback(self, msg: VehicleCommandAck) -> None:
        if msg.command == VehicleCommand.VEHICLE_CMD_DO_GIMBAL_MANAGER_CONFIGURE:
            # 忽略启动前 Navigator 留下的 TRANSIENT_LOCAL 历史 ACK，仅响应本节点发出的配置请求
            if (
                self.last_gimbal_cfg_try > 0.0
                and msg.target_system == 1
                and msg.target_component == 1
                and msg.result == VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED
            ):
                if not self.gimbal_configured:
                    self.gimbal_configured = True
                    self.last_diag_pub_time = 0.0
                    self.get_logger().info(f'[{self.drone_id}] PX4 原生云台控制器已接管并确认 (ACK=ACCEPTED)')
        elif msg.command == VehicleCommand.VEHICLE_CMD_DO_GIMBAL_MANAGER_PITCHYAW:
            if msg.result == VehicleCommandAck.VEHICLE_CMD_RESULT_DENIED:
                # 若被 Navigator（如降落/RTL阶段）释放所有权，自动清零标志并在下个周期重新申领
                self.gimbal_configured = False
        elif msg.result not in (
            VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED,
            VehicleCommandAck.VEHICLE_CMD_RESULT_IN_PROGRESS,
        ):
            self.get_logger().warn(
                f'[{self.drone_id}] PX4 Command {msg.command} ACK result={msg.result}',
                throttle_duration_sec=2.0,
            )

    def _battery_callback(self, msg: BatteryStatus) -> None:
        out = BatteryState()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = f'{self.drone_id}_base_link'
        v_filt = float(getattr(msg, 'voltage_filtered_v', 0.0))
        out.voltage = v_filt if v_filt > 0.0 else float(msg.voltage_v)
        c_filt = getattr(msg, 'current_filtered_a', msg.current_a)
        out.current = float(c_filt if msg.current_a >= 0.0 else 0.0)
        out.percentage = float(msg.remaining) if msg.remaining >= 0.0 else 1.0
        out.temperature = float(msg.temperature) if math.isfinite(msg.temperature) else 25.0
        out.power_supply_status = BatteryState.POWER_SUPPLY_STATUS_DISCHARGING
        self.battery_pub.publish(out)

    # -------------------- 发布 ENU Odometry 与 PX4 诊断 --------------------
    def _publish_enu_odometry(self) -> None:
        if self.local_pos is None:
            return
        lp = self.local_pos
        if not (lp.xy_valid and lp.z_valid):
            return

        offset_d = self.home_d_offset if self.home_d_offset is not None else 0.0
        wx, wy, wz = ned_to_enu_pos(
            lp.x, lp.y, float(lp.z) - offset_d, self.offset_x, self.offset_y
        )
        vx, vy, vz = ned_to_enu_vel(lp.vx, lp.vy, lp.vz)

        odom = Odometry()
        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id = 'world'
        odom.child_frame_id = f'{self.drone_id}_base_link'
        odom.pose.pose.position.x = wx
        odom.pose.pose.position.y = wy
        odom.pose.pose.position.z = wz

        if self.attitude is not None:
            raw_q = self.attitude.q
        elif self.px4_odom is not None:
            raw_q = self.px4_odom.q
        else:
            raw_q = None

        if raw_q is not None:
            if self.vehicle_profile == 'blackbird':
                qx, qy, qz, qw = quat_px4_hover_to_fuselage_flu_enu(raw_q)
            else:
                qx, qy, qz, qw = quat_frd_ned_to_flu_enu(raw_q)
        else:
            qx, qy, qz, qw = (0.0, 0.0, 0.0, 1.0)

        self._last_fuse_quat_xyzw = (qx, qy, qz, qw)
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw

        odom.twist.twist.linear.x = vx
        odom.twist.twist.linear.y = vy
        odom.twist.twist.linear.z = vz

        if self.px4_odom is not None:
            av = self.px4_odom.angular_velocity
            if all(math.isfinite(float(v)) for v in av):
                if self.vehicle_profile == 'blackbird':
                    ax_f, ay_f, az_f = angvel_px4_hover_frd_to_fuselage_flu(av)
                    odom.twist.twist.angular.x = ax_f
                    odom.twist.twist.angular.y = ay_f
                    odom.twist.twist.angular.z = az_f
                else:
                    odom.twist.twist.angular.x = float(av[0])
                    odom.twist.twist.angular.y = -float(av[1])
                    odom.twist.twist.angular.z = -float(av[2])

        self.state_pub.publish(odom)

    def _publish_fc_diagnostics(self, now: float) -> None:
        if now - self.last_diag_pub_time < 0.5:
            return
        self.last_diag_pub_time = now
        st = DiagnosticStatus()
        st.hardware_id = self.drone_id
        st.name = f'PX4 Bridge ({self.flight_phase}/{self.current_action})'
        ekf_ok = True
        if self.estimator_flags is not None:
            ekf_ok = bool(self.estimator_flags.cs_tilt_align and self.estimator_flags.cs_yaw_align)
        fs_breach = False
        fs_obl = False
        bat_warn = 0
        if self.failsafe_flags is not None:
            fs_breach = bool(self.failsafe_flags.geofence_breached)
            fs_obl = bool(self.failsafe_flags.offboard_control_signal_lost)
            bat_warn = int(self.failsafe_flags.battery_warning)

        if fs_breach or bat_warn >= 2:
            st.level = DiagnosticStatus.ERROR
            st.message = 'PX4 Failsafe Active'
        elif not ekf_ok or fs_obl:
            st.level = DiagnosticStatus.WARN
            st.message = 'EKF / Offboard Warning'
        else:
            st.level = DiagnosticStatus.OK
            st.message = 'PX4 Nominal'

        nav_state = getattr(self.vehicle_status, 'nav_state', -1)
        arm_state = getattr(self.vehicle_status, 'arming_state', -1)
        heartbeat_age_ms = (
            (now - self.last_heartbeat_time) * 1000.0
            if self.last_heartbeat_time > 0.0
            else -1.0
        )
        st.values = [
            KeyValue(key='nav_state', value=str(nav_state)),
            KeyValue(key='arming_state', value=str(arm_state)),
            KeyValue(key='ekf_aligned', value=str(ekf_ok)),
            KeyValue(key='geofence_breached', value=str(fs_breach)),
            KeyValue(key='gimbal_configured', value=str(self.gimbal_configured)),
            KeyValue(key='acc_ff', value=str(self.use_acc_feedforward)),
            KeyValue(key='heartbeat_age_ms', value=f'{heartbeat_age_ms:.1f}'),
        ]
        self.fc_status_pub.publish(st)

    # -------------------- PX4 指令与云台协同下发 --------------------
    def _publish_offboard_control_mode(self, attitude_mode: bool = False) -> None:
        msg = OffboardControlMode()
        msg.timestamp = self._px4_timestamp_us()
        if attitude_mode:
            msg.position = False
            msg.velocity = False
            msg.acceleration = False
            msg.attitude = True
        else:
            msg.position = True
            msg.velocity = bool(self.use_vel_feedforward)
            msg.acceleration = bool(self.use_acc_feedforward)
            msg.attitude = False
        msg.body_rate = False
        msg.thrust_and_torque = False
        msg.direct_actuator = False
        self.offboard_mode_pub.publish(msg)

    def _publish_attitude_setpoint(
        self,
        q_wxyz: tuple,
        thr_norm: float,
        yaw_sp_move_rate: float = 0.0,
    ) -> None:
        msg = VehicleAttitudeSetpoint()
        msg.timestamp = self._px4_timestamp_us()
        msg.q_d = [float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])]
        msg.thrust_body = [0.0, 0.0, -float(max(0.0, min(1.0, thr_norm)))]
        msg.yaw_sp_move_rate = float(yaw_sp_move_rate)
        self.att_sp_pub.publish(msg)

    def _publish_trajectory_setpoint(
        self,
        n: float,
        e: float,
        d: float,
        yaw_ned: float,
        vel_ned: Optional[tuple] = None,
        acc_ned: Optional[tuple] = None,
        yawspeed_ned: float = float('nan'),
    ) -> None:
        msg = TrajectorySetpoint()
        msg.timestamp = self._px4_timestamp_us()
        msg.position = [float(n), float(e), float(d)]
        if self.use_vel_feedforward and vel_ned is not None:
            msg.velocity = [float(vel_ned[0]), float(vel_ned[1]), float(vel_ned[2])]
        else:
            msg.velocity = [float('nan'), float('nan'), float('nan')]
        if self.use_acc_feedforward and acc_ned is not None:
            msg.acceleration = [float(acc_ned[0]), float(acc_ned[1]), float(acc_ned[2])]
        else:
            msg.acceleration = [float('nan'), float('nan'), float('nan')]
        msg.jerk = [float('nan'), float('nan'), float('nan')]
        msg.yaw = float(yaw_ned)
        msg.yawspeed = float(yawspeed_ned)
        self.traj_pub.publish(msg)

    def _publish_vehicle_command(
        self,
        command: int,
        target_system: Optional[int] = None,
        target_component: int = 1,
        **params: float,
    ) -> None:
        msg = VehicleCommand()
        msg.timestamp = self._px4_timestamp_us()
        msg.command = int(command)
        msg.param1 = float(params.get('param1', 0.0))
        msg.param2 = float(params.get('param2', 0.0))
        msg.param3 = float(params.get('param3', 0.0))
        msg.param4 = float(params.get('param4', 0.0))
        msg.param5 = float(params.get('param5', 0.0))
        msg.param6 = float(params.get('param6', 0.0))
        msg.param7 = float(params.get('param7', 0.0))
        msg.target_system = self.target_system_id if target_system is None else int(target_system)
        msg.target_component = int(target_component)
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.cmd_pub.publish(msg)

    def _ensure_gz_gimbal_pubs(self) -> bool:
        if self._gz_gimbal_pubs is not None:
            return True
        if self._gz_gimbal_init_failed or not self.gz_model:
            return False
        try:
            import gz.transport13 as gzt
            from gz.msgs10 import double_pb2
        except ImportError:
            self._gz_gimbal_init_failed = True
            return False
        node = gzt.Node()
        p_pitch = node.advertise(f'/model/{self.gz_model}/gimbal_pitch', double_pb2.Double)
        p_roll = node.advertise(f'/model/{self.gz_model}/gimbal_roll', double_pb2.Double)
        p_yaw = node.advertise(f'/model/{self.gz_model}/gimbal_yaw', double_pb2.Double)
        self._gz_gimbal_node = node
        self._gz_gimbal_pubs = (double_pb2.Double, p_pitch, p_roll, p_yaw)
        return True

    def _compute_desired_gimbal_enu_los(self, now: float) -> tuple:
        """Compute desired ENU line-of-sight (azimuth_rad, elevation_rad) and fallback flags."""
        drone_alt = -self.real_d
        wx, wy, _ = ned_to_enu_pos(self.real_n, self.real_e, self.real_d, self.offset_x, self.offset_y)
        gimbal_fresh = (
            self.gimbal_target_yaw_ned is not None
            and (now - self.last_gimbal_recv_time) < self.gimbal_timeout_s
        )
        if gimbal_fresh and getattr(self, 'gimbal_target_az_enu', None) is not None:
            return float(self.gimbal_target_az_enu), float(self.gimbal_target_el_enu)
        if self.latest_target is not None and self.current_action in ('TRACK', 'INTERCEPT', 'ATTACK'):
            tgt = self.latest_target.pose.position
            dx = tgt.x - wx
            dy = tgt.y - wy
            h_dist = math.hypot(dx, dy)
            az_enu = math.atan2(dy, dx) if h_dist > 0.5 else yaw_ned_to_enu(self.desired_yaw_ned)
            el_enu = math.atan2(tgt.z - drone_alt, max(h_dist, 0.1))
            return az_enu, el_enu
        return yaw_ned_to_enu(self.desired_yaw_ned), math.radians(-18.0)

    def _update_px4_gimbal(self, now: float) -> None:
        if not self.enable_gimbal_cmd:
            return

        if self.vehicle_profile == 'blackbird' and self.gz_model and self._ensure_gz_gimbal_pubs():
            min_dt = 0.02 if self.flight_phase in ('AIRBORNE', 'FAILSAFE_DECEL') else 0.25
            if now - self.last_gimbal_sent_time < min_dt:
                return
            self.last_gimbal_sent_time = now
            if self.flight_phase in ('AIRBORNE', 'FAILSAFE_DECEL'):
                az_enu, el_enu = self._compute_desired_gimbal_enu_los(now)
            else:
                az_enu = yaw_ned_to_enu(self.desired_yaw_ned)
                el_enu = 0.0
            q_fuse = getattr(self, '_last_fuse_quat_xyzw', (0.0, 0.0, 0.0, 1.0))
            q_yaw, q_roll, q_pitch = compute_blackbird_gimbal_joints(q_fuse, az_enu, el_enu)
            double_cls, p_pitch, p_roll, p_yaw = self._gz_gimbal_pubs
            for pub, val in ((p_pitch, q_pitch), (p_roll, q_roll), (p_yaw, q_yaw)):
                m = double_cls()
                m.data = float(val)
                pub.publish(m)
            return

        if not self.gimbal_configured:
            if now - self.last_gimbal_cfg_try >= 1.0:
                self.last_gimbal_cfg_try = now
                self._publish_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_DO_GIMBAL_MANAGER_CONFIGURE,
                    target_system=0,
                    target_component=0,
                    param1=1.0,
                    param2=1.0,
                    param3=-1.0,
                    param4=-1.0,
                )
            return

        if self.flight_phase == 'AIRBORNE':
            if now - self.last_gimbal_sent_time < 0.05:
                return
            self.last_gimbal_sent_time = now
            drone_alt = -self.real_d
            gimbal_fresh = (
                self.gimbal_target_yaw_ned is not None
                and (now - self.last_gimbal_recv_time) < self.gimbal_timeout_s
            )
            if gimbal_fresh:
                yaw_deg = math.degrees(self.gimbal_target_yaw_ned)
                pitch_deg = max(
                    self.gimbal_min_pitch_deg,
                    min(self.gimbal_max_pitch_deg, math.degrees(self.gimbal_target_pitch_rad)),
                )
            elif self.latest_target is not None and self.current_action in ('TRACK', 'INTERCEPT', 'ATTACK'):
                tgt = self.latest_target.pose.position
                tn, te, _ = enu_to_ned_pos(tgt.x, tgt.y, tgt.z, self.offset_x, self.offset_y)
                dn = tn - self.real_n
                de = te - self.real_e
                h_dist = math.hypot(dn, de)
                yaw_deg = math.degrees(math.atan2(de, dn)) if h_dist > 0.5 else math.degrees(self.desired_yaw_ned)
                pitch_deg = compute_gimbal_pitch_ned(
                    drone_alt,
                    tgt.z,
                    h_dist,
                    min_pitch_deg=self.gimbal_min_pitch_deg,
                    max_pitch_deg=self.gimbal_max_pitch_deg,
                )
            else:
                yaw_deg = math.degrees(self.desired_yaw_ned)
                pitch_deg = -18.0

            self._publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_DO_GIMBAL_MANAGER_PITCHYAW,
                target_system=0,
                target_component=0,
                param1=pitch_deg,
                param2=yaw_deg,
                param3=float('nan'),
                param4=float('nan'),
                param5=_GIMBAL_FLAGS_WORLD_LOCK,
            )
        else:
            if now - self.last_gimbal_sent_time < 0.5:
                return
            self.last_gimbal_sent_time = now
            self._publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_DO_GIMBAL_MANAGER_PITCHYAW,
                target_system=0,
                target_component=0,
                param1=0.0,
                param2=0.0,
                param3=float('nan'),
                param4=float('nan'),
                param5=_GIMBAL_FLAGS_HORIZON_LOCK,
            )

    def _engage_offboard_and_arm(self) -> None:
        self._publish_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        self._publish_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)

    def _land(self) -> None:
        self._publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)

    def _rtl(self) -> None:
        self._publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_RETURN_TO_LAUNCH)

    def _disarm(self) -> None:
        self._publish_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=0.0)

    def _reset_to_ground(self, reset_mode: bool = True) -> None:
        self.flight_phase = 'GROUND'
        self.latest_target = None
        self.prev_tgt_ned = None
        self.tgt_vel_ned = (0.0, 0.0, 0.0)
        self.prev_vel_cmd_ned = (0.0, 0.0, 0.0)
        self.prev_acc_cmd_ned = (0.0, 0.0, 0.0)
        self._reg_vel_ned_xy = (0.0, 0.0)
        self._vz_int = 0.0
        self.land_brake_start = None
        self.arm_tick_count = 0
        self.last_heartbeat_time = 0.0
        self._terminal_enter_time = 0.0
        if reset_mode:
            self._publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=4.0, param3=3.0
            )

    def _step_terminal_phase(
        self,
        now: float,
        valid_nav_states: tuple,
        retry_cmd,
        done_msg: str,
        min_disarm_wait_s: float = 0.0,
    ) -> None:
        """Monitor PX4 RTL/Land completion, assist disarm after touchdown, and reset to GROUND."""
        if self.vehicle_status.arming_state == VehicleStatus.ARMING_STATE_DISARMED:
            self._reset_to_ground(reset_mode=True)
            self.get_logger().info(f'[{self.drone_id}] {done_msg}')
            return

        if now - self.last_cmd_retry_time > 1.0:
            self.last_cmd_retry_time = now
            speed = math.sqrt(
                self.local_pos.vx ** 2 + self.local_pos.vy ** 2 + self.local_pos.vz ** 2
            )
            disarm_armed_ok = (now - self._terminal_enter_time) >= min_disarm_wait_s
            if disarm_armed_ok and self.real_d > self.land_d_threshold and speed < 0.25:
                self._disarm()
            elif self.vehicle_status.nav_state not in valid_nav_states:
                retry_cmd()

    def _select_max_speed(self) -> float:
        if self.current_action == 'ATTACK':
            return self.max_step_attack * _REF_STEP_HZ
        if self.current_action == 'INTERCEPT':
            return self.max_step_intercept * _REF_STEP_HZ
        return self.max_step_default * _REF_STEP_HZ

    def _current_speed_mps(self) -> float:
        if self.local_pos is None:
            return 0.0
        vx = float(self.local_pos.vx)
        vy = float(self.local_pos.vy)
        vz = float(self.local_pos.vz)
        if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
            return 0.0
        return math.sqrt(vx * vx + vy * vy + vz * vz)

    def _run_blackbird_so3_step(
        self,
        tgt_enu: tuple,
        tgt_vel_enu: tuple,
        max_speed: float,
        terminal_stop: bool,
        max_lat_g: float,
    ) -> None:
        self._publish_offboard_control_mode(attitude_mode=True)
        wx, wy, wz = ned_to_enu_pos(self.real_n, self.real_e, self.real_d, self.offset_x, self.offset_y)
        vx_f = float(self.local_pos.vx) if math.isfinite(float(self.local_pos.vx)) else 0.0
        vy_f = float(self.local_pos.vy) if math.isfinite(float(self.local_pos.vy)) else 0.0
        vz_f = float(self.local_pos.vz) if math.isfinite(float(self.local_pos.vz)) else 0.0
        evx, evy, evz = ned_to_enu_vel(vx_f, vy_f, vz_f)
        q_now = (
            (
                float(self.attitude.q[0]),
                float(self.attitude.q[1]),
                float(self.attitude.q[2]),
                float(self.attitude.q[3]),
            )
            if self.attitude is not None
            else None
        )
        q_px4, thr_norm, _thrust_n, _alpha_deg, self._vz_int, _aero = compute_blackbird_so3_command(
            (wx, wy, wz),
            (evx, evy, evz),
            tgt_enu,
            tgt_vel_enu,
            yaw_ned_to_enu(self.desired_yaw_ned),
            self._vz_int,
            self.dt,
            max_speed=max_speed,
            terminal_stop=terminal_stop,
            max_lat_g=max_lat_g,
            q_now_ned_frd=q_now,
            flare_latched=self._blackbird_flare_latched,
        )
        spd_now = math.sqrt(evx * evx + evy * evy + evz * evz)
        if not terminal_stop or spd_now > 58.0 or _aero:
            self._blackbird_flare_latched = False
        elif (not self._blackbird_flare_latched) and spd_now >= 42.0:
            self._blackbird_flare_latched = True
        elif self._blackbird_flare_latched and spd_now <= max(14.0, min(28.0, float(max_speed) * 0.90)):
            self._blackbird_flare_latched = False
        self._publish_attitude_setpoint(q_px4, thr_norm, yaw_sp_move_rate=0.0)

    # -------------------- 高频主控制循环 --------------------
    def _control_loop(self) -> None:
        now = time.time()

        if self.local_pos is None or self.vehicle_status is None:
            self.get_logger().info(
                f'[{self.drone_id}] 等待 PX4 uXRCE-DDS 状态话题 ({self.px4_prefix}/fmu/out/*)...',
                throttle_duration_sec=3.0,
            )
            return

        self._publish_fc_diagnostics(now)
        self._update_px4_gimbal(now)
        cur_speed = self._current_speed_mps()
        active_hb_timeout = (
            self.high_speed_heartbeat_timeout
            if (cur_speed >= self.high_speed_threshold_mps and self.high_speed_heartbeat_timeout > 0.0)
            else self.heartbeat_timeout
        )

        # 1. 心跳看门狗：地面预流断联退回待命；升空后失联触发分档超时（高速>=100 m/s 用 0.5s，常规 1.5s），黑鸟高速段先气动减速再移交 PX4 RTL
        if (
            self.last_heartbeat_time > 0.0
            and (now - self.last_heartbeat_time > active_hb_timeout)
            and self.flight_phase in ('ARMING', 'AIRBORNE')
        ):
            on_ground_prelaunch = (
                self.flight_phase == 'ARMING'
                and (
                    self.vehicle_status.arming_state == VehicleStatus.ARMING_STATE_DISARMED
                    or self.real_d > -0.35
                )
            )
            if on_ground_prelaunch:
                self.get_logger().warn(
                    f'[{self.drone_id}] 地面预流期心跳失联超过 {active_hb_timeout:.1f}s，中止起飞退回 GROUND',
                    throttle_duration_sec=1.0,
                )
                if self.vehicle_status.arming_state != VehicleStatus.ARMING_STATE_DISARMED:
                    self._disarm()
                self._reset_to_ground(reset_mode=False)
                return

            self.latest_target = None
            self.prev_tgt_ned = None
            self.tgt_vel_ned = (0.0, 0.0, 0.0)
            self.land_brake_start = None
            self._terminal_enter_time = now
            self.last_cmd_retry_time = now
            if (
                self.vehicle_profile == 'blackbird'
                and cur_speed > self.failsafe_decel_handoff_speed_mps
            ):
                self.get_logger().error(
                    f'[{self.drone_id}] 中枢心跳失联超过 {active_hb_timeout:.1f}s（当前 {cur_speed:.1f} m/s），'
                    '先执行高机动气动减速转向再移交 PX4 RTL！',
                    throttle_duration_sec=1.0,
                )
                self.flight_phase = 'FAILSAFE_DECEL'
                self._run_blackbird_so3_step(
                    (self.offset_x, self.offset_y, 25.0),
                    (0.0, 0.0, 0.0),
                    max_speed=14.0,
                    terminal_stop=True,
                    max_lat_g=10.0,
                )
                return

            self.get_logger().error(
                f'[{self.drone_id}] 中枢心跳失联超过 {active_hb_timeout:.1f}s，触发失控返航(RTL)返回起飞点！',
                throttle_duration_sec=1.0,
            )
            self.flight_phase = 'FAILSAFE_RTL'
            self._rtl()
            return

        # 1b. 黑鸟高速失控先减速段：将速度压至安全接管阈值以下后移交 PX4 原生 RTL
        if self.flight_phase == 'FAILSAFE_DECEL':
            if (
                cur_speed <= self.failsafe_decel_handoff_speed_mps
                or (now - self._terminal_enter_time >= 25.0)
            ):
                self.get_logger().warn(
                    f'[{self.drone_id}] 失控气动减速完成（speed={cur_speed:.1f} m/s），正式切换 PX4 AUTO_RTL'
                )
                self.flight_phase = 'FAILSAFE_RTL'
                self._terminal_enter_time = now
                self.last_cmd_retry_time = now
                self._rtl()
                return
            self._run_blackbird_so3_step(
                (self.offset_x, self.offset_y, 25.0),
                (0.0, 0.0, 0.0),
                max_speed=14.0,
                terminal_stop=True,
                max_lat_g=10.0,
            )
            return

        # 2. 失控返航监控态（交由 PX4 Navigator 自主返航并降落，期间不再下发 Offboard 设定点）
        if self.flight_phase == 'FAILSAFE_RTL':
            self._step_terminal_phase(
                now,
                (
                    VehicleStatus.NAVIGATION_STATE_AUTO_RTL,
                    VehicleStatus.NAVIGATION_STATE_AUTO_LAND,
                ),
                self._rtl,
                '失控返航已触地并 disarm，回到 GROUND 待命',
                min_disarm_wait_s=4.0,
            )
            return

        # 2. 目标保鲜期检查：超 2 秒无新坐标则清空旧目标原地悬停
        if self.latest_target is not None and (now - self.last_target_time > self.target_fresh_timeout):
            self.latest_target = None
            self.get_logger().warn(
                f'[{self.drone_id}] 中枢长时间未发新坐标，维持原地悬停',
                throttle_duration_sec=2.0,
            )

        # 3. 地面待命态（EKF 对齐门禁 + Offboard 预流）
        if self.flight_phase == 'GROUND':
            if self.latest_target is not None and self.latest_target.pose.position.z >= 0.3:
                ekf_ready = True
                if self.estimator_flags is not None:
                    ekf_ready = bool(self.estimator_flags.cs_tilt_align and self.estimator_flags.cs_yaw_align)
                if not (self.local_pos.xy_valid and self.local_pos.z_valid and ekf_ready):
                    self.get_logger().warn(
                        f'[{self.drone_id}] EKF2 位置/航向尚未收敛，等待起飞...',
                        throttle_duration_sec=2.0,
                    )
                    return
                self.shadow_n = self.real_n
                self.shadow_e = self.real_e
                self.shadow_d = self.real_d
                self.prev_vel_cmd_ned = (0.0, 0.0, 0.0)
                self.prev_acc_cmd_ned = (0.0, 0.0, 0.0)
                self._reg_vel_ned_xy = (0.0, 0.0)
                self.arm_tick_count = 0
                self.flight_phase = 'ARMING'
                self.get_logger().info(f'[{self.drone_id}] 收到首个起飞目标，开始预流并切入 Offboard...')
            return

        # 4. 预流与解锁态
        if self.flight_phase == 'ARMING':
            offset_d = self.home_d_offset if self.home_d_offset is not None else 0.0
            self._publish_offboard_control_mode()
            self._publish_trajectory_setpoint(
                self.real_n,
                self.real_e,
                self.real_d + offset_d,
                self.desired_yaw_ned,
                vel_ned=(0.0, 0.0, 0.0),
                acc_ned=(0.0, 0.0, 0.0),
                yawspeed_ned=0.0,
            )
            self.arm_tick_count += 1

            if self.arm_tick_count >= self.prestream_ticks:
                armed = self.vehicle_status.arming_state == VehicleStatus.ARMING_STATE_ARMED
                in_offboard = self.vehicle_status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
                if armed and in_offboard:
                    self.flight_phase = 'AIRBORNE'
                    self.get_logger().info(f'[{self.drone_id}] 已解锁并进入 Offboard 飞行态')
                elif not self.vehicle_status.pre_flight_checks_pass:
                    self.get_logger().warn(
                        f'[{self.drone_id}] 等待 PX4 起飞前自检通过...',
                        throttle_duration_sec=2.0,
                    )
                elif now - self.last_cmd_retry_time > 0.5:
                    self.last_cmd_retry_time = now
                    self._engage_offboard_and_arm()
            return

        # 5. 空中 Offboard 执行态（黑鸟：离地后切气动反演 SO(3) 姿态+推力；x500*：NED 位置/速度/加速度前馈）
        if self.flight_phase == 'AIRBORNE':
            vel_cmd = (0.0, 0.0, 0.0)
            acc_cmd = (0.0, 0.0, 0.0)
            yawspeed_cmd = 0.0
            use_blackbird_so3 = (
                self.vehicle_profile == 'blackbird'
                and (-self.real_d >= self.aero_takeoff_handoff_alt_m or cur_speed >= 3.0)
            )

            if self.latest_target is not None:
                tgt_pos = self.latest_target.pose.position
                tgt_n, tgt_e, tgt_d = enu_to_ned_pos(
                    tgt_pos.x, tgt_pos.y, tgt_pos.z, self.offset_x, self.offset_y
                )
                # 垂直降落前水平刹车
                if tgt_pos.z < 0.3:
                    h_spd = math.hypot(self.local_pos.vx, self.local_pos.vy)
                    if self.land_brake_start is None:
                        self.land_brake_start = now
                    max_brake_wait = 20.0 if self.vehicle_profile == 'blackbird' else 1.2
                    if h_spd > 0.8 and (now - self.land_brake_start) < max_brake_wait:
                        if use_blackbird_so3:
                            brake_alt = max(-self.real_d, 6.0)
                            self._run_blackbird_so3_step(
                                (tgt_pos.x, tgt_pos.y, brake_alt),
                                (0.0, 0.0, 0.0),
                                max_speed=15.0,
                                terminal_stop=True,
                                max_lat_g=10.0,
                            )
                            return
                        self._publish_offboard_control_mode(attitude_mode=False)
                        offset_d = self.home_d_offset if self.home_d_offset is not None else 0.0
                        self.shadow_n, self.shadow_e = tgt_n, tgt_e
                        self._publish_trajectory_setpoint(
                            tgt_n,
                            tgt_e,
                            self.real_d + offset_d,
                            self.desired_yaw_ned,
                            vel_ned=(0.0, 0.0, 0.0),
                            acc_ned=(0.0, 0.0, 0.0),
                            yawspeed_ned=0.0,
                        )
                        return
                    self.land_brake_start = None
                    self.flight_phase = 'LANDING'
                    self.latest_target = None
                    self._land()
                    self.get_logger().info(f'[{self.drone_id}] 收到垂直降落目标，切换 PX4 自动降落')
                    return
                self.land_brake_start = None

                if tgt_d > 0.0:
                    tgt_d = 0.0

                if self.current_action in ('TRACK', 'HOVER') and self.min_track_alt > 0.0:
                    if tgt_d > -self.min_track_alt:
                        raw_alt = -tgt_d
                        tgt_d = -self.min_track_alt
                        self.get_logger().warn(
                            f'[{self.drone_id}] {self.current_action} 目标高度 {raw_alt:.2f}m '
                            f'低于 min_track_alt={self.min_track_alt:.2f}m，已钳位至 {self.min_track_alt:.2f}m',
                            throttle_duration_sec=2.0,
                        )

                if self.align_yaw:
                    dn = tgt_n - self.real_n
                    de = tgt_e - self.real_e
                    gimbal_fresh = (
                        self.gimbal_target_yaw_ned is not None
                        and (now - self.last_gimbal_recv_time) < max(1.5, self.gimbal_timeout_s)
                    )
                    target_yaw = self.desired_yaw_ned
                    if self.current_action == 'TRACK' and gimbal_fresh:
                        target_yaw = self.gimbal_target_yaw_ned
                    elif math.hypot(dn, de) > 0.4:
                        target_yaw = math.atan2(de, dn)
                    elif gimbal_fresh:
                        target_yaw = self.gimbal_target_yaw_ned
                    yawspeed_cmd = compute_yawspeed_ned(
                        self.desired_yaw_ned,
                        target_yaw,
                        tau=0.28,
                        max_yaw_rate_rad=self.max_yaw_rate_rad,
                    )
                    self.desired_yaw_ned = slew_yaw_ned(
                        self.desired_yaw_ned,
                        target_yaw,
                        self.max_yaw_rate_rad * self.dt,
                    )

                max_speed = self._select_max_speed()
                vel_ff_base = (
                    self.tgt_vel_ned if (now - self.last_target_time) < 0.35 else (0.0, 0.0, 0.0)
                )

                if use_blackbird_so3:
                    tgt_z_eff = max(float(tgt_pos.z), -tgt_d)
                    tgt_vel_enu = ned_to_enu_vel(vel_ff_base[0], vel_ff_base[1], vel_ff_base[2])
                    terminal_stop = (self.current_action != 'ATTACK')
                    if self.current_action in ('RETURN', 'HOVER'):
                        lat_g = 10.0
                    elif self.current_action in ('INTERCEPT', 'ATTACK'):
                        lat_g = 8.0
                    else:
                        lat_g = 5.0
                    self._run_blackbird_so3_step(
                        (float(tgt_pos.x), float(tgt_pos.y), tgt_z_eff),
                        tgt_vel_enu,
                        max_speed=max_speed,
                        terminal_stop=terminal_stop,
                        max_lat_g=lat_g,
                    )
                    return

                max_step_tick = max_speed * self.dt
                if self.current_action == 'ATTACK':
                    gain_p = min(4.0, max(3.2, 0.08 * max_speed)) if max_speed > 20.0 else 3.2
                    deadband_m = 0.06
                    max_tether = max(3.8, 0.12 * max_speed) if max_speed > 20.0 else 3.8
                    vz_up, vz_dn = 5.5, 5.5
                    max_ah = min(60.0, max(10.0, 0.35 * max_speed)) if max_speed > 20.0 else 10.0
                    max_av = 5.5
                elif self.current_action == 'INTERCEPT':
                    gain_p = min(3.0, max(1.8, 0.06 * max_speed)) if max_speed > 20.0 else 1.8
                    deadband_m = 0.12
                    max_tether = max(2.4, 0.10 * max_speed) if max_speed > 20.0 else 2.4
                    vz_up, vz_dn = 4.5, 4.5
                    max_ah = min(45.0, max(8.0, 0.30 * max_speed)) if max_speed > 20.0 else 8.0
                    max_av = 4.5
                else:
                    gain_p = 0.40
                    deadband_m = 0.22
                    max_tether = max(0.9, 0.10 * max_speed) if max_speed > 10.0 else 0.9
                    vz_up, vz_dn = 3.5, 3.0
                    max_ah = min(20.0, max(5.0, 0.50 * max_speed)) if max_speed > 10.0 else 5.0
                    max_av = 3.5

                prev_shadow_xy = (self.shadow_n, self.shadow_e)
                (self.shadow_n, self.shadow_e, self.shadow_d), vel_cmd, acc_cmd = compute_shadow_ff_accel(
                    (self.shadow_n, self.shadow_e, self.shadow_d),
                    (self.real_n, self.real_e, self.real_d),
                    (tgt_n, tgt_e, tgt_d),
                    vel_ff_base,
                    self.prev_vel_cmd_ned,
                    self.prev_acc_cmd_ned,
                    dt=self.dt,
                    max_step=max_step_tick,
                    max_tether=max_tether,
                    max_speed=max_speed,
                    gain_p=gain_p,
                    deadband_m=deadband_m,
                    max_vz_up=vz_up,
                    max_vz_dn=vz_dn,
                    max_acc_hor=max_ah,
                    max_acc_vert=max_av,
                )
                if self.current_action not in ('ATTACK', 'INTERCEPT'):
                    (self.shadow_n, self.shadow_e), (vc_n, vc_e), (ac_n, ac_e), self._reg_vel_ned_xy = (
                        regulate_regular_horizontal(
                            prev_shadow_xy,
                            (self.real_n, self.real_e),
                            (
                                float(self.local_pos.vx) if math.isfinite(float(self.local_pos.vx)) else 0.0,
                                float(self.local_pos.vy) if math.isfinite(float(self.local_pos.vy)) else 0.0,
                            ),
                            (tgt_n, tgt_e),
                            (vel_cmd[0], vel_cmd[1]),
                            self._reg_vel_ned_xy,
                            dt=self.dt,
                            max_speed=max_speed,
                            max_tether=max_tether,
                            max_acc_hor=max_ah,
                        )
                    )
                    vel_cmd = (vc_n, vc_e, vel_cmd[2])
                    acc_cmd = (ac_n, ac_e, acc_cmd[2])
                self.prev_vel_cmd_ned = vel_cmd
                self.prev_acc_cmd_ned = acc_cmd
            elif use_blackbird_so3:
                wx, wy, wz = ned_to_enu_pos(self.real_n, self.real_e, self.real_d, self.offset_x, self.offset_y)
                self._run_blackbird_so3_step(
                    (wx, wy, max(wz, 5.0)),
                    (0.0, 0.0, 0.0),
                    max_speed=15.0,
                    terminal_stop=True,
                    max_lat_g=5.0,
                )
                return

            self._publish_offboard_control_mode(attitude_mode=False)
            offset_d = self.home_d_offset if self.home_d_offset is not None else 0.0
            self._publish_trajectory_setpoint(
                self.shadow_n,
                self.shadow_e,
                self.shadow_d + offset_d,
                self.desired_yaw_ned,
                vel_ned=vel_cmd,
                acc_ned=acc_cmd,
                yawspeed_ned=yawspeed_cmd,
            )
            return

        # 6. 降落与自动上锁态
        if self.flight_phase == 'LANDING':
            self._step_terminal_phase(
                now,
                (VehicleStatus.NAVIGATION_STATE_AUTO_LAND,),
                self._land,
                '已安全触地并 disarm，回到 GROUND 待命',
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Px4BridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
