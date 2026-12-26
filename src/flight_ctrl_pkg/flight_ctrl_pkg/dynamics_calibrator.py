# -*- coding: utf-8 -*-
"""
dynamics_calibrator.py —— 机型物理动力学阶跃响应实测脚本

用途（配合《内部分工细节 V2.0》与接口规范 6.2 节）：
  在 PX4 + Gazebo 仿真启动后，通过向 /{drone_id}/fmu/in/trajectory_setpoint 与 /{drone_id}/action
  发布标准矩形边长阶跃指令，实时记录 /{drone_id}/state 与 PX4 原生
  {px4_prefix}/fmu/out/vehicle_local_position，自动测算并打印：
    - V_cruise（TRACK/常规非交战档限幅峰值与 2s 稳态均值）
    - V_intercept（INTERCEPT 拦截档峰值与 2s 稳态均值）
    - V_max（ATTACK 进攻档峰值与 2s 稳态均值）
    - a_max（Odometry 二维矢量差分加速度 & PX4 原始 ax/ay 合矢量加速度峰值）
    - yaw_rate（偏航角速度峰值 deg/s）
    - R_min（最小转弯半径近似估算 V_cruise^2 / a_lat）
    - px4-rc.params 关键动力学参数快照
"""

import copy
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from px4_msgs.msg import VehicleLocalPosition
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import Empty, String

from .coord_utils import versioned_px4_topic

OdomSample = Tuple[float, float, float, float, float, float, float]
LposSample = Tuple[float, float, float, float, float]

PX4_PARAM_SNAPSHOT_KEYS: Tuple[str, ...] = (
    'MPC_XY_VEL_MAX',
    'MPC_XY_CRUISE',
    'MPC_ACC_HOR',
    'MPC_ACC_HOR_MAX',
    'MPC_JERK_AUTO',
    'MPC_YAWRAUTO_MAX',
    'MC_YAWRATE_MAX',
    'MPC_TILTMAX_AIR',
    'GF_MAX_HOR_DIST',
)

_PARAM_LINE_RE = re.compile(r'^\s*param\s+set(?:-default)?\s+([A-Z0-9_]+)\s+([^\s#]+)')


def find_px4_params_file(vehicle_profile: str = 'px4-rc') -> Optional[Path]:
    """定位随包安装或源码目录下的 PX4 参数文件（默认 px4-rc.params，支持 blackbird）。"""
    fname = 'px4-blackbird.params' if str(vehicle_profile).strip().lower() == 'blackbird' else 'px4-rc.params'
    source_candidate = Path(__file__).resolve().parent.parent / 'scripts' / fname
    try:
        from ament_index_python.packages import get_package_share_directory

        share_candidate = Path(get_package_share_directory('flight_ctrl_pkg')) / 'scripts' / fname
        if share_candidate.is_file():
            return share_candidate
    except Exception:
        pass
    return source_candidate if source_candidate.is_file() else None


def parse_px4_params_file(
    params_path: Optional[Path],
    keys: Sequence[str] = PX4_PARAM_SNAPSHOT_KEYS,
) -> Dict[str, str]:
    """从 px4-rc.params 解析关键动力学参数快照，保持 keys 顺序。"""
    if params_path is None or not params_path.is_file():
        return {}
    raw: Dict[str, str] = {}
    for line in params_path.read_text(encoding='utf-8').splitlines():
        m = _PARAM_LINE_RE.match(line)
        if m:
            raw[m.group(1)] = m.group(2)
    return {k: raw[k] for k in keys if k in raw}


def compute_rolling_steady_speed(
    times: Sequence[float],
    speeds: Sequence[float],
    window_s: float = 2.0,
) -> float:
    """计算满足连续 window_s 时长的最大滑动窗口平均水平速度（用于刻画匀速段）。"""
    n = len(times)
    if n == 0:
        return 0.0
    if times[-1] - times[0] < window_s or n < 3:
        top = sorted(speeds, reverse=True)
        k = max(1, len(top) // 4)
        return sum(top[:k]) / float(k)

    best_mean = 0.0
    left = 0
    running_sum = 0.0
    found_window = False
    for right in range(n):
        running_sum += speeds[right]
        while left < right and times[right] - times[left + 1] >= window_s:
            running_sum -= speeds[left]
            left += 1
        if times[right] - times[left] >= window_s:
            found_window = True
            mean_v = running_sum / float(right - left + 1)
            if mean_v > best_mean:
                best_mean = mean_v
    if found_window:
        return best_mean
    return sum(speeds) / float(n)


def analyze_odom_segment(
    samples: Sequence[OdomSample],
    t0: float,
    t1: float,
    steady_window_s: float = 2.0,
) -> Dict[str, float]:
    """分析单段 Odometry 轨迹的峰值速度、2s 稳态均值、二维矢量差分加速度与偏航角速度。"""
    seg = [s for s in samples if t0 <= s[0] <= t1]
    if len(seg) < 5:
        return {
            'max_speed': 0.0,
            'steady_speed': 0.0,
            'max_acc_odom': 0.0,
            'max_yaw_rate': 0.0,
        }
    times = [s[0] for s in seg]
    speeds = [math.hypot(s[4], s[5]) for s in seg]
    max_v = max(speeds)
    steady_v = compute_rolling_steady_speed(times, speeds, window_s=steady_window_s)

    max_a = 0.0
    max_yaw_rate = 0.0
    prev_idx = 0
    for i in range(1, len(seg)):
        dt = seg[i][0] - seg[prev_idx][0]
        if dt < 0.10:
            continue
        acc_vec = math.hypot(seg[i][4] - seg[prev_idx][4], seg[i][5] - seg[prev_idx][5]) / dt
        if acc_vec > max_a:
            max_a = acc_vec
        dyaw = (seg[i][6] - seg[prev_idx][6] + math.pi) % (2.0 * math.pi) - math.pi
        yr = abs(dyaw) / dt
        if yr > max_yaw_rate:
            max_yaw_rate = yr
        prev_idx = i
    return {
        'max_speed': max_v,
        'steady_speed': steady_v,
        'max_acc_odom': max_a,
        'max_yaw_rate': max_yaw_rate,
    }


def analyze_lpos_segment(
    lpos_samples: Sequence[LposSample],
    t0: float,
    t1: float,
) -> Dict[str, float]:
    """分析 PX4 /fmu/out/vehicle_local_position 在时间窗内的 ax/ay 合矢量峰值与 P95。"""
    seg = [s for s in lpos_samples if t0 <= s[0] <= t1]
    if not seg:
        return {
            'max_acc_lpos': 0.0,
            'p95_acc_lpos': 0.0,
            'max_speed_lpos': 0.0,
            'sample_count': 0.0,
        }
    accs = sorted(math.hypot(s[1], s[2]) for s in seg)
    speeds = [math.hypot(s[3], s[4]) for s in seg]
    p95_idx = min(len(accs) - 1, int(0.95 * (len(accs) - 1)))
    return {
        'max_acc_lpos': accs[-1],
        'p95_acc_lpos': accs[p95_idx],
        'max_speed_lpos': max(speeds),
        'sample_count': float(len(seg)),
    }


class DynamicsCalibrator(Node):
    """自动阶跃响应标定节点（含 TRACK / INTERCEPT / ATTACK 三档与 PX4 加速度直采）。"""

    def __init__(self) -> None:
        super().__init__('dynamics_calibrator')

        self.declare_parameter('drone_id', 'drone_1')
        self.declare_parameter('px4_ns', '')
        self.declare_parameter('cruise_alt', 12.0)
        self.declare_parameter('step_dist', 45.0)
        self.declare_parameter('track_target_speed', 30.0)
        self.declare_parameter('intercept_target_speed', 100.0)
        self.declare_parameter('attack_target_speed', 200.0)
        self.declare_parameter('vehicle_profile', 'blackbird')

        self.drone_id: str = str(self.get_parameter('drone_id').value)
        raw_ns: str = str(self.get_parameter('px4_ns').value).strip().strip('/')
        self.px4_prefix: str = f'/{raw_ns}' if raw_ns else ''
        self.cruise_alt: float = float(self.get_parameter('cruise_alt').value)
        self.step_dist: float = float(self.get_parameter('step_dist').value)
        self.track_target_speed: float = float(self.get_parameter('track_target_speed').value)
        self.intercept_target_speed: float = float(self.get_parameter('intercept_target_speed').value)
        self.attack_target_speed: float = float(self.get_parameter('attack_target_speed').value)
        self.vehicle_profile: str = str(self.get_parameter('vehicle_profile').value)

        self.state: Optional[Odometry] = None
        self.samples: List[OdomSample] = []
        self.lpos_samples: List[LposSample] = []

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(Odometry, f'/{self.drone_id}/state', self._state_cb, 20)
        self.create_subscription(
            VehicleLocalPosition,
            versioned_px4_topic(self.px4_prefix, '/fmu/out/vehicle_local_position', VehicleLocalPosition),
            self._lpos_cb,
            px4_qos,
        )
        self.target_pub = self.create_publisher(
            PoseStamped, f'/{self.drone_id}/fmu/in/trajectory_setpoint', 10
        )
        self.action_pub = self.create_publisher(String, f'/{self.drone_id}/action', 10)
        self.hb_pub = self.create_publisher(Empty, f'/{self.drone_id}/heartbeat', 10)

        self.phase: str = 'WAIT_STATE'
        self.phase_start: float = time.time()
        self.origin_xy: Tuple[float, float] = (0.0, 0.0)
        self.metrics: Dict[str, dict] = {}
        self.return_descend: bool = False

        self.create_timer(0.05, self._tick)
        self.get_logger().info(
            f'[{self.drone_id}] 动力学标定节点已启动 (step_dist={self.step_dist:.1f}m)，'
            f'等待 /{self.drone_id}/state...'
        )

    def _state_cb(self, msg: Odometry) -> None:
        self.state = copy.deepcopy(msg)
        p = msg.pose.pose.position
        v = msg.twist.twist.linear
        q = msg.pose.pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        self.samples.append((time.time(), p.x, p.y, p.z, v.x, v.y, yaw))

    def _lpos_cb(self, msg: VehicleLocalPosition) -> None:
        if not msg.xy_valid:
            return
        ax, ay = float(msg.ax), float(msg.ay)
        vx, vy = float(msg.vx), float(msg.vy)
        if all(math.isfinite(val) for val in (ax, ay, vx, vy)):
            self.lpos_samples.append((time.time(), ax, ay, vx, vy))

    def _send_target(self, x: float, y: float, z: float, action: str) -> None:
        act = String()
        act.data = action
        self.action_pub.publish(act)

        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = float(z)
        self.target_pub.publish(msg)

    def _record_phase(self, key: str, t0: float, t1: float) -> None:
        odom_stats = analyze_odom_segment(self.samples, t0, t1, steady_window_s=2.0)
        lpos_stats = analyze_lpos_segment(self.lpos_samples, t0, t1)
        self.metrics[key] = {**odom_stats, **lpos_stats}

    def _tick(self) -> None:
        self.hb_pub.publish(Empty())
        now = time.time()
        if self.state is None:
            return

        pos = self.state.pose.pose.position
        vel = self.state.twist.twist.linear
        speed_xy = math.hypot(vel.x, vel.y)
        elapsed = now - self.phase_start

        if self.phase == 'WAIT_STATE':
            self.origin_xy = (pos.x, pos.y)
            self.phase = 'TAKEOFF'
            self.phase_start = now
            self.get_logger().info(f'阶段 1/5：起飞至 {self.cruise_alt:.1f}m...')
            return

        if self.phase == 'TAKEOFF':
            self._send_target(self.origin_xy[0], self.origin_xy[1], self.cruise_alt, 'TAKEOFF')
            if abs(pos.z - self.cruise_alt) < 0.8 and elapsed > 4.0:
                self.phase = 'STEP_TRACK'
                self.phase_start = now
                self.get_logger().info(f'阶段 2/5：测试 TRACK 常规巡航阶跃响应 (限幅 {self.track_target_speed:.1f} m/s)...')
            return

        if self.phase == 'STEP_TRACK':
            wp_x = self.origin_xy[0] + self.step_dist
            wp_y = self.origin_xy[1]
            self._send_target(wp_x, wp_y, self.cruise_alt, 'TRACK')
            dist_wp = math.hypot(wp_x - pos.x, wp_y - pos.y)
            max_dur = max(16.0, self.step_dist / max(4.5, self.track_target_speed * 0.5) + 6.0)
            if (elapsed > 6.0 and dist_wp < 5.0 and speed_xy < 2.0) or elapsed > max_dur:
                self._record_phase('TRACK', self.phase_start, now)
                self.phase = 'STEP_INTERCEPT'
                self.phase_start = now
                self.get_logger().info(f'阶段 3/5：测试 INTERCEPT 快速拦截阶跃响应 (限幅 {self.intercept_target_speed:.1f} m/s)...')
            return

        if self.phase == 'STEP_INTERCEPT':
            wp_x = self.origin_xy[0] + self.step_dist
            wp_y = self.origin_xy[1] + self.step_dist
            self._send_target(wp_x, wp_y, self.cruise_alt, 'INTERCEPT')
            dist_wp = math.hypot(wp_x - pos.x, wp_y - pos.y)
            max_dur = max(12.0, self.step_dist / max(7.6, self.intercept_target_speed * 0.4) + 5.0)
            if (elapsed > 5.0 and dist_wp < 5.0 and speed_xy < 2.5) or elapsed > max_dur:
                self._record_phase('INTERCEPT', self.phase_start, now)
                self.phase = 'STEP_ATTACK'
                self.phase_start = now
                self.get_logger().info(f'阶段 4/5：测试 ATTACK 全速冲刺阶跃响应 (限幅 {self.attack_target_speed:.1f} m/s)...')
            return

        if self.phase == 'STEP_ATTACK':
            wp_x = self.origin_xy[0]
            wp_y = self.origin_xy[1] + self.step_dist
            self._send_target(wp_x, wp_y, self.cruise_alt, 'ATTACK')
            dist_wp = math.hypot(wp_x - pos.x, wp_y - pos.y)
            max_dur = max(11.0, self.step_dist / max(12.4, self.attack_target_speed * 0.4) + 5.0)
            if (elapsed > 5.0 and dist_wp < 6.0 and speed_xy < 3.0) or elapsed > max_dur:
                self._record_phase('ATTACK', self.phase_start, now)
                self.phase = 'RETURN'
                self.phase_start = now
                self.return_descend = False
                self._print_report()
                self.get_logger().info('阶段 5/5：返航归位并降落...')
            return

        if self.phase == 'RETURN':
            dist_home = math.hypot(self.origin_xy[0] - pos.x, self.origin_xy[1] - pos.y)
            return_timeout = max(20.0, self.step_dist / 8.0 + 10.0)
            if not self.return_descend and ((dist_home < 3.0 and speed_xy < 1.2) or elapsed > return_timeout):
                self.return_descend = True
            target_z = 0.0 if self.return_descend else self.cruise_alt
            self._send_target(self.origin_xy[0], self.origin_xy[1], target_z, 'RETURN')
            if (self.return_descend and pos.z < 0.45 and speed_xy < 0.35) or elapsed > return_timeout + 18.0:
                self.get_logger().info('标定完成，安全落地！')
                raise SystemExit(0)

    def _print_report(self) -> None:
        trk = self.metrics.get('TRACK', {})
        icp = self.metrics.get('INTERCEPT', {})
        atk = self.metrics.get('ATTACK', {})

        v_cruise_peak = trk.get('max_speed', 0.0)
        v_cruise_steady = trk.get('steady_speed', 0.0)
        v_icp_peak = icp.get('max_speed', 0.0)
        v_icp_steady = icp.get('steady_speed', 0.0)
        v_max_peak = atk.get('max_speed', 0.0)
        v_max_steady = atk.get('steady_speed', 0.0)

        a_odom_max = max(
            trk.get('max_acc_odom', 0.0),
            icp.get('max_acc_odom', 0.0),
            atk.get('max_acc_odom', 0.0),
        )
        a_lpos_icp = icp.get('max_acc_lpos', 0.0)
        a_lpos_atk = atk.get('max_acc_lpos', 0.0)
        a_lpos_max = max(trk.get('max_acc_lpos', 0.0), a_lpos_icp, a_lpos_atk)

        yr_deg = math.degrees(
            max(
                trk.get('max_yaw_rate', 0.0),
                icp.get('max_yaw_rate', 0.0),
                atk.get('max_yaw_rate', 0.0),
            )
        )
        a_ref = max(a_lpos_max, a_odom_max, 0.5)
        r_min = (v_cruise_steady ** 2 / a_ref) if v_cruise_steady > 0.1 else 0.0

        params_path = find_px4_params_file(self.vehicle_profile)
        params_snap = parse_px4_params_file(params_path)
        params_label = f'scripts/{params_path.name}' if params_path is not None else 'px4 params'
        params_lines = (
            '\n'.join(f'    {k:<16} = {v}' for k, v in params_snap.items())
            if params_snap
            else f'    (未找到 {params_label})'
        )

        report = (
            '\n==================== 实测动力学参数报告 ====================\n'
            f'  TRACK     : steady_2s = {v_cruise_steady:.2f} m/s | peak = {v_cruise_peak:.2f} m/s '
            f'| a_odom = {trk.get("max_acc_odom", 0.0):.2f} m/s^2 '
            f'| a_px4 = {trk.get("max_acc_lpos", 0.0):.2f} m/s^2 (p95={trk.get("p95_acc_lpos", 0.0):.2f})\n'
            f'  INTERCEPT : steady_2s = {v_icp_steady:.2f} m/s | peak = {v_icp_peak:.2f} m/s '
            f'| a_odom = {icp.get("max_acc_odom", 0.0):.2f} m/s^2 '
            f'| a_px4 = {a_lpos_icp:.2f} m/s^2 (p95={icp.get("p95_acc_lpos", 0.0):.2f})\n'
            f'  ATTACK    : steady_2s = {v_max_steady:.2f} m/s | peak = {v_max_peak:.2f} m/s '
            f'| a_odom = {atk.get("max_acc_odom", 0.0):.2f} m/s^2 '
            f'| a_px4 = {a_lpos_atk:.2f} m/s^2 (p95={atk.get("p95_acc_lpos", 0.0):.2f})\n'
            f'  汇总指标  : a_odom_max = {a_odom_max:.2f} m/s^2 | a_px4_max = {a_lpos_max:.2f} m/s^2 '
            f'| yaw_rate = {yr_deg:.1f} deg/s | R_min(估) = {r_min:.2f} m\n'
            f'  PX4 参数快照 ({params_label}):\n'
            f'{params_lines}\n'
            '============================================================'
        )
        print(report, flush=True)
        self.get_logger().info(report)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DynamicsCalibrator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
