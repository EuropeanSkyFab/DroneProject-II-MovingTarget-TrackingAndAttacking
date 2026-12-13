#!/usr/bin/env python3
"""联调任务 P-1 ～ P-8 自动化采集脚本（在 Humble/p5_sitl 整栈就绪后运行）。

严格只通过标准 ROS 2 话题观测与发令，不修改任何上游/下游功能包代码。
输出 CSV 与统计 JSON 至 ``src/algorithm_pkg/docs/联调-<日期>/``。
"""

from __future__ import annotations

import argparse
import csv
from datetime import date
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Optional

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

PKG_ROOT = Path(__file__).resolve().parents[2]
DRONE_IDS = ("drone_1", "drone_2", "drone_3")
PADS = {"drone_1": (0.0, 0.0), "drone_2": (0.0, 3.0), "drone_3": (0.0, 6.0)}


class CollectorNode(Node):
    """话题订阅、指令注入与同步采样的联调探针节点。"""

    def __init__(self) -> None:
        super().__init__("p1_p8_collector")
        self.states: dict[str, Odometry] = {}
        self.state_times: dict[str, float] = {}
        self.setpoints: dict[str, PoseStamped] = {}
        self.setpoint_times: dict[str, float] = {}

        self._plan_cb: Optional[Callable[[dict[str, Any], float], None]] = None
        self._sp_cb: Optional[Callable[[str, PoseStamped, float], None]] = None
        self._state_cb: Optional[Callable[[str, Odometry, float], None]] = None

        self.cmd_pub = self.create_publisher(String, "/strategy/cmd", 10)
        self.vision_pub = self.create_publisher(PoseStamped, "/vision/target_pose", 10)
        self.plan_sub = self.create_subscription(
            String, "/planning/target_pose", self._on_plan, 50
        )

        for d_id in DRONE_IDS:
            self.create_subscription(
                Odometry,
                f"/{d_id}/state",
                lambda msg, d=d_id: self._on_state(d, msg),
                20,
            )
            self.create_subscription(
                PoseStamped,
                f"/{d_id}/fmu/in/trajectory_setpoint",
                lambda msg, d=d_id: self._on_setpoint(d, msg),
                20,
            )

    def _on_state(self, drone_id: str, msg: Odometry) -> None:
        now = time.time()
        self.states[drone_id] = msg
        self.state_times[drone_id] = now
        if self._state_cb is not None:
            self._state_cb(drone_id, msg, now)

    def _on_setpoint(self, drone_id: str, msg: PoseStamped) -> None:
        now = time.time()
        self.setpoints[drone_id] = msg
        self.setpoint_times[drone_id] = now
        if self._sp_cb is not None:
            self._sp_cb(drone_id, msg, now)

    def _on_plan(self, msg: String) -> None:
        now = time.time()
        if self._plan_cb is None:
            return
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        self._plan_cb(data, now)

    def send_cmd(self, drone_id: str, action: str) -> None:
        msg = String()
        msg.data = json.dumps({"drone_id": drone_id, "action": action})
        self.cmd_pub.publish(msg)

    def send_vision(self, x: float, y: float, z: float) -> None:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = float(z)
        msg.pose.orientation.w = 1.0
        self.vision_pub.publish(msg)

    def spin_for(
        self,
        seconds: float,
        *,
        tick_cb: Optional[Callable[[float], None]] = None,
        tick_dt: float = 0.1,
    ) -> None:
        t0 = time.monotonic()
        next_tick = t0
        while True:
            now_m = time.monotonic()
            if now_m - t0 >= seconds:
                break
            rclpy.spin_once(self, timeout_sec=0.02)
            now_m = time.monotonic()
            if tick_cb is not None and now_m >= next_tick:
                tick_cb(now_m - t0)
                next_tick += tick_dt

    def wait_until(
        self,
        predicate: Callable[[], bool],
        timeout: float,
        *,
        poll_cb: Optional[Callable[[], None]] = None,
    ) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            if poll_cb is not None:
                poll_cb()
            if predicate():
                return True
        return False


def _pos_of(odom: Odometry) -> tuple[float, float, float]:
    p = odom.pose.pose.position
    return float(p.x), float(p.y), float(p.z)


def _vel_of(odom: Odometry) -> tuple[float, float, float]:
    v = odom.twist.twist.linear
    return float(v.x), float(v.y), float(v.z)


def _run_shell(cmd: str) -> str:
    res = subprocess.run(
        ["bash", "-lc", cmd],
        capture_output=True,
        text=True,
        timeout=15,
    )
    return (res.stdout or "") + (res.stderr or "")


def _read_text(path: Optional[Path]) -> str:
    if path is None or not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def run_p2_topology(node: CollectorNode, out_dir: Path, date_tag: str) -> dict[str, Any]:
    """P-2 三机命名与拓扑自检。"""
    node_list = _run_shell("ros2 node list | sort").strip().splitlines()
    topic_list = _run_shell(
        'ros2 topic list | grep -E "^/drone_[123]/(state|action|heartbeat)$" | sort'
    ).strip().splitlines()
    gz_models = _run_shell("gz model --list").strip()
    px4_ps = _run_shell("ps -eo args | grep '[p]x4 -i' || true").strip().splitlines()

    # 校验三机各自停机坪初始位置与预期一致，证明不串号
    init_pos = {}
    for d_id in DRONE_IDS:
        x, y, z = _pos_of(node.states[d_id])
        px, py = PADS[d_id]
        init_pos[d_id] = {
            "x": round(x, 3),
            "y": round(y, 3),
            "z": round(z, 3),
            "err_to_pad_m": round(math.hypot(x - px, y - py), 3),
        }

    txt_path = out_dir / f"联调-{date_tag}-P2-拓扑自检.txt"
    txt_path.write_text(
        "\n".join(
            [
                "=== ros2 node list ===",
                *node_list,
                "",
                "=== /drone_{1,2,3}/{state,action,heartbeat} ===",
                *topic_list,
                "",
                "=== gz model --list ===",
                gz_models,
                "",
                "=== px4 processes ===",
                *px4_ps,
                "",
                "=== initial /state positions ===",
                json.dumps(init_pos, ensure_ascii=False, indent=2),
            ]
        ),
        encoding="utf-8",
    )

    ok_topics = len(topic_list) == 9
    ok_models = all(f"x500_down_cam_{i}" in gz_models for i in (0, 1, 2))
    ok_pads = all(v["err_to_pad_m"] < 0.8 for v in init_pos.values())
    return {
        "pass": ok_topics and ok_models and ok_pads,
        "node_count": len(node_list),
        "topic_count": len(topic_list),
        "gz_models_ok": ok_models,
        "init_pos": init_pos,
        "evidence_file": txt_path.name,
    }


def run_p7_ground_gates(
    node: CollectorNode, center_log: Optional[Path], algo_log: Optional[Path]
) -> dict[str, Any]:
    """P-7 ①地面 PATROL 拒收 + ③RESUME_PATROL 废弃拒收（起飞前阶段）。"""
    c_before = len(_read_text(center_log))
    a_before = len(_read_text(algo_log))

    node.send_cmd("drone_1", "PATROL")
    node.spin_for(1.2)
    node.send_cmd("drone_1", "RESUME_PATROL")
    node.spin_for(1.2)

    c_slice = _read_text(center_log)[c_before:]
    a_slice = _read_text(algo_log)[a_before:]
    return {
        "ground_patrol_rejected": "请先发送 TAKEOFF" in c_slice,
        "center_resume_rejected": "RESUME_PATROL 已废弃" in c_slice,
        "algo_resume_rejected": ("RESUME_PATROL" in a_slice and "PATROL" in a_slice),
        "center_snippet": [ln for ln in c_slice.splitlines() if "TAKEOFF" in ln or "RESUME_PATROL" in ln],
        "algo_snippet": [ln for ln in a_slice.splitlines() if "RESUME_PATROL" in ln],
    }


def takeoff_all_and_wait_hover(
    node: CollectorNode, center_log: Optional[Path]
) -> dict[str, Any]:
    """三机同时 TAKEOFF 并等待全部自动切 HOVER。"""
    c_before = len(_read_text(center_log))
    for _ in range(2):
        for d_id in DRONE_IDS:
            node.send_cmd(d_id, "TAKEOFF")
        node.spin_for(0.2)

    def _all_hover_ready() -> bool:
        c_slice = _read_text(center_log)[c_before:]
        hover_logged = all(f"{d_id} 起飞完成" in c_slice for d_id in DRONE_IDS)
        alt_ok = all(
            d_id in node.states
            and 9.0 <= _pos_of(node.states[d_id])[2] <= 11.2
            and abs(_vel_of(node.states[d_id])[2]) < 0.6
            for d_id in DRONE_IDS
        )
        return hover_logged and alt_ok

    t0 = time.monotonic()
    ok = node.wait_until(_all_hover_ready, timeout=45.0)
    elapsed = time.monotonic() - t0
    node.spin_for(1.0)
    return {
        "ok": ok,
        "elapsed_s": round(elapsed, 2),
        "altitudes": {
            d_id: round(_pos_of(node.states[d_id])[2], 2) for d_id in DRONE_IDS
        },
    }


def run_p5_single_patrol_and_p7_air(
    node: CollectorNode,
    out_dir: Path,
    date_tag: str,
    center_log: Optional[Path],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """P-5 单机 PATROL（35 s）+ P-7 ②空中 PATROL->HOVER 立即切换。"""
    c_before = len(_read_text(center_log))
    sp_rows: list[dict[str, Any]] = []
    waypoints: list[tuple[float, float, float]] = []
    t_start = time.time()

    def _on_sp(d_id: str, msg: PoseStamped, now: float) -> None:
        if d_id != "drone_1":
            return
        tx = float(msg.pose.position.x)
        ty = float(msg.pose.position.y)
        tz = float(msg.pose.position.z)
        own = _pos_of(node.states["drone_1"])
        dist = math.hypot(tx - own[0], ty - own[1])
        sp_rows.append(
            {
                "t": f"{now - t_start:.3f}",
                "drone_id": d_id,
                "target_x": f"{tx:.3f}",
                "target_y": f"{ty:.3f}",
                "target_z": f"{tz:.3f}",
                "dist": f"{dist:.3f}",
                "own_z": f"{own[2]:.3f}",
            }
        )
        if not waypoints or math.hypot(tx - waypoints[-1][0], ty - waypoints[-1][1]) > 1.0:
            waypoints.append((tx, ty, tz))

    node._sp_cb = _on_sp
    node.send_cmd("drone_1", "PATROL")
    node.spin_for(35.0)
    node._sp_cb = None

    p5_csv = out_dir / f"联调-{date_tag}-P5-单机巡逻.csv"
    with p5_csv.open("w", newline="", encoding="utf-8") as f:
        fields = ["t", "drone_id", "target_x", "target_y", "target_z", "dist", "own_z"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sp_rows)

    c_patrol_slice = _read_text(center_log)[c_before:]
    xs = [float(r["target_x"]) for r in sp_rows]
    ys = [float(r["target_y"]) for r in sp_rows]
    zs = [float(r["target_z"]) for r in sp_rows]
    own_zs_late = [float(r["own_z"]) for r in sp_rows if float(r["t"]) >= 12.0]
    patrol_logs = [ln for ln in c_patrol_slice.splitlines() if "drone_1 巡逻中" in ln]
    new_wp_logs = [ln for ln in c_patrol_slice.splitlines() if "drone_1 新巡逻航点" in ln]

    # P-7 ②：空中 PATROL -> HOVER 立即切换
    c_hover_before = len(_read_text(center_log))
    node.send_cmd("drone_1", "HOVER")
    node.spin_for(2.0)
    c_hover_slice = _read_text(center_log)[c_hover_before:]
    sp_after_hover = _pos_of_sp(node.setpoints["drone_1"])
    own_d1 = _pos_of(node.states["drone_1"])
    hover_switched = (
        "收到指令：drone_1 执行 HOVER" in c_hover_slice
        and "drone_1 巡逻中" not in c_hover_slice
        and math.hypot(sp_after_hover[0] - own_d1[0], sp_after_hover[1] - own_d1[1]) < 3.0
    )

    p5_res = {
        "samples": len(sp_rows),
        "unique_waypoints": len(waypoints),
        "new_wp_log_count": len(new_wp_logs),
        "periodic_5s_log_count": len(patrol_logs),
        "max_abs_x": round(max(abs(v) for v in xs), 2) if xs else None,
        "max_abs_y": round(max(abs(v) for v in ys), 2) if ys else None,
        "target_z_min_max": [round(min(zs), 2), round(max(zs), 2)] if zs else None,
        "own_z_late_min_max": (
            [round(min(own_zs_late), 2), round(max(own_zs_late), 2)]
            if own_zs_late
            else None
        ),
        "csv": p5_csv.name,
    }
    p7_air_res = {
        "air_patrol_to_hover_immediate": hover_switched,
        "hover_sp_dist_m": round(
            math.hypot(sp_after_hover[0] - own_d1[0], sp_after_hover[1] - own_d1[1]), 2
        ),
    }
    return p5_res, p7_air_res


def _pos_of_sp(sp: PoseStamped) -> tuple[float, float, float]:
    p = sp.pose.position
    return float(p.x), float(p.y), float(p.z)


def run_p3_and_p6_patrol(
    node: CollectorNode,
    out_dir: Path,
    date_tag: str,
    center_log: Optional[Path],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """P-3 三机 4.5 m/s 闭环测速（35 s）+ P-6 多机动态子区切换与间距统计。"""
    c_before = len(_read_text(center_log))
    vel_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    t_start = time.time()
    # 先全 3 机 PATROL 35 s（覆盖 P-3 测速 + P-6 阶段 A）
    for d_id in DRONE_IDS:
        node.send_cmd(d_id, "PATROL")

    def _on_state_p3(d_id: str, msg: Odometry, now: float) -> None:
        t_rel = now - t_start
        vx, vy, _ = _vel_of(msg)
        spd = math.hypot(vx, vy)
        vel_rows.append(
            {
                "t": f"{t_rel:.3f}",
                "drone_id": d_id,
                "vx": f"{vx:.3f}",
                "vy": f"{vy:.3f}",
                "speed": f"{spd:.3f}",
            }
        )

    def _sample_pairs(t_rel: float) -> None:
        for i, d_a in enumerate(DRONE_IDS):
            for d_b in DRONE_IDS[i + 1 :]:
                pa = _pos_of(node.states[d_a])
                pb = _pos_of(node.states[d_b])
                dist = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
                pair_rows.append(
                    {
                        "t": f"{t_rel:.3f}",
                        "pair": f"{d_a}-{d_b}",
                        "distance": f"{dist:.3f}",
                    }
                )

    node._state_cb = _on_state_p3
    node.spin_for(35.0, tick_cb=lambda _: _sample_pairs(time.time() - t_start), tick_dt=0.2)
    node._state_cb = None

    # P-6 阶段 B：drone_3 切 HOVER 20 s
    c_p6_b_start = len(_read_text(center_log))
    node.send_cmd("drone_3", "HOVER")
    node.spin_for(20.0, tick_cb=lambda _: _sample_pairs(time.time() - t_start), tick_dt=0.2)

    # P-6 阶段 C：drone_3 切回 PATROL 20 s
    c_p6_c_start = len(_read_text(center_log))
    node.send_cmd("drone_3", "PATROL")
    node.spin_for(20.0, tick_cb=lambda _: _sample_pairs(time.time() - t_start), tick_dt=0.2)

    p3_csv = out_dir / f"联调-{date_tag}-P3-三机测速.csv"
    with p3_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["t", "drone_id", "vx", "vy", "speed"])
        w.writeheader()
        w.writerows(vel_rows)

    p6_csv = out_dir / f"联调-{date_tag}-P6-机间距.csv"
    with p6_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["t", "pair", "distance"])
        w.writeheader()
        w.writerows(pair_rows)

    speed_stats = {}
    for d_id in DRONE_IDS:
        spds = [float(r["speed"]) for r in vel_rows if r["drone_id"] == d_id]
        # 巡航稳态段：跳过前 4 s 起步爬升，并统计 >= 3.5 m/s 平飞稳态样本与全段样本
        cruise = [
            float(r["speed"])
            for r in vel_rows
            if r["drone_id"] == d_id and float(r["t"]) >= 4.0 and float(r["speed"]) >= 3.5
        ]
        speed_stats[d_id] = {
            "samples": len(spds),
            "overall_mean_mps": round(sum(spds) / len(spds), 3) if spds else 0.0,
            "cruise_steady_mean_mps": round(sum(cruise) / len(cruise), 3) if cruise else 0.0,
            "cruise_samples": len(cruise),
            "peak_mps": round(max(spds), 3) if spds else 0.0,
        }

    c_all = _read_text(center_log)
    c_p3_slice = c_all[c_before:c_p6_b_start]
    c_p6_b_slice = c_all[c_p6_b_start:c_p6_c_start]
    c_p6_c_slice = c_all[c_p6_c_start:]

    dists = [float(r["distance"]) for r in pair_rows]
    ge12 = sum(1 for d in dists if d >= 12.0)

    def _extract_subareas(txt: str) -> dict[str, list[str]]:
        found: dict[str, set[str]] = {d: set() for d in DRONE_IDS}
        for ln in txt.splitlines():
            for d in DRONE_IDS:
                if f"{d} 巡逻中" in ln and "子区" in ln:
                    found[d].add(ln.split("子区", 1)[1].strip())
        return {k: sorted(v) for k, v in found.items()}

    p3_res = {
        "speed_stats": speed_stats,
        "patrol_log_counts_in_35s": {
            d: sum(1 for ln in c_p3_slice.splitlines() if f"{d} 巡逻中" in ln)
            for d in DRONE_IDS
        },
        "csv": p3_csv.name,
    }
    p6_res = {
        "pair_samples": len(dists),
        "min_distance_m": round(min(dists), 3) if dists else None,
        "ge_12m_ratio": round(ge12 / len(dists), 4) if dists else 0.0,
        "subareas_3_drones_A": _extract_subareas(c_p3_slice),
        "subareas_2_drones_B": _extract_subareas(c_p6_b_slice),
        "subareas_3_drones_C": _extract_subareas(c_p6_c_slice),
        "csv": p6_csv.name,
    }
    return p3_res, p6_res


def run_p8_recapture_geometry(
    node: CollectorNode,
    out_dir: Path,
    date_tag: str,
    center_log: Optional[Path],
) -> dict[str, Any]:
    """P-8 重捕获队形几何验证：注入视觉帧 -> 停发超时进重捕获 -> 验证 14 m 等边三角。"""
    for d_id in DRONE_IDS:
        node.send_cmd(d_id, "HOVER")
    node.spin_for(2.0)

    c_before = len(_read_text(center_log))
    # 注入 15 帧 (40, 0, 10) 让中枢进入 vision_tracking，同时三机进 TRACK
    for _ in range(15):
        node.send_vision(40.0, 0.0, 10.0)
        node.spin_for(0.1)
    for d_id in DRONE_IDS:
        node.send_cmd(d_id, "TRACK")

    # 停发视觉，等待 VISION_EXPIRE=2.0 s 切换到规划重捕获，并持续采样 2.8 s（落在 track_recapture_sec=5.0 s 内）
    node.spin_for(2.3)

    geom_rows: list[dict[str, Any]] = []
    t_recap0 = time.time()

    def _record_geom(_elapsed: float) -> None:
        if not all(d in node.setpoints and d in node.states for d in DRONE_IDS):
            return
        sp1 = _pos_of_sp(node.setpoints["drone_1"])
        sp2 = _pos_of_sp(node.setpoints["drone_2"])
        sp3 = _pos_of_sp(node.setpoints["drone_3"])
        p1 = _pos_of(node.states["drone_1"])
        dx, dy = sp1[0] - p1[0], sp1[1] - p1[1]
        norm = math.hypot(dx, dy)
        ux, uy = (dx / norm, dy / norm) if norm > 1.0 else (1.0, 0.0)
        nx, ny = -uy, ux

        d12 = math.hypot(sp1[0] - sp2[0], sp1[1] - sp2[1])
        d13 = math.hypot(sp1[0] - sp3[0], sp1[1] - sp3[1])
        d23 = math.hypot(sp2[0] - sp3[0], sp2[1] - sp3[1])

        # 相对领机在追击方向上的前后/左右投影
        rel2_along = (sp2[0] - sp1[0]) * ux + (sp2[1] - sp1[1]) * uy
        rel2_lat = (sp2[0] - sp1[0]) * nx + (sp2[1] - sp1[1]) * ny
        rel3_along = (sp3[0] - sp1[0]) * ux + (sp3[1] - sp1[1]) * uy
        rel3_lat = (sp3[0] - sp1[0]) * nx + (sp3[1] - sp1[1]) * ny

        geom_rows.append(
            {
                "t": f"{time.time() - t_recap0:.3f}",
                "sp1_x": f"{sp1[0]:.3f}",
                "sp1_y": f"{sp1[1]:.3f}",
                "sp2_x": f"{sp2[0]:.3f}",
                "sp2_y": f"{sp2[1]:.3f}",
                "sp3_x": f"{sp3[0]:.3f}",
                "sp3_y": f"{sp3[1]:.3f}",
                "d12": f"{d12:.3f}",
                "d13": f"{d13:.3f}",
                "d23": f"{d23:.3f}",
                "rel2_along": f"{rel2_along:.3f}",
                "rel2_lat": f"{rel2_lat:.3f}",
                "rel3_along": f"{rel3_along:.3f}",
                "rel3_lat": f"{rel3_lat:.3f}",
            }
        )

    node.spin_for(2.5, tick_cb=_record_geom, tick_dt=0.1)
    c_slice = _read_text(center_log)[c_before:]
    # 只统计切换进重捕获后的日志是否含避碰关键字
    recap_marker = "切换到规划重捕获"
    after_recap = c_slice.split(recap_marker, 1)[1] if recap_marker in c_slice else c_slice
    avoid_hits = [
        ln
        for ln in after_recap.splitlines()
        if any(k in ln for k in ("避让", "拉升", "弹开", "排斥"))
    ]

    p8_csv = out_dir / f"联调-{date_tag}-P8-重捕获队形.csv"
    with p8_csv.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "t", "sp1_x", "sp1_y", "sp2_x", "sp2_y", "sp3_x", "sp3_y",
            "d12", "d13", "d23", "rel2_along", "rel2_lat", "rel3_along", "rel3_lat",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(geom_rows)

    last = geom_rows[-1] if geom_rows else {}
    return {
        "entered_recapture": recap_marker in c_slice,
        "samples": len(geom_rows),
        "last_sample": last,
        "avoid_hits_after_recapture": len(avoid_hits),
        "csv": p8_csv.name,
    }


def run_p1_clock_probe(
    node: CollectorNode,
    out_dir: Path,
    date_tag: str,
    center_log: Optional[Path],
    duration_s: float = 300.0,
) -> dict[str, Any]:
    """P-1 跨节点时钟偏差采样（/planning/target_pose JSON stamp）。"""
    c_before = len(_read_text(center_log))
    for d_id in DRONE_IDS:
        node.send_cmd(d_id, "TRACK")

    rows: list[dict[str, Any]] = []
    deltas_ms: list[float] = []
    t_start = time.time()

    def _on_plan(data: dict[str, Any], now: float) -> None:
        stamp = data.get("stamp")
        if not isinstance(stamp, (int, float)):
            return
        delta_ms = (now - float(stamp)) * 1000.0
        deltas_ms.append(delta_ms)
        rows.append(
            {
                "t": f"{now - t_start:.3f}",
                "stamp": f"{float(stamp):.6f}",
                "now": f"{now:.6f}",
                "delta_ms": f"{delta_ms:.3f}",
                "drone_id": str(data.get("drone_id", "")),
            }
        )

    def _vision_tick(elapsed: float) -> None:
        # 缓慢匀速移动点（保持在 50 m 围栏内来回巡回），确保 300 s 内持续产生新鲜规划点
        ang = elapsed * 0.12
        tx = 20.0 * math.cos(ang)
        ty = 20.0 * math.sin(ang)
        node.send_vision(tx, ty, 10.0)

    node._plan_cb = _on_plan
    node.spin_for(duration_s, tick_cb=_vision_tick, tick_dt=0.1)
    node._plan_cb = None

    p1_csv = out_dir / f"联调-{date_tag}-P1-时钟偏差.csv"
    with p1_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["t", "stamp", "now", "delta_ms", "drone_id"])
        w.writeheader()
        w.writerows(rows)

    c_slice = _read_text(center_log)[c_before:]
    future_drops = sum(1 for ln in c_slice.splitlines() if "超前" in ln)
    stale_drops = sum(1 for ln in c_slice.splitlines() if "数据过期" in ln)

    abs_ms = sorted(abs(x) for x in deltas_ms)
    n = len(abs_ms)
    within_50 = sum(1 for x in abs_ms if x < 50.0)
    return {
        "duration_s": duration_s,
        "samples": n,
        "within_50ms_ratio": round(within_50 / n, 5) if n else 0.0,
        "abs_p50_ms": round(abs_ms[n // 2], 3) if n else None,
        "abs_p95_ms": round(abs_ms[int(n * 0.95)], 3) if n else None,
        "abs_p99_ms": round(abs_ms[int(n * 0.99)], 3) if n else None,
        "abs_max_ms": round(abs_ms[-1], 3) if n else None,
        "center_future_drops": future_drops,
        "center_stale_drops": stale_drops,
        "csv": p1_csv.name,
    }


def run_p4_return_landing(
    node: CollectorNode,
    out_dir: Path,
    date_tag: str,
    center_log: Optional[Path],
) -> dict[str, Any]:
    """P-4 三机同时 RETURN 落点精度验证。"""
    c_before = len(_read_text(center_log))
    for _ in range(2):
        for d_id in DRONE_IDS:
            node.send_cmd(d_id, "RETURN")
        node.spin_for(0.2)

    def _all_landed() -> bool:
        c_slice = _read_text(center_log)[c_before:]
        ground_logged = all(f"{d_id} 已落地" in c_slice for d_id in DRONE_IDS)
        pos_landed = all(
            _pos_of(node.states[d_id])[2] < 0.35
            and math.hypot(*_vel_of(node.states[d_id])[:2]) < 0.35
            for d_id in DRONE_IDS
        )
        return ground_logged or pos_landed

    t0 = time.monotonic()
    ok = node.wait_until(_all_landed, timeout=100.0)
    node.spin_for(4.0)
    elapsed = time.monotonic() - t0

    pad_rows = []
    for d_id in DRONE_IDS:
        x, y, z = _pos_of(node.states[d_id])
        px, py = PADS[d_id]
        dist = math.hypot(x - px, y - py)
        pad_rows.append(
            {
                "drone_id": d_id,
                "final_x": f"{x:.3f}",
                "final_y": f"{y:.3f}",
                "final_z": f"{z:.3f}",
                "pad_x": f"{px:.1f}",
                "pad_y": f"{py:.1f}",
                "dist_to_pad": f"{dist:.3f}",
            }
        )

    p4_csv = out_dir / f"联调-{date_tag}-P4-返航落点.csv"
    with p4_csv.open("w", newline="", encoding="utf-8") as f:
        fields = ["drone_id", "final_x", "final_y", "final_z", "pad_x", "pad_y", "dist_to_pad"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(pad_rows)

    return {
        "landed_ok": ok,
        "elapsed_s": round(elapsed, 2),
        "pads": pad_rows,
        "max_dist_to_pad_m": round(max(float(r["dist_to_pad"]) for r in pad_rows), 3),
        "csv": p4_csv.name,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="联调任务 P-1 ～ P-8 自动化执行器")
    today = date.today().isoformat()
    parser.add_argument("--out-dir", type=Path, default=PKG_ROOT / "docs" / f"联调-{today}")
    parser.add_argument("--date-tag", default=today)
    parser.add_argument("--center-log", type=Path, default=Path("/tmp/p1_p8_logs/center_node.log"))
    parser.add_argument("--algo-log", type=Path, default=Path("/tmp/p1_p8_logs/algorithm_node.log"))
    parser.add_argument("--p1-duration", type=float, default=300.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = CollectorNode()

    try:
        print("[WAIT] 等待三机 /drone_{1,2,3}/state 就绪...", flush=True)
        ready = node.wait_until(
            lambda: all(d in node.states for d in DRONE_IDS),
            timeout=90.0,
        )
        if not ready:
            print("[ERROR] 超时未收到三机 /state", file=sys.stderr)
            return 1
        # 等待 EKF 稳定和日志刷出
        node.spin_for(5.0)

        results: dict[str, Any] = {}

        print("[P-2] 三机命名与拓扑自检...", flush=True)
        results["P2"] = run_p2_topology(node, args.out_dir, args.date_tag)
        print("  -> P2:", json.dumps(results["P2"], ensure_ascii=False), flush=True)

        print("[P-7 ground] 地面 PATROL 与 RESUME_PATROL 门禁...", flush=True)
        p7_ground = run_p7_ground_gates(node, args.center_log, args.algo_log)

        print("[TAKEOFF] 三机起飞并等待自动切 HOVER...", flush=True)
        takeoff_res = takeoff_all_and_wait_hover(node, args.center_log)
        results["takeoff"] = takeoff_res
        print("  -> takeoff:", json.dumps(takeoff_res, ensure_ascii=False), flush=True)
        if not takeoff_res["ok"]:
            print("[WARN] 部分飞机未在 45s 内确认自动切 HOVER，继续执行后续阶段", flush=True)

        print("[P-5 + P-7 air] 单机 PATROL (35s) + 空中切 HOVER...", flush=True)
        p5_res, p7_air = run_p5_single_patrol_and_p7_air(
            node, args.out_dir, args.date_tag, args.center_log
        )
        results["P5"] = p5_res
        results["P7"] = {**p7_ground, **p7_air}
        print("  -> P5:", json.dumps(p5_res, ensure_ascii=False), flush=True)
        print("  -> P7:", json.dumps(results["P7"], ensure_ascii=False), flush=True)

        print("[P-3 + P-6] 三机 PATROL 测速 (35s) + 动态子区切换 (40s)...", flush=True)
        p3_res, p6_res = run_p3_and_p6_patrol(
            node, args.out_dir, args.date_tag, args.center_log
        )
        results["P3"] = p3_res
        results["P6"] = p6_res
        print("  -> P3:", json.dumps(p3_res, ensure_ascii=False), flush=True)
        print("  -> P6:", json.dumps(p6_res, ensure_ascii=False), flush=True)

        print("[P-8] 重捕获队形几何验证...", flush=True)
        results["P8"] = run_p8_recapture_geometry(
            node, args.out_dir, args.date_tag, args.center_log
        )
        print("  -> P8:", json.dumps(results["P8"], ensure_ascii=False), flush=True)

        print(f"[P-1] 跨节点时钟偏差采样 ({args.p1_duration:.0f}s)...", flush=True)
        results["P1"] = run_p1_clock_probe(
            node, args.out_dir, args.date_tag, args.center_log, duration_s=args.p1_duration
        )
        print("  -> P1:", json.dumps(results["P1"], ensure_ascii=False), flush=True)

        print("[P-4] 三机同时 RETURN 落点验证...", flush=True)
        results["P4"] = run_p4_return_landing(
            node, args.out_dir, args.date_tag, args.center_log
        )
        print("  -> P4:", json.dumps(results["P4"], ensure_ascii=False), flush=True)

        summary_json = args.out_dir / f"联调-{args.date_tag}-P1_P8-原始统计.json"
        summary_json.write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[DONE] 原始统计已写入 {summary_json}", flush=True)
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
