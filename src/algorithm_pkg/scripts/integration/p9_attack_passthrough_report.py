#!/usr/bin/env python3
"""P-9 纯规划侧自证：ATTACK 末段 20 m 穿越点与一阶滞后穿飞数值验证。

复用生产基线参数（``launch/algorithm.launch.py``）与 ``adapter_core.plan_drone``，
对 4 m/s 横穿、6 m/s 横穿与静止过靶锁存三个工况进行一阶滞后（gain=3.2、a_max=10 m/s²）
闭环仿真，输出：
  - ``联调-<日期>-P9-ATTACK穿透自证.csv``（工况汇总表）
  - ``联调-<日期>-P9-逐帧轨迹.csv``（每帧原始数据）
"""

from __future__ import annotations

import argparse
import ast
import csv
from dataclasses import dataclass
from datetime import date
from math import acos, degrees, hypot
from pathlib import Path
import re
import sys

PKG_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from algorithm_pkg.adapter_core import (  # noqa: E402
    DroneRuntime,
    TargetBuffer,
    plan_drone,
    should_publish,
)
from algorithm_pkg.algorithm_core import TargetState, _solve_intercept_roots  # noqa: E402
from algorithm_pkg.plan_params import PlanParams  # noqa: E402

DT = 0.05
T_START = 100.0
GAIN_P = 3.2
MAX_ACC = 10.0

_ENTRY_RE = re.compile(r"\{\s*'([a-z_]+)'\s*:\s*([^{}]+?)\s*\}")


def load_production_params() -> PlanParams:
    """从 launch/algorithm.launch.py 解析生产参数，避免手写副本漂移。"""
    launch_path = PKG_ROOT / "launch" / "algorithm.launch.py"
    text = launch_path.read_text(encoding="utf-8")
    values: dict[str, object] = {}
    for name, raw in _ENTRY_RE.findall(text):
        values[name] = ast.literal_eval(raw.strip().rstrip(","))
    return PlanParams(
        **{k: v for k, v in values.items() if k in PlanParams.__dataclass_fields__}
    )


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _segment_min_distance(
    p_prev: tuple[float, float, float],
    p_curr: tuple[float, float, float],
    t_prev: tuple[float, float, float],
    t_curr: tuple[float, float, float],
) -> float:
    """计算两帧之间相对线段到原点的最短 3D 距离（识别子步穿飞命中）。"""
    r0 = (p_prev[0] - t_prev[0], p_prev[1] - t_prev[1], p_prev[2] - t_prev[2])
    r1 = (p_curr[0] - t_curr[0], p_curr[1] - t_curr[1], p_curr[2] - t_curr[2])
    dr = (r1[0] - r0[0], r1[1] - r0[1], r1[2] - r0[2])
    denom = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]
    if denom <= 1e-12:
        return _dist3(p_prev, t_prev)
    s = max(0.0, min(1.0, -(r0[0] * dr[0] + r0[1] * dr[1] + r0[2] * dr[2]) / denom))
    closest = (r0[0] + s * dr[0], r0[1] + s * dr[1], r0[2] + s * dr[2])
    return hypot(closest[0], closest[1], closest[2])


def _step_lag_plant(
    own: tuple[float, float, float],
    vel: tuple[float, float, float],
    point: tuple[float, float, float],
    v_max: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """一阶滞后（gain=3.2）+ 10 m/s^2 加速度限幅动力学推进。"""
    dx = point[0] - own[0]
    dy = point[1] - own[1]
    dz = point[2] - own[2]
    dist = hypot(dx, dy, dz)
    if dist > 1e-6:
        speed_cmd = min(v_max, dist / DT)
        vel_cmd = (dx / dist * speed_cmd, dy / dist * speed_cmd, dz / dist * speed_cmd)
    else:
        vel_cmd = (0.0, 0.0, 0.0)

    ax = GAIN_P * (vel_cmd[0] - vel[0])
    ay = GAIN_P * (vel_cmd[1] - vel[1])
    az = GAIN_P * (vel_cmd[2] - vel[2])
    acc_norm = hypot(ax, ay, az)
    if acc_norm > MAX_ACC and acc_norm > 1e-9:
        scale = MAX_ACC / acc_norm
        ax, ay, az = ax * scale, ay * scale, az * scale

    new_vel = (vel[0] + ax * DT, vel[1] + ay * DT, vel[2] + az * DT)
    new_own = (
        own[0] + new_vel[0] * DT,
        own[1] + new_vel[1] * DT,
        own[2] + new_vel[2] * DT,
    )
    return new_own, new_vel


def _compute_base_point(
    own: tuple[float, float, float],
    target: TargetState,
    params: PlanParams,
) -> tuple[float, float, float]:
    """还原当前帧 ATTACK 穿越点的基准点（P_hit 或静止/单帧回退 target.position）。"""
    if target.velocity_valid:
        roots = _solve_intercept_roots(
            own, target, params.v_max_attack, params.t_go_max
        )
        if roots:
            t_go = roots[0]
            return (
                target.position[0] + target.velocity[0] * t_go,
                target.position[1] + target.velocity[1] * t_go,
                target.position[2] + target.velocity[2] * t_go,
            )
    return target.position


@dataclass(frozen=True)
class ScenarioSpec:
    """单个 P-9 验证工况定义。"""

    scenario_id: str
    label: str
    target_start: tuple[float, float, float]
    target_vel: tuple[float, float, float]
    run_seconds: float


SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        scenario_id="attack_cross_4mps",
        label="4 m/s 横穿",
        target_start=(25.0, 0.0, 10.0),
        target_vel=(0.0, 4.0, 0.0),
        run_seconds=3.4,
    ),
    ScenarioSpec(
        scenario_id="attack_cross_6mps",
        label="6 m/s 横穿",
        target_start=(25.0, 0.0, 10.0),
        target_vel=(0.0, 6.0, 0.0),
        run_seconds=3.6,
    ),
    ScenarioSpec(
        scenario_id="attack_static_latch",
        label="静止目标过靶锁存",
        target_start=(20.0, 0.0, 10.0),
        target_vel=(0.0, 0.0, 0.0),
        run_seconds=3.0,
    ),
)


def run_scenario(
    spec: ScenarioSpec, params: PlanParams
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """运行单个工况，返回汇总行与逐帧轨迹列表。"""
    buffer = TargetBuffer()
    runtime = DroneRuntime.create(params)
    own = (0.0, 0.0, 10.0)
    vel = (0.0, 0.0, 0.0)

    min_seg = float("inf")
    t_min = 0.0
    speed_at_pass = 0.0
    peak_speed = 0.0

    enter_20m_t: float | None = None
    enter_20m_reason = ""
    enter_20m_lead_dist = 0.0
    enter_20m_align_deg = 0.0
    enter_20m_speed = 0.0

    prev_reason: str | None = None
    prev_cmd_dir: tuple[float, float] | None = None
    switch_angle = 0.0
    switch_measured = False
    flips = 0
    post_pass_flips = 0
    passed_target = False

    trace_rows: list[dict[str, object]] = []
    total = int(round(spec.run_seconds / DT)) + 1

    for idx in range(total):
        t = round(DT * idx, 6)
        now = T_START + t
        truth = (
            spec.target_start[0] + spec.target_vel[0] * t,
            spec.target_start[1] + spec.target_vel[1] * t,
            spec.target_start[2] + spec.target_vel[2] * t,
        )
        buffer.offer(now, truth, now)
        target = buffer.predict(now, max_age=1.0, max_speed=20.0)
        assert target is not None

        res = plan_drone(
            runtime,
            "ATTACK",
            own,
            target,
            now,
            now,
            params,
            ego_velocity=vel,
        )
        assert should_publish(res) and res.point is not None

        horiz_dist = hypot(truth[0] - own[0], truth[1] - own[1])
        own_speed = hypot(vel[0], vel[1], vel[2])
        peak_speed = max(peak_speed, own_speed)

        base_pt = _compute_base_point(own, target, params)
        lead_vec = (
            res.point[0] - base_pt[0],
            res.point[1] - base_pt[1],
            res.point[2] - base_pt[2],
        )
        lead_dist = hypot(*lead_vec)
        app_vec = (
            base_pt[0] - own[0],
            base_pt[1] - own[1],
            base_pt[2] - own[2],
        )
        app_norm = hypot(*app_vec)
        if lead_dist > 1e-6 and app_norm > 1e-6:
            cos_a = max(
                -1.0,
                min(
                    1.0,
                    (
                        lead_vec[0] * app_vec[0]
                        + lead_vec[1] * app_vec[1]
                        + lead_vec[2] * app_vec[2]
                    )
                    / (lead_dist * app_norm),
                ),
            )
            align_deg = degrees(acos(cos_a))
        else:
            align_deg = 0.0

        if horiz_dist <= params.attack_pass_distance and enter_20m_t is None:
            enter_20m_t = t
            enter_20m_reason = res.reason
            enter_20m_lead_dist = lead_dist
            enter_20m_align_deg = align_deg
            enter_20m_speed = own_speed

        cdx = res.point[0] - own[0]
        cdy = res.point[1] - own[1]
        cnorm = hypot(cdx, cdy)
        if cnorm > 0.2:
            cmd_dir = (cdx / cnorm, cdy / cnorm)
            if prev_cmd_dir is not None:
                dot = max(
                    -1.0,
                    min(1.0, prev_cmd_dir[0] * cmd_dir[0] + prev_cmd_dir[1] * cmd_dir[1]),
                )
                if (
                    prev_reason == "intercept_point"
                    and res.reason == "attack_pass_through"
                    and not switch_measured
                ):
                    switch_angle = degrees(acos(dot))
                    switch_measured = True
                if dot < 0.0:
                    flips += 1
                    if passed_target:
                        post_pass_flips += 1
            prev_cmd_dir = cmd_dir
        prev_reason = res.reason

        next_own, next_vel = _step_lag_plant(own, vel, res.point, params.v_max_attack)
        next_truth = (
            spec.target_start[0] + spec.target_vel[0] * (t + DT),
            spec.target_start[1] + spec.target_vel[1] * (t + DT),
            spec.target_start[2] + spec.target_vel[2] * (t + DT),
        )
        seg = _segment_min_distance(own, next_own, truth, next_truth)
        if seg < min_seg:
            min_seg = seg
            t_min = t
            speed_at_pass = hypot(next_vel[0], next_vel[1], next_vel[2])

        trace_rows.append(
            {
                "scenario_id": spec.scenario_id,
                "t_s": f"{t:.2f}",
                "own_x_m": f"{own[0]:.3f}",
                "own_y_m": f"{own[1]:.3f}",
                "own_z_m": f"{own[2]:.3f}",
                "own_speed_mps": f"{own_speed:.3f}",
                "target_x_m": f"{truth[0]:.3f}",
                "target_y_m": f"{truth[1]:.3f}",
                "target_z_m": f"{truth[2]:.3f}",
                "horiz_dist_m": f"{horiz_dist:.3f}",
                "reason": res.reason,
                "cmd_x_m": f"{res.point[0]:.3f}",
                "cmd_y_m": f"{res.point[1]:.3f}",
                "cmd_z_m": f"{res.point[2]:.3f}",
                "lead_from_base_m": f"{lead_dist:.3f}",
                "align_deg": f"{align_deg:.2f}",
                "seg_dist_m": f"{seg:.4f}",
            }
        )

        if next_own[0] >= next_truth[0] - 0.5:
            passed_target = True
        own, vel = next_own, next_vel

    summary = {
        "scenario_id": spec.scenario_id,
        "label": spec.label,
        "v_max_attack_mps": f"{params.v_max_attack:.2f}",
        "attack_pass_distance_m": f"{params.attack_pass_distance:.1f}",
        "attack_pass_lead_m": f"{params.attack_pass_lead:.1f}",
        "enter_20m_t_s": f"{enter_20m_t:.2f}" if enter_20m_t is not None else "",
        "enter_20m_reason": enter_20m_reason,
        "enter_20m_lead_m": f"{enter_20m_lead_dist:.3f}",
        "enter_20m_align_deg": f"{enter_20m_align_deg:.2f}",
        "enter_20m_speed_mps": f"{enter_20m_speed:.3f}",
        "switch_angle_deg": f"{switch_angle:.2f}",
        "min_seg_dist_m": f"{min_seg:.4f}",
        "t_pass_s": f"{t_min:.2f}",
        "speed_at_pass_mps": f"{speed_at_pass:.3f}",
        "peak_speed_mps": f"{peak_speed:.3f}",
        "speed_ge_8_pass": str(speed_at_pass >= 8.0),
        "post_pass_flips": str(post_pass_flips),
        "total_flips": str(flips),
        "end_own_x_m": f"{own[0]:.2f}",
    }
    return summary, trace_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 P-9 ATTACK 穿越纯规划自证数据表")
    today = date.today().isoformat()
    default_out = PKG_ROOT / "docs" / f"联调-{today}"
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--date-tag", default=today)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    params = load_production_params()

    summaries: list[dict[str, object]] = []
    all_traces: list[dict[str, object]] = []
    for spec in SCENARIOS:
        s, traces = run_scenario(spec, params)
        summaries.append(s)
        all_traces.extend(traces)

    summary_csv = args.out_dir / f"联调-{args.date_tag}-P9-ATTACK穿透自证.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    trace_csv = args.out_dir / f"联调-{args.date_tag}-P9-逐帧轨迹.csv"
    with trace_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_traces[0].keys()))
        writer.writeheader()
        writer.writerows(all_traces)

    print(f"wrote {summary_csv}")
    print(f"wrote {trace_csv}")
    for s in summaries:
        print(
            f"[{s['scenario_id']}] enter_20m={s['enter_20m_t_s']}s({s['enter_20m_reason']}) "
            f"lead={s['enter_20m_lead_m']}m align={s['enter_20m_align_deg']}deg "
            f"switch={s['switch_angle_deg']}deg min_seg={s['min_seg_dist_m']}m@{s['t_pass_s']}s "
            f"v_pass={s['speed_at_pass_mps']}m/s v_peak={s['peak_speed_mps']}m/s "
            f"flips={s['total_flips']}(post={s['post_pass_flips']}) end_x={s['end_own_x_m']}m"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
