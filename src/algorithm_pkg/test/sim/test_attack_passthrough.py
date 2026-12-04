"""多帧 ATTACK 末段穿越测试：拦截提前量穿透（4/6 m/s 横穿）与过靶方向锁存。

验证 `ATTACK` 在水平 20 m 内启用拦截提前量穿越点与近距方向锁存后的真实追击效果：
1. 20 m 内仍基于速度闭合解出拦截点 `P_hit`，再沿 `own -> P_hit` 延伸 `10 m` 作为
   穿越虚拟点，使 4 m/s 与 6 m/s 横穿目标的 20 m 边界切换角接近 0°、脱靶量 < 0.5 m；
2. 进入 `<= 3 m` 近距圈并穿飞到目标后方时，方向锁存保持固定前向穿透点，不再因
   己方飞过目标而在 20 m 边界或目标前后发生 180° 锯齿回折，直穿至 `30 m` 穿透锚点。
"""

from math import acos, degrees, hypot

from algorithm_pkg.adapter_core import (
    DroneRuntime,
    TargetBuffer,
    plan_drone,
    should_publish,
)
from support.params import PRODUCTION_PARAMS

DT = 0.05
T_START = 100.0
GAIN_P = 3.2
MAX_ACC = 10.0


def _dist3(a, b) -> float:
    return hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _segment_min_distance(p_prev, p_curr, t_prev, t_curr) -> float:
    """计算两帧之间相对线段到原点的最短 3D 距离（识别高速运动目标子步穿飞命中）。"""
    r0 = (p_prev[0] - t_prev[0], p_prev[1] - t_prev[1], p_prev[2] - t_prev[2])
    r1 = (p_curr[0] - t_curr[0], p_curr[1] - t_curr[1], p_curr[2] - t_curr[2])
    dr = (r1[0] - r0[0], r1[1] - r0[1], r1[2] - r0[2])
    denom = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]
    if denom <= 1e-12:
        return _dist3(p_prev, t_prev)
    t = max(0.0, min(1.0, -(r0[0] * dr[0] + r0[1] * dr[1] + r0[2] * dr[2]) / denom))
    closest = (r0[0] + t * dr[0], r0[1] + t * dr[1], r0[2] + t * dr[2])
    return hypot(closest[0], closest[1], closest[2])


def _step_lag_plant(own, vel, point, v_max: float):
    """用一阶滞后 + 10 m/s^2 加速度限幅模型推进己方状态（比理想瞬时折返更贴近 PX4）。"""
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


def _run_attack_sim(
    *,
    target_start,
    target_vel,
    run_seconds: float,
    scenario_chart,
    series_name: str,
    headline: str,
    subtitle: str,
    note: str,
):
    buffer = TargetBuffer()
    runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    own = (0.0, 0.0, 10.0)
    vel = (0.0, 0.0, 0.0)

    min_seg = float("inf")
    t_min = None
    t_pass_start = None
    prev_reason = None
    prev_cmd_dir = None
    switch_angle = None
    flips = 0
    post_pass_flips = 0
    passed_target = False

    scenario_chart.configure(headline=headline, subtitle=subtitle)
    scenario_chart.note(note)

    total = int(round(run_seconds / DT)) + 1
    for idx in range(total):
        t = DT * idx
        now = T_START + t
        truth = (
            target_start[0] + target_vel[0] * t,
            target_start[1] + target_vel[1] * t,
            target_start[2] + target_vel[2] * t,
        )
        buffer.offer(now, truth, now)
        target = buffer.predict(now, max_age=1.0, max_speed=20.0)

        res = plan_drone(
            runtime,
            "ATTACK",
            own,
            target,
            now,
            now,
            PRODUCTION_PARAMS,
            ego_velocity=vel,
        )
        assert should_publish(res)
        assert res.point is not None

        if res.reason == "attack_pass_through" and t_pass_start is None:
            t_pass_start = now
            scenario_chart.event(now, "进入 20 m 穿越窗")
            scenario_chart.band(now, T_START + run_seconds, "20 m 穿透与锁存段", "#E4F0E8")

        cdx = res.point[0] - own[0]
        cdy = res.point[1] - own[1]
        cnorm = hypot(cdx, cdy)
        if cnorm > 0.2:
            cmd_dir = (cdx / cnorm, cdy / cnorm)
            if prev_cmd_dir is not None:
                dot = max(-1.0, min(1.0, prev_cmd_dir[0] * cmd_dir[0] + prev_cmd_dir[1] * cmd_dir[1]))
                if (
                    prev_reason == "intercept_point"
                    and res.reason == "attack_pass_through"
                    and switch_angle is None
                ):
                    switch_angle = degrees(acos(dot))
                if dot < 0.0:
                    flips += 1
                    if passed_target:
                        post_pass_flips += 1
            prev_cmd_dir = cmd_dir
        prev_reason = res.reason

        scenario_chart.add(
            now,
            own=own,
            target=target.position if target is not None else truth,
            truth=truth,
            point=res.point,
            level=res.level,
            reason=res.reason,
            series=series_name,
            own_truth=own,
        )

        next_own, next_vel = _step_lag_plant(own, vel, res.point, PRODUCTION_PARAMS.v_max_attack)
        next_truth = (
            target_start[0] + target_vel[0] * (t + DT),
            target_start[1] + target_vel[1] * (t + DT),
            target_start[2] + target_vel[2] * (t + DT),
        )
        seg = _segment_min_distance(own, next_own, truth, next_truth)
        if seg < min_seg:
            min_seg = seg
            t_min = t
        if next_own[0] >= next_truth[0] - 0.5:
            passed_target = True
        own, vel = next_own, next_vel

    if t_min is not None:
        scenario_chart.event(T_START + t_min, f"最近穿飞 {min_seg:.2f} m")

    return {
        "min_seg": min_seg,
        "t_min": t_min,
        "switch_angle": switch_angle if switch_angle is not None else 0.0,
        "flips": flips,
        "post_pass_flips": post_pass_flips,
        "end_own": own,
    }


def test_multiframe_attack_crossing_4mps_hits_cleanly(measured, scenario_chart):
    """场景：4 m/s 横穿目标在 20 m 内应沿拦截点延伸穿透，不应切回滞后尾追。

    操作：己方从 (0,0,10) 以生产 ATTACK 速度（12.4 m/s）与一阶滞后动力学追击
          (25, 4t, 10) 横穿目标，持续 3.4 s，统计 20 m 边界切换角与最小脱靶距离。
    输入：生产基线参数，attack_pass_distance=20.0 m，attack_pass_lead=10.0 m。
    预期：20 m 切换角 < 5°（无 59° 瞬间回折），连续段最短脱靶距离 < 0.5 m，顺利穿飞。
    """
    stats = _run_attack_sim(
        target_start=(25.0, 0.0, 10.0),
        target_vel=(0.0, 4.0, 0.0),
        run_seconds=3.4,
        scenario_chart=scenario_chart,
        series_name="attack_cross_4mps",
        headline="ATTACK 横穿 4 m/s：20 m 拦截提前量穿飞（< 1° 平滑切换，命中 < 0.5 m）",
        subtitle="己方 (0,0,10) 从零加速追击 (25, 4t, 10)，一阶滞后 gain=3.2、a_max=10 m/s²；"
                 "若仅指 P_target 会在 20 m 处 59.3° 回折并脱靶。",
        note="参数：attack_pass_distance=20.0 m，attack_pass_lead=10.0 m，v_max_attack=12.4 m/s。\n"
             "观察：20 m 切入穿透窗时，发点方向与拦截提前量共线，无向后回折，顺利穿飞命中。",
    )
    assert stats["min_seg"] < 0.5
    assert stats["switch_angle"] < 5.0
    assert stats["post_pass_flips"] == 0

    measured(
        f"min_seg={stats['min_seg']:.3f} m @ {stats['t_min']:.2f} s; "
        f"switch_angle={stats['switch_angle']:.1f} deg; "
        f"post_pass_flips={stats['post_pass_flips']}; end_x={stats['end_own'][0]:.2f} m"
    )


def test_multiframe_attack_crossing_6mps_hits_cleanly(measured, scenario_chart):
    """场景：6 m/s 高速横穿目标下，拦截提前量穿透仍须保证精准穿飞。

    操作：己方从 (0,0,10) 追击 (25, 6t, 10) 高速横穿目标，持续 3.6 s。
    输入：生产基线参数 + 一阶滞后动力学模型（gain=3.2, max_acc=10 m/s^2）。
    预期：20 m 边界切换角 < 5°，连续段最短脱靶距离 < 0.5 m，过靶后无回折。
    """
    stats = _run_attack_sim(
        target_start=(25.0, 0.0, 10.0),
        target_vel=(0.0, 6.0, 0.0),
        run_seconds=3.6,
        scenario_chart=scenario_chart,
        series_name="attack_cross_6mps",
        headline="ATTACK 横穿 6 m/s：高速横穿仍实现 < 2° 平滑穿飞（命中 < 0.5 m）",
        subtitle="己方 (0,0,10) 从零加速追击 (25, 6t, 10)，验证大横向速度下 20 m 拦截延伸穿透的鲁棒性。",
        note="参数：attack_pass_distance=20.0 m，attack_pass_lead=10.0 m，v_max_attack=12.4 m/s。\n"
             "观察：即便横向速度 6 m/s（全速近一半），20 m 切换仍无明显偏折且连续脱靶 < 0.5 m。",
    )
    assert stats["min_seg"] < 0.5
    assert stats["switch_angle"] < 5.0
    assert stats["post_pass_flips"] == 0

    measured(
        f"min_seg={stats['min_seg']:.3f} m @ {stats['t_min']:.2f} s; "
        f"switch_angle={stats['switch_angle']:.1f} deg; "
        f"post_pass_flips={stats['post_pass_flips']}; end_x={stats['end_own'][0]:.2f} m"
    )


def test_multiframe_attack_postpass_latches_without_flip(measured, scenario_chart):
    """场景：穿飞命中静止目标后继续运行 1.35 s，近距方向锁存阻止过靶 180° 往返振荡。

    操作：己方从 (0,0,10) 攻击静止目标 (20,0,10)，共运行 3.0 s（约 1.65 s 命中后
          继续飞行至目标后方 10 m 穿透锚点 (30,0,10)）。
    输入：生产基线参数，attack_pass_distance=20.0 m，attack_pass_lead=10.0 m。
    预期：全程 180° 反向翻转次数 flips=0（无锁存对照会来回翻转 32 次），最终平滑
          抵达并稳于 (30,0,10) 附近（end_x > 29.0 m）。
    """
    stats = _run_attack_sim(
        target_start=(20.0, 0.0, 10.0),
        target_vel=(0.0, 0.0, 0.0),
        run_seconds=3.0,
        scenario_chart=scenario_chart,
        series_name="attack_postpass_latch",
        headline="ATTACK 过靶方向锁存：穿飞后单向直抵 30 m 穿透点，零 180° 来回振荡",
        subtitle="目标静止于 (20,0,10)，己方穿飞后继续运行至 3.0 s；"
                 "无锁存时会在目标后方发生 32 次 180° 锯齿回折。",
        note="参数：<= 3.0 m 触发过靶方向锁存并固定穿透锚点 (30,0,10)。\n"
             "观察：1.65 s 穿飞后 X 坐标单调滑过 20 m 并稳定在 30 m，无任何锯齿往返。",
    )
    assert stats["min_seg"] < 0.5
    assert stats["flips"] == 0
    assert stats["end_own"][0] > 29.0

    measured(
        f"min_seg={stats['min_seg']:.3f} m @ {stats['t_min']:.2f} s; "
        f"flips={stats['flips']}; end_x={stats['end_own'][0]:.2f} m"
    )
