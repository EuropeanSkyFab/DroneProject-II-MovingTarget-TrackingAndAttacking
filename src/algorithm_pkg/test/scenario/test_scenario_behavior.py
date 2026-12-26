"""情景 1～7 的单点行为测试：从公开入口跑完整数据流，每个用例出图。

多帧降级测试在 ``test/sim/test_multiframe_degrade.py``；情景 8～10
不做单点。

每个用例对应一个情景，只断言业务结果（发不发点、点的位置、reason、
级别），时间线通过 ``measured()`` 打到终端。与单元测试的分工：

- 单元测试验证单个函数的边界；
- 本文件验证“连续若干帧、按生产参数”时，整条链路是否还满足约定。

参数取 launch 的运行值，不是 ``PlanParams()`` 的宪章兜底值。
"""

from math import hypot

import pytest

from algorithm_pkg.adapter_core import (
    DroneRuntime,
    TargetBuffer,
    payload,
    plan_drone,
    should_publish,
)
from algorithm_pkg.algorithm_core import TargetSample, predict_target
from support.params import PRODUCTION_PARAMS



def _fmt(point):
    """把三维点格式化成终端时间线用的短字符串。"""
    if point is None:
        return "None"
    return f"({point[0]:.2f},{point[1]:.2f},{point[2]:.2f})"


def test_scenario1_hover_holds_entry_anchor(measured, scenario_chart):
    """场景：目标从未出现，drone_1 第 1 帧在 (10, 20, 5) m，之后每帧向东漂 2 m；指令 HOVER。

    预期：第 1 帧锚点为 (10, 20, 5)；之后己方位置变到 (12,20,5)…(18,20,5)，
    发点仍是第 1 帧锚点，reason=hover_hold，stamp 用发布时刻、
    source_stamp 用当前己方时刻，级别一直 NORMAL；目标缺失不进入降级状态机。
    """
    runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    anchor = (10.0, 20.0, 5.0)
    timeline = []

    scenario_chart.configure(
        headline="HOVER：进入时锚点固定，己方漂 8 m 后发点仍是 (10,20,5)",
        subtitle="参数：生产基线 v_max=4.50 m/s，50 Hz 分档步长 0.09/0.152/0.248 m/帧；"
                 "5 帧，50 Hz；目标缺失不驱动降级状态机。",
    )

    for frame in range(5):
        now = 100.0 + 0.02 * frame
        own = (10.0 + 2.0 * frame, 20.0, 5.0)
        result = plan_drone(
            runtime,
            "HOVER",
            own,
            None,
            ego_stamp=now,
            now=now,
            params=PRODUCTION_PARAMS,
        )

        assert should_publish(result), f"第 {frame + 1} 帧不该停发"
        assert result.point == pytest.approx(anchor)
        assert result.reason == "hover_hold"
        assert result.level == "NORMAL"
        assert result.action == "HOVER"
        assert result.source_stamp == pytest.approx(now)

        data = payload("drone_1", now, result)
        assert data["action"] == "HOVER"
        assert (data["x"], data["y"], data["z"]) == pytest.approx(anchor)
        assert data["stamp"] == pytest.approx(now)
        assert data["source_stamp"] == pytest.approx(now)
        scenario_chart.add(
            now, own=own, target=None, point=result.point,
            level=result.level, reason=result.reason, series="HOVER",
        )
        timeline.append(
            f"t={now:.2f}s own_x={own[0]:.1f} 发点_x={data['x']:.1f} "
            f"stamp={data['stamp']:.2f}"
        )

    # HOVER 是中枢动作，P3 直接透传：连续 5 帧没有目标，FSM 也不该被驱动。
    assert runtime.fsm.bad_frames == 0
    assert runtime.fsm.last_event.reason == "init"
    assert runtime.fsm.level.value == "NORMAL"

    measured(" | ".join(timeline))


def test_scenario2_single_frame_target_is_not_chased(measured, scenario_chart):
    """场景：目标只在 t=100.00 s 出现一帧，位置 (30,10,5) m；己方在 (28,10,5) m，随后 5 帧目标消失。

    预期：单帧估不出速度，velocity_valid=False。TRACK 不做前向引导，只发最后
    位置方向上的 0.09 m 点（50 Hz）；INTERCEPT 首帧以 velocity_unavailable 拒发，目标
    消失连续 5 帧（n_enter=5）后进 L1 也只发保持点，不追。
    """
    own = (28.0, 10.0, 5.0)
    scenario_chart.configure(
        headline="单帧目标：估不出速度，TRACK 只发 0.09 m，INTERCEPT 拒发",
        subtitle="目标只在 t=100.00 s 出现一帧；v_max=4.50 m/s，"
                 "v_max_intercept=7.60 m/s，50 Hz TRACK 步长 0.09 m/帧。",
    )
    target = predict_target(
        [TargetSample(stamp=100.0, x=30.0, y=10.0, z=5.0)],
        now=100.0,
        max_age=1.0,
        max_speed=15.0,
    )
    assert target is not None
    assert target.velocity == pytest.approx((0.0, 0.0, 0.0))
    assert target.velocity_valid is False

    track_runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    intercept_runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    timeline = []

    track1 = plan_drone(
        track_runtime, "TRACK", own, target, 100.0, 100.0, PRODUCTION_PARAMS
    )
    intercept1 = plan_drone(
        intercept_runtime, "INTERCEPT", own, target, 100.0, 100.0, PRODUCTION_PARAMS
    )

    assert should_publish(track1)
    assert track1.reason == "track_target_point"
    assert track1.point == pytest.approx((28.09, 10.0, 5.0))
    assert abs(track1.point[0] - own[0]) == pytest.approx(0.09)
    assert not should_publish(intercept1)
    assert intercept1.reason == "velocity_unavailable"
    assert intercept1.level == "NORMAL"
    scenario_chart.add(100.0, own=own, target=target.position,
                       point=track1.point, level=track1.level,
                       reason=track1.reason, series="TRACK")
    scenario_chart.add(100.0, own=own, target=target.position,
                       point=intercept1.point, level=intercept1.level,
                       reason=intercept1.reason, series="INTERCEPT")
    timeline.append(
        "t=100.00s 目标出现1帧 "
        f"TRACK 发点={_fmt(track1.point)} reason={track1.reason} | "
        f"INTERCEPT 不发 reason={intercept1.reason}"
    )

    for step in range(1, 5):
        now = 100.0 + 0.02 * step
        track_miss = plan_drone(
            track_runtime, "TRACK", own, None, now, now, PRODUCTION_PARAMS
        )
        intercept_miss = plan_drone(
            intercept_runtime, "INTERCEPT", own, None, now, now, PRODUCTION_PARAMS
        )
        assert not should_publish(track_miss)
        assert not should_publish(intercept_miss)
        assert track_miss.reason == "target_missing"
        assert intercept_miss.reason == "target_missing"
        assert track_miss.level == "NORMAL"
        scenario_chart.add(now, own=own, target=None, point=track_miss.point,
                           level=track_miss.level, reason=track_miss.reason,
                           series="TRACK")
        scenario_chart.add(now, own=own, target=None, point=intercept_miss.point,
                           level=intercept_miss.level, reason=intercept_miss.reason,
                           series="INTERCEPT")
    timeline.append(
        "t=100.02~100.08s 目标消失前4帧 "
        "TRACK/INTERCEPT 都不发 reason=target_missing"
    )

    track_l1 = plan_drone(
        track_runtime, "TRACK", own, None, 100.10, 100.10, PRODUCTION_PARAMS
    )
    intercept_l1 = plan_drone(
        intercept_runtime, "INTERCEPT", own, None, 100.10, 100.10, PRODUCTION_PARAMS
    )
    assert track_l1.level == "EXTRAPOLATING"
    assert track_l1.reason == "track_target_point"
    assert track_l1.point == pytest.approx((28.09, 10.0, 5.0))
    assert intercept_l1.level == "EXTRAPOLATING"
    assert intercept_l1.reason == "hold_fallback_velocity_unavailable"
    assert intercept_l1.point == pytest.approx(own)
    scenario_chart.add(100.10, own=own, target=None, point=track_l1.point,
                       level=track_l1.level, reason=track_l1.reason,
                       series="TRACK")
    scenario_chart.add(100.10, own=own, target=None, point=intercept_l1.point,
                       level=intercept_l1.level, reason=intercept_l1.reason,
                       series="INTERCEPT")
    timeline.append(
        "t=100.10s 目标消失第5帧 进 L1 "
        f"TRACK 发点={_fmt(track_l1.point)} reason={track_l1.reason} | "
        f"INTERCEPT 保持={_fmt(intercept_l1.point)} "
        f"reason={intercept_l1.reason}"
    )

    # 没有任何一帧把点推到目标最后位置，更没有按 4 m/s 做提前量。
    assert track1.point != target.position
    assert track_l1.point != target.position
    assert intercept_l1.point != target.position

    measured(" | ".join(timeline))


def test_scenario3_constant_velocity_is_estimated_and_extrapolated(measured, scenario_chart):
    """场景：目标从 (20,0,10) m 以 4 m/s 沿 +x 匀速直线飞，50 Hz 连采 5 帧；now=100.18 s 时规划。

    预期：P1 用 5 帧最小二乘拟合出 v=(4,0,0)，把最新采样外推到
    (20.72,0,10)。TRACK 叠加 0.5 s 前向引导到 (22.72,0,10) 并受 50 Hz 步长 0.09 m 裁剪
    发 (20.99,0,10)（reason=track_lead_point）；INTERCEPT 解出
    t_go≈5.762 s，原始拦截点≈(43.77,0,10)，受 50 Hz INTERCEPT 步长 0.152 裁剪
    后发 (0.152,0,10)。
    """
    buffer = TargetBuffer()
    for frame in range(5):
        stamp = 100.0 + 0.02 * frame
        buffer.offer(
            stamp,
            (20.0 + 4.0 * (stamp - 100.0), 0.0, 10.0),
            stamp,
        )

    state = buffer.predict(100.18, max_age=1.0, max_speed=15.0)
    assert state is not None
    assert state.velocity == pytest.approx((4.0, 0.0, 0.0))
    scenario_chart.configure(
        headline="匀速目标：5 帧拟合 4 m/s，TRACK 前向引导，INTERCEPT 取最早根",
        subtitle="目标外推到 (20.72,0,10)，TRACK 引导到 (22.72,0,10)；"
                 "50 Hz TRACK 步长 0.09、INTERCEPT 步长 0.152。",
    )
    assert state.position == pytest.approx((20.72, 0.0, 10.0))
    assert state.velocity_valid is True
    assert state.age == pytest.approx(0.10)

    track_runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    track = plan_drone(
        track_runtime,
        "TRACK",
        (20.9, 0.0, 10.0),
        state,
        100.18,
        100.18,
        PRODUCTION_PARAMS,
    )
    assert should_publish(track)
    assert track.point == pytest.approx((20.99, 0.0, 10.0))
    assert track.reason == "track_lead_point"
    assert track.level == "NORMAL"

    intercept_runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    intercept = plan_drone(
        intercept_runtime,
        "INTERCEPT",
        (0.0, 0.0, 10.0),
        state,
        100.18,
        100.18,
        PRODUCTION_PARAMS,
    )
    assert should_publish(intercept)
    assert intercept.reachable is True
    assert intercept.reason == "intercept_point"
    assert intercept.t_go == pytest.approx(5.7556, abs=1e-2)
    raw_point_x = state.position[0] + state.velocity[0] * intercept.t_go
    assert raw_point_x == pytest.approx(43.74, abs=5e-2)
    assert intercept.point == pytest.approx((0.152, 0.0, 10.0))
    assert intercept.clipped is True
    scenario_chart.add(100.18, own=(20.9, 0.0, 10.0),
                       target=state.position, point=track.point,
                       level=track.level, reason=track.reason,
                       series="TRACK")
    scenario_chart.add(100.18, own=(0.0, 0.0, 10.0),
                       target=state.position, point=intercept.point,
                       level=intercept.level, reason=intercept.reason,
                       series="INTERCEPT")

    measured(
        "5 帧拟合 v=(4.00,0,0)，外推 now=100.18 → (20.72,0,10) | "
        f"TRACK 发点={_fmt(track.point)} reason={track.reason} | "
        f"INTERCEPT t_go={intercept.t_go:.3f}s "
        f"原始点=({raw_point_x:.2f},0,10) "
        f"max_step 裁剪后={_fmt(intercept.point)} reason={intercept.reason}"
    )


def test_scenario4_crossing_target_takes_earliest_intercept_root(measured, scenario_chart):
    """场景：目标在 (10,10,5) m 以 10 m/s 向西横穿，己方在 (0,0,5) m；v_max_intercept=7.60 m/s。

    预期：目标比己方快，但朝己方一侧横穿，拦截方程有两个正根：
    t1≈1.435 s、t2≈3.300 s。代码取最早 t1。原始拦截点约 (-4.35,10,5)，
    距己方 10.90 m = 7.6×1.435；50 Hz 受 INTERCEPT 步长 0.152 裁剪后点距己方
    0.152 m。
    """
    state = predict_target(
        [
            TargetSample(stamp=99.98, x=10.2, y=10.0, z=5.0),
            TargetSample(stamp=100.0, x=10.0, y=10.0, z=5.0),
        ],
        now=100.0,
        max_age=1.0,
        max_speed=15.0,
    )
    assert state is not None
    assert state.velocity == pytest.approx((-10.0, 0.0, 0.0))
    assert state.velocity_valid is True

    runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    result = plan_drone(
        runtime,
        "INTERCEPT",
        (0.0, 0.0, 5.0),
        state,
        100.0,
        100.0,
        PRODUCTION_PARAMS,
    )

    scenario_chart.configure(
        headline="横穿目标：两个正根，取最早的可达根 t=1.435 s",
        subtitle="目标 (10,10,5) 以 10 m/s 向西横穿，己方 (0,0,5)，"
                 "v_max_intercept=7.60 m/s；原始点 (-4.35,10,5)，"
                 "50 Hz INTERCEPT 步长 0.152 裁剪到 0.152 m。",
    )

    assert should_publish(result)
    assert result.reachable is True
    assert result.reason == "intercept_point"
    assert result.t_go == pytest.approx(1.4348, abs=1e-3)
    assert result.t_go < 3.3001

    raw_point = (
        state.position[0] + state.velocity[0] * result.t_go,
        state.position[1] + state.velocity[1] * result.t_go,
        state.position[2] + state.velocity[2] * result.t_go,
    )
    assert raw_point[0] == pytest.approx(-4.3477, abs=1e-2)
    assert raw_point[1] == pytest.approx(10.0)
    assert raw_point[2] == pytest.approx(5.0)
    assert hypot(
        raw_point[0], raw_point[1], raw_point[2] - 5.0
    ) == pytest.approx(PRODUCTION_PARAMS.v_max_intercept * result.t_go, abs=1e-2)

    assert hypot(
        result.point[0], result.point[1], result.point[2] - 5.0
    ) == pytest.approx(0.152)
    assert result.clipped is True
    scenario_chart.add(100.0, own=(0.0, 0.0, 5.0),
                       target=state.position, point=result.point,
                       level=result.level, reason=result.reason,
                       series="INTERCEPT")

    measured(
        "目标 (10,10,5) 以 10 m/s 向西横穿；两个正根 "
        f"t1=1.435s、t2=3.300s，取 t1={result.t_go:.3f}s | "
        f"原始拦截点=({raw_point[0]:.2f},{raw_point[1]:.2f},{raw_point[2]:.2f}) "
        f"距己方 {PRODUCTION_PARAMS.v_max_intercept * result.t_go:.2f}m | "
        f"max_step 裁剪后={_fmt(result.point)}，距己方 0.152m"
    )


def test_scenario5_faster_target_without_solution_uses_tail_point(measured, scenario_chart):
    """场景：目标在 (30,0,10) m 以 10 m/s 沿 +x 远离，己方在 (0,0,10) m；v_max_intercept=7.60 m/s，d_tail=4.0 m。连跑两帧。

    预期：目标比己方快且远离，拦截方程没有正根。INTERCEPT 发目标后方
    4 m 的尾随点，reachable=False，但仍发布；50 Hz INTERCEPT 步长 0.152 把本帧点
    裁到 (0.152,0,10)。
    """
    buffer = TargetBuffer()
    buffer.offer(99.98, (29.8, 0.0, 10.0), 99.98)
    buffer.offer(100.0, (30.0, 0.0, 10.0), 100.0)

    state1 = buffer.predict(100.0, max_age=1.0, max_speed=15.0)
    assert state1 is not None
    assert state1.velocity == pytest.approx((10.0, 0.0, 0.0))
    assert state1.velocity_valid is True
    assert state1.position == pytest.approx((30.0, 0.0, 10.0))
    assert PRODUCTION_PARAMS.v_max_intercept < state1.velocity[0]

    runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    result1 = plan_drone(
        runtime,
        "INTERCEPT",
        (0.0, 0.0, 10.0),
        state1,
        100.0,
        100.0,
        PRODUCTION_PARAMS,
    )

    raw_tail1 = (
        state1.position[0] - PRODUCTION_PARAMS.d_tail,
        state1.position[1],
        state1.position[2],
    )
    assert raw_tail1 == pytest.approx((26.0, 0.0, 10.0))
    assert state1.position[0] - raw_tail1[0] == pytest.approx(
        PRODUCTION_PARAMS.d_tail
    )
    assert should_publish(result1)
    assert result1.reachable is False
    assert result1.reason == "fallback_tail"
    assert result1.t_go is None
    assert result1.point == pytest.approx((0.152, 0.0, 10.0))
    assert hypot(
        result1.point[0], result1.point[1], result1.point[2] - 10.0
    ) == pytest.approx(0.152)
    assert result1.clipped is True
    scenario_chart.configure(
        headline="目标 10 m/s 远离：INTERCEPT 无解，发目标后方 4 m 尾随点",
        subtitle="目标 (30,0,10) 以 10 m/s 沿 +x 逃离，己方 (0,0,10)，"
                 "v_max_intercept=7.60 m/s，d_tail=4.0 m，50 Hz INTERCEPT 步长 0.152 m/帧。",
        mode="decision",
        decision={
            "extra_points": [
                (0.0, 0.0, "己方 (0,0)", "#2F5D8A", "s"),
                (
                    26.0, 0.0, "尾随点原值 (26,0)", "#2E7D32", "*",
                    (16.0, 2.2),
                ),
            ],
            "arrows": [(30.0, 0.0, 40.0, 0.0, "10 m/s 逃离", "#D55E00")],
            "texts": [
                (11.0, 3.2, "目标速度 10 m/s 大于拦截上限 7.60 m/s"),
                (5.0, -2.6, "拦截方程无正根：尾随点仍发布，下一帧可能重解"),
            ],
            "note": "reachable=False，reason=fallback_tail；"
                    "INTERCEPT 步长把本帧点截到 (0.152,0,10)。",
            "xlim": (-2.0, 42.0),
            "ylim": (-5.0, 5.0),
            "pursuit": {
                "target_x0": 30.0,
                "target_speed": 10.0,
                "own_speed": 7.60,
                "duration": 8.0,
                "note": "8 s 时：目标 110 m，己方最多 60.8 m",
            },
        },
    )
    scenario_chart.add(100.0, own=(0.0, 0.0, 10.0),
                       target=state1.position, point=result1.point,
                       level=result1.level, reason=result1.reason,
                       series="INTERCEPT")

    buffer.offer(100.02, (30.2, 0.0, 10.0), 100.02)
    state2 = buffer.predict(100.02, max_age=1.0, max_speed=15.0)
    assert state2 is not None
    assert state2.position == pytest.approx((30.2, 0.0, 10.0))

    result2 = plan_drone(
        runtime,
        "INTERCEPT",
        (0.0, 0.0, 10.0),
        state2,
        100.02,
        100.02,
        PRODUCTION_PARAMS,
    )

    raw_tail2 = (
        state2.position[0] - PRODUCTION_PARAMS.d_tail,
        state2.position[1],
        state2.position[2],
    )
    assert raw_tail2 == pytest.approx((26.2, 0.0, 10.0))
    assert should_publish(result2)
    assert result2.reachable is False
    assert result2.reason == "fallback_tail"
    assert result2.t_go is None
    assert result2.point == pytest.approx((0.152, 0.0, 10.0))
    assert result2.clipped is True
    scenario_chart.add(100.02, own=(0.0, 0.0, 10.0),
                       target=state2.position, point=result2.point,
                       level=result2.level, reason=result2.reason,
                       series="INTERCEPT")

    measured(
        "t=100.00 目标 (30,0,10) 10 m/s 远离；"
        f"尾随原始点={_fmt(raw_tail1)}，reachable=False，"
        f"发点={_fmt(result1.point)} reason={result1.reason} | "
        "t=100.02 目标 (30.2,0,10)；"
        f"尾随原始点={_fmt(raw_tail2)}，"
        f"发点={_fmt(result2.point)} reason={result2.reason}"
    )


def test_scenario6_target_behind_triggers_u_turn_check(measured, scenario_chart):
    """目标跑到己方身后：INTERCEPT 判掉头不可达退尾随点，ATTACK 不判掉头且近距直穿。

    场景：己方在 (0,0,5) m 以 5 m/s 沿 +x 飞；目标在 (-2,0,5) m 以
    4 m/s 沿 -x 远离，50 Hz 两帧拟合出 v=(-4,0,0)。v_max_intercept=7.60
    m/s，a_max=9.79 m/s²，yaw_rate_max=172.4°/s；INTERCEPT 步长 0.152 m，
    ATTACK 启用 20 m 穿越点（L=10 m）且放开 own+0.248 m 拉近裁剪。

    预期：拦截方程正根 t≈0.556 s，原始拦截点 (-4.22,0,5) 在己方身后，
    要 180° 掉头，所需半径 2.11 m < R_min(5 m/s)=2.55 m，INTERCEPT 退
    目标后方 4 m 的尾随点 (2,0,5)，50 Hz INTERCEPT 步长裁到 (0.152,0,5)。同一
    几何 ATTACK 因距目标仅 2.0 m（<=20 m）且不做掉头判定，直接输出穿越点
    (-12.9524,0,5)。
    """
    buffer = TargetBuffer()
    buffer.offer(99.98, (-1.92, 0.0, 5.0), 99.98)
    buffer.offer(100.0, (-2.0, 0.0, 5.0), 100.0)
    state = buffer.predict(100.0, max_age=1.0, max_speed=15.0)
    assert state is not None
    assert state.velocity == pytest.approx((-4.0, 0.0, 0.0))
    assert state.velocity_valid is True

    own = (0.0, 0.0, 5.0)
    own_velocity = (5.0, 0.0, 0.0)

    scenario_chart.configure(
        headline="目标跑到身后：INTERCEPT 判掉头不可达，ATTACK 不判",
        subtitle="己方 (0,0,5) 以 5 m/s 向东，目标 (-2,0,5) 以 4 m/s 向西；"
                 "R_req=2.11 m < R_min=2.55 m，INTERCEPT 退尾随点 (2,0,5)。",
    )

    # 正根 t=0.5556 s 对应的拦截点在己方身后，需 180° 掉头。
    raw_intercept_x = state.position[0] + state.velocity[0] * 0.5556
    assert raw_intercept_x == pytest.approx(-4.2222, abs=1e-3)
    chord = abs(raw_intercept_x - own[0])
    required_radius = chord / 2.0
    min_radius = max(
        own_velocity[0] ** 2 / PRODUCTION_PARAMS.a_max,
        own_velocity[0] / PRODUCTION_PARAMS.yaw_rate_max,
    )
    assert required_radius == pytest.approx(2.1111, abs=1e-3)
    assert min_radius == pytest.approx(2.5536, abs=1e-3)
    assert required_radius < min_radius

    intercept_runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    intercept = plan_drone(
        intercept_runtime,
        "INTERCEPT",
        own,
        state,
        100.0,
        100.0,
        PRODUCTION_PARAMS,
        ego_velocity=own_velocity,
    )

    # 掉头不可达：不发拦截点，发目标运动方向后方的尾随点。
    assert should_publish(intercept)
    assert intercept.reason == "dynamic_infeasible_tail"
    assert intercept.reachable is False
    assert intercept.t_go is None
    assert intercept.level == "NORMAL"
    raw_tail = (
        state.position[0] - (-1.0) * PRODUCTION_PARAMS.d_tail,
        state.position[1],
        state.position[2],
    )
    assert raw_tail == pytest.approx((2.0, 0.0, 5.0))
    assert intercept.point == pytest.approx((0.152, 0.0, 5.0))
    assert intercept.clipped is True

    # 同一几何换 ATTACK：已在 20 m 内（2.0 m），按拦截点叠加 10 m 穿透点
    # (-2.95 - 10, 0, 5) = (-12.9524, 0, 5)，不做掉头判定，也不再裁回 own + 0.62 m。
    expected_tgo = 2.0 / (PRODUCTION_PARAMS.v_max_attack - 4.0)
    expected_pass_x = -2.0 - 4.0 * expected_tgo - PRODUCTION_PARAMS.attack_pass_lead
    attack_runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    attack = plan_drone(
        attack_runtime,
        "ATTACK",
        own,
        state,
        100.0,
        100.0,
        PRODUCTION_PARAMS,
        ego_velocity=own_velocity,
    )
    assert should_publish(attack)
    assert attack.reason == "attack_pass_through"
    assert attack.reachable is True
    assert attack.t_go is None
    assert attack.point == pytest.approx((expected_pass_x, 0.0, 5.0), abs=1e-4)
    assert attack.clipped is False
    scenario_chart.add(100.0, own=(0.0, 0.0, 5.0),
                       target=state.position, point=intercept.point,
                       level=intercept.level, reason=intercept.reason,
                       series="INTERCEPT")
    scenario_chart.add(100.0, own=(0.0, 0.0, 5.0),
                       target=state.position, point=attack.point,
                       level=attack.level, reason=attack.reason,
                       series="ATTACK")

    measured(
        "目标 (-2,0,5) 以 4 m/s 向西远离，己方 (0,0,5) 以 5 m/s 向东飞 | "
        f"INTERCEPT 原始拦截点=({raw_intercept_x:.2f},0,5)，在身后，"
        f"R_req={required_radius:.2f}m < R_min={min_radius:.2f}m → "
        f"退尾随点={_fmt(raw_tail)}，max_step 裁到={_fmt(intercept.point)} "
        f"reason={intercept.reason} | "
        f"ATTACK 2 m 处于 20 m 穿越窗，直接输出穿越点={_fmt(attack.point)} "
        f"reason={attack.reason}"
    )


def test_scenario7_target_loss_0p3s_stale_sample_vs_l1(measured, scenario_chart):
    """目标消失 0.3 s：缓存样本走 L0 外推，目标流断掉走 L1 外推。

    场景：目标以 2 m/s 沿 +x 飞，最后两帧采样在 t=99.95/100.00 s，
    t=100.00 时在 (20,0,10)。t=100.30 时比较两种输入形态：缓存里仍有
    缓存样本，或目标流已经完全消失（target=None）。

    预期：缓存样本 age=0.30 s < max_pred_age=0.45 s，TRACK 仍在 NORMAL，
    P1 已把位置外推到 (20.60,0,10)，叠加 0.5 s 引导后按 50 Hz TRACK 步长 0.09
    裁剪到 (20.49,0,10)。目标流消失时，前 4 帧（n_enter=5）NORMAL 不发，第 5 帧进 L1；
    t=100.30 时 L1 用最后可用样本加 CV 外推到 (20.60,0,10)，同样按步长裁剪。
    t_extrap_max=1.0 s 是 L1 的上限；TRACK 在 L2 的重捕获上限为 5.0 s。
    """
    buffer = TargetBuffer()
    buffer.offer(99.98, (19.96, 0.0, 10.0), 99.98)
    buffer.offer(100.0, (20.0, 0.0, 10.0), 100.0)

    last = buffer.predict(100.0, max_age=1.0, max_speed=15.0)
    assert last is not None
    assert last.position == pytest.approx((20.0, 0.0, 10.0))
    assert last.velocity == pytest.approx((2.0, 0.0, 0.0))
    assert last.velocity_valid is True

    # 形态一：缓存里还有样本。P1 外推到 now，P2 按 age<=0.45 放行。
    stale = buffer.predict(100.30, max_age=1.0, max_speed=15.0)
    assert stale is not None
    assert stale.age == pytest.approx(0.30)
    assert stale.valid is True
    assert stale.position == pytest.approx((20.6, 0.0, 10.0))
    assert stale.age < PRODUCTION_PARAMS.max_pred_age

    scenario_chart.configure(
        headline="目标消失 0.3 s：缓存样本走 NORMAL，目标流断掉走 L1",
        subtitle="最后样本 (20,0,10)，速度 2 m/s；max_pred_age=0.45 s，"
                 "t_extrap_max=1.0 s，50 Hz TRACK 步长 0.09 m/帧；外推到 (20.6,0,10)。",
    )

    stale_runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    stale_result = plan_drone(
        stale_runtime,
        "TRACK",
        (20.4, 0.0, 10.0),
        stale,
        100.30,
        100.30,
        PRODUCTION_PARAMS,
    )
    assert should_publish(stale_result)
    assert stale_result.level == "NORMAL"
    assert stale_result.reason == "track_lead_point"
    assert stale_result.point == pytest.approx((20.49, 0.0, 10.0))
    scenario_chart.add(100.30, own=(20.4, 0.0, 10.0),
                       target=stale.position, point=stale_result.point,
                       level=stale_result.level,
                       reason=stale_result.reason, series="A 缓存样本")

    # 形态二：目标流完全消失，target=None，以 50 Hz 逐帧推进状态机。
    runtime = DroneRuntime.create(PRODUCTION_PARAMS)

    frame1 = plan_drone(
        runtime, "TRACK", (19.8, 0.0, 10.0), last, 100.0, 100.0, PRODUCTION_PARAMS
    )
    assert should_publish(frame1)
    assert frame1.level == "NORMAL"
    assert frame1.reason == "track_lead_point"
    assert frame1.point == pytest.approx((19.89, 0.0, 10.0))
    scenario_chart.add(100.0, own=(19.8, 0.0, 10.0),
                       target=last.position, point=frame1.point,
                       level=frame1.level, reason=frame1.reason,
                       series="B 目标流断掉")

    for step in range(1, 5):
        now = 100.0 + 0.02 * step
        miss = plan_drone(
            runtime, "TRACK", (19.8, 0.0, 10.0), None, now, now, PRODUCTION_PARAMS
        )
        assert not should_publish(miss)
        assert miss.level == "NORMAL"
        assert miss.reason == "target_missing"
        scenario_chart.add(now, own=(19.8, 0.0, 10.0),
                           target=None, point=miss.point,
                           level=miss.level, reason=miss.reason,
                           series="B 目标流断掉")

    l1_enter = plan_drone(
        runtime, "TRACK", (19.9, 0.0, 10.0), None, 100.10, 100.10, PRODUCTION_PARAMS
    )
    assert should_publish(l1_enter)
    assert l1_enter.level == "EXTRAPOLATING"
    assert l1_enter.reason == "track_lead_point"
    # 输出护栏以 frame1 (19.89) 为基准限一步 0.09 -> 19.98（<= 19.9+0.09=19.99）。
    assert l1_enter.point == pytest.approx((19.98, 0.0, 10.0))
    scenario_chart.add(100.10, own=(19.9, 0.0, 10.0),
                       target=None, point=l1_enter.point,
                       level=l1_enter.level, reason=l1_enter.reason,
                       series="B 目标流断掉")

    frame4 = plan_drone(
        runtime, "TRACK", (20.4, 0.0, 10.0), None, 100.30, 100.30, PRODUCTION_PARAMS
    )
    expected_l1 = (
        last.position[0] + last.velocity[0] * 0.30,
        last.position[1] + last.velocity[1] * 0.30,
        last.position[2] + last.velocity[2] * 0.30,
    )
    assert expected_l1 == pytest.approx((20.6, 0.0, 10.0))
    assert should_publish(frame4)
    assert frame4.level == "EXTRAPOLATING"
    assert frame4.reason == "track_lead_point"
    # 输出护栏以 l1_enter 的 19.98 为基准再限一步 0.09，最终发 20.07。
    assert frame4.point == pytest.approx((20.07, 0.0, 10.0))
    assert 100.30 - last.stamp < PRODUCTION_PARAMS.t_extrap_max
    scenario_chart.add(100.30, own=(20.4, 0.0, 10.0),
                       target=None, point=frame4.point,
                       level=frame4.level, reason=frame4.reason,
                       series="B 目标流断掉")

    measured(
        "t=100.30 缓存样本：age=0.30s < max_pred_age=0.45s "
        f"→ NORMAL，P1 外推到 {_fmt(stale_result.point)} | "
        "目标流断：t=100.02~100.08 前4帧 NORMAL 不发；"
        "t=100.10 第5帧进 L1，原始快照 (20.20,0,10)；"
        "t=100.30 L1 原始快照 (20.60,0,10)，两步长裁剪后 "
        f"= {_fmt(frame4.point)}；t_extrap_max=1.0s 才进 L2"
    )
