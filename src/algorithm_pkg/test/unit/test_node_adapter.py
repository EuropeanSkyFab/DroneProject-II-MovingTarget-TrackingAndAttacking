"""适配层纯逻辑测试（不启动 ROS）。

覆盖 ``algorithm_pkg.adapter_core``：时间戳门控、目标缓冲、目标源选择、
接口 C 载荷、ATTACK 无解保持点、己方缺失/时间戳倒退的降级行为。

运行：

    PYTHONPATH=src/algorithm_pkg python3 -m pytest -q \
        src/algorithm_pkg/test/unit/test_node_adapter.py
"""

from __future__ import annotations

import pytest

from algorithm_pkg.adapter_core import (
    ATTACK_HOLD_REASON,
    STAMP_FUTURE,
    STAMP_NON_FINITE,
    STAMP_REVERSED,
    STAMP_ZERO,
    POINT_NON_FINITE,
    DroneRuntime,
    TargetBuffer,
    VisionTargetFeed,
    choose_target,
    level_transition,
    payload,
    plan_drone,
    should_publish,
    stamp_problem,
)
from algorithm_pkg.algorithm_core import TargetState
from algorithm_pkg.plan_params import PlanParams
from algorithm_pkg.plan_types import PlanResult
from algorithm_pkg.vision_gate import (
    TARGET_CLASS_FIXED_WING,
    TARGET_CLASS_MULTIROTOR,
    TARGET_CLASS_OWN_UAV,
    TARGET_SOURCE_HIGH,
    TARGET_SOURCE_OMNI,
    VisionTargetCandidate,
)


def _params(**overrides) -> PlanParams:
    """测试用参数：默认 50 Hz 单帧跳变 0.12 m，与 launch 默认一致。"""
    values = {"max_step": 0.12}
    values.update(overrides)
    return PlanParams(**values)


def _target(
    now: float,
    position: tuple[float, float, float] = (20.0, 0.0, 10.0),
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> TargetState:
    """构造一个“刚采到、速度已估出”的目标状态。"""
    return TargetState(
        position=position,
        velocity=velocity,
        stamp=now,
        age=0.0,
        valid=True,
        velocity_valid=True,
    )


def test_stamp_problem_classifies_zero_future_reversed(measured):
    """场景：目标帧时间戳为 0、超前、倒退、正常。

    预期：分别返回 stamp_zero / stamp_future / stamp_reversed / None。
    """
    now = 10.0
    actual = [
        stamp_problem(0.0, now, None),
        stamp_problem(11.0, now, None),
        stamp_problem(9.0, now, 9.5),
        stamp_problem(9.5, now, 9.0),
    ]
    measured(
        f"zero={actual[0]}, future={actual[1]}, "
        f"reversed={actual[2]}, ok={actual[3]}"
    )
    assert actual == [STAMP_ZERO, STAMP_FUTURE, STAMP_REVERSED, None]


def test_stamp_problem_rejects_non_finite(measured):
    """场景：时间戳为 NaN。

    预期：返回 stamp_non_finite，不进入预测。
    """
    actual = stamp_problem(float("nan"), 10.0)
    measured(f"problem={actual}")
    assert actual == STAMP_NON_FINITE


def test_target_buffer_drops_reversed_without_moving_last_stamp(measured):
    """场景：先接受 stamp=10.0，再来一帧 stamp=9.5。

    预期：倒退帧被丢弃，last_stamp 仍是 10.0，采样数不增加。
    """
    buffer = TargetBuffer(history_sec=3.0)
    accepted = buffer.offer(10.0, (20.0, 0.0, 10.0), now=10.0)
    dropped = buffer.offer(9.5, (19.0, 0.0, 10.0), now=10.0)
    measured(
        f"accepted={accepted}, dropped={dropped}, "
        f"last_stamp={buffer.last_stamp}, samples={len(buffer.samples)}"
    )
    assert accepted is None
    assert dropped == STAMP_REVERSED
    assert buffer.last_stamp == 10.0
    assert len(buffer.samples) == 1


def test_target_buffer_rejects_future_and_zero(measured):
    """场景：来帧时间戳为 11.0（now=10）和 0。

    预期：future/zero 都丢弃，缓冲保持为空。
    """
    buffer = TargetBuffer()
    future = buffer.offer(11.0, (20.0, 0.0, 10.0), now=10.0)
    zero = buffer.offer(0.0, (20.0, 0.0, 10.0), now=10.0)
    measured(
        f"future={future}, zero={zero}, samples={len(buffer.samples)}"
    )
    assert future == STAMP_FUTURE
    assert zero == STAMP_ZERO
    assert len(buffer.samples) == 0


def test_target_buffer_rejects_non_finite_point(measured):
    """场景：时间戳合法但坐标含 NaN。

    预期：返回 point_non_finite，不写入采样。
    """
    buffer = TargetBuffer()
    problem = buffer.offer(10.0, (float("nan"), 0.0, 10.0), now=10.0)
    measured(f"problem={problem}, samples={len(buffer.samples)}")
    assert problem == POINT_NON_FINITE
    assert len(buffer.samples) == 0


def test_target_buffer_normalizes_negative_float_zero_z(measured):
    """场景：地面投影写入 z=-8.88e-16 的负浮点零。

    预期：入库时归零为 0.0，避免下游因 target_min_alt=0.0 误杀。
    """
    buffer = TargetBuffer()
    problem = buffer.offer(
        10.0, (2.913, 3.484, -8.881784197001252e-16), now=10.0
    )
    stored_z = buffer.samples[-1].z
    measured(f"problem={problem}, stored_z={stored_z}")
    assert problem is None
    assert stored_z == 0.0


def test_choose_target_prefers_fresh_vision(measured):
    """场景：视觉与外部源都新鲜。

    预期：优先用视觉的预测点。
    """
    vision = TargetBuffer()
    external = TargetBuffer()
    vision.offer(10.0, (20.0, 0.0, 10.0), now=10.0)
    external.offer(10.0, (30.0, 0.0, 10.0), now=10.0)
    state = choose_target(
        vision,
        external,
        now=10.0,
        target_timeout=0.5,
        max_age=1.0,
        max_speed=15.0,
    )
    measured(f"target_position={state.position if state else None}")
    assert state is not None
    assert state.position[0] == pytest.approx(20.0)


def test_choose_target_falls_back_to_external(measured):
    """场景：视觉最后一帧是 1.0s 前，外部源刚更新。

    预期：视觉超过 target_timeout=0.5s，改用外部目标。
    """
    vision = TargetBuffer()
    external = TargetBuffer()
    vision.offer(9.0, (20.0, 0.0, 10.0), now=9.0)
    external.offer(10.0, (30.0, 0.0, 10.0), now=10.0)
    state = choose_target(
        vision,
        external,
        now=10.0,
        target_timeout=0.5,
        max_age=1.0,
        max_speed=15.0,
    )
    measured(f"target_position={state.position if state else None}")
    assert state is not None
    assert state.position[0] == pytest.approx(30.0)


def test_payload_falls_back_to_now_without_source(measured):
    """场景：结果没有 source_stamp（兼容直接调用），发布时刻 now=123.456。

    预期：接口 C 的 stamp 回落到 123.456，不抛异常。
    """
    result = PlanResult(
        action="TRACK",
        raw_action="TRACK",
        point=(1.0, 2.0, 3.0),
        reachable=True,
        t_go=None,
        reason="track_target_point",
    )
    data = payload("drone_1", 123.456, result)
    measured(f"payload={data}")
    assert set(data) == {
        "drone_id",
        "stamp",
        "x",
        "y",
        "z",
        "action",
    }
    assert data["stamp"] == pytest.approx(123.456)
    assert data["x"] == pytest.approx(1.0)
    assert data["drone_id"] == "drone_1"


def test_plan_carries_target_source_stamp(measured):
    """场景：目标源头 stamp=100.0，规划在 now=100.05 发布。

    预期：接口 C 的 stamp 是发布时刻 100.05，source_stamp 是源头时刻
    100.0。中枢按前者判断新鲜度，后者只用于溯源。
    """
    params = _params()
    runtime = DroneRuntime.create(params)
    target = _target(now=100.0, position=(20.0, 0.0, 10.0))
    result = plan_drone(
        runtime, "TRACK", (0.0, 0.0, 8.0), target, 100.0, 100.05, params
    )
    assert should_publish(result)
    measured(f"source_stamp={result.source_stamp}")
    assert result.source_stamp == pytest.approx(100.0)
    data = payload("drone_1", 100.05, result)
    assert data["stamp"] == pytest.approx(100.05)
    assert data["source_stamp"] == pytest.approx(100.0)


def test_hover_uses_ego_source_stamp(measured):
    """场景：HOVER 不发目标点，发己方当前位置。

    预期：接口 C 的 stamp 用发布时刻 100.0，source_stamp 取己方状态的
    源头时刻 99.0。
    """
    params = _params()
    runtime = DroneRuntime.create(params)
    result = plan_drone(
        runtime, "HOVER", (1.0, 2.0, 8.0), None, 99.0, 100.0, params
    )
    assert should_publish(result)
    measured(f"source_stamp={result.source_stamp}")
    assert result.source_stamp == pytest.approx(99.0)
    data = payload("drone_1", 100.0, result)
    assert data["stamp"] == pytest.approx(100.0)
    assert data["source_stamp"] == pytest.approx(99.0)


def test_payload_rejects_missing_point(measured):
    """场景：PlanResult 没有点。

    预期：payload 抛 ValueError，避免发布空坐标。
    """
    result = PlanResult(
        action="HOVER",
        raw_action="HOVER",
        point=None,
        reachable=False,
        t_go=None,
        reason="hover_center_generated",
    )
    with pytest.raises(ValueError):
        payload("drone_1", 1.0, result)
    measured("payload raised ValueError")


def test_attack_no_solution_publishes_hold_point(measured):
    """场景：ATTACK 目标以 30 m/s 远离，己方 12.4 m/s 追不上。

    预期：P2 返回 attack_no_solution；适配层补己方当前位置保持点，
    reason=hold_attack_no_solution，action 仍是 ATTACK。
    """
    runtime = DroneRuntime.create(_params())
    target = _target(
        now=10.0,
        position=(100.0, 0.0, 10.0),
        velocity=(30.0, 0.0, 0.0),
    )
    result = plan_drone(
        runtime,
        "ATTACK",
        own=(0.0, 0.0, 10.0),
        target=target,
        ego_stamp=10.0,
        now=10.0,
        params=_params(),
    )
    measured(
        f"point={result.point}, reason={result.reason}, level={result.level}"
    )
    assert result.point == pytest.approx((0.0, 0.0, 10.0))
    assert result.reason == ATTACK_HOLD_REASON
    assert result.action == "ATTACK"


def test_missing_ego_goes_no_plan_and_does_not_publish(measured):
    """场景：连续 5 帧没有己方状态，目标是新鲜的（n_enter=5）。

    预期：第 5 帧进入 NO_PLAN（no_plan_ego_lost），point=None。
    """
    runtime = DroneRuntime.create(_params())
    target = _target(now=10.0)
    first = plan_drone(
        runtime, "TRACK", None, target, None, 10.0, _params()
    )
    entered = first
    for index in range(1, 5):
        entered = plan_drone(
            runtime, "TRACK", None, target, None, 10.0 + 0.02 * index, _params()
        )
    measured(
        f"first_level={first.level}, entered_level={entered.level}, "
        f"entered_reason={entered.reason}, publish={should_publish(entered)}"
    )
    assert first.level == "NORMAL"
    assert entered.level == "NO_PLAN"
    assert entered.reason == "no_plan_ego_lost"
    assert not should_publish(entered)


def test_ego_time_reversed_frame_is_discarded(measured):
    """场景：己方状态 stamp 先 10.0，下一帧倒退到 9.9。

    预期：P3 返回 frame_discarded_time_reversed，不发点，级别不变。
    """
    runtime = DroneRuntime.create(_params())
    target = _target(now=10.0)
    first = plan_drone(
        runtime,
        "TRACK",
        (0.0, 0.0, 10.0),
        target,
        10.0,
        10.0,
        _params(),
    )
    second = plan_drone(
        runtime,
        "TRACK",
        (0.0, 0.0, 10.0),
        target,
        9.9,
        10.1,
        _params(),
    )
    measured(
        f"first_level={first.level}, second_reason={second.reason}, "
        f"second_level={second.level}, publish={should_publish(second)}"
    )
    assert second.reason == "frame_discarded_time_reversed"
    assert second.level == first.level
    assert not should_publish(second)


def test_level_transition_reports_only_on_change(measured):
    """场景：级别从 NORMAL 变到 HOLDING，再保持 HOLDING。

    预期：第一次返回带 reason 的迁移串，第二次返回 None。
    """
    holding = PlanResult(
        action="TRACK",
        raw_action="TRACK",
        point=(0.0, 0.0, 10.0),
        reachable=False,
        t_go=None,
        reason="hold_last_valid",
        level="HOLDING",
    )
    changed = level_transition("NORMAL", holding)
    unchanged = level_transition("HOLDING", holding)
    measured(f"changed={changed}, unchanged={unchanged}")
    assert changed is not None and "NORMAL->HOLDING" in changed
    assert "hold_last_valid" in changed
    assert unchanged is None


def test_track_recapture_carries_target_source_stamp_and_defers_anchor(measured):
    """场景：TRACK 丢失 1.5～5.5 s，己方持续朝重捕获点前进。

    预期：1.5～5.0 s 输出 track_recapture_point，source_stamp 保持最后目标采样时刻，
          不捕获 l2_anchor；超过 5.0 s 超时才以当前最新己方位置固定锚点，不往回飞。
    """
    params = PlanParams(
        max_step=0.12,
        max_step_track=0.09,
        max_pred_age=0.45,
        t_extrap_max=1.0,
        track_lead_sec=0.5,
        track_recapture_sec=5.0,
    )
    runtime = DroneRuntime.create(params)
    own = (0.0, 0.0, 10.0)
    for index in range(10):
        now = 100.0 + 0.02 * index
        plan_drone(
            runtime,
            "TRACK",
            own,
            _target(now, position=(20.0 + 2.0 * (now - 100.0), 0.0, 10.0), velocity=(2.0, 0.0, 0.0)),
            now,
            now,
            params,
        )
    last_target_stamp = 100.18

    # 丢失 2.5 s（102.68 s）：已过 t_extrap_max=1.0 s，但在 track_recapture_sec=5.0 s 内。
    recap = None
    for index in range(1, 126):
        now = last_target_stamp + 0.02 * index
        own = (own[0] + 0.08, 0.0, 10.0)
        recap = plan_drone(runtime, "TRACK", own, None, now, now, params)

    assert recap is not None
    assert recap.level == "HOLDING"
    assert recap.reason == "track_recapture_point"
    assert recap.source_stamp == pytest.approx(last_target_stamp)
    assert runtime.l2_anchor is None

    # 继续丢失到 5.2 s（105.38 s）：超过 track_recapture_sec=5.0 s，此时以当前位置固定锚点。
    timeout = None
    own_at_timeout = None
    for index in range(126, 261):
        now = last_target_stamp + 0.02 * index
        own = (own[0] + 0.08, 0.0, 10.0)
        timeout = plan_drone(runtime, "TRACK", own, None, now, now, params)
        if timeout.reason == "hold_fixed_anchor" and own_at_timeout is None:
            own_at_timeout = own

    assert timeout is not None
    assert timeout.reason == "hold_fixed_anchor"
    assert own_at_timeout is not None
    assert timeout.point == pytest.approx(own_at_timeout)
    assert timeout.source_stamp == pytest.approx(last_target_stamp + 0.02 * 260)

    measured(
        f"2.5s={recap.reason} source={recap.source_stamp:.2f}; "
        f"5.2s={timeout.reason} anchor_x={timeout.point[0]:.2f}"
    )


def test_patrol_stops_publishing_and_clears_anchors(measured):
    """场景：飞机在 HOVER / 失标 L2 后切换到 PATROL。

    预期：适配层停止发布（point=None，should_publish=False，
          reason=patrol_center_generated），并清空 hover_anchor / l2_anchor / l3_anchor。
    """
    params = _params()
    runtime = DroneRuntime.create(params)

    hover_res = plan_drone(
        runtime, "HOVER", (1.0, 2.0, 10.0), None, 99.0, 100.0, params
    )
    assert should_publish(hover_res)
    assert runtime.hover_anchor is not None

    patrol_res = plan_drone(
        runtime, "PATROL", (1.0, 2.0, 10.0), None, 99.1, 100.1, params
    )
    assert not should_publish(patrol_res)
    assert patrol_res.point is None
    assert patrol_res.reason == "patrol_center_generated"
    assert runtime.hover_anchor is None
    assert runtime.l2_anchor is None
    assert runtime.l3_anchor is None

    measured(f"point={patrol_res.point}, reason={patrol_res.reason}, anchors=cleared")


def test_attack_pass_through_switches_at_20m_and_crosses_05m(measured):
    """场景：ATTACK 从 25 m 外切入 20 m 内穿越点，并在距目标 0.2 m 内继续发布。

    预期：25 m 时走 intercept_point；进入 18 m 瞬间立刻切 attack_pass_through=(35,0,10)，
          不被 p_prev 的 0.248 m 步长拖慢；距目标 0.2 m 仍输出 (35,0,10)，不触发拒发保持。
    """
    params = PlanParams(
        v_max_attack=12.4,
        max_step_attack=0.248,
        min_distance=0.5,
        attack_pass_distance=20.0,
        attack_pass_lead=10.0,
    )
    runtime = DroneRuntime.create(params)
    tgt_far = _target(100.0, position=(25.0, 0.0, 10.0), velocity=(0.0, 0.0, 0.0))
    r1 = plan_drone(runtime, "ATTACK", (0.0, 0.0, 10.0), tgt_far, 100.0, 100.0, params)
    assert r1.reason == "intercept_point"

    tgt_near = _target(100.02, position=(25.0, 0.0, 10.0), velocity=(0.0, 0.0, 0.0))
    r2 = plan_drone(runtime, "ATTACK", (7.0, 0.0, 10.0), tgt_near, 100.02, 100.02, params)
    assert r2.reason == "attack_pass_through"
    assert r2.point == pytest.approx((35.0, 0.0, 10.0))

    tgt_close = _target(100.04, position=(25.0, 0.0, 10.0), velocity=(0.0, 0.0, 0.0))
    r3 = plan_drone(runtime, "ATTACK", (24.8, 0.0, 10.0), tgt_close, 100.04, 100.04, params)
    assert should_publish(r3)
    assert r3.reason == "attack_pass_through"
    assert r3.point == pytest.approx((35.0, 0.0, 10.0))

    # 穿飞到目标后方 0.5 m 时，因近距锁存仍在激活期，不能 180° 折返指回 (15,0,10)。
    tgt_passed = _target(100.06, position=(25.0, 0.0, 10.0), velocity=(0.0, 0.0, 0.0))
    r4 = plan_drone(runtime, "ATTACK", (25.5, 0.0, 10.0), tgt_passed, 100.06, 100.06, params)
    assert should_publish(r4)
    assert r4.reason == "attack_pass_through"
    assert r4.point == pytest.approx((35.0, 0.0, 10.0))

    measured(
        f"25m={r1.reason}; 18m={r2.point}; 0.2m={r3.point}; passed={r4.point}"
    )


def test_vision_target_feed_filters_and_resets_buffer_on_id_switch(measured):
    """场景：/vision/targets 同帧混入 OMNI/己方/高精敌方，随后关联敌机 ID 从 1 切到 2。

    预期：OMNI 与己方目标被过滤；切到不同 target_id 时清空旧采样缓存，
          避免两个不同目标的跨位置拟合出超速坏点。
    """
    cov = [0.0] * 36
    cov[0] = cov[7] = cov[14] = 1.0
    feed = VisionTargetFeed(buffer=TargetBuffer(history_sec=3.0))

    omni = VisionTargetCandidate(
        target_id=-1,
        class_id=TARGET_CLASS_FIXED_WING,
        source=TARGET_SOURCE_OMNI,
        position=(100.0, 0.0, 10.0),
        covariance=cov,
        confidence=0.5,
        stamp=10.0,
    )
    own = VisionTargetCandidate(
        target_id=99,
        class_id=TARGET_CLASS_OWN_UAV,
        source=TARGET_SOURCE_HIGH,
        position=(5.0, 0.0, 10.0),
        covariance=cov,
        confidence=0.99,
        stamp=10.0,
    )
    enemy1_a = VisionTargetCandidate(
        target_id=1,
        class_id=TARGET_CLASS_MULTIROTOR,
        source=TARGET_SOURCE_HIGH,
        position=(20.0, 0.0, 10.0),
        covariance=cov,
        confidence=0.9,
        stamp=10.0,
    )
    selected1, problem1, rejects1 = feed.ingest([omni, own, enemy1_a], now=10.0)
    assert selected1 is not None and selected1.target_id == 1
    assert problem1 is None
    assert rejects1 == {"not_high_source": 1, "own_uav_ignored": 1}

    enemy1_b = VisionTargetCandidate(
        target_id=1,
        class_id=TARGET_CLASS_MULTIROTOR,
        source=TARGET_SOURCE_HIGH,
        position=(20.2, 0.0, 10.0),
        covariance=cov,
        confidence=0.9,
        stamp=10.1,
    )
    feed.ingest([enemy1_b], now=10.1)
    assert len(feed.buffer.samples) == 2
    assert feed.active_target_id == 1

    # 切换到远处的敌机 id=2：如果不清缓存，0.1 s 跳 200 m 会被 max_speed=15 拒掉。
    enemy2 = VisionTargetCandidate(
        target_id=2,
        class_id=TARGET_CLASS_FIXED_WING,
        source=TARGET_SOURCE_HIGH,
        position=(220.0, 50.0, 10.0),
        covariance=cov,
        confidence=0.95,
        stamp=10.2,
    )
    selected2, problem2, _ = feed.ingest([enemy2], now=10.2)
    assert selected2 is not None and selected2.target_id == 2
    assert problem2 is None
    assert feed.active_target_id == 2
    assert len(feed.buffer.samples) == 1
    pred = feed.buffer.predict(10.2, max_age=1.0, max_speed=15.0)
    assert pred is not None
    assert pred.position == pytest.approx((220.0, 50.0, 10.0))

    measured(
        f"id=1 样本={2}，切 id=2 后缓存重置为 {len(feed.buffer.samples)} 帧，pred={pred.position}"
    )
