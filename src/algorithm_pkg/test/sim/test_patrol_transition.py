"""多帧 PATROL 交接：废弃指令拒绝、停发清锚、常规档平滑恢复。

模拟一次完整的 PATROL 业务切换周期（50 Hz，生产基线）：
- 0.00～1.00 s：HOVER 固定锚点 (0,0,10)；
- 1.00 s：收到已废弃 RESUME_PATROL → 校验层拒绝并维持 HOVER 继续发锚点；
- 1.50～3.50 s：切入 PATROL（2.00～3.50 s 期间目标丢失、且飞机在中枢驱动下
  以常规档 4.5 m/s 爬升至 20 m 巡逻区）→ 规划立刻停发、清空锚点、FSM 保持 NORMAL；
- 3.50～6.00 s：目标重新出现，切回 TRACK → 按常规档 50 Hz 步长 0.09 平滑接管，无旧锚残留。
"""

from math import hypot

import pytest

from algorithm_pkg.adapter_core import (
    DroneRuntime,
    TargetBuffer,
    plan_drone,
    should_publish,
)
from algorithm_pkg.plan_types import mode_after_command
from algorithm_pkg.validators import CmdCode, validate_cmd
from support.params import PRODUCTION_PARAMS

DT = 0.02
T_START = 100.0
RUN_SECONDS = 6.0
PATROL_WP = (9.0, 4.0, 20.0)


def _distance(a, b) -> float:
    return hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _step_toward(own, point, limit: float):
    delta = (point[0] - own[0], point[1] - own[1], point[2] - own[2])
    length = hypot(delta[0], delta[1], delta[2])
    if length <= 1e-9:
        return own
    step = min(limit, length)
    return (
        own[0] + delta[0] / length * step,
        own[1] + delta[1] / length * step,
        own[2] + delta[2] / length * step,
    )


def test_multiframe_patrol_handoff_and_deprecated_rejection(
    measured, scenario_chart
):
    """场景：HOVER → 收到废弃 RESUME_PATROL → 切 PATROL 停发并丢失目标 → 切 TRACK 恢复。

    操作：以 50 Hz 运行 plan_drone() 共 6.0 s；在 1.00 s 注入 RESUME_PATROL，
          1.50 s 切 PATROL，2.00～3.50 s 断掉目标流，3.50 s 切回 TRACK。
    输入：生产基线（常规档 4.50 m/s、50 Hz TRACK 步长 0.09 m/帧）。
    预期：
    1. 1.00 s 收到 RESUME_PATROL 返回 INVALID/cmd_deprecated_action，模式维持 HOVER；
    2. 1.50 s 切入 PATROL 立即停发（point=None，reason=patrol_center_generated），
       清空 hover_anchor；即便 2.00～3.50 s 目标丢失，FSM 始终保持 NORMAL；
    3. 3.50 s 切回 TRACK 立即恢复 NORMAL 发点，且第一步相对己方受 0.09 m 限制，
       不沿用旧 HOVER 锚点或交战步长。
    """
    buffer = TargetBuffer()
    runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    own = (0.0, 0.0, 10.0)
    mode = "HOVER"
    records = {}
    deprecated_cmd = None
    patrol_drop_seen = False

    scenario_chart.configure(
        headline="PATROL 交接：拒收废弃指令，停发清锚且不降级，恢复常规档跟踪",
        subtitle="HOVER → 1.0 s 拒收 RESUME_PATROL → 1.5 s PATROL 停发（高 20 m，4.5 m/s）→ 3.5 s TRACK 恢复；50 Hz 生产基线。",
    )
    scenario_chart.note(
        "参数：生产基线 v_max=4.50 m/s、50 Hz TRACK/PATROL 步长 0.09 m/帧。\n"
        "事件：1.00 s 拒收 RESUME_PATROL；1.50 s 切 PATROL 停发；"
        "2.00 s 目标丢失（FSM 不进 L1/L2/L3）；3.50 s 切回 TRACK 恢复。\n"
        "注意：1.50～3.50 s 规划停发，己方由中枢按 4.5 m/s 飞往 20 m 巡逻点（3D 见同名 __3d 图）。"
    )
    scenario_chart.band(
        T_START + 1.50, T_START + 3.50, "PATROL 中枢接管（规划停发）", "#E6EEF8"
    )
    for event_t, label in (
        (T_START + 1.00, "拒收 RESUME_PATROL"),
        (T_START + 1.50, "切 PATROL 停发"),
        (T_START + 2.00, "目标消失"),
        (T_START + 3.50, "切 TRACK 恢复"),
    ):
        scenario_chart.event(event_t, label)

    total = int(round(RUN_SECONDS / DT)) + 1
    for index in range(total):
        now = T_START + DT * index
        t = round(now - T_START, 2)

        if abs(t - 1.00) < 1e-6:
            deprecated_cmd = validate_cmd(
                '{"drone_id":"drone_1","action":"RESUME_PATROL"}'
            )
            mode = mode_after_command(mode, deprecated_cmd.action)
        elif abs(t - 1.50) < 1e-6:
            patrol_cmd = validate_cmd(
                '{"drone_id":"drone_1","action":"PATROL"}'
            )
            assert patrol_cmd.code is CmdCode.FRESH
            mode = mode_after_command(mode, patrol_cmd.action)
        elif abs(t - 3.50) < 1e-6:
            track_cmd = validate_cmd(
                '{"drone_id":"drone_1","action":"TRACK"}'
            )
            assert track_cmd.code is CmdCode.FRESH
            mode = mode_after_command(mode, track_cmd.action)

        # 0~2.0 s 与 3.5~6.0 s 目标可见，沿 +x 以 2.0 m/s 飞行；2.0~3.5 s 丢失。
        truth = (23.0 + 2.0 * t, 4.0, 20.0)
        visible = t < 2.00 or t >= 3.50
        if visible:
            buffer.offer(now, truth, now)
        target = (
            buffer.predict(now, max_age=1.0, max_speed=15.0)
            if visible
            else None
        )

        own_before_step = own
        result = plan_drone(
            runtime, mode, own, target, now, now, PRODUCTION_PARAMS
        )
        if mode == "PATROL" and target is None:
            patrol_drop_seen = True
            assert result.level == "NORMAL"
            assert not should_publish(result)

        records[t] = (mode, result, own_before_step, truth)
        scenario_chart.add(
            now,
            own=own_before_step,
            target=target.position if target is not None else None,
            truth=truth,
            point=result.point,
            level=result.level,
            reason=result.reason,
            series="patrol_handoff",
            own_truth=own_before_step,
        )

        if mode == "PATROL":
            # PATROL 期间规划停发，中枢自主生成 4.5 m/s 巡逻轨迹。
            own = _step_toward(own, PATROL_WP, PRODUCTION_PARAMS.v_max * DT)
        elif result.point is not None:
            own = _step_toward(own, result.point, PRODUCTION_PARAMS.v_max * DT)

    assert deprecated_cmd is not None
    assert deprecated_cmd.code is CmdCode.INVALID
    assert deprecated_cmd.reason == "cmd_deprecated_action"
    assert records[1.00][0] == "HOVER"
    assert should_publish(records[1.00][1])
    assert records[1.00][1].point == pytest.approx((0.0, 0.0, 10.0))

    assert records[1.50][0] == "PATROL"
    assert not should_publish(records[1.50][1])
    assert records[1.50][1].reason == "patrol_center_generated"
    assert records[1.50][1].level == "NORMAL"
    assert runtime.hover_anchor is None or records[3.48][1].point is None
    assert patrol_drop_seen

    assert records[3.50][0] == "TRACK"
    first_track_res = records[3.50][1]
    first_track_own = records[3.50][2]
    assert should_publish(first_track_res)
    assert first_track_res.level == "NORMAL"
    first_step = _distance(first_track_own, first_track_res.point)
    assert first_step == pytest.approx(0.09, abs=1e-6)
    assert records[6.00][0] == "TRACK"
    assert _distance(records[6.00][2], records[6.00][3]) < _distance(
        records[3.50][2], records[3.50][3]
    )

    measured(
        f"1.0s={deprecated_cmd.reason}(保持HOVER)；1.5s={records[1.50][1].reason}(停发)；"
        f"3.5s 恢复步长={first_step:.3f} m；6.0s 距目标={_distance(records[6.00][2], records[6.00][3]):.2f} m"
    )
