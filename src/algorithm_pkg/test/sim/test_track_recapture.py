"""多帧 TRACK 重捕获：覆盖 2 s 视觉切换窗、积极外推追击与 5 s 超时收口。

模拟中枢两态 TRACK 的规划配合：
- 0～2.0 s：目标可见，TRACK 输出前向引导点（track_lead_point）；
- 2.0～4.0 s：目标丢失头 2 s（对应中枢 VISION_EXPIRE=2.0 s 窗口），
  规划分别经过 L1 外推和 L2 重捕获（track_recapture_point），持续前推；
- 4.0～7.0 s：中枢切到规划点直飞，己方按重捕获点继续拉近与目标距离；
- > 7.0 s：丢失超过 track_recapture_sec=5.0 s，以当前位置固定锚点收敛。
"""

from math import hypot

import pytest

from algorithm_pkg.adapter_core import (
    DroneRuntime,
    TargetBuffer,
    plan_drone,
    should_publish,
)
from support.params import PRODUCTION_PARAMS

DT = 0.02
T_START = 100.0
LOSS_START = 2.0
RUN_SECONDS = 8.0
TARGET_START_X = 25.0
TARGET_SPEED = 3.0
OWN_START = (10.0, 0.0, 10.0)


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


def test_multiframe_track_recapture_across_center_switch_and_timeout(
    measured, scenario_chart
):
    """场景：目标 3 m/s 向东，2.0 s 后完全丢失 6.0 s；己方 50 Hz 执行 TRACK。

    预期：
    1. 可见期发 track_lead_point；
    2. 丢失 1.0～5.0 s（对应相对时刻 3.0～7.0 s）虽在 L2 但持续发
       track_recapture_point，在 t=4.0 s 中枢切入时不是旧位置，且 4.0～7.0 s
       持续拉近与外推目标的距离；
    3. 丢失超过 5.0 s（t=7.0 s 后）转入 hold_fixed_anchor，以超时时刻己方
       最新位置悬停，不往回飞也不无限外推。
    """
    buffer = TargetBuffer()
    runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    own = OWN_START
    records = {}

    scenario_chart.configure(
        headline="TRACK 重捕获：跨越 2 s 切换窗持续外推，超 5 s 超时停在前方",
        subtitle="目标 (25,0,10) 东 3 m/s，2.0 s 后丢失；"
                 "50 Hz TRACK 步长 0.09、lead=0.5 s、重捕获上限 5.0 s。",
    )
    scenario_chart.note(
        "参数：生产基线 v_max=4.50、50 Hz TRACK 步长 0.09、lead=0.5、recapture=5.0。\n"
        "2.00 s 丢失；2.08 s 进 L1；3.00 s 进 L2 保持 track_recapture_point；\n"
        "4.00 s 对应中枢 VISION_EXPIRE 切换时刻；7.00 s 超重捕获上限固定锚点。"
    )
    scenario_chart.band(
        T_START + LOSS_START, T_START + RUN_SECONDS, "目标丢失", "#F2D7C8"
    )
    for event_t, label in (
        (T_START + 2.0, "目标丢失"),
        (T_START + 3.0, "进 L2 重捕获"),
        (T_START + 4.0, "中枢切规划点"),
        (T_START + 7.0, "重捕获超时锚定"),
    ):
        scenario_chart.event(event_t, label)

    total = int(round(RUN_SECONDS / DT)) + 1
    for index in range(total):
        now = T_START + DT * index
        t = now - T_START
        truth = (TARGET_START_X + TARGET_SPEED * t, 0.0, 10.0)
        visible = t < LOSS_START
        if visible:
            buffer.offer(now, truth, now)
        target = (
            buffer.predict(now, max_age=1.0, max_speed=15.0)
            if visible
            else None
        )

        result = plan_drone(
            runtime, "TRACK", own, target, now, now, PRODUCTION_PARAMS
        )
        dist = _distance(own, truth)
        records[round(t, 2)] = (result, own, truth, dist)
        scenario_chart.add(
            now,
            own=own,
            target=target.position if target is not None else None,
            truth=truth,
            point=result.point,
            level=result.level,
            reason=result.reason,
            series="track_recapture",
            own_truth=own,
        )
        if result.point is not None:
            own = _step_toward(own, result.point, PRODUCTION_PARAMS.v_max * DT)

    # 1. 可见期前向引导。
    assert records[1.5][0].level == "NORMAL"
    assert records[1.5][0].reason == "track_lead_point"

    # 2. 丢失 1.0~5.0 s 内（3.0~6.95 s）：处于 L2 但发 track_recapture_point。
    assert records[3.0][0].level == "HOLDING"
    assert records[3.0][0].reason == "track_recapture_point"
    at_center_switch = records[4.0][0]
    assert at_center_switch.level == "HOLDING"
    assert at_center_switch.reason == "track_recapture_point"
    assert should_publish(at_center_switch)
    # 规划点仍在继续向前推进，而不是锚定在 3.0 s 的旧己方位置。
    assert at_center_switch.point[0] > records[3.0][1][0] + 1.0
    assert records[6.5][3] < records[4.0][3]

    # 3. 超过重捕获上限 5.0 s（最后可用样本在 1.95 s，6.95 s 后超时）。
    after_timeout = records[7.5][0]
    assert after_timeout.level == "HOLDING"
    assert after_timeout.reason == "hold_fixed_anchor"
    assert after_timeout.point[0] > records[3.0][1][0] + 10.0
    assert records[8.0][0].point == pytest.approx(after_timeout.point)

    measured(
        f"4.0 s 切换点 x={at_center_switch.point[0]:.2f} m（{at_center_switch.reason}）；"
        f"4.0→6.5 s 距离 {records[4.0][3]:.2f}→{records[6.5][3]:.2f} m；"
        f"7.5 s 超时锚定 x={after_timeout.point[0]:.2f} m"
    )
