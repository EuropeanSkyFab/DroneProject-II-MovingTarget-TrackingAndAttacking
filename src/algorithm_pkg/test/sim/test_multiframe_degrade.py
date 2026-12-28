"""多帧追逃仿真：先追 5 s、目标丢失、己方断流、重捕后追上。

这条用例带简化己方运动模型：每帧朝规划点最多飞 ``v_max*dt``，目标以
2 m/s 沿 +x 飞。它和单点行为测试分开收集；图表由 ``scenario_chart``
fixture 在用例结束后生成。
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
TARGET_START_X = 25.0
TARGET_SPEED = 2.0
LOSS_START = 5.0
LOSS_END = 6.5
EGO_LOSS_START = 8.0
EGO_LOSS_END = 8.5
RUN_SECONDS = 12.2


def _distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _step_toward(own, point, max_step):
    dx = point[0] - own[0]
    dy = point[1] - own[1]
    dz = point[2] - own[2]
    distance = hypot(dx, dy, dz)
    if distance <= 1e-9:
        return own
    step = min(max_step, distance)
    return (
        own[0] + dx / distance * step,
        own[1] + dy / distance * step,
        own[2] + dz / distance * step,
    )


def test_multiframe_chase_loss_dropout_reacquire(measured, scenario_chart):
    """场景：先追 5 s，目标消失 1.5 s，己方断流 0.5 s，重捕后追上。

    设定：目标从 (25,0,10) 以 2 m/s 沿 +x 飞；己方从 (0,0,10) 出发，
    50 Hz TRACK 步长 0.09 m/帧（50 Hz 下点流约 4.5 m/s，对 2 m/s 目标的闭合
    速度约 2.5 m/s）。5.0～6.5 s 目标流消失（仍在重捕获窗口 5.0 s 内）；
    8.0～8.5 s 己方状态消失。目标流消失、己方断流分别用阶段底色 A/B 标出。

    预期：前 5 s 距离持续缩小；丢失 1.5 s 先 L1（5.08 s）再进 L2（6.00 s），L2 期间仍输出
    重捕获外推引导点（track_recapture_point）继续拉近距离；己方断流进 L3（8.08 s），
    不发点；重捕后回 NORMAL 并追上进入 0.5 m 命中门限（随后领飞在前方 1.0 m 处）。
    """
    buffer = TargetBuffer()
    runtime = DroneRuntime.create(PRODUCTION_PARAMS)
    own = (0.0, 0.0, 10.0)
    records = {}

    scenario_chart.configure(
        headline="多帧追逃：先追 5 s，目标丢失 1.5 s 持续重捕获，己方断流 0.5 s 后追上",
        subtitle="参数：生产基线 v_max=4.50 m/s、50 Hz TRACK 步长 0.09 m/帧；"
                 "target_timeout=0.5 s、t_extrap_max=1.0 s、重捕获 5.0 s；50 Hz。",
    )
    scenario_chart.note(
        "参数：生产基线 v_max=4.50、50 Hz 分档步长 0.09/0.152/0.248、"
        "max_pred_age=0.45、t_extrap_max=1.0、track_recapture=5.0；action=TRACK。\n"
        "拐点 A：105.00 target_missing；105.08 L1；"
        "106.00 track_recapture_point（L2 窗口内继续外推）；"
        "106.50 目标回来；106.64 恢复 NORMAL。\n"
        "拐点 B：108.00 own_invalid；108.08 no_plan_ego_lost（L3 不发点）；"
        "108.54 恢复 HOLDING；108.64 NORMAL；重捕后追至 0.5 m 内。"
    )
    scenario_chart.band(T_START + LOSS_START, T_START + LOSS_END,
                        "A 目标流消失", "#F2D7C8")
    scenario_chart.band(T_START + EGO_LOSS_START, T_START + EGO_LOSS_END,
                        "B 己方断流", "#D9D9D9")
    for event_t, label in (
        (T_START + 5.0, "目标丢失"),
        (T_START + 6.0, "进 L2 重捕获"),
        (T_START + 6.5, "目标回来"),
        (T_START + 8.08, "进 L3"),
        (T_START + 8.5, "己方恢复"),
        (T_START + 12.0, "重捕"),
    ):
        scenario_chart.event(event_t, label)

    total_frames = int(round(RUN_SECONDS / DT)) + 1
    for index in range(total_frames):
        now = T_START + DT * index
        t = now - T_START
        target_truth = (
            TARGET_START_X + TARGET_SPEED * t,
            0.0,
            10.0,
        )
        target_visible = not (LOSS_START <= t < LOSS_END)
        if target_visible:
            buffer.offer(now, target_truth, now)
        target = (
            buffer.predict(now, max_age=1.0, max_speed=15.0)
            if target_visible
            else None
        )

        ego_lost = EGO_LOSS_START <= t < EGO_LOSS_END
        own_arg = None if ego_lost else own
        ego_stamp = None if ego_lost else now
        result = plan_drone(
            runtime, "TRACK", own_arg, target, ego_stamp, now, PRODUCTION_PARAMS
        )
        distance = _distance(own, target_truth)
        records[round(t, 2)] = (result, own, target_truth, distance)
        scenario_chart.add(
            now, own=own_arg, target=target.position if target else None,
            truth=target_truth, point=result.point, level=result.level,
            reason=result.reason, series="chase", own_truth=own,
        )

        if result.point is not None and not ego_lost:
            own = _step_toward(own, result.point, PRODUCTION_PARAMS.v_max * DT)

    # 前 5 s：以 4.5 m/s 追 2 m/s 目标，距离缩小约 12 m。
    assert records[5.0][3] < records[0.0][3] - 10.0
    assert records[5.0][3] > 0.5
    assert records[5.0][0].level == "NORMAL"

    # 5.0 s：目标流刚断，第 1 帧不降级，不发点。
    first_missing = records[5.0][0]
    assert first_missing.level == "NORMAL"
    assert first_missing.reason == "target_missing"
    assert not should_publish(first_missing)

    # 5.08 s：第 5 帧异常（n_enter=5），进 L1，继续外推。
    extrapolating = records[5.08][0]
    assert extrapolating.level == "EXTRAPOLATING"
    assert should_publish(extrapolating)

    # 6.0 s：丢失达到 1.0 s，进 L2；TRACK 在重捕获窗口内继续朝外推点前进，距离继续缩小。
    holding = records[6.0][0]
    assert holding.level == "HOLDING"
    assert holding.reason == "track_recapture_point"
    assert holding.point is not None
    assert holding.point[0] > records[5.0][1][0]
    assert records[6.5][3] < records[6.0][3]

    # 6.5 s：目标回来，但还在 HOLDING 确认；6.64 s（n_recover=8）已回到 NORMAL。
    assert records[6.5][0].level == "HOLDING"
    assert records[6.64][0].level == "NORMAL"

    # 8.0 s：己方断流第 1 帧，仍 NORMAL，但不发点。
    ego_first = records[8.0][0]
    assert ego_first.level == "NORMAL"
    assert ego_first.reason == "own_invalid"
    assert not should_publish(ego_first)

    # 8.08 s：第 5 帧异常，进 L3，不发点。
    no_plan = records[8.08][0]
    assert no_plan.level == "NO_PLAN"
    assert no_plan.reason == "no_plan_ego_lost"
    assert not should_publish(no_plan)

    # 8.54 s 恢复（n_exit=3）：先 HOLDING，8.64 s（n_recover=8）回 NORMAL。
    assert records[8.54][0].level == "HOLDING"
    assert records[8.64][0].level == "NORMAL"

    # 重捕后在 8.64~12.2 s 之间追上目标（最小距离进入 0.5 m），12.2 s 稳定领飞在前方约 1 m。
    min_post_reacquire = min(
        entry[3] for t_key, entry in records.items() if t_key >= 8.64
    )
    assert min_post_reacquire <= 0.5
    assert records[12.2][3] < records[8.5][3] - 1.0
    assert records[12.2][0].level == "NORMAL"

    measured(
        f"5 s 追到 {records[5.0][3]:.2f} m；丢失期 L2 继续重捕获到 "
        f"{records[6.5][3]:.2f} m；断流 0.5 s 进 L3；"
        f"重捕后最近 {min_post_reacquire:.2f} m（末帧领飞 {records[12.2][3]:.2f} m，"
        f"50 Hz 生产步 0.09 m/帧）"
    )
