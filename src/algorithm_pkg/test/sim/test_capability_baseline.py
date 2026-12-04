"""极限能力基线：只说明算法在更快的速度和更大的单帧位移下能做什么。

这一层不是交付验收基线。交付行为由 ``PRODUCTION_PARAMS`` 覆盖；这里用
``CAPABILITY_PARAMS``（``v_max_attack=14.80``、``max_step=0.74``）保留历史
能力证据，避免把“能力上限”误当成“生产参数下的结论”。
"""

from math import hypot

import pytest

from algorithm_pkg.adapter_core import (
    DroneRuntime,
    TargetBuffer,
    plan_drone,
    should_publish,
)
from algorithm_pkg.algorithm_core import TargetState
from support.params import CAPABILITY_PARAMS, PRODUCTION_PARAMS

DT = 0.05
T_START = 100.0


def test_capability_chase_catches_2mps_target(measured):
    """场景：能力基线追 2 m/s 目标，12.2 s 内进入 0.5 m。

    操作：目标从 (25,0,10) 以 2 m/s 沿 +x 飞，己方从 (0,0,10) 出发，
    每帧朝规划点最多飞 ``v_max*dt``；参数用 ``CAPABILITY_PARAMS``。

    预期：能力基线点流 0.74 m/帧，闭合速度约 2.5 m/s，12.2 s 内命中。
    生产基线的闭合速度只有约 0.8 m/s，不能拿这个结论当交付验收。
    """
    buffer = TargetBuffer()
    runtime = DroneRuntime.create(CAPABILITY_PARAMS)
    own = (0.0, 0.0, 10.0)
    distance = None

    for index in range(int(round(12.2 / DT)) + 1):
        now = T_START + DT * index
        t = now - T_START
        truth = (25.0 + 2.0 * t, 0.0, 10.0)
        buffer.offer(now, truth, now)
        target = buffer.predict(now, max_age=1.0, max_speed=15.0)
        assert target is not None
        result = plan_drone(
            runtime, "TRACK", own, target, now, now, CAPABILITY_PARAMS
        )
        assert should_publish(result)

        distance = hypot(*(own[i] - truth[i] for i in range(3)))
        delta = (
            result.point[0] - own[0],
            result.point[1] - own[1],
            result.point[2] - own[2],
        )
        length = hypot(*delta)
        if length > 1e-9:
            step = min(CAPABILITY_PARAMS.v_max * DT, length)
            own = tuple(
                own[i] + delta[i] / length * step for i in range(3)
            )

    assert distance is not None
    assert distance <= 0.5
    measured(f"能力基线 12.2 s 距离={distance:.2f} m")


def test_capability_attack_is_faster_than_production(measured):
    """场景：同一 20 m 外几何 ATTACK，能力基线的拦截时间 t_go 更短。

    输入：己方 (0,0,5) 以 5 m/s 沿 +x，目标 (-25,0,5) 以 4 m/s 沿 -x（水平 > 20 m）。
    预期：能力基线 ``v_max_attack=14.80`` 的 t_go 小于生产值 12.40 的 t_go；
          且两者均不再把远端拦截点裁回 own + max_step。
    """
    target = TargetState(
        position=(-25.0, 0.0, 5.0),
        velocity=(-4.0, 0.0, 0.0),
        stamp=T_START,
        age=0.0,
        valid=True,
        velocity_valid=True,
    )
    own = (0.0, 0.0, 5.0)
    own_velocity = (5.0, 0.0, 0.0)

    capability = plan_drone(
        DroneRuntime.create(CAPABILITY_PARAMS),
        "ATTACK",
        own,
        target,
        T_START,
        T_START,
        CAPABILITY_PARAMS,
        ego_velocity=own_velocity,
    )
    production = plan_drone(
        DroneRuntime.create(PRODUCTION_PARAMS),
        "ATTACK",
        own,
        target,
        T_START,
        T_START,
        PRODUCTION_PARAMS,
        ego_velocity=own_velocity,
    )

    assert should_publish(capability)
    assert should_publish(production)
    assert capability.t_go < production.t_go
    capability_distance = hypot(
        capability.point[0] - own[0],
        capability.point[1] - own[1],
        capability.point[2] - own[2],
    )
    production_distance = hypot(
        production.point[0] - own[0],
        production.point[1] - own[1],
        production.point[2] - own[2],
    )
    assert capability_distance > 25.0
    assert production_distance > 25.0
    measured(
        f"能力 t_go={capability.t_go:.4f}s（点距 {capability_distance:.2f} m）；"
        f"生产 t_go={production.t_go:.4f}s（点距 {production_distance:.2f} m）"
    )
