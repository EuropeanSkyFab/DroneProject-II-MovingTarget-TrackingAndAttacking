"""ATTACK_FAILED 纯逻辑测试；不启动 ROS。"""

import pytest

from center_node_pkg.attack_failed import (
    ATTACK_FAILED_RANGE_HALF_M,
    ATTACK_FAILED_SPEED_MPS,
    attack_failed_ready,
    inside_tactical_area,
    is_out_of_attack_range,
    tactical_inside_target,
)


def test_attack_range_3km_square_boundary():
    """3 km × 3 km（±1500 m）：边界内不算超出，越界才算。"""
    assert ATTACK_FAILED_RANGE_HALF_M == pytest.approx(1500.0)
    assert not is_out_of_attack_range(1499.9, 0.0)
    assert not is_out_of_attack_range(0.0, -1500.0)
    assert is_out_of_attack_range(1500.1, 0.0)
    assert is_out_of_attack_range(0.0, -1500.1)
    assert is_out_of_attack_range(2000.0, 2000.0)


def test_tactical_return_target_clamps_to_nearest_inside_point():
    """区外：取最近内点（默认 ±499 m）；区内：原地。"""
    assert tactical_inside_target(600.0, 0.0, 10.0) == pytest.approx((499.0, 0.0, 10.0))
    assert tactical_inside_target(-800.0, 0.0, 12.0) == pytest.approx((-499.0, 0.0, 12.0))
    assert tactical_inside_target(0.0, 900.0, 15.0) == pytest.approx((0.0, 499.0, 15.0))
    assert tactical_inside_target(120.0, -30.0, 18.0) == pytest.approx((120.0, -30.0, 18.0))


def test_inside_tactical_area_boundary():
    assert inside_tactical_area(499.0, 499.0)
    assert not inside_tactical_area(499.1, 0.0)
    assert not inside_tactical_area(0.0, -499.1)


def test_attack_failed_ready_requires_both_conditions():
    """必须「回战术区」且「速度 ≤30 m/s」同时满足。"""
    assert ATTACK_FAILED_SPEED_MPS == pytest.approx(30.0)
    assert attack_failed_ready(0.0, 0.0, 30.0)
    assert attack_failed_ready(499.0, -499.0, 30.0)    # 恰在 ±499 内 + 刚好 30 m/s
    assert not attack_failed_ready(500.0, 0.0, 10.0)   # ±499 外 + 低速
    assert not attack_failed_ready(600.0, 0.0, 10.0)   # 区外 + 低速
    assert not attack_failed_ready(0.0, 0.0, 30.1)     # 区内 + 超速
    assert not attack_failed_ready(600.0, 0.0, 30.1)   # 两个都不满足


def test_attack_failed_ready_rejects_non_finite_speed():
    assert not attack_failed_ready(0.0, 0.0, float("nan"))
    assert not attack_failed_ready(0.0, 0.0, float("inf"))
    assert not attack_failed_ready(0.0, 0.0, None)
