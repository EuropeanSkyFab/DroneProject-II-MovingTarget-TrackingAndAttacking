"""ATTACK_FAILED 状态的无 ROS 纯逻辑辅助函数。

2026-12-25 决定：
- ATTACK 状态下取消水平围栏（不在 send_single_target 里夹回目标）；
- ATTACK_FAILED 由「脱靶」或「飞出 3 km × 3 km 范围」触发；
- 该状态自动返回战术区，并减速到 30 m/s；两个条件同时满足后切回 HOVER。

本模块只放可单测的纯函数，方便 test_attack_failed.py 直接验证边界。
"""

# 3 km × 3 km，原点居中 → ±1500 m。
ATTACK_FAILED_RANGE_HALF_M = 1500.0
# “减速到 30 m/s”的判定阈值（三维速度）。
ATTACK_FAILED_SPEED_MPS = 30.0


def is_out_of_attack_range(x, y, half_m=ATTACK_FAILED_RANGE_HALF_M):
    """是否已经超出 3 km × 3 km 区域（原点居中方形）。"""
    return abs(float(x)) > float(half_m) or abs(float(y)) > float(half_m)


def inside_tactical_area(x, y, center=(0.0, 0.0), half_m=499.0):
    """是否已回到战术区（按给定战术区半边长，默认中心 ±499 m）。"""
    cx, cy = center
    return abs(float(x) - cx) <= float(half_m) and abs(float(y) - cy) <= float(half_m)


def tactical_inside_target(x, y, z, center=(0.0, 0.0), half_m=499.0):
    """ATTACK_FAILED 的返回目标：当前位置在战术区内则原地，否则取最近内点。"""
    cx, cy = center
    half_m = float(half_m)
    tx = min(max(float(x), cx - half_m), cx + half_m)
    ty = min(max(float(y), cy - half_m), cy + half_m)
    return (tx, ty, float(z))


def attack_failed_ready(x, y, speed, center=(0.0, 0.0), half_m=499.0,
                        speed_limit_mps=ATTACK_FAILED_SPEED_MPS):
    """ATTACK_FAILED → HOVER 的条件：已在战术区内且速度 ≤30 m/s。"""
    if speed is None:
        return False
    try:
        speed = float(speed)
    except (TypeError, ValueError):
        return False
    # 非有限速度（NaN/Inf）不允许切 HOVER，保持当前状态继续减速。
    if not (speed == speed and abs(speed) != float("inf")):
        return False
    return inside_tactical_area(x, y, center=center, half_m=half_m) and speed <= float(speed_limit_mps)
