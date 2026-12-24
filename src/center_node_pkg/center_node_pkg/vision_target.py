"""视觉第二版（/vision/targets, TargetArray）的筛选规则。

中枢只消费高精确认（source=HIGH）的敌方目标（固定翼 / 多旋翼）；
全向候选（source=OMNI）、己方（OWN_UAV）、未知（UNKNOWN）一律不用于跟飞。
多目标时选择一个用于中枢跟飞：优先最新图像帧，同帧取置信度高者。
"""

from __future__ import annotations

from math import isfinite
from typing import Optional, Sequence

from vision_pkg_interfaces.msg import Target

ENEMY_CLASS_IDS = (Target.CLASS_FIXED_WING, Target.CLASS_MULTIROTOR)


def _finite_position(target: Target) -> bool:
    return all(
        isfinite(float(value))
        for value in (target.position.x, target.position.y, target.position.z)
    )


def validate_vision_target(
    target: Target,
    max_var: float = 100.0,
    min_z: float = -1.0,
    max_z: float = 50.0,
) -> tuple[bool, str]:
    """检查一个视觉目标能否进入中枢。"""
    if target.source != Target.SOURCE_HIGH:
        return False, "not_high_source"
    if target.class_id not in ENEMY_CLASS_IDS:
        return False, "not_enemy"
    if not _finite_position(target):
        return False, "position_non_finite"

    z = float(target.position.z)
    if z < min_z or z > max_z:
        return False, "z_out_of_range"

    confidence = float(target.confidence)
    if not isfinite(confidence) or not (0.0 <= confidence <= 1.0):
        return False, "confidence_invalid"

    if not isfinite(max_var) or max_var <= 0.0:
        return False, "bad_max_var"

    covariance = target.covariance
    if covariance is None:
        return False, "covariance_missing"
    try:
        if len(covariance) != 36:
            return False, "covariance_size"
        diag = (float(covariance[0]), float(covariance[7]), float(covariance[14]))
    except (TypeError, ValueError, IndexError):
        return False, "covariance_invalid"
    if not all(isfinite(value) and value >= 0.0 for value in diag):
        return False, "covariance_invalid"
    if max(diag) > max_var:
        return False, "covariance_too_large"
    return True, "ok"


def select_vision_target(
    targets: Sequence[Target],
    max_var: float = 100.0,
    min_z: float = -1.0,
    max_z: float = 50.0,
) -> Optional[Target]:
    """从 TargetArray.targets 里选一个供中枢跟飞的目标。

    规则：source=HIGH 且敌方类别；位置/协方差/z 通过校验。
    多目标时选最新图像帧（stamp 最大），同帧取置信度最高。
    """
    best: Optional[Target] = None
    best_key = None
    for target in targets:
        ok, _ = validate_vision_target(target, max_var=max_var, min_z=min_z, max_z=max_z)
        if not ok:
            continue
        key = (int(target.stamp.sec), int(target.stamp.nanosec), float(target.confidence))
        if best_key is None or key > best_key:
            best = target
            best_key = key
    return best
