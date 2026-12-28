"""算法侧视觉输入门：/vision/targets 多目标过滤、校验与选源（纯 Python，不依赖 ROS）。"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Optional, Sequence

from algorithm_pkg.algorithm_core import normalize_ground_z

Vec3 = tuple[float, float, float]

# 与 vision_pkg_interfaces/msg/Target.msg 对齐的常量（不直接 import ROS 消息以保纯 Python 单测）。
TARGET_CLASS_FIXED_WING = 0
TARGET_CLASS_MULTIROTOR = 1
TARGET_CLASS_OWN_UAV = 2
TARGET_CLASS_UNKNOWN = 3
ENEMY_CLASS_IDS = (TARGET_CLASS_FIXED_WING, TARGET_CLASS_MULTIROTOR)

TARGET_SOURCE_OMNI = 0
TARGET_SOURCE_HIGH = 1


@dataclass(frozen=True)
class VisionTargetCandidate:
    """从 ``vision_pkg_interfaces/msg/Target`` 解包后的纯 Python 候选目标。"""

    target_id: int
    class_id: int
    source: int
    position: Vec3
    velocity: Vec3 = (0.0, 0.0, 0.0)
    covariance: Optional[Sequence[float]] = None
    confidence: float = 1.0
    stamp: float = 0.0


def _finite_vec(point: Optional[Vec3]) -> bool:
    if point is None:
        return False
    try:
        return len(point) == 3 and all(isfinite(float(value)) for value in point)
    except TypeError:
        return False


def validate_vision_target(
    candidate: VisionTargetCandidate,
    max_var: float = 100.0,
    min_z: float = -1e-3,
    max_z: float = 50.0,
    min_confidence: float = 0.0,
) -> tuple[bool, str]:
    """检查 ``/vision/targets`` 中的单个目标能否进入规划缓存。

    规则（对齐《课题二内部接口规范》接口 A）：
    - 仅接收 ``source == SOURCE_HIGH (1)`` 的高精确认目标，拒绝 ``OMNI (0)``；
    - 仅接收敌方类别 ``class_id in {0, 1}``，严禁将 ``OWN_UAV (2)`` 或 ``UNKNOWN (3)`` 当目标；
    - 位置有限且高度在 ``[min_z, max_z]`` 内（先归零地面负浮点零）；
    - 置信度在 ``[min_confidence, 1.0]`` 内，6×6 位置协方差对角元非负、有限且 ``<= max_var``。
    """
    if candidate.source != TARGET_SOURCE_HIGH:
        return False, "not_high_source"
    if candidate.class_id == TARGET_CLASS_OWN_UAV:
        return False, "own_uav_ignored"
    if candidate.class_id not in ENEMY_CLASS_IDS:
        return False, "not_enemy"
    if not _finite_vec(candidate.position):
        return False, "position_non_finite"
    if not isfinite(max_var) or max_var <= 0.0:
        return False, "bad_max_var"
    if not isfinite(min_z) or not isfinite(max_z) or min_z > max_z:
        return False, "bad_z_range"
    if not isfinite(min_confidence) or not (0.0 <= min_confidence <= 1.0):
        return False, "bad_min_confidence"

    # ! 地面投影或几何解算可能产出 -8.88e-16 等负浮点零；比较前先归零，
    # ! 避免显式传 min_z=0.0 时被误判为 z_out_of_range。
    z = normalize_ground_z(float(candidate.position[2]))
    if z < min_z or z > max_z:
        return False, "z_out_of_range"

    confidence = float(candidate.confidence)
    if not isfinite(confidence) or not (0.0 <= confidence <= 1.0):
        return False, "confidence_invalid"
    if confidence < min_confidence:
        return False, "confidence_too_low"

    covariance = candidate.covariance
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
    candidates: Sequence[VisionTargetCandidate],
    *,
    max_var: float = 100.0,
    min_z: float = -1e-3,
    max_z: float = 50.0,
    min_confidence: float = 0.0,
    preferred_id: Optional[int] = None,
) -> tuple[Optional[VisionTargetCandidate], dict[str, int]]:
    """从一组视觉候选中选出一个有效敌方目标。

    优先选最新采集时刻（``stamp`` 最大）；同帧多目标时若上帧已跟踪的
    ``preferred_id``（``>= 0``）仍在有效敌方高精目标中则保持跟踪，否则取
    ``confidence`` 最高者。
    """
    best: Optional[VisionTargetCandidate] = None
    best_key: Optional[tuple[float, int, float, int]] = None
    reject_counts: dict[str, int] = {}

    for candidate in candidates:
        ok, reason = validate_vision_target(
            candidate,
            max_var=max_var,
            min_z=min_z,
            max_z=max_z,
            min_confidence=min_confidence,
        )
        if not ok:
            reject_counts[reason] = reject_counts.get(reason, 0) + 1
            continue

        is_preferred = (
            1
            if (preferred_id is not None and preferred_id >= 0 and candidate.target_id == preferred_id)
            else 0
        )
        key = (
            float(candidate.stamp),
            is_preferred,
            float(candidate.confidence),
            int(candidate.target_id),
        )
        if best_key is None or key > best_key:
            best = candidate
            best_key = key

    return best, reject_counts
