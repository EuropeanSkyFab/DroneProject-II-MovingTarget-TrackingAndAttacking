"""算法侧视觉门测试（/vision/targets 多目标过滤与选取，不启动 ROS）。"""

from algorithm_pkg.vision_gate import (
    TARGET_CLASS_FIXED_WING,
    TARGET_CLASS_MULTIROTOR,
    TARGET_CLASS_OWN_UAV,
    TARGET_CLASS_UNKNOWN,
    TARGET_SOURCE_HIGH,
    TARGET_SOURCE_OMNI,
    VisionTargetCandidate,
    select_vision_target,
    validate_vision_target,
)

POSITION = (10.0, 20.0, 5.0)


def _cov(x=1.0, y=1.0, z=1.0):
    cov = [0.0] * 36
    cov[0] = x
    cov[7] = y
    cov[14] = z
    return cov


def _candidate(**overrides) -> VisionTargetCandidate:
    defaults = {
        "target_id": 1,
        "class_id": TARGET_CLASS_MULTIROTOR,
        "source": TARGET_SOURCE_HIGH,
        "position": POSITION,
        "velocity": (2.0, 0.0, 0.0),
        "covariance": _cov(),
        "confidence": 0.9,
        "stamp": 100.0,
    }
    defaults.update(overrides)
    return VisionTargetCandidate(**defaults)


def test_high_enemy_classes_are_accepted():
    assert validate_vision_target(_candidate(class_id=TARGET_CLASS_FIXED_WING)) == (True, "ok")
    assert validate_vision_target(_candidate(class_id=TARGET_CLASS_MULTIROTOR)) == (True, "ok")


def test_omni_own_uav_and_unknown_are_rejected():
    assert validate_vision_target(_candidate(source=TARGET_SOURCE_OMNI))[1] == "not_high_source"
    assert validate_vision_target(_candidate(class_id=TARGET_CLASS_OWN_UAV))[1] == "own_uav_ignored"
    assert validate_vision_target(_candidate(class_id=TARGET_CLASS_UNKNOWN))[1] == "not_enemy"


def test_ground_target_z_zero_and_negative_float_zero_handling():
    assert validate_vision_target(_candidate(position=(10.0, 20.0, 0.0)), min_z=0.0) == (True, "ok")
    neg_zero = -8.881784197001252e-16
    assert validate_vision_target(_candidate(position=(2.913, 3.484, neg_zero))) == (True, "ok")
    assert validate_vision_target(_candidate(position=(2.913, 3.484, neg_zero)), min_z=0.0) == (True, "ok")
    assert validate_vision_target(_candidate(position=(2.913, 3.484, -50.0)))[1] == "z_out_of_range"
    assert validate_vision_target(_candidate(position=(2.913, 3.484, -0.01)))[1] == "z_out_of_range"


def test_high_covariance_and_bad_covariance_are_rejected():
    assert validate_vision_target(_candidate(covariance=_cov(1e6, 1e6, 1e6)), max_var=100.0)[1] == "covariance_too_large"
    assert validate_vision_target(_candidate(covariance=None))[1] == "covariance_missing"
    assert validate_vision_target(_candidate(covariance=[0.0] * 35))[1] == "covariance_size"
    assert validate_vision_target(_candidate(covariance=_cov(-1.0, 1.0, 1.0)))[1] == "covariance_invalid"


def test_position_and_confidence_validation():
    assert validate_vision_target(_candidate(position=None))[1] == "position_non_finite"
    assert validate_vision_target(_candidate(position=(float("nan"), 0.0, 5.0)))[1] == "position_non_finite"
    assert validate_vision_target(_candidate(confidence=1.2))[1] == "confidence_invalid"
    assert validate_vision_target(_candidate(confidence=0.3), min_confidence=0.5)[1] == "confidence_too_low"


def test_select_vision_target_filters_and_prefers_stamp_then_preferred_then_confidence():
    omni = _candidate(target_id=-1, source=TARGET_SOURCE_OMNI, class_id=TARGET_CLASS_UNKNOWN, confidence=0.5, stamp=101.0)
    own = _candidate(target_id=9, class_id=TARGET_CLASS_OWN_UAV, confidence=0.99, stamp=100.0)
    enemy_low = _candidate(target_id=1, class_id=TARGET_CLASS_FIXED_WING, confidence=0.7, stamp=100.0)
    enemy_high = _candidate(target_id=2, class_id=TARGET_CLASS_MULTIROTOR, confidence=0.95, stamp=100.0)

    selected, rejects = select_vision_target([omni, own, enemy_low, enemy_high])
    assert selected is not None
    assert selected.target_id == 2
    assert rejects == {"not_high_source": 1, "own_uav_ignored": 1}

    # 已关联目标 id=1 仍在同一帧有效敌方目标中时，优先保持跟踪 id=1 防抖。
    sticky, _ = select_vision_target([enemy_low, enemy_high], preferred_id=1)
    assert sticky is not None
    assert sticky.target_id == 1

    # 更晚采集的帧（stamp 更大）仍优先于同帧置信度比较。
    newer = _candidate(target_id=3, confidence=0.6, stamp=100.1)
    picked_newer, _ = select_vision_target([enemy_high, newer], preferred_id=2)
    assert picked_newer is not None
    assert picked_newer.target_id == 3


def test_select_vision_target_returns_none_when_no_valid_enemy():
    omni = _candidate(target_id=-1, source=TARGET_SOURCE_OMNI, class_id=TARGET_CLASS_UNKNOWN, confidence=0.5)
    own = _candidate(target_id=2, class_id=TARGET_CLASS_OWN_UAV, confidence=0.9)
    selected, rejects = select_vision_target([omni, own])
    assert selected is None
    assert rejects == {"not_high_source": 1, "own_uav_ignored": 1}
