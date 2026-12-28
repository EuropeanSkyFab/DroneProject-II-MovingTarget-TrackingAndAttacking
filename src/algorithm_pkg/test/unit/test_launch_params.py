"""生产 launch 的关键参数检查：防止代码默认值和交付值再次分叉。"""

from pathlib import Path

import pytest

from support.params import CAPABILITY_PARAMS, LAUNCH_VALUES, PRODUCTION_PARAMS

LAUNCH = (
    Path(__file__).resolve().parents[2] / "launch" / "algorithm.launch.py"
)


def _text() -> str:
    return LAUNCH.read_text(encoding="utf-8")


def test_launch_uses_50hz_per_action_step_and_v2_vision(measured):
    """场景：读取生产 launch。

    预期：50 Hz；速度用 4.50/7.60/12.40；单帧位移按 50 Hz 分档 0.09/0.152/0.248、
    兜底 0.12；降级帧数 5/3/8/0.08/13；视觉订阅 /vision/targets，不再含旧 cov 参数。
    """
    text = _text()
    for item in (
        "{'publish_rate_hz': 50.0}",
        "{'v_max': 4.50}",
        "{'v_max_intercept': 7.60}",
        "{'v_max_attack': 12.40}",
        "{'max_step': 0.12}",
        "{'max_step_track': 0.09}",
        "{'max_step_intercept': 0.152}",
        "{'max_step_attack': 0.248}",
        "{'n_enter': 5}",
        "{'n_exit': 3}",
        "{'n_recover': 8}",
        "{'max_step_recover': 0.08}",
        "{'n_recover_step': 13}",
        "{'vision_topic': '/vision/targets'}",
        "{'vision_max_var': 100.0}",
        "{'vision_min_z': -1e-3}",
        "{'vision_min_confidence': 0.0}",
        "{'track_lead_sec': 0.5}",
        "{'track_recapture_sec': 5.0}",
        "{'attack_pass_distance': 20.0}",
        "{'attack_pass_lead': 10.0}",
    ):
        assert item in text, item

    for removed in (
        "vision_use_covariance",
        "vision_cov_topic",
        "vision_cov_max_var",
        "vision_cov_min_z",
        "vision_legacy_timeout",
        "/vision/target_pose_cov",
    ):
        assert removed not in text, removed

    measured(
        "launch：50 Hz；4.50/7.60/12.40；步长 0.09/0.152/0.248（兜底 0.12）；"
        "P3 帧门限 5/3/8/0.08/13；视觉 /vision/targets"
    )


def test_launch_prediction_threshold_is_045(measured):
    """场景：读取生产 launch 的预测阈值。

    预期：0.45 s；0.5 s 边界在 Gazebo 实测里会抖进 L1。
    """
    text = _text()
    assert "{'max_pred_age': 0.45}" in text

    measured("launch：max_pred_age=0.45 s")


def test_production_baseline_parses_launch_values(measured):
    """场景：测试生产基线从 launch 参数字典解析，不手写第二份。

    预期：50 Hz 下攻击速度 12.40、分档步长 0.09/0.152/0.248、max_pred_age 0.45、
    P3 帧门限 5/3/8/0.08/13、TRACK 引导 0.5 s / 重捕获 5.0 s；能力基线仍是
    14.80 / 0.74，只用于 ``test_capability_baseline.py``。
    """
    assert LAUNCH_VALUES["publish_rate_hz"] == pytest.approx(50.0)
    assert LAUNCH_VALUES["vision_topic"] == "/vision/targets"
    assert PRODUCTION_PARAMS.v_max_attack == pytest.approx(12.40)
    assert PRODUCTION_PARAMS.v_max_for("PATROL") == pytest.approx(4.50)
    assert PRODUCTION_PARAMS.max_step_for("PATROL") == pytest.approx(0.09)
    assert PRODUCTION_PARAMS.max_step_for("TRACK") == pytest.approx(0.09)
    assert PRODUCTION_PARAMS.max_step_for("INTERCEPT") == pytest.approx(0.152)
    assert PRODUCTION_PARAMS.max_step_for("ATTACK") == pytest.approx(0.248)
    assert PRODUCTION_PARAMS.max_step_for("HOVER") == pytest.approx(0.12)
    assert PRODUCTION_PARAMS.n_enter == 5
    assert PRODUCTION_PARAMS.n_exit == 3
    assert PRODUCTION_PARAMS.n_recover == 8
    assert PRODUCTION_PARAMS.max_step_recover == pytest.approx(0.08)
    assert PRODUCTION_PARAMS.n_recover_step == 13
    assert PRODUCTION_PARAMS.max_pred_age == pytest.approx(0.45)
    assert PRODUCTION_PARAMS.track_lead_sec == pytest.approx(0.5)
    assert PRODUCTION_PARAMS.track_recapture_sec == pytest.approx(5.0)
    assert PRODUCTION_PARAMS.attack_pass_distance == pytest.approx(20.0)
    assert PRODUCTION_PARAMS.attack_pass_lead == pytest.approx(10.0)
    assert CAPABILITY_PARAMS.v_max_attack == pytest.approx(14.80)
    assert CAPABILITY_PARAMS.max_step_for("TRACK") == pytest.approx(0.74)
    measured(
        "生产基线 50Hz / 12.40 / 0.09-0.152-0.248 / 5-3-8-0.08-13 / 0.45；"
        "能力基线 14.80 / 0.74"
    )
