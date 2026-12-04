"""生产 launch 的关键参数检查：防止代码默认值和交付值再次分叉。"""

from pathlib import Path

import pytest

from support.params import CAPABILITY_PARAMS, PRODUCTION_PARAMS

LAUNCH = (
    Path(__file__).resolve().parents[2] / "launch" / "algorithm.launch.py"
)


def _text() -> str:
    return LAUNCH.read_text(encoding="utf-8")


def test_launch_uses_per_action_step_and_w11_speed(measured):
    """场景：读取生产 launch。

    预期：速度用 4.50/7.60/12.40；单帧位移按动作 0.225/0.38/0.62；
    兜底 0.30；TRACK 引导 0.5 s、重捕获 5.0 s；不再用单值 0.74。
    """
    text = _text()
    for item in (
        "{'v_max': 4.50}",
        "{'v_max_intercept': 7.60}",
        "{'v_max_attack': 12.40}",
        "{'max_step': 0.30}",
        "{'max_step_track': 0.225}",
        "{'max_step_intercept': 0.38}",
        "{'max_step_attack': 0.62}",
        "{'track_lead_sec': 0.5}",
        "{'track_recapture_sec': 5.0}",
        "{'attack_pass_distance': 20.0}",
        "{'attack_pass_lead': 10.0}",
    ):
        assert item in text, item

    measured(
        "launch：4.50/7.60/12.40；步长 0.225/0.38/0.62；兜底 0.30；"
        "TRACK lead=0.5s, recapture=5.0s"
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

    预期：攻击速度 12.40、分档步长 0.225/0.38/0.62、max_pred_age 0.45、
    TRACK 引导 0.5 s / 重捕获 5.0 s；能力基线仍是 14.80 / 0.74，只用于
    ``test_capability_baseline.py``。
    """
    assert PRODUCTION_PARAMS.v_max_attack == pytest.approx(12.40)
    assert PRODUCTION_PARAMS.v_max_for("PATROL") == pytest.approx(4.50)
    assert PRODUCTION_PARAMS.max_step_for("PATROL") == pytest.approx(0.225)
    assert PRODUCTION_PARAMS.max_step_for("TRACK") == pytest.approx(0.225)
    assert PRODUCTION_PARAMS.max_step_for("INTERCEPT") == pytest.approx(0.38)
    assert PRODUCTION_PARAMS.max_step_for("ATTACK") == pytest.approx(0.62)
    assert PRODUCTION_PARAMS.max_pred_age == pytest.approx(0.45)
    assert PRODUCTION_PARAMS.track_lead_sec == pytest.approx(0.5)
    assert PRODUCTION_PARAMS.track_recapture_sec == pytest.approx(5.0)
    assert PRODUCTION_PARAMS.attack_pass_distance == pytest.approx(20.0)
    assert PRODUCTION_PARAMS.attack_pass_lead == pytest.approx(10.0)
    assert CAPABILITY_PARAMS.v_max_attack == pytest.approx(14.80)
    assert CAPABILITY_PARAMS.max_step_for("TRACK") == pytest.approx(0.74)
    measured(
        "生产基线 12.40 / 0.225-0.38-0.62 / 0.45 / TRACK(0.5s,5.0s)；"
        "能力基线 14.80 / 0.74"
    )
