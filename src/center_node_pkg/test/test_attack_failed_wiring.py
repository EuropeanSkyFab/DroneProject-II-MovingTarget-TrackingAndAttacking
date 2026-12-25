"""ATTACK_FAILED / 取消 ATTACK 围栏的关键接线检查（不启动 ROS）。"""

from pathlib import Path

CENTER = (
    Path(__file__).resolve().parents[1]
    / "center_node_pkg"
    / "center_node.py"
)


def test_attack_fence_removed():
    text = CENTER.read_text(encoding="utf-8")
    assert 'if current_mode == "INTERCEPT":' in text
    assert 'if current_mode in ("ATTACK", "INTERCEPT")' not in text
    assert "ATTACK 状态完全取消围栏" in text


def test_attack_failed_state_wired():
    text = CENTER.read_text(encoding="utf-8")
    assert '"ATTACK_FAILED"' in text
    assert "_enter_attack_failed" in text
    assert "is_out_of_attack_range" in text
    assert "attack_failed_ready" in text
    assert "ATTACK_FAILED_BRIDGE_ACTION" in text
    assert 'elif mode == "ATTACK_FAILED":' in text


def test_attack_plan_targets_not_xy_filtered():
    text = CENTER.read_text(encoding="utf-8")
    assert '_xy_bad = (_plan_mode != "ATTACK"' in text
