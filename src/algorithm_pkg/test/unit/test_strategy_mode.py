"""策略指令到模式的纯函数测试：合法枚举切换与已废弃 RESUME_PATROL 保持原模式。"""

from algorithm_pkg.plan_types import mode_after_command


def test_deprecated_resume_patrol_keeps_current_mode(measured):
    """场景：当前 TRACK 或 ATTACK，收到已废弃的 RESUME_PATROL。

    预期：模式保持不变；中枢收到 RESUME_PATROL 会拒绝并维持原态，
    算法侧在校验层拒绝且模式映射保持原模式，避免双边状态分叉。
    """
    assert mode_after_command("TRACK", "RESUME_PATROL") == "TRACK"
    assert mode_after_command("ATTACK", " resume_patrol ") == "ATTACK"

    measured("TRACK + RESUME_PATROL -> TRACK；ATTACK -> ATTACK")


def test_normal_action_switches_mode(measured):
    """场景：当前 TRACK，收到 INTERCEPT、小写 hover 或 PATROL。

    预期：模式按归一化后的动作切换（含新动作 PATROL）。
    """
    assert mode_after_command("TRACK", "INTERCEPT") == "INTERCEPT"
    assert mode_after_command("TRACK", " hover ") == "HOVER"
    assert mode_after_command("TRACK", "PATROL") == "PATROL"
    assert mode_after_command("ATTACK", " patrol ") == "PATROL"

    measured("TRACK + INTERCEPT/hover/PATROL -> 对应归一化枚举")
