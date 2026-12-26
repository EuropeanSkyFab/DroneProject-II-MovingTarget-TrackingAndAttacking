"""P2 参数测试：确认“按动作选速度”和错误配置会被拦住。

运行：
    PYTHONPATH=src/algorithm_pkg /usr/bin/python3 -m pytest -q \
        src/algorithm_pkg/test
"""

import math

import pytest

from algorithm_pkg.plan_params import PlanParams


def test_default_params_follow_charter_v_max(measured):
    """场景：不传参数，速度口径必须服从《内部分工细节》。

    操作：构造 PlanParams()，读取三个速度字段。
    输入：无。
    预期：宪章 V_max=6.0，三个字段同为 6.0 m/s。
    """
    params = PlanParams()

    assert params.v_max == pytest.approx(6.0)
    assert params.v_max_intercept == pytest.approx(6.0)
    assert params.v_max_attack == pytest.approx(6.0)

    measured(
        f"v_max={params.v_max:.1f}, "
        f"v_intercept={params.v_max_intercept:.1f}, "
        f"v_attack={params.v_max_attack:.1f}"
    )


def test_v_max_for_selects_by_action(measured):
    """场景：同一个参数对象，不同动作要拿不同速度。

    操作：调用 v_max_for()，分别传入 TRACK/INTERCEPT/ATTACK/unknown。
    输入：默认 PlanParams。
    预期：宪章下 TRACK/INTERCEPT/ATTACK 都是 6.0，unknown 同样回落到 6.0。
    """
    params = PlanParams()

    assert params.v_max_for("TRACK") == pytest.approx(6.0)
    assert params.v_max_for("PATROL") == pytest.approx(6.0)
    assert params.v_max_for("INTERCEPT") == pytest.approx(6.0)
    assert params.v_max_for("ATTACK") == pytest.approx(6.0)
    assert params.v_max_for("something") == pytest.approx(6.0)

    launch_regular = PlanParams(v_max=4.50, v_max_intercept=7.60, v_max_attack=12.40)
    assert launch_regular.v_max_for("PATROL") == pytest.approx(4.50)

    measured(
        f"TRACK={params.v_max_for('TRACK'):.1f}, "
        f"INTERCEPT={params.v_max_for('INTERCEPT'):.1f}, "
        f"ATTACK={params.v_max_for('ATTACK'):.1f}"
    )


def test_v_max_for_is_case_and_space_insensitive(measured):
    """场景：上游传了小写和空格的模式名。

    操作：调用 v_max_for(" intercept ")。
    输入：小写且带空格的 INTERCEPT。
    预期：仍返回 INTERCEPT 的 6.0 m/s。
    """
    params = PlanParams()

    assert params.v_max_for(" intercept ") == pytest.approx(6.0)

    measured(f"v_max_for(' intercept ')={params.v_max_for(' intercept '):.1f}")


def test_charter_a_max_and_yaw_rate_defaults(measured):
    """场景：a_max / yaw_rate 只从宪章常量取默认值。

    操作：构造 PlanParams()，读取 a_max 和 yaw_rate_max。
    输入：默认参数。
    预期：a_max=2.0 m/s²，yaw_rate_max=pi/2 rad/s；
          学长桥接模块的 10.82 m/s²、185.2 deg/s 不进入默认值。
    """
    params = PlanParams()

    assert params.a_max == pytest.approx(2.0)
    assert params.yaw_rate_max == pytest.approx(math.pi / 2.0)

    measured(
        f"a_max={params.a_max:.1f} m/s^2, "
        f"yaw_rate_max={params.yaw_rate_max:.3f} rad/s"
    )


def test_custom_params_are_kept(measured):
    """场景：联调时想临时改速度和最大预测年龄。

    操作：构造 PlanParams(v_max_intercept=9.0, max_pred_age=0.3)。
    输入：自定义参数。
    预期：读回 9.0 和 0.3。
    """
    params = PlanParams(v_max_intercept=9.0, max_pred_age=0.3)

    assert params.v_max_for("INTERCEPT") == pytest.approx(9.0)
    assert params.max_pred_age == pytest.approx(0.3)

    measured(
        f"v_intercept={params.v_max_for('INTERCEPT'):.1f}, "
        f"max_pred_age={params.max_pred_age:.2f}s"
    )


def test_p3_defaults_are_documented_initial_values(measured):
    """场景：P3 参数先用一套可跑、可解释的初值，联调后再标定。

    操作：构造 PlanParams()，读取 P3 字段。
    输入：默认参数。
    预期：t_extrap_max=1.0、n_enter=5、n_exit=3、n_recover=8、
          max_step_recover=0.08、n_recover_step=13、频率检测关闭、
          hold_point_source=last_valid、ego_timeout=1.0。
    """
    params = PlanParams()

    assert params.t_extrap_max == pytest.approx(1.0)
    assert params.n_enter == 5
    assert params.n_exit == 3
    assert params.n_recover == 8
    assert params.max_step_recover == pytest.approx(0.08)
    assert params.n_recover_step == 13
    assert params.freq_anomaly_enabled is False
    assert params.freq_anomaly_threshold == pytest.approx(0.5)
    assert params.freq_window_size == 20
    assert params.hold_point_source == "last_valid"
    assert params.ego_timeout == pytest.approx(1.0)
    assert params.target_min_alt == pytest.approx(0.0)
    assert params.track_lead_sec == pytest.approx(0.0)
    assert params.track_recapture_sec == pytest.approx(0.0)

    measured(
        f"t_extrap_max={params.t_extrap_max:.1f}s, n_enter={params.n_enter}, "
        f"n_exit={params.n_exit}, n_recover={params.n_recover}, "
        f"max_step_recover={params.max_step_recover:.2f}, "
        f"freq_enabled={params.freq_anomaly_enabled}"
    )


def test_max_step_none_means_no_limit(measured):
    """场景：默认不限制单帧位移，交给飞控自己的步长限制。

    操作：构造 PlanParams()，读取 max_step。
    输入：默认参数。
    预期：max_step 是 None。
    """
    params = PlanParams()

    assert params.max_step is None

    measured(f"max_step={params.max_step}")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"v_max": 0.0},
        {"v_max_intercept": 0.0},
        {"v_max_attack": 0.0},
        {"t_go_max": 0.0},
        {"min_distance": -1.0},
        {"d_tail": -1.0},
        {"max_xy": 0.0},
        {"a_max": 0.0},
        {"a_max": -1.0},
        {"a_max": math.nan},
        {"yaw_rate_max": 0.0},
        {"yaw_rate_max": math.inf},
        {"max_pred_age": 0.0},
        {"max_step": 0.0},
        {"max_alt": 4.0},
        {"t_extrap_max": 0.0},
        {"n_enter": 0},
        {"n_exit": 0},
        {"n_recover": 0},
        {"n_recover_step": 0},
        {"max_step_recover": 0.0},
        {"freq_anomaly_threshold": 1.5},
        {"freq_window_size": 1},
        {"hold_point_source": "somewhere"},
        {"ego_timeout": 0.0},
        {"target_min_alt": -1.0},
        {"target_min_alt": 60.0},
        {"track_lead_sec": -0.1},
        {"track_lead_sec": math.nan},
        {"track_recapture_sec": -1.0},
        {"track_recapture_sec": math.inf},
        {"attack_pass_distance": -0.1},
        {"attack_pass_distance": math.nan},
        {"attack_pass_lead": -1.0},
        {"attack_pass_lead": math.inf},
        {"v_max": math.nan},
        {"t_go_max": math.inf},
        {"min_alt": math.nan},
        {"max_xy": math.inf},
        {"max_pred_age": math.nan},
        {"t_extrap_max": math.inf},
        {"max_step_recover": math.inf},
        {"freq_anomaly_threshold": math.nan},
        {"n_enter": 2.5},
        {"freq_window_size": 3.5},
    ],
)
def test_invalid_params_raise_value_error(kwargs, measured):
    """场景：配置里出现 0、负数或高度矛盾，不能悄悄继续飞。

    操作：用非法参数构造 PlanParams()。
    输入：kwargs 指定一个非法字段。
    预期：抛出 ValueError。
    """
    with pytest.raises(ValueError):
        PlanParams(**kwargs)

    measured(f"kwargs={kwargs} -> ValueError")


def test_max_step_for_action_uses_override_or_fallback(measured):
    """场景：同时配置兜底步长和三个动作的专用步长。

    预期：TRACK/INTERCEPT/ATTACK 返回专用值；HOVER 和未知动作回落到兜底值。
    """
    params = PlanParams(
        max_step=0.12,
        max_step_track=0.09,
        max_step_intercept=0.152,
        max_step_attack=0.248,
    )
    assert params.max_step_for("TRACK") == pytest.approx(0.09)
    assert params.max_step_for("PATROL") == pytest.approx(0.09)
    assert params.max_step_for("intercept") == pytest.approx(0.152)
    assert params.max_step_for(" Attack ") == pytest.approx(0.248)
    assert params.max_step_for("HOVER") == pytest.approx(0.12)
    assert params.max_step_for("UNKNOWN") == pytest.approx(0.12)

    fallback = PlanParams(max_step=0.74)
    assert fallback.max_step_for("TRACK") == pytest.approx(0.74)
    assert fallback.max_step_for("ATTACK") == pytest.approx(0.74)

    measured("TRACK 0.09 / INTERCEPT 0.152 / ATTACK 0.248 / 其他回落到 max_step")
