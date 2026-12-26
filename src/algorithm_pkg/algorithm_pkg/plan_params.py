"""P2 策略参数：集中所有可调参数，启动时校验。

代码兜底仍是宪章 ``V_max = 6.0 m/s``、``a_max = 2.0 m/s²``、``yaw = 90°/s``，
所以不依赖 launch 的单测也能跑。

launch 按本机实测能力配置（``x500_down_cam``）：
``V_cruise=4.50``（实测 5.49，保守取值）、``V_intercept=7.60``、
``V_attack=12.40``（与桥接 ATTACK 档一致；本机实测峰值 14.69 只作参考）、
``a_max=9.79``（与飞控包 PX4 v1.17 下 ``INTERCEPT`` 实测 ``ax/ay`` 第 95 百分位
``9.72 m/s²``、瞬时峰值 ``11.50 m/s²`` 及 ``MPC_ACC_HOR_MAX=10.5`` 口径衔接；
注意 ``9.79`` 略高于 95% 持续值 ``9.72``，若某次转弯仅用到 ``MPC_ACC_HOR=8.0``
则会低估约 18% 最小转弯半径）、``yaw=172.4°/s``（飞控实测峰值 174.4°/s）。
学长理论值 ``23.59 / 10.82 / 185.2`` 保留为常量只作参考，本仿真不可达。
实测数据见 ``docs/算法测试基本方法.md`` 第 8 章与 ``flight_ctrl_pkg/README.md`` 第五节。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, radians
from typing import Optional

# 代码兜底值：宪章 6.0 / 2.0 / 90。launch 会覆盖成本机实测值。
CHARTER_V_MAX = 6.0
CHARTER_A_MAX = 2.0
CHARTER_YAW_RATE_MAX = radians(90.0)

# ! 学长桥接模块的基准，只作理论参考，不是本机实测。
# ! 本机实测（x500_down_cam）：V_max=14.69、a_max=9.79、yaw=172.4 deg/s、R_min≈3.03 m。
# ! 理论 23.59 在本仿真不可达，只保留常量作对照。
THEORY_V_CRUISE = 4.50
THEORY_V_INTERCEPT = 7.60
THEORY_V_MAX = 23.59
THEORY_A_MAX = 10.82
THEORY_YAW_RATE_MAX = radians(185.2)


@dataclass(frozen=True)
class PlanParams:
    """P2 一帧规划需要的全部参数。

    Attributes:
        v_max: 兜底速度上限，米/秒；代码兜底 6.0，launch 用学长理论 4.50。
        v_max_intercept: INTERCEPT 速度上限，米/秒；代码兜底 6.0，
            launch 用 7.60（桥接 INTERCEPT 档 0.38×20）。
        v_max_attack: ATTACK 速度上限，米/秒；代码兜底 6.0，
            launch 用 12.40（与桥接 ATTACK 档一致；本机实测峰值
            14.69 和理论 23.59 只作参考）。
        a_max: 最大水平加速度，米/秒²；代码兜底 2.0，
            launch 保持本机实测 9.79（对照飞控 PX4 v1.17 实测 ``ax/ay``
            第 95 百分位 9.72、瞬时峰值 11.50 及 ``MPC_ACC_HOR_MAX=10.5``）。
            注意 9.79 略高于 95% 持续值 9.72，若局部机动仅达到 ``MPC_ACC_HOR=8.0``，
            最小转弯半径 ``R_min`` 会偏乐观约 18%。参与 ``solve_intercept`` 的
            最小转弯半径判定 ``R_min = max(v²/a_max, v/yaw_rate_max)``，
            只在 INTERCEPT 且拿到己方速度时生效。
        yaw_rate_max: 最大偏航角速度，弧度/秒；代码兜底 90°/s，
            launch 用本机实测 172.4°/s。与 a_max 一起构成
            最小转弯半径的角速度约束。
        t_go_max: 最长允许拦截时间，秒；超过认为追不上。
        min_distance: 目标太近时不出点，米。
        d_tail: INTERCEPT 追不上时，尾随点距目标多远，米。
        min_alt: ATTACK 最低高度，米。
        safe_alt: TRACK/INTERCEPT 最低高度，米。
        max_alt: 最高高度，米。
        max_xy: 水平边界，x/y 限制在 ±max_xy，米。
        max_step: 单帧最大位移兜底，米；None 表示不限制。
        max_step_track: TRACK 的单帧最大位移，米；None 表示用 max_step。
        max_step_intercept: INTERCEPT 的单帧最大位移，米；None 表示用 max_step。
        max_step_attack: ATTACK 的单帧最大位移，米；None 表示用 max_step。
        max_pred_age: 目标预测允许的最大年龄，秒。
            即使 ``TargetState.valid`` 为 True，超过这个年龄也不规划。
        t_extrap_max: P3 允许用 CV 外推继续追的时间上限，秒。
            目标年龄在 ``(max_pred_age, t_extrap_max]`` 内进 L1，
            超过进 L2；默认 1.0 s，待联调确认。
        n_enter: 连续多少帧异常才进入更差的降级级别；50 Hz 下默认 5 帧（0.10 s）。
        n_exit: 从 L3 恢复到 L2 所需的连续有效帧数；50 Hz 下默认 3 帧（≈0.06 s）。
        n_recover: 从降级状态回到 L0 所需的连续有效帧数；50 Hz 下默认 8 帧
            （≈0.16 s）。
        max_step_recover: 恢复期第一帧临时收紧的单帧位移，米；
            None 表示不额外收紧。50 Hz 下默认 0.08 m/帧（约 4 m/s）。
        n_recover_step: 恢复期逐步放开 ``max_step`` 所用的帧数；
            50 Hz 下默认 13 帧（≈0.26 s）。
        freq_anomaly_enabled: 是否启用目标丢帧率检测；默认关闭。
        freq_anomaly_threshold: 丢帧率阈值，0～1；默认 0.5，待确认。
        freq_window_size: 丢帧率统计窗口（帧数）；默认 20。
        hold_point_source: L2 保持点来源，``"last_valid"`` 或
            ``"current_ego"``；默认 ``"last_valid"``，待确认。
        ego_timeout: 己方状态允许的最大年龄，秒；默认 1.0，与适配层一致。
        target_min_alt: 目标输入的最低高度，米；默认 0.0（地面）。
            低于这个值按输入越界处理；目标贴地 1 米仍合法，是否抬高由
            输出护栏按模式决定。
        track_lead_sec: ``TRACK`` 可见期的前向引导时间，秒。沿目标估计
            速度方向适当超前包抄，防止下帧遮挡时掉队；0 表示退回纯当前
            预测点（代码兜底 0.0，launch 与节点默认 0.5 s）。
        track_recapture_sec: ``TRACK`` 目标丢失后的重捕获外推时长上限，秒。
            需覆盖中枢 ``VISION_EXPIRE=2.0 s`` 切换窗口并留出主动追击裕量；
            超时后回落到 L2 固定锚点防止越界（代码兜底 0.0，launch 与节点
            默认 5.0 s）。
        attack_pass_distance: ``ATTACK`` 末段启用水平穿越点的水平距离阈值，米。
            己方到目标水平距离 ``<= attack_pass_distance`` 时切为目标后方穿越点；
            0 表示关闭该末段分支（代码兜底 0.0，launch 与节点默认 20.0 m）。
        attack_pass_lead: ``ATTACK`` 末段穿越点沿水平连线向目标后方的延伸
            距离 ``L``，米（需 ``>= 1.2 * 刹车距离``；launch 默认 10.0 m）。
    """

    # ! 代码兜底仍是宪章值；launch 用本机实测口径。理论值不是本机实测。
    v_max: float = CHARTER_V_MAX
    v_max_intercept: float = CHARTER_V_MAX
    v_max_attack: float = CHARTER_V_MAX
    a_max: float = CHARTER_A_MAX
    yaw_rate_max: float = CHARTER_YAW_RATE_MAX
    t_go_max: float = 8.0
    min_distance: float = 0.5
    d_tail: float = 4.0
    min_alt: float = 3.0
    safe_alt: float = 5.0
    max_alt: float = 50.0
    max_xy: float = 1000.0
    max_step: Optional[float] = None
    max_step_track: Optional[float] = None
    max_step_intercept: Optional[float] = None
    max_step_attack: Optional[float] = None
    max_pred_age: float = 0.5

    # ------------------------- P3 异常降级参数 -------------------------
    # 以下是“可配置、可标定”的初值，联调后按 src/algorithm_pkg/README.md
    # 的“降级生存法则”调整；
    # 不要在降级代码里再写死这些数字。
    t_extrap_max: float = 1.0
    n_enter: int = 5
    n_exit: int = 3
    n_recover: int = 8
    max_step_recover: Optional[float] = 0.08
    n_recover_step: int = 13
    freq_anomaly_enabled: bool = False
    freq_anomaly_threshold: float = 0.5
    freq_window_size: int = 20
    hold_point_source: str = "last_valid"
    ego_timeout: float = 1.0
    target_min_alt: float = 0.0
    track_lead_sec: float = 0.0
    track_recapture_sec: float = 0.0
    attack_pass_distance: float = 0.0
    attack_pass_lead: float = 0.0

    def max_step_for(self, action: object) -> Optional[float]:
        """返回某个动作的单帧最大位移，米。

        ``TRACK`` 与 ``PATROL`` 沿用常规档 ``max_step_track``（禁止为
        ``PATROL`` 单开档位或放宽限幅）；``INTERCEPT``/``ATTACK`` 用
        各自专用值；其余未专用动作回落到 ``max_step``。
        """
        key = str(action).strip().upper()
        override = {
            "TRACK": self.max_step_track,
            "PATROL": self.max_step_track,
            "INTERCEPT": self.max_step_intercept,
            "ATTACK": self.max_step_attack,
        }.get(key)
        return override if override is not None else self.max_step

    def __post_init__(self) -> None:
        """在创建参数对象时就把配置错误暴露出来。"""
        if not isfinite(self.v_max) or self.v_max <= 0.0:
            raise ValueError("v_max must be positive")
        if not isfinite(self.v_max_intercept) or self.v_max_intercept <= 0.0:
            raise ValueError("v_max_intercept must be positive")
        if not isfinite(self.v_max_attack) or self.v_max_attack <= 0.0:
            raise ValueError("v_max_attack must be positive")
        if not isfinite(self.a_max) or self.a_max <= 0.0:
            raise ValueError("a_max must be positive")
        if not isfinite(self.yaw_rate_max) or self.yaw_rate_max <= 0.0:
            raise ValueError("yaw_rate_max must be positive")
        if not isfinite(self.t_go_max) or self.t_go_max <= 0.0:
            raise ValueError("t_go_max must be positive")
        if not isfinite(self.min_distance) or self.min_distance < 0.0:
            raise ValueError("min_distance must be non-negative")
        if not isfinite(self.d_tail) or self.d_tail < 0.0:
            raise ValueError("d_tail must be non-negative")
        if not isfinite(self.min_alt) or self.min_alt < 0.0:
            raise ValueError("min_alt must be non-negative")
        if not isfinite(self.safe_alt) or self.safe_alt < 0.0:
            raise ValueError("safe_alt must be non-negative")
        if not isfinite(self.max_alt) or self.max_alt < 0.0:
            raise ValueError("max_alt must be non-negative")
        if self.max_alt < max(self.min_alt, self.safe_alt):
            raise ValueError("max_alt must be at least min_alt and safe_alt")
        if not isfinite(self.max_xy) or self.max_xy <= 0.0:
            raise ValueError("max_xy must be positive")
        for name, value in (
            ("max_step", self.max_step),
            ("max_step_track", self.max_step_track),
            ("max_step_intercept", self.max_step_intercept),
            ("max_step_attack", self.max_step_attack),
        ):
            if value is not None:
                if not isfinite(value) or value <= 0.0:
                    raise ValueError(f"{name} must be positive when provided")
        if not isfinite(self.max_pred_age) or self.max_pred_age <= 0.0:
            raise ValueError("max_pred_age must be positive")

        # P3 参数的校验：错误配置在节点启动时即暴露，而不是在降级过程中才失败。
        if not isfinite(self.t_extrap_max) or self.t_extrap_max <= 0.0:
            raise ValueError("t_extrap_max must be positive")
        for name, value in (
            ("n_enter", self.n_enter),
            ("n_exit", self.n_exit),
            ("n_recover", self.n_recover),
            ("n_recover_step", self.n_recover_step),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
            if value < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.max_step_recover is not None:
            if (
                not isfinite(self.max_step_recover)
                or self.max_step_recover <= 0.0
            ):
                raise ValueError(
                    "max_step_recover must be positive when provided"
                )
        if not isfinite(self.freq_anomaly_threshold):
            raise ValueError("freq_anomaly_threshold must be finite")
        if not 0.0 <= self.freq_anomaly_threshold <= 1.0:
            raise ValueError("freq_anomaly_threshold must be within [0, 1]")
        if not isinstance(self.freq_window_size, int) or isinstance(
            self.freq_window_size, bool
        ):
            raise ValueError("freq_window_size must be an integer")
        if self.freq_window_size < 2:
            raise ValueError("freq_window_size must be at least 2")
        if self.hold_point_source not in ("last_valid", "current_ego"):
            raise ValueError(
                "hold_point_source must be 'last_valid' or 'current_ego'"
            )
        if not isfinite(self.ego_timeout) or self.ego_timeout <= 0.0:
            raise ValueError("ego_timeout must be positive")
        if not isfinite(self.target_min_alt) or self.target_min_alt < 0.0:
            raise ValueError("target_min_alt must be non-negative")
        if self.target_min_alt > self.max_alt:
            raise ValueError("target_min_alt must not exceed max_alt")
        if not isfinite(self.track_lead_sec) or self.track_lead_sec < 0.0:
            raise ValueError("track_lead_sec must be non-negative")
        if not isfinite(self.track_recapture_sec) or self.track_recapture_sec < 0.0:
            raise ValueError("track_recapture_sec must be non-negative")
        if not isfinite(self.attack_pass_distance) or self.attack_pass_distance < 0.0:
            raise ValueError("attack_pass_distance must be non-negative")
        if not isfinite(self.attack_pass_lead) or self.attack_pass_lead < 0.0:
            raise ValueError("attack_pass_lead must be non-negative")

    def v_max_for(self, action: str) -> float:
        """按动作选速度上限；``PATROL`` 及常规/未知动作返回 ``v_max``。

        ``PATROL`` 必须沿用常规档 ``v_max``（4.5 m/s），禁止单开档位或沿用
        切入前的 ``INTERCEPT`` / ``ATTACK`` 档。``plan()`` 会先拒绝未知动作，
        所以这里的兜底只防调用方直接拿这个方法来选速度。
        """
        normalized = str(action).strip().upper()
        if normalized == "INTERCEPT":
            return self.v_max_intercept
        if normalized == "ATTACK":
            return self.v_max_attack
        return self.v_max
