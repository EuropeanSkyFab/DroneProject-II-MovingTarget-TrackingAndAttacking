# -*- coding: utf-8 -*-
"""
坐标系与姿态转换工具模块（课题二飞控桥接专用）

全系统约定（严格遵守《课题二内部接口规范 V3.0》）：
  - 上层模块（中枢、视觉、规划）统一使用全局 ENU（东-北-天，Z 向上为正），机体 FLU（前-左-上）
  - PX4 飞控底层使用局部 NED（北-东-地，Z 向下为正），机体 FRD（前-右-下）
  - 全部 ENU <-> NED 转换仅在此层完成
"""

import math
from typing import Optional, Sequence, Tuple


def wrap_pi(angle: float) -> float:
    """将角度规范化到 [-pi, pi]。"""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def enu_to_ned_pos(
    x_east: float,
    y_north: float,
    z_up: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> Tuple[float, float, float]:
    """全局 ENU 位置 -> PX4 局部 NED 位置（扣除多机出生点世界偏移）。"""
    local_east = float(x_east) - float(offset_x)
    local_north = float(y_north) - float(offset_y)
    down = -float(z_up)
    return local_north, local_east, down


def ned_to_enu_pos(
    north: float,
    east: float,
    down: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> Tuple[float, float, float]:
    """PX4 局部 NED 位置 -> 全局 ENU 位置（加上多机出生点世界偏移）。"""
    world_east = float(east) + float(offset_x)
    world_north = float(north) + float(offset_y)
    up = -float(down)
    return world_east, world_north, up


def ned_to_enu_vel(vn: float, ve: float, vd: float) -> Tuple[float, float, float]:
    """NED 速度 -> ENU 速度。"""
    return float(ve), float(vn), -float(vd)


def yaw_enu_to_ned(yaw_enu_rad: float) -> float:
    """ENU 偏航角（东=0, 北=+pi/2）-> NED 偏航角（北=0, 东=+pi/2）。"""
    return wrap_pi(math.pi / 2.0 - float(yaw_enu_rad))


def yaw_ned_to_enu(yaw_ned_rad: float) -> float:
    """NED 偏航角（北=0, 东=+pi/2）-> ENU 偏航角（东=0, 北=+pi/2）。"""
    return wrap_pi(math.pi / 2.0 - float(yaw_ned_rad))


def _quat_wxyz_to_matrix(w: float, x: float, y: float, z: float) -> Tuple[Tuple[float, float, float], ...]:
    """Hamilton 四元数 (w, x, y, z) -> 3x3 旋转矩阵。"""
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    w, x, y, z = w / n, x / n, y / n, z / n
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )


def _matrix_to_quat_xyzw(m: Sequence[Sequence[float]]) -> Tuple[float, float, float, float]:
    """3x3 正交旋转矩阵 -> ROS 标准四元数 (x, y, z, w)。"""
    m00, m01, m02 = m[0]
    m10, m11, m12 = m[1]
    m20, m21, m22 = m[2]
    trace = m00 + m11 + m22

    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def quat_frd_ned_to_flu_enu(q_wxyz: Sequence[float]) -> Tuple[float, float, float, float]:
    """
    将 PX4 VehicleAttitude.q (w, x, y, z)（机体 FRD 相对世界 NED）
    转换为 ROS Odometry 四元数 (x, y, z, w)（机体 FLU 相对世界 ENU）。

    推导：R_{ENU <- FLU} = C_{ENU <- NED} @ R_{NED <- FRD} @ C_{FRD <- FLU}
    其中：
      C_{ENU <- NED} = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
      C_{FRD <- FLU} = diag(1, -1, -1)
    """
    if len(q_wxyz) != 4:
        raise ValueError(f"Expected 4-element quaternion, got {len(q_wxyz)}")
    r = _quat_wxyz_to_matrix(
        float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    )
    # 先左乘 C_{ENU <- NED}（交换0/1行，第2行取反），再右乘 diag(1, -1, -1)（第1/2列取反）
    r_enu_flu = (
        (r[1][0], -r[1][1], -r[1][2]),
        (r[0][0], -r[0][1], -r[0][2]),
        (-r[2][0], r[2][1], r[2][2]),
    )
    return _matrix_to_quat_xyzw(r_enu_flu)


def clamp_step_3d(
    cur_n: float,
    cur_e: float,
    cur_d: float,
    tgt_n: float,
    tgt_e: float,
    tgt_d: float,
    max_step: float,
) -> Tuple[float, float, float]:
    """基于三维向量距离的比例平滑步长限幅（NED 空间）。"""
    assert max_step > 0.0, "max_step must be positive"
    dn = float(tgt_n) - float(cur_n)
    de = float(tgt_e) - float(cur_e)
    dd = float(tgt_d) - float(cur_d)
    dist = math.sqrt(dn * dn + de * de + dd * dd)
    if dist <= max_step or dist < 1e-9:
        return float(tgt_n), float(tgt_e), float(tgt_d)
    scale = max_step / dist
    return cur_n + dn * scale, cur_e + de * scale, cur_d + dd * scale


def slew_yaw_ned(cur_yaw: float, tgt_yaw: float, max_delta: float) -> float:
    """带最大步长限幅的最短路径偏航角更新（NED 弧度）。"""
    assert max_delta >= 0.0, "max_delta must be non-negative"
    diff = wrap_pi(float(tgt_yaw) - float(cur_yaw))
    if abs(diff) <= max_delta:
        return wrap_pi(float(tgt_yaw))
    return wrap_pi(float(cur_yaw) + math.copysign(max_delta, diff))


def compute_shadow_and_ff(
    shadow_ned: Tuple[float, float, float],
    real_ned: Tuple[float, float, float],
    tgt_ned: Tuple[float, float, float],
    tgt_vel_ned: Tuple[float, float, float],
    max_step: float,
    max_tether: float,
    max_speed: float,
    gain_p: float,
    deadband_m: float,
    max_vz_up: float,
    max_vz_dn: float,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """
    结合防积分抗饱和拴绳（anti-windup tether）与速度前馈，计算平滑位置/速度设定点（NED）。

    返回: ((sn, se, sd), (vn, ve, vd))
    """
    sn, se, sd = shadow_ned
    rn, re, rd = real_ned
    tn, te, td = tgt_ned

    # 1. Anti-windup tether：防止影子位置脱离开实际飞机太远造成拐弯滞后
    t_dn = float(sn) - float(rn)
    t_de = float(se) - float(re)
    t_dd = float(sd) - float(rd)
    t_dist = math.sqrt(t_dn * t_dn + t_de * t_de + t_dd * t_dd)
    if t_dist > max_tether and t_dist > 1e-9:
        sc = max_tether / t_dist
        sn = rn + t_dn * sc
        se = re + t_de * sc
        sd = rd + t_dd * sc

    # 2. 位置设定点按 3D 矢量步长平滑推进
    new_shadow = clamp_step_3d(sn, se, sd, tn, te, td, max_step)

    # 3. 速度前馈：目标估计速度 + 朝向目标误差的比例闭合速度
    edn = float(tn) - float(rn)
    ede = float(te) - float(re)
    edd = float(td) - float(rd)
    edist = math.sqrt(edn * edn + ede * ede + edd * edd)

    if edist <= deadband_m:
        vn_err, ve_err, vd_err = 0.0, 0.0, 0.0
    else:
        v_mag = min(float(max_speed), edist * float(gain_p))
        inv = v_mag / edist
        vn_err, ve_err, vd_err = edn * inv, ede * inv, edd * inv

    vn = float(tgt_vel_ned[0]) + vn_err
    ve = float(tgt_vel_ned[1]) + ve_err
    vd = float(tgt_vel_ned[2]) + vd_err

    # 总速度矢量限幅 + 垂直速率独立限幅（NED 中向上为负、向下为正）
    vd = max(-float(max_vz_up), min(float(max_vz_dn), vd))
    h_spd = math.hypot(vn, ve)
    if h_spd > max_speed and h_spd > 1e-9:
        h_sc = max_speed / h_spd
        vn *= h_sc
        ve *= h_sc

    return new_shadow, (vn, ve, vd)


def compute_yawspeed_ned(
    cur_yaw: float,
    tgt_yaw: float,
    tau: float = 0.25,
    max_yaw_rate_rad: float = math.pi,
) -> float:
    """基于最小弧度差计算平滑偏航角速度前馈（NED 弧度/秒）。"""
    assert tau > 0.0, "tau must be positive"
    assert max_yaw_rate_rad >= 0.0, "max_yaw_rate_rad must be non-negative"
    err = wrap_pi(float(tgt_yaw) - float(cur_yaw))
    rate = err / float(tau)
    return max(-float(max_yaw_rate_rad), min(float(max_yaw_rate_rad), rate))


def compute_gimbal_pitch_ned(
    drone_z_enu: float,
    target_z_enu: float,
    horiz_dist_m: float,
    min_pitch_deg: float = -55.0,
    max_pitch_deg: float = 15.0,
) -> float:
    """计算由无人机指向空中目标的三维俯仰角（度，向下为负）。"""
    dz = float(target_z_enu) - float(drone_z_enu)
    hd = max(0.5, float(horiz_dist_m))
    pitch_deg = math.degrees(math.atan2(dz, hd))
    return max(float(min_pitch_deg), min(float(max_pitch_deg), pitch_deg))


def compute_shadow_ff_accel(
    shadow_ned: Tuple[float, float, float],
    real_ned: Tuple[float, float, float],
    tgt_ned: Tuple[float, float, float],
    tgt_vel_ned: Tuple[float, float, float],
    prev_vel_cmd_ned: Tuple[float, float, float],
    prev_acc_cmd_ned: Tuple[float, float, float],
    dt: float,
    max_step: float,
    max_tether: float,
    max_speed: float,
    gain_p: float,
    deadband_m: float,
    max_vz_up: float,
    max_vz_dn: float,
    max_acc_hor: float = 8.0,
    max_acc_vert: float = 5.0,
    acc_alpha: float = 0.28,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """
    计算 3-DOF 位置 + 速度 + 平滑加速度前馈设定点（NED），匹配 PX4 PositionControl 级联前馈律。

    返回: ((sn, se, sd), (vn, ve, vd), (an, ae, ad))
    """
    new_shadow, vel_cmd = compute_shadow_and_ff(
        shadow_ned,
        real_ned,
        tgt_ned,
        tgt_vel_ned,
        max_step=max_step,
        max_tether=max_tether,
        max_speed=max_speed,
        gain_p=gain_p,
        deadband_m=deadband_m,
        max_vz_up=max_vz_up,
        max_vz_dn=max_vz_dn,
    )
    dt_safe = max(1e-3, float(dt))
    raw_an = (vel_cmd[0] - float(prev_vel_cmd_ned[0])) / dt_safe
    raw_ae = (vel_cmd[1] - float(prev_vel_cmd_ned[1])) / dt_safe
    raw_ad = (vel_cmd[2] - float(prev_vel_cmd_ned[2])) / dt_safe

    an = (1.0 - acc_alpha) * float(prev_acc_cmd_ned[0]) + acc_alpha * raw_an
    ae = (1.0 - acc_alpha) * float(prev_acc_cmd_ned[1]) + acc_alpha * raw_ae
    ad = (1.0 - acc_alpha) * float(prev_acc_cmd_ned[2]) + acc_alpha * raw_ad

    ah = math.hypot(an, ae)
    if ah > max_acc_hor and ah > 1e-9:
        sc = float(max_acc_hor) / ah
        an *= sc
        ae *= sc
    ad = max(-float(max_acc_vert), min(float(max_acc_vert), ad))
    return new_shadow, vel_cmd, (an, ae, ad)


def versioned_px4_topic(px4_prefix: str, base_topic: str, msg_cls) -> str:
    """依据 px4_msgs 消息类的 MESSAGE_VERSION 构造兼容 v1.15/v1.17/main 的 uXRCE-DDS 话题路径。"""
    ver = int(getattr(msg_cls, 'MESSAGE_VERSION', 0) or 0)
    suffix = f'_v{ver}' if ver > 0 else ''
    clean_prefix = str(px4_prefix or '').strip().rstrip('/')
    if clean_prefix and not clean_prefix.startswith('/'):
        clean_prefix = '/' + clean_prefix
    clean_base = '/' + str(base_topic).lstrip('/')
    return f'{clean_prefix}{clean_base}{suffix}'


def regulate_regular_horizontal(
    prev_shadow_xy: Tuple[float, float],
    real_xy: Tuple[float, float],
    real_vel_xy: Tuple[float, float],
    tgt_xy: Tuple[float, float],
    des_vel_xy: Tuple[float, float],
    prev_reg_vel_xy: Tuple[float, float],
    *,
    dt: float,
    max_speed: float,
    max_tether: float,
    max_acc_hor: float,
    cruise_scale: float = 0.975,
    slew_tau: float = 0.38,
    px4_pos_p: float = 1.6,
    pos_comp_gain: float = 1.3,
    overspeed_brake_gain: float = 0.6,
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """
    常规非交战档（TAKEOFF/HOVER/RETURN/TRACK/PATROL）水平速度调节与 PX4 位置环超调抑制。

    设计原理：PX4 PositionControl 在 Offboard 同时启用位置与速度控制时，会在内部叠加
    MPC_XY_P * (p_shadow - p_real) 与速度环积分。若影子点超前 0.9 m 且前馈瞬时阶跃至
    4.5 m/s，实飞稳态/峰值会冲高到 5.0~5.5 m/s。该函数通过 S 型速度斜坡、影子同步推进
    与前馈反补，保证 PX4 合成水平指令受控在 cruise_scale * max_speed 内，同时在低速悬停
    段保留完整位置保持刚度。

    返回: ((new_sn, new_se), (vc_n, vc_e), (ac_n, ac_e), (new_reg_vn, new_reg_ve))
    """
    dt_safe = max(1e-3, float(dt))
    v_cap = max(0.1, float(max_speed) * float(cruise_scale))
    rn, re = float(real_xy[0]), float(real_xy[1])
    if not (math.isfinite(rn) and math.isfinite(re)):
        return (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
    rvn_raw, rve_raw = float(real_vel_xy[0]), float(real_vel_xy[1])
    rvn = rvn_raw if math.isfinite(rvn_raw) else 0.0
    rve = rve_raw if math.isfinite(rve_raw) else 0.0
    sn_raw, se_raw = float(prev_shadow_xy[0]), float(prev_shadow_xy[1])
    sn = sn_raw if math.isfinite(sn_raw) else rn
    se = se_raw if math.isfinite(se_raw) else re
    tn_raw, te_raw = float(tgt_xy[0]), float(tgt_xy[1])
    tn = tn_raw if math.isfinite(tn_raw) else rn
    te = te_raw if math.isfinite(te_raw) else re
    reg_vn_raw, reg_ve_raw = float(prev_reg_vel_xy[0]), float(prev_reg_vel_xy[1])
    reg_vn = reg_vn_raw if math.isfinite(reg_vn_raw) else 0.0
    reg_ve = reg_ve_raw if math.isfinite(reg_ve_raw) else 0.0

    # 1. 目标速度按等效有效上限收敛
    dvn_raw, dve_raw = float(des_vel_xy[0]), float(des_vel_xy[1])
    dvn_tgt = dvn_raw if math.isfinite(dvn_raw) else 0.0
    dve_tgt = dve_raw if math.isfinite(dve_raw) else 0.0
    ds = math.hypot(dvn_tgt, dve_tgt)
    if ds > v_cap and ds > 1e-9:
        sc = v_cap / ds
        dvn_tgt *= sc
        dve_tgt *= sc

    # 2. 一阶平滑 S 曲线 + 加速度限幅（拐角圆滑，减少 PX4 速度积分过冲）
    alpha_tau = min(1.0, dt_safe / max(dt_safe, float(slew_tau)))
    dvn = (dvn_tgt - reg_vn) * alpha_tau
    dve = (dve_tgt - reg_ve) * alpha_tau
    dv = math.hypot(dvn, dve)
    max_dv = max(0.1, float(max_acc_hor) * 0.85) * dt_safe
    if dv > max_dv and dv > 1e-9:
        sc = max_dv / dv
        dvn *= sc
        dve *= sc

    new_reg_vn = reg_vn + dvn
    new_reg_ve = reg_ve + dve
    ac_n = (new_reg_vn - reg_vn) / dt_safe
    ac_e = (new_reg_ve - reg_ve) / dt_safe

    # 3. 影子点紧随平滑参考速度推进；若仍处于高速超速（如 ATTACK->PATROL）且影子领先，则立即收回
    real_spd = math.hypot(rvn, rve)
    en = sn - rn
    ee = se - re
    if real_spd > float(max_speed) and (rvn * en + rve * ee) > 0.0:
        sn, se = rn, re
    else:
        ed = math.hypot(en, ee)
        if ed > float(max_tether) and ed > 1e-9:
            sc = float(max_tether) / ed
            sn = rn + en * sc
            se = re + ee * sc
        dn = tn - sn
        de = te - se
        dist = math.hypot(dn, de)
        reg_spd = math.hypot(new_reg_vn, new_reg_ve)
        step_len = min(float(max_speed), reg_spd) * dt_safe
        if dist <= step_len or dist < 1e-9:
            sn, se = tn, te
        else:
            sc = step_len / dist
            sn += dn * sc
            se += de * sc

    # 4. 巡航段位置环前馈反补与总速度合成上限钳位（低速悬停保留完整位置刚度）
    lead_n = sn - rn
    lead_e = se - re
    reg_spd = math.hypot(new_reg_vn, new_reg_ve)
    comp_ref_spd = max(2.5, 0.35 * float(max_speed))
    comp_weight = min(1.0, reg_spd / comp_ref_spd)
    vc_n = new_reg_vn - comp_weight * float(pos_comp_gain) * lead_n
    vc_e = new_reg_ve - comp_weight * float(pos_comp_gain) * lead_e

    if real_spd > v_cap and real_spd > 1e-9:
        brake = (real_spd - v_cap) * float(overspeed_brake_gain)
        vc_n -= (rvn / real_spd) * brake
        vc_e -= (rve / real_spd) * brake

    px4_n = vc_n + float(px4_pos_p) * lead_n
    px4_e = vc_e + float(px4_pos_p) * lead_e
    px4_spd = math.hypot(px4_n, px4_e)
    if px4_spd > v_cap and px4_spd > 1e-9:
        excess = px4_spd - v_cap
        vc_n -= (px4_n / px4_spd) * excess
        vc_e -= (px4_e / px4_spd) * excess

    return (sn, se), (vc_n, vc_e), (ac_n, ac_e), (new_reg_vn, new_reg_ve)


def enu_los_to_ned_pitch_yaw(
    azimuth_rad: float,
    elevation_rad: float,
    prev_yaw_ned_rad: float = 0.0,
    min_pitch_deg: float = -52.0,
    max_pitch_deg: float = 15.0,
    singularity_eps_rad: float = 1e-3,
) -> Tuple[float, float]:
    """
    将全局 ENU 视线方位角/仰角（GimbalSetpoint）转换为 PX4 MAVLink 云台目标俯仰/偏航角（度）。

    输入约定:
      - azimuth_rad: 东起算，逆时针为正 (rad)
      - elevation_rad: 水平面起算，向上为正 (rad)
      - prev_yaw_ned_rad: 上一有效周期 NED 偏航角 (rad)，用于天顶/天底奇异点冻结保持
    输出:
      - (pitch_deg, yaw_deg): PX4 云台世界锁定期望角（度，向上为正俯仰，正北为零、向东为正偏航）
    """
    az = float(azimuth_rad)
    el_raw = float(elevation_rad)
    if not (math.isfinite(az) and math.isfinite(el_raw)):
        raise ValueError(f"Non-finite LOS angles: azimuth={azimuth_rad}, elevation={elevation_rad}")
    if float(min_pitch_deg) > float(max_pitch_deg):
        raise ValueError(f"Invalid pitch limits: min={min_pitch_deg} > max={max_pitch_deg}")

    el = max(-math.pi / 2.0, min(math.pi / 2.0, el_raw))
    cos_el = math.cos(el)
    # u_enu = [cos(el)*cos(az), cos(el)*sin(az), sin(el)]
    # C_{NED <- ENU} 置换后: u_ned = [E->N=u_enu_y, N->E=u_enu_x, -u_enu_z]
    u_n = cos_el * math.sin(az)
    u_e = cos_el * math.cos(az)
    u_d = -math.sin(el)

    h_norm = math.hypot(u_n, u_e)
    if abs(el) > (math.pi / 2.0 - float(singularity_eps_rad)) or h_norm < 1e-6:
        prev_finite = math.isfinite(float(prev_yaw_ned_rad))
        yaw_ned = wrap_pi(float(prev_yaw_ned_rad) if prev_finite else 0.0)
    else:
        yaw_ned = math.atan2(u_e, u_n)

    pitch_rad = math.asin(max(-1.0, min(1.0, -u_d)))
    pitch_deg = max(float(min_pitch_deg), min(float(max_pitch_deg), math.degrees(pitch_rad)))
    yaw_deg = math.degrees(yaw_ned)
    return pitch_deg, yaw_deg


def _cross3(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot3(a: Sequence[float], b: Sequence[float]) -> float:
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def _norm3(a: Sequence[float]) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _unit3(a: Sequence[float], fallback: Tuple[float, float, float] = (0.0, 0.0, 1.0)) -> Tuple[float, float, float]:
    n = _norm3(a)
    if n < 1e-9 or not math.isfinite(n):
        return fallback
    return (a[0] / n, a[1] / n, a[2] / n)


def flu_enu_matrix_to_px4_frd_ned(
    r_enu_flu: Sequence[Sequence[float]],
) -> Tuple[float, float, float, float]:
    """
    将机体 FLU 相对 ENU 世界系的 3x3 旋转矩阵转换为 PX4 期望姿态四元数 (w, x, y, z)（FRD 相对 NED）。
    为 quat_frd_ned_to_flu_enu 的严格逆映射。
    """
    r_ned_frd = (
        (r_enu_flu[1][0], -r_enu_flu[1][1], -r_enu_flu[1][2]),
        (r_enu_flu[0][0], -r_enu_flu[0][1], -r_enu_flu[0][2]),
        (-r_enu_flu[2][0], r_enu_flu[2][1], r_enu_flu[2][2]),
    )
    qx, qy, qz, qw = _matrix_to_quat_xyzw(r_ned_frd)
    return (qw, qx, qy, qz)


def quat_px4_hover_to_fuselage_flu_enu(
    q_wxyz: Sequence[float],
) -> Tuple[float, float, float, float]:
    """
    将黑鸟 PX4 垂直悬停 base_link (+Z 机头) FRD->NED 四元数转换到
    机身纵轴坐标系 (+X 机头, +Y 左翼, +Z 机背) FLU->ENU 四元数 (x, y, z, w)。
    R_wb_fuse = R_wb_base @ Ry(-pi/2)，对应 [c0, c1, c2] -> [c2, c1, -c0]。
    """
    if len(q_wxyz) != 4:
        raise ValueError(f"Expected 4-element quaternion, got {len(q_wxyz)}")
    r = _quat_wxyz_to_matrix(
        float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    )
    r_base = (
        (r[1][0], -r[1][1], -r[1][2]),
        (r[0][0], -r[0][1], -r[0][2]),
        (-r[2][0], r[2][1], r[2][2]),
    )
    r_fuse = (
        (r_base[0][2], r_base[0][1], -r_base[0][0]),
        (r_base[1][2], r_base[1][1], -r_base[1][0]),
        (r_base[2][2], r_base[2][1], -r_base[2][0]),
    )
    return _matrix_to_quat_xyzw(r_fuse)


def angvel_px4_hover_frd_to_fuselage_flu(
    w_frd: Sequence[float],
) -> Tuple[float, float, float]:
    """将 PX4 base_link (+Z 机头) FRD 角速度转换到黑鸟机身 (+X 机头) FLU 角速度。"""
    p, q, r = float(w_frd[0]), float(w_frd[1]), float(w_frd[2])
    # base_link FLU: (p, -q, -r); R_fuse_to_base^T @ [wx, wy, wz] = [wz, wy, -wx] = (-r, -q, -p)
    return (-r, -q, -p)


def compute_blackbird_gimbal_joints(
    q_fuse_xyzw: Sequence[float],
    azimuth_enu_rad: float,
    elevation_enu_rad: float,
    min_pitch_rad: float = -2.50,
    max_pitch_rad: float = 1.05,
    max_roll_rad: float = 1.55,
) -> Tuple[float, float, float]:
    """
    依据黑鸟机身实时四元数与全局 ENU 视线 (az, el)，按 SDF 关节链 Rz(-yaw) @ Rx(roll) @ Ry(-pitch)
    精确反解三轴云台舵机转角 (servo_1_yaw, servo_2_roll, servo_0_pitch) (rad)，消除 ±90° 俯仰万向节死锁。
    """
    az = float(azimuth_enu_rad)
    el = max(-math.pi / 2.0 + 1e-3, min(math.pi / 2.0 - 1e-3, float(elevation_enu_rad)))
    if not (math.isfinite(az) and math.isfinite(el)):
        raise ValueError("Non-finite gimbal angles")
    qx, qy, qz, qw = [float(v) for v in q_fuse_xyzw]
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-9:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    else:
        qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    # R_wb_fuse (xyzw -> wxyz input for _quat_wxyz_to_matrix)
    r_wb = _quat_wxyz_to_matrix(qw, qx, qy, qz)

    ce, se = math.cos(el), math.sin(el)
    ca, sa = math.cos(az), math.sin(az)
    x_w = (ce * ca, ce * sa, se)
    y_w = (-sa, ca, 0.0)
    z_w = _cross3(x_w, y_w)

    # R_rel = R_wb^T @ R_w_tgt; compute columns needed: col0, col1, row2
    r_rel = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    w_cols = (x_w, y_w, z_w)
    for i in range(3):
        ri = (r_wb[0][i], r_wb[1][i], r_wb[2][i])
        for j in range(3):
            r_rel[i][j] = _dot3(ri, w_cols[j])

    sin_b = max(-1.0, min(1.0, r_rel[2][1]))
    cos_b = math.sqrt(max(0.0, 1.0 - sin_b * sin_b))
    q_roll = math.asin(sin_b)
    if cos_b > 1e-4:
        alpha = math.atan2(-r_rel[0][1], r_rel[1][1])
        gamma = math.atan2(-r_rel[2][0], r_rel[2][2])
    else:
        alpha = 0.0
        gamma = math.atan2(r_rel[0][2], r_rel[0][0])

    q_yaw = wrap_pi(-alpha)
    q_pitch = max(float(min_pitch_rad), min(float(max_pitch_rad), -gamma))
    q_roll = max(-float(max_roll_rad), min(float(max_roll_rad), q_roll))
    return (q_yaw, q_roll, q_pitch)


def compute_blackbird_so3_command(
    pos_enu: Sequence[float],
    vel_enu: Sequence[float],
    tgt_pos_enu: Sequence[float],
    tgt_vel_enu: Sequence[float],
    desired_yaw_enu_rad: float,
    vz_int: float,
    dt: float,
    *,
    max_speed: float = 30.0,
    terminal_stop: bool = True,
    max_lat_g: float = 8.0,
    mass_kg: float = 3.0,
    t_max_n: float = 117.72,
    rho: float = 1.225,
    wing_area: float = 0.08,
    cl_alpha: float = 3.2,
    cda0: float = 0.0025,
    k_ind: float = 0.15,
    kp_xy: float = 1.5,
    kv_lon: float = 2.2,
    kp_z: float = 1.0,
    kv_z: float = 2.6,
    ki_z: float = 0.85,
    max_vz_up: float = 10.0,
    max_vz_dn: float = 10.0,
    thr_min: float = 0.06,
    thr_max: float = 0.94,
    aero_speed_thresh: float = 34.0,
    q_now_ned_frd: Optional[Sequence[float]] = None,
    kp_att_lead: float = 8.5,
    flare_latched: bool = False,
) -> Tuple[Tuple[float, float, float, float], float, float, float, float, bool]:
    """
    黑鸟 +X 前拉尾座构型全包线气动反演 SO(3) 姿态-推力联合控制器 (0 ~ 200 m/s)。

    物理模型:
      - PX4 机体 hover base_link: +Z_b 为机头推力轴 (+X_mesh), -X_b 为机背法向 (+Z_mesh)。
      - 低速悬停/过渡/减速拉起段: 全三维推力矢量追踪，并在 4~15 m/s 平滑补偿预期气动升力以消除跃升。
      - 高速气动巡航/拦截/进攻段 (V >= aero_speed_thresh 且非末端拉起刹停):
        横航向采取协调倾斜转弯 (bank-to-turn) 使机背始终对准总垂向+向心法向合力，
        纵平面牛顿求解小迎角 alpha 与推力 T 满足 L(alpha) + T*sin(alpha) = F_perp，T*cos(alpha) = F_par + D。
      - 末端减速与高速返航 (terminal_stop=True):
        目标在后方时通过大过载协调转弯折返，速度低于 50 m/s 后触发抬头拉起气动减速，平稳衔接低速悬停。

    返回:
      (q_px4_wxyz, thr_norm, thrust_n, alpha_deg, new_vz_int, aero_active)
    """
    g = 9.81
    weight = mass_kg * g
    dt_safe = max(1e-3, min(0.1, float(dt)))

    px, py, pz = [float(v) if math.isfinite(float(v)) else 0.0 for v in pos_enu]
    vx, vy, vz = [float(v) if math.isfinite(float(v)) else 0.0 for v in vel_enu]
    tx, ty, tz = [float(v) if math.isfinite(float(v)) else 0.0 for v in tgt_pos_enu]
    tvx, tvy, tvz = [float(v) if math.isfinite(float(v)) else 0.0 for v in tgt_vel_enu]

    dpx, dpy, dpz = tx - px, ty - py, tz - pz
    dist_xy = math.hypot(dpx, dpy)
    dir_xy = (dpx / dist_xy, dpy / dist_xy, 0.0) if dist_xy > 1e-6 else (math.cos(desired_yaw_enu_rad), math.sin(desired_yaw_enu_rad), 0.0)

    spd_xy = math.hypot(vx, vy)
    spd = math.sqrt(vx * vx + vy * vy + vz * vz)
    fwd_ref = (math.cos(desired_yaw_enu_rad), math.sin(desired_yaw_enu_rad), 0.0)

    vz_des = max(-float(max_vz_dn), min(float(max_vz_up), tvz + kp_z * dpz))
    vz_err = vz_des - vz
    vz_int_base = float(vz_int) * (0.92 if (dpz * float(vz_int) < 0.0) else 1.0)
    new_vz_int = max(-3.0, min(3.0, vz_int_base + ki_z * vz_err * dt_safe))
    # 允许足够向下控制 authority（至 -2.5g），防止高空/跃升后被正重力卡住无法低头降高
    az_feedback = max(-2.5 * g, min(2.2 * g, float(kv_z) * vz_err + new_vz_int))

    u_nose_now_z = 0.0
    dor_enu_now: Optional[Tuple[float, float, float]] = None
    if q_now_ned_frd is not None and len(q_now_ned_frd) >= 4:
        qw, qx, qy, qz = [float(v) for v in q_now_ned_frd[:4]]
        q_norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if q_norm > 1e-6:
            qw, qx, qy, qz = qw / q_norm, qx / q_norm, qy / q_norm, qz / q_norm
            # FRD -Z (机头 fwd) 在 NED 下垂向分量 f_d = -(1 - 2*(x^2 + y^2)), ENU +Z = -f_d
            u_nose_now_z = 1.0 - 2.0 * (qx * qx + qy * qy)
            dn_0 = -(1.0 - 2.0 * (qy * qy + qz * qz))
            de_0 = -2.0 * (qx * qy + qw * qz)
            dd_0 = -2.0 * (qx * qz - qw * qy)
            dor_enu_now = (de_0, dn_0, -dd_0)

    flare_ceil = 58.0 if (flare_latched or (u_nose_now_z > 0.38 and spd <= 58.0)) else 50.0
    v_flare_stop = max(14.0, min(28.0, float(max_speed) * 0.90)) if flare_latched else max(float(max_speed) + 4.0, 14.0)
    v_brake_cap = math.sqrt(max(0.0, 2.0 * 14.0 * max(0.0, dist_xy - 3.0)))
    cos_align_pre = (vx * dir_xy[0] + vy * dir_xy[1]) / max(spd_xy, 1e-6) if spd_xy > 1e-3 else 1.0
    need_flare_brake = bool(
        terminal_stop
        and (
            (spd <= flare_ceil and spd > max(v_brake_cap + 2.0, 12.0))
            or (spd < 34.0 and dist_xy < 30.0 and spd > 10.0)
            or (spd <= 38.0 and cos_align_pre < -0.20 and dist_xy > 15.0)
            or (float(max_speed) <= 35.0 and spd <= flare_ceil and spd > v_flare_stop)
        )
    )

    aero_active = (spd >= aero_speed_thresh) and (not need_flare_brake)
    alpha_deg = 0.0
    eff_thr_min_out = float(thr_min)

    if aero_active:
        v_hat = (vx / spd, vy / spd, vz / spd)
        v_xy_hat = (vx / spd_xy, vy / spd_xy, 0.0) if spd_xy > 1e-6 else fwd_ref
        qbar = 0.5 * rho * spd * spd

        # 1) 横航向协调转弯：背向目标时单侧满过载掉头；低速限目标 (RETURN/FAILSAFE_DECEL) 速度超停机包线时先盘旋泄能至 <= 50 m/s 再拉起空刹
        cos_align = v_xy_hat[0] * dir_xy[0] + v_xy_hat[1] * dir_xy[1]
        sin_cross = v_xy_hat[0] * dir_xy[1] - v_xy_hat[1] * dir_xy[0]
        in_failsafe_decel = terminal_stop and (float(max_speed) <= 22.0) and (spd > 50.0)
        need_circle_bleed = (
            terminal_stop
            and (float(max_speed) <= 35.0)
            and (spd > 50.0)
            and (not flare_latched)
            and (in_failsafe_decel or ((dist_xy < 200.0 or spd > v_brake_cap) and (spd > 0.55 * v_brake_cap)))
        )
        lat_hat_pre = (-v_xy_hat[1], v_xy_hat[0], 0.0)
        lat_dot_now = _dot3(dor_enu_now, lat_hat_pre) if dor_enu_now is not None else 0.0
        if need_circle_bleed:
            # 高速泄能盘旋保持当前滚转侧持续转弯（若当前已侧倾超过 ~15° 则锁定原方向，严禁中途跨 0° 反转）
            if abs(lat_dot_now) > 0.25:
                turn_dir = 1.0 if lat_dot_now >= 0.0 else -1.0
            else:
                turn_dir = 1.0 if sin_cross >= -0.10 else -1.0
            a_lat = float(max_lat_g) * g * turn_dir
        elif cos_align < -0.25 and terminal_stop:
            # 退段切出盘旋但机头仍背向目标时，沿用现有侧倾方向完成掉头，严禁从 -85° 突然反翻至 +85°
            if abs(lat_dot_now) > 0.25:
                turn_dir = 1.0 if lat_dot_now >= 0.0 else -1.0
            else:
                turn_dir = 1.0 if sin_cross >= -0.05 else -1.0
            a_lat = float(max_lat_g) * g * turn_dir
        else:
            psi_err = math.atan2(sin_cross, cos_align)
            # 对直线冲刺/追踪，温和比例 0.55 rad/s 并保留足够电机差动余量
            a_lat = max(-float(max_lat_g) * g, min(float(max_lat_g) * g, 0.55 * spd_xy * psi_err))

        # 2) 先预估前向推力并扣除推力沿倾斜速度矢量 (+v_hat_z) 的攀升分量，避免满推力大坡度转弯时无法压头下高
        t_spd_along = tvx * dir_xy[0] + tvy * dir_xy[1]
        if terminal_stop:
            v_tgt_mag = min(float(max_speed), max(0.0, t_spd_along + v_brake_cap) if cos_align > 0.3 else min(float(max_speed), 20.0))
        else:
            v_tgt_mag = float(max_speed)
        a_lon_req = kv_lon * (v_tgt_mag - spd)
        d0 = qbar * cda0
        f_par_req = mass_kg * a_lon_req + d0
        eff_thr_min = min(float(thr_min), 0.020) if (terminal_stop and f_par_req < 0.0) else float(thr_min)
        eff_thr_min_out = eff_thr_min
        thrust_n = eff_thr_min * t_max_n if f_par_req < 0.0 else min(t_max_n * thr_max, f_par_req)

        # 垂向加速需兼顾高空下压与低空防撞：预估下沉最低点低于 14m 时收窄大坡度并保底正过载拉起
        vz_down = max(0.0, -float(vel_enu[2]))
        vz_up = max(0.0, float(vel_enu[2]))
        z_pred_low = float(pos_enu[2]) - (vz_down * vz_down) / (2.0 * 1.5 * g) - 0.45 * vz_down
        alt_clr = max(0.0, min(1.0, (z_pred_low - 14.0) / 6.0))
        excess_alt = max(0.0, float(pos_enu[2]) - float(tgt_pos_enu[2]) - 1.5) + 0.55 * vz_up
        a_vert_high_floor = max(-2.2 * g, 0.20 * g - 0.12 * excess_alt * g)
        a_vert_min = 0.5 * g * (1.0 - alt_clr) + a_vert_high_floor * alt_clr
        low_pullup = (z_pred_low < 16.0) and (vz_down > 2.0)
        a_vert_cap = 8.0 * g if low_pullup else 4.0 * g
        a_vert_req = max(a_vert_min, min(a_vert_cap, g + az_feedback - (thrust_n * v_hat[2] / mass_kg)))
        if low_pullup:
            pull_boost = max(0.0, min(1.0, (16.0 - z_pred_low) / 7.0))
            a_vert_req = max(a_vert_req, (1.5 + 5.0 * pull_boost) * g)
        a_vert_for_bank = max(g, abs(a_vert_req))
        alpha_max = math.radians(16.5)
        # 保守估算可用推力与机翼最大可用法向力（0.85 安全余量确保永远保留垂向升力控制权）
        f_n_cap = 0.85 * (qbar * wing_area * cl_alpha * alpha_max + thrust_n * math.sin(alpha_max))
        a_lat_phys_cap = math.sqrt(max(0.0, (f_n_cap / mass_kg) ** 2 - a_vert_req ** 2))
        lat_relax = max(0.20, min(1.0, (z_pred_low - 9.0) / 7.0)) if vz_down > 2.0 else 1.0
        max_bank_lim = min(float(max_lat_g) * g * lat_relax, math.tan(math.radians(84.0)) * a_vert_for_bank, a_lat_phys_cap)
        a_lat_clamped = max(-max_bank_lim, min(max_bank_lim, a_lat))

        lat_hat = (-v_xy_hat[1], v_xy_hat[0], 0.0)
        e_up = (0.0, 0.0, 1.0)
        # 直飞保持翼面接近水平并以负迎角压头（避免 a_lat 过零引发 ±85° 翻转），大机动转弯允许超 90° 滚转压升
        turn_blend = min(1.0, max(0.0, (abs(a_lat_clamped) - 1.5 * g) / (2.0 * g)))
        a_vert_phi = (1.0 - turn_blend) * max(g, a_vert_req) + turn_blend * max(-0.45 * abs(a_lat_clamped), a_vert_req)
        if turn_blend > 0.25 and abs(a_vert_phi) < 0.25 * g and abs(a_lat_clamped) < 2.5 * g:
            a_vert_phi = 0.25 * g if a_vert_phi >= 0.0 else -0.25 * g
        phi = math.atan2(a_lat_clamped, a_vert_phi)
        cos_p, sin_p = math.cos(phi), math.sin(phi)
        # 投影垂直于 v_hat 的局部垂向上轴 u_up_perp 与左轴 u_left_perp = u_up_perp x v_hat
        d_up_v = _dot3(e_up, v_hat)
        u_up_perp = _unit3((e_up[0] - d_up_v * v_hat[0], e_up[1] - d_up_v * v_hat[1], e_up[2] - d_up_v * v_hat[2]), fallback=e_up)
        u_left_perp = _unit3(_cross3(u_up_perp, v_hat), fallback=lat_hat)
        # 协调向内侧滚转（a_lat > 0 向左转 -> 机背向左倾斜，即 +u_left_perp 分量！）
        n_dorsal = _unit3((
            cos_p * u_up_perp[0] + sin_p * u_left_perp[0],
            cos_p * u_up_perp[1] + sin_p * u_left_perp[1],
            cos_p * u_up_perp[2] + sin_p * u_left_perp[2],
        ), fallback=u_up_perp)

        # 所需沿 n_dorsal 方向的法向合力
        f_req_world = (
            mass_kg * (a_lat_clamped * lat_hat[0]),
            mass_kg * (a_lat_clamped * lat_hat[1]),
            mass_kg * a_vert_req,
        )
        f_normal_signed = _dot3(f_req_world, n_dorsal)

        # 滚转过渡升力保护：滚转未到位且当前机背仍朝上时限制垂向法向合力，防止入弯瞬间被 8g 升力抛高
        f_normal_cmd = f_normal_signed
        roll_scale = 1.0
        dor_up_z: Optional[float] = None
        if q_now_ned_frd is not None and len(q_now_ned_frd) >= 4:
            qw, qx, qy, qz = [float(v) for v in q_now_ned_frd[:4]]
            q_norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if q_norm > 1e-6:
                qw, qx, qy, qz = qw / q_norm, qx / q_norm, qy / q_norm, qz / q_norm
                # FRD +X (腹) 在 NED 中为 R[:,0]；机背 (-X_frd) 在 ENU 中为 [d_e, d_n, -d_d]
                dn = -(1.0 - 2.0 * (qy * qy + qz * qz))
                de = -2.0 * (qx * qy + qw * qz)
                dd = -2.0 * (qx * qz - qw * qy)
                dor_enu = (de, dn, -dd)
                dv = _dot3(dor_enu, v_hat)
                dor_perp_raw = (dor_enu[0] - dv * v_hat[0], dor_enu[1] - dv * v_hat[1], dor_enu[2] - dv * v_hat[2])
                if math.sqrt(_dot3(dor_perp_raw, dor_perp_raw)) > 0.1:
                    dor_perp = _unit3(dor_perp_raw, fallback=n_dorsal)
                    dor_up_z = dor_perp[2]
                    if dor_up_z > 0.18 and f_normal_cmd > 0.0:
                        v_floor = 0.5 * g * (1.0 - alt_clr)
                        f_cap_req = min(1.15 * g, a_vert_req + 0.25 * g) if a_vert_req < 0.5 * g else (a_vert_req + 0.25 * g)
                        f_vert_cap = mass_kg * max(v_floor, f_cap_req)
                        f_normal_cmd = min(f_normal_cmd, f_vert_cap / dor_up_z)
                    align_now = max(0.0, _dot3(dor_perp, n_dorsal))
                    roll_scale = align_now * align_now
                    if f_normal_cmd > 0.0:
                        f_normal_cmd = min(f_normal_cmd, f_normal_signed * max(0.20, align_now))

        # 3) 纵平面推力与有符号迎角求解 (alpha in [-12 deg, +18 deg]) + 曲率角速率前馈

        alpha_min = math.radians(-12.0)
        alpha_max = math.radians(16.5)
        alpha = max(alpha_min, min(alpha_max, f_normal_cmd / max(qbar * wing_area * cl_alpha + thrust_n, 1.0)))
        for _ in range(4):
            l_a = qbar * wing_area * cl_alpha * alpha
            d_i = qbar * k_ind * wing_area * (cl_alpha * alpha) ** 2
            res = l_a + thrust_n * math.sin(alpha) - f_normal_cmd
            dres = qbar * wing_area * cl_alpha + thrust_n * math.cos(alpha)
            alpha = max(alpha_min, min(alpha_max, alpha - res / max(dres, 1.0)))
            if f_par_req >= 0.0:
                thrust_n = max(eff_thr_min * t_max_n, min(t_max_n * thr_max, (f_par_req + d_i) / max(math.cos(alpha), 0.2)))

        if float(kp_att_lead) > 0.0 and f_normal_cmd > 0.0:
            a_net_vec = (
                (f_normal_cmd / mass_kg) * n_dorsal[0],
                (f_normal_cmd / mass_kg) * n_dorsal[1],
                (f_normal_cmd / mass_kg) * n_dorsal[2] - g,
            )
            a_dot_v = _dot3(a_net_vec, v_hat)
            a_net_perp = (
                a_net_vec[0] - a_dot_v * v_hat[0],
                a_net_vec[1] - a_dot_v * v_hat[1],
                a_net_vec[2] - a_dot_v * v_hat[2],
            )
            a_n_curve = max(0.0, _dot3(a_net_perp, n_dorsal))
            omega_path = a_n_curve / max(spd, 10.0)
            alpha_lead = min(math.radians(5.5), (omega_path / float(kp_att_lead)) * roll_scale)
            alpha = max(alpha_min, min(alpha_max, alpha + alpha_lead))
            if dor_up_z is not None and dor_up_z > 0.25:
                v_floor = 0.5 * g * (1.0 - alt_clr)
                alpha_vert_max = (mass_kg * max(v_floor, a_vert_req + 0.25 * g)) / max(
                    1e-3, (qbar * wing_area * cl_alpha + thrust_n) * dor_up_z
                )
                alpha = min(alpha, alpha_vert_max)

        alpha_deg = math.degrees(alpha)
        u_nose = _unit3((
            math.cos(alpha) * v_hat[0] + math.sin(alpha) * n_dorsal[0],
            math.cos(alpha) * v_hat[1] + math.sin(alpha) * n_dorsal[1],
            math.cos(alpha) * v_hat[2] + math.sin(alpha) * n_dorsal[2],
        ))
        dorsal_ref = n_dorsal
    else:
        # 低速矢量悬停 / 过渡 / 拉起刹停段
        if dist_xy > 1.5:
            des_vx = dir_xy[0] * min(float(max_speed), kp_xy * dist_xy, v_brake_cap if terminal_stop else float(max_speed)) + tvx
            des_vy = dir_xy[1] * min(float(max_speed), kp_xy * dist_xy, v_brake_cap if terminal_stop else float(max_speed)) + tvy
        else:
            des_vx = kp_xy * dpx + tvx
            des_vy = kp_xy * dpy + tvy
        des_h = math.hypot(des_vx, des_vy)
        if des_h > float(max_speed) and des_h > 1e-6:
            des_vx *= float(max_speed) / des_h
            des_vy *= float(max_speed) / des_h

        ax_cmd = max(-35.0, min(35.0, kv_lon * (des_vx - vx)))
        ay_cmd = max(-35.0, min(35.0, kv_lon * (des_vy - vy)))
        az_cmd = az_feedback

        a_par_v = ((ax_cmd * vx + ay_cmd * vy) / spd_xy) if spd_xy > 1e-6 else 0.0
        braking_low_v = (not need_flare_brake) and (spd <= 20.0) and (a_par_v < -0.5)

        # 仅在非剧烈减速时扣除前倾对称翼升力；显式触发空刹 (need_flare_brake) 时按直立 airbrake 控制，避免平飞微调误抬头
        lift_z_est = 0.0
        if spd > 4.0 and spd_xy > 3.0 and (not need_flare_brake) and (a_par_v >= -1.5):
            qbar_low = 0.5 * rho * spd * spd
            a_tot_tmp = math.sqrt(ax_cmd * ax_cmd + ay_cmd * ay_cmd + (az_cmd + g) ** 2)
            sin_tilt = min(1.0, spd_xy / max(spd, 1e-3))
            cos_tilt = max(0.0, (az_cmd + g) / max(a_tot_tmp, 1e-3))
            lift_z_est = min(0.85 * weight, qbar_low * wing_area * cl_alpha * sin_tilt * cos_tilt)

        fz_req = mass_kg * (az_cmd + g) - lift_z_est
        if need_flare_brake:
            if spd > 20.0:
                # 失速前直立空刹：限幅逆速水平分量为 >= -3.0 m/s^2 维持 ~82~88° 仰角，利用平板阻力减速且保持垂直推力余量不砸地
                fz_req = max(0.85 * weight, mass_kg * (az_cmd + g))
                if spd_xy > 1e-6 and a_par_v < -3.0:
                    vh_x, vh_y = vx / spd_xy, vy / spd_xy
                    delta_par = -3.0 - a_par_v
                    ax_cmd += delta_par * vh_x
                    ay_cmd += delta_par * vh_y
                eff_thr_min_out = min(float(thr_min), 0.020)
            else:
                fz_req = max(0.55 * weight, mass_kg * (az_cmd + g))
                h_mag = math.hypot(ax_cmd, ay_cmd) * mass_kg
                h_cap = 1.15 * fz_req
                if h_mag > h_cap and h_mag > 1e-6:
                    scale_h = h_cap / h_mag
                    ax_cmd *= scale_h
                    ay_cmd *= scale_h
        elif braking_low_v or (spd > 20.0 and a_par_v < -2.0):
            fz_req = max(0.55 * weight, mass_kg * (az_cmd + g))
            h_mag = math.hypot(ax_cmd, ay_cmd) * mass_kg
            h_cap = (0.75 if spd > 20.0 else 1.15) * fz_req
            if h_mag > h_cap and h_mag > 1e-6:
                scale_h = h_cap / h_mag
                ax_cmd *= scale_h
                ay_cmd *= scale_h
        elif fz_req < 0.08 * weight:
            fz_req = 0.08 * weight

        f_req = (mass_kg * ax_cmd, mass_kg * ay_cmd, fz_req)
        f_mag = _norm3(f_req)
        if need_flare_brake and spd > 20.0 and q_now_ned_frd is not None and u_nose_now_z < 0.65:
            # 机头尚未抬头到 40° 以上之前禁止正推力前推，防止空速反弹回切盘旋段形成极限环震荡
            thrust_n = eff_thr_min_out * t_max_n
        else:
            thrust_n = max(eff_thr_min_out * t_max_n, min(t_max_n * thr_max, f_mag))
        u_nose = _unit3(f_req, fallback=(0.0, 0.0, 1.0))

        if need_flare_brake and spd_xy > 1.5:
            # 纵平面拉起空刹：以速度左翼向量定机背，消除越过 (0, 0, +1) 垂向奇异点时的 180° 滚转翻转
            vh_x, vh_y = vx / spd_xy, vy / spd_xy
            y_flu_ref = (-vh_y, vh_x, 0.0)
            dorsal_ref = _unit3(_cross3(u_nose, y_flu_ref), fallback=(-vh_x, -vh_y, 0.0))
        else:
            # 从低速机背朝后 (-fwd_ref) 随速度平滑过渡到世界正上方 (+Z)
            w_aero = min(1.0, max(0.0, (spd - 6.0) / 24.0))
            dorsal_ref = (
                -(1.0 - w_aero) * fwd_ref[0],
                -(1.0 - w_aero) * fwd_ref[1],
                w_aero,
            )

    # 构造 base_link FLU->ENU 旋转矩阵: z_b = u_nose, x_b = -dorsal_orth, y_b = z_b x x_b
    z_b = u_nose
    dot_d = _dot3(dorsal_ref, z_b)
    dorsal_orth = (
        dorsal_ref[0] - dot_d * z_b[0],
        dorsal_ref[1] - dot_d * z_b[1],
        dorsal_ref[2] - dot_d * z_b[2],
    )
    if _norm3(dorsal_orth) < 1e-4:
        # 退化 fallback: 优先世界 +Z，否则 -fwd_ref
        alt_ref = (0.0, 0.0, 1.0) if abs(z_b[2]) < 0.9 else (-fwd_ref[0], -fwd_ref[1], 0.0)
        dot_a = _dot3(alt_ref, z_b)
        dorsal_orth = (
            alt_ref[0] - dot_a * z_b[0],
            alt_ref[1] - dot_a * z_b[1],
            alt_ref[2] - dot_a * z_b[2],
        )
    d_u = _unit3(dorsal_orth, fallback=(-fwd_ref[0], -fwd_ref[1], 0.0))
    x_b = (-d_u[0], -d_u[1], -d_u[2])
    y_b = _unit3(_cross3(z_b, x_b), fallback=(0.0, 1.0, 0.0))
    x_b = _unit3(_cross3(y_b, z_b), fallback=x_b)

    r_wb_flu = (
        (x_b[0], y_b[0], z_b[0]),
        (x_b[1], y_b[1], z_b[1]),
        (x_b[2], y_b[2], z_b[2]),
    )
    q_px4_wxyz = flu_enu_matrix_to_px4_frd_ned(r_wb_flu)
    thr_norm = max(eff_thr_min_out, min(float(thr_max), thrust_n / max(float(t_max_n), 1e-6)))
    return q_px4_wxyz, thr_norm, thrust_n, alpha_deg, new_vz_int, aero_active

