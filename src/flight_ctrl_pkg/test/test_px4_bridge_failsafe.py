# -*- coding: utf-8 -*-
"""Unit tests for minimal PX4 failsafe RTL behavior in Px4BridgeNode."""

import importlib.util
import math
import re
import time
from pathlib import Path

from diagnostic_msgs.msg import DiagnosticStatus
from geometry_msgs.msg import PoseStamped
from vision_pkg_interfaces.msg import GimbalSetpoint
from launch import LaunchContext
from px4_msgs.msg import VehicleAttitude, VehicleAttitudeSetpoint, VehicleCommand, VehicleLocalPosition, VehicleStatus
import rclpy
from rclpy.parameter import Parameter
from std_msgs.msg import Empty, String
import yaml

from flight_ctrl_pkg.px4_bridge_node import _VALID_ACTIONS, Px4BridgeNode


class _CapturePub:
    def __init__(self) -> None:
        self.msgs = []

    def publish(self, msg) -> None:
        self.msgs.append(msg)


def _make_lpos(n: float, e: float, d: float, vx: float = 0.0, vy: float = 0.0, vz: float = 0.0) -> VehicleLocalPosition:
    msg = VehicleLocalPosition()
    msg.x = float(n)
    msg.y = float(e)
    msg.z = float(d)
    msg.vx = float(vx)
    msg.vy = float(vy)
    msg.vz = float(vz)
    msg.xy_valid = True
    msg.z_valid = True
    msg.heading = 0.0
    return msg


def _make_status(arming_state: int, nav_state: int) -> VehicleStatus:
    msg = VehicleStatus()
    msg.arming_state = int(arming_state)
    msg.nav_state = int(nav_state)
    msg.pre_flight_checks_pass = True
    return msg


def _make_target(x: float, y: float, z: float) -> PoseStamped:
    msg = PoseStamped()
    msg.pose.position.x = float(x)
    msg.pose.position.y = float(y)
    msg.pose.position.z = float(z)
    return msg


def _setup_node(heartbeat_timeout: float = 1.0, vehicle_profile: str = 'x500_v2_cam_test', legacy_steps: bool = True):
    node = Px4BridgeNode()
    node.timer.cancel()
    node.vehicle_profile = vehicle_profile
    node.heartbeat_timeout = float(heartbeat_timeout)
    if legacy_steps:
        node.control_hz = 50.0
        node.dt = 0.02
        node.max_step_default = 0.225
        node.max_step_intercept = 0.38
        node.max_step_attack = 0.62
        node.target_max_jump_m = 1.8
        node.target_max_vel_hor = 5.0
        node.target_max_vel_vert = 2.5
    cmds = _CapturePub()
    offboards = _CapturePub()
    trajs = _CapturePub()
    att_sps = _CapturePub()
    node.cmd_pub = cmds
    node.offboard_mode_pub = offboards
    node.traj_pub = trajs
    node.att_sp_pub = att_sps
    node._status_callback(
        _make_status(VehicleStatus.ARMING_STATE_DISARMED, VehicleStatus.NAVIGATION_STATE_AUTO_LOITER)
    )
    node._local_pos_callback(_make_lpos(0.0, 0.0, 0.0))
    return node, cmds, offboards, trajs


def test_heartbeat_loss_airborne_triggers_px4_rtl_without_offboard_fight():
    """Verify center heartbeat loss triggers NAV_RETURN_TO_LAUNCH and yields Offboard control."""
    rclpy.init()
    node = None
    try:
        node, cmds, offboards, trajs = _setup_node(heartbeat_timeout=0.5)
        node._status_callback(
            _make_status(VehicleStatus.ARMING_STATE_ARMED, VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        )
        node.flight_phase = 'AIRBORNE'
        node._local_pos_callback(_make_lpos(20.0, 15.0, -9.0, vx=2.0))
        node._target_callback(_make_target(15.0, 20.0, 9.0))
        node._heartbeat_callback(Empty())
        node.last_heartbeat_time = time.time() - 1.0

        cmds.msgs.clear()
        offboards.msgs.clear()
        trajs.msgs.clear()
        node._control_loop()

        assert node.flight_phase == 'FAILSAFE_RTL'
        assert node.latest_target is None
        assert len(offboards.msgs) == 0
        assert len(trajs.msgs) == 0
        assert [c.command for c in cmds.msgs if c.command in (
            VehicleCommand.VEHICLE_CMD_NAV_RETURN_TO_LAUNCH,
            VehicleCommand.VEHICLE_CMD_NAV_LAND,
        )] == [VehicleCommand.VEHICLE_CMD_NAV_RETURN_TO_LAUNCH]

        # While PX4 is executing AUTO_RTL, bridge must not overwrite it with NAV_LAND
        node._status_callback(
            _make_status(VehicleStatus.ARMING_STATE_ARMED, VehicleStatus.NAVIGATION_STATE_AUTO_RTL)
        )
        cmds.msgs.clear()
        node.last_cmd_retry_time = time.time() - 2.0
        node._control_loop()
        assert len(offboards.msgs) == 0
        assert len(trajs.msgs) == 0
        assert not any(c.command == VehicleCommand.VEHICLE_CMD_NAV_LAND for c in cmds.msgs)
        assert not any(c.command == VehicleCommand.VEHICLE_CMD_NAV_RETURN_TO_LAUNCH for c in cmds.msgs)

        # If PX4 is still in OFFBOARD (e.g. first RTL packet dropped), retry RTL cleanly
        node._status_callback(
            _make_status(VehicleStatus.ARMING_STATE_ARMED, VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        )
        node.last_cmd_retry_time = time.time() - 2.0
        node._control_loop()
        assert any(c.command == VehicleCommand.VEHICLE_CMD_NAV_RETURN_TO_LAUNCH for c in cmds.msgs)

        # Even if near ground shortly after entering FAILSAFE_RTL (e.g. climbing out), do not disarm early
        node._status_callback(
            _make_status(VehicleStatus.ARMING_STATE_ARMED, VehicleStatus.NAVIGATION_STATE_AUTO_RTL)
        )
        node._local_pos_callback(_make_lpos(2.0, 1.0, -0.1, vx=0.0, vy=0.0, vz=0.0))
        node._terminal_enter_time = time.time() - 1.5
        node.last_cmd_retry_time = time.time() - 2.0
        cmds.msgs.clear()
        node._control_loop()
        assert not any(c.command == VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM for c in cmds.msgs)

        # After sufficient flight/return time and touchdown on pad, assist disarm if still armed
        node._local_pos_callback(_make_lpos(0.0, 0.0, -0.05))
        node._terminal_enter_time = time.time() - 5.0
        node.last_cmd_retry_time = time.time() - 2.0
        cmds.msgs.clear()
        node._control_loop()
        assert any(c.command == VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM for c in cmds.msgs)

        # After RTL returns home and lands/disarms, bridge resets cleanly to GROUND
        node._status_callback(
            _make_status(VehicleStatus.ARMING_STATE_DISARMED, VehicleStatus.NAVIGATION_STATE_AUTO_RTL)
        )
        cmds.msgs.clear()
        node._control_loop()
        assert node.flight_phase == 'GROUND'
        assert node.last_heartbeat_time == 0.0
        assert any(c.command == VehicleCommand.VEHICLE_CMD_DO_SET_MODE for c in cmds.msgs)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_heartbeat_loss_on_ground_prelaunch_aborts_to_ground_not_rtl():
    """Verify heartbeat timeout while still on ground during ARMING aborts cleanly instead of RTL."""
    rclpy.init()
    node = None
    try:
        node, cmds, _offboards, _trajs = _setup_node(heartbeat_timeout=0.5)
        node.flight_phase = 'ARMING'
        node.last_heartbeat_time = time.time() - 1.0
        cmds.msgs.clear()

        node._control_loop()
        assert node.flight_phase == 'GROUND'
        assert not any(c.command == VehicleCommand.VEHICLE_CMD_NAV_RETURN_TO_LAUNCH for c in cmds.msgs)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_normal_vertical_land_target_keeps_landing_behavior():
    """Verify intentional landing setpoint (z < 0.3) still triggers NAV_LAND normally."""
    rclpy.init()
    node = None
    try:
        node, cmds, _offboards, _trajs = _setup_node(heartbeat_timeout=1.5)
        node._status_callback(
            _make_status(VehicleStatus.ARMING_STATE_ARMED, VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        )
        node.flight_phase = 'AIRBORNE'
        node._local_pos_callback(_make_lpos(0.0, 0.0, -3.0, vx=0.0, vy=0.0))
        node._target_callback(_make_target(0.0, 0.0, 0.0))
        node._heartbeat_callback(Empty())
        cmds.msgs.clear()

        node._control_loop()
        assert node.flight_phase == 'LANDING'
        assert any(c.command == VehicleCommand.VEHICLE_CMD_NAV_LAND for c in cmds.msgs)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_px4_rc_params_sets_return_mode_on_offboard_loss():
    """Verify px4-rc.params and px4-blackbird.params configure COM_OBL_RC_ACT=3 and 1500m GF."""
    scripts_dir = Path(__file__).resolve().parent.parent / 'scripts'
    for fname in ('px4-rc.params', 'px4-blackbird.params'):
        text = (scripts_dir / fname).read_text(encoding='utf-8')
        m_act = re.search(r'^param\s+set\s+COM_OBL_RC_ACT\s+(\d+)', text, re.MULTILINE)
        m_gf = re.search(r'^param\s+set\s+GF_MAX_HOR_DIST\s+([0-9.]+)', text, re.MULTILINE)
        assert m_act is not None and int(m_act.group(1)) == 3
        assert m_gf is not None and float(m_gf.group(1)) >= 1500.0


def test_speed_tiers_and_heartbeat_defaults():
    """Verify Stage 2 default three-tier speed caps (30 / 100 / 200 m/s), 1.5s regular & 0.5s high-speed HB."""
    rclpy.init()
    node = None
    try:
        node = Px4BridgeNode()
        node.timer.cancel()
        assert node.vehicle_profile == 'blackbird'
        assert math.isclose(node.heartbeat_timeout, 1.5, abs_tol=1e-6)
        assert math.isclose(node.high_speed_heartbeat_timeout, 0.5, abs_tol=1e-6)
        assert math.isclose(node.max_step_default, 1.5, abs_tol=1e-6)
        assert math.isclose(node.max_step_intercept, 5.0, abs_tol=1e-6)
        assert math.isclose(node.max_step_attack, 10.0, abs_tol=1e-6)

        for action, expected_speed in [
            ('TRACK', 30.0),
            ('HOVER', 30.0),
            ('RETURN', 30.0),
            ('TAKEOFF', 30.0),
            ('PATROL', 30.0),
            ('INTERCEPT', 100.0),
            ('ATTACK', 200.0),
        ]:
            msg = String()
            msg.data = action
            node._action_callback(msg)
            assert math.isclose(node._select_max_speed(), expected_speed, abs_tol=1e-6)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_swarm_launch_and_script_helipad_offsets():
    """Verify flight_ctrl_swarm.launch.py and start_px4_swarm.sh align offsets to (0, 3, 6)."""
    pkg_root = Path(__file__).resolve().parent.parent
    launch_path = pkg_root / 'launch' / 'flight_ctrl_swarm.launch.py'
    spec = importlib.util.spec_from_file_location('flight_ctrl_swarm_launch', launch_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ld = mod.generate_launch_description()
    ctx = LaunchContext()
    defaults = {}
    bridge_offsets = {}

    def _eval_key(raw_key):
        if isinstance(raw_key, str):
            return raw_key
        if isinstance(raw_key, (list, tuple)):
            return ''.join(sub.perform(ctx) if hasattr(sub, 'perform') else str(sub) for sub in raw_key)
        return raw_key.perform(ctx) if hasattr(raw_key, 'perform') else str(raw_key)

    def _eval_val(raw_val):
        if hasattr(raw_val, 'evaluate'):
            return raw_val.evaluate(ctx)
        if isinstance(raw_val, (list, tuple)):
            text = ''.join(sub.perform(ctx) if hasattr(sub, 'perform') else str(sub) for sub in raw_val)
            return yaml.safe_load(text)
        val = raw_val.perform(ctx) if hasattr(raw_val, 'perform') else raw_val
        return yaml.safe_load(val) if isinstance(val, str) else val

    for entity in ld.entities:
        if hasattr(entity, 'name') and hasattr(entity, 'default_value') and entity.default_value is not None:
            defaults[entity.name] = ''.join(sub.perform(ctx) for sub in entity.default_value)
            ctx.launch_configurations[entity.name] = defaults[entity.name]
        elif entity.__class__.__name__ == 'Node':
            params_tuple = entity.__dict__.get('_Node__parameters') or ()
            for p_entry in params_tuple:
                if not isinstance(p_entry, dict):
                    continue
                resolved_dict = {_eval_key(k): _eval_val(v) for k, v in p_entry.items()}
                if 'drone_id' in resolved_dict and 'offset_y' in resolved_dict:
                    bridge_offsets[str(resolved_dict['drone_id'])] = float(resolved_dict['offset_y'])

    assert defaults['offset_y_drone_1'] == '0.0'
    assert defaults['offset_y_drone_2'] == '3.0'
    assert defaults['offset_y_drone_3'] == '6.0'
    assert bridge_offsets == {'drone_1': 0.0, 'drone_2': 3.0, 'drone_3': 6.0}

    script_text = (pkg_root / 'scripts' / 'start_px4_swarm.sh').read_text(encoding='utf-8')
    assert '"0,0,${SPAWN_Z},0,0,0" "0,3,${SPAWN_Z},0,0,0" "0,6,${SPAWN_Z},0,0,0"' in script_text


def test_patrol_uses_default_tier_speed_and_gains():
    """Verify PATROL reuses the regular non-engagement speed cap and Shadow-FF gains (R1/R2/R3)."""
    rclpy.init()
    node = None
    try:
        node, _cmds, _offboards, trajs = _setup_node(heartbeat_timeout=1.5)
        node.current_action = 'PATROL'
        assert math.isclose(node._select_max_speed(), node.max_step_default * 20.0, abs_tol=1e-6)

        results = {}
        for action in ('TRACK', 'PATROL', 'INTERCEPT', 'ATTACK'):
            trajs.msgs.clear()
            node._status_callback(
                _make_status(VehicleStatus.ARMING_STATE_ARMED, VehicleStatus.NAVIGATION_STATE_OFFBOARD)
            )
            node.flight_phase = 'AIRBORNE'
            node.shadow_n, node.shadow_e, node.shadow_d = 0.0, 0.0, -20.0
            node.prev_vel_cmd_ned = (0.0, 0.0, 0.0)
            node.prev_acc_cmd_ned = (0.0, 0.0, 0.0)
            node._reg_vel_ned_xy = (0.0, 0.0)
            node.tgt_vel_ned = (0.0, 0.0, 0.0)
            px, vx = 0.0, 0.0
            node._local_pos_callback(_make_lpos(px, 0.0, -20.0, vx=vx))
            node._target_callback(_make_target(0.0, 40.0, 20.0))
            node._heartbeat_callback(Empty())
            msg = String()
            msg.data = action
            node._action_callback(msg)
            for _ in range(100):
                node._control_loop()
                sp = trajs.msgs[-1]
                v_sp_px4 = sp.velocity[0] + 1.6 * (sp.position[0] - px)
                vx += (v_sp_px4 - vx) * 0.2
                px += vx * 0.02
                node._local_pos_callback(_make_lpos(px, 0.0, -20.0, vx=vx))
            assert len(trajs.msgs) == 100
            results[action] = (list(trajs.msgs), vx, px)

        for i in range(100):
            p_i = results['PATROL'][0][i]
            t_i = results['TRACK'][0][i]
            assert list(p_i.position) == list(t_i.position)
            assert list(p_i.velocity) == list(t_i.velocity)
            assert list(p_i.acceleration) == list(t_i.acceleration)
            assert math.hypot(p_i.velocity[0], p_i.velocity[1]) <= 4.5 + 1e-5

        patrol_v = results['PATROL'][1]
        intercept_v = results['INTERCEPT'][1]
        attack_v = results['ATTACK'][1]
        assert 4.05 <= patrol_v <= 4.5
        assert patrol_v < intercept_v < attack_v

        # Verify ATTACK -> PATROL transition snaps extended shadow lead back to real pos
        node.shadow_n, node.shadow_e = 3.5, 0.0
        node._local_pos_callback(_make_lpos(0.0, 0.0, -20.0, vx=10.0, vy=0.0))
        m_pat = String()
        m_pat.data = 'PATROL'
        node._action_callback(m_pat)
        assert math.isclose(node.shadow_n, 0.0, abs_tol=1e-6)
        assert math.isclose(math.hypot(node._reg_vel_ned_xy[0], node._reg_vel_ned_xy[1]), 4.5 * 0.975, abs_tol=1e-5)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_action_whitelist_and_takeoff_to_hover_no_warn():
    """Verify R4 whitelist rejects invalid strings cleanly and TAKEOFF->HOVER triggers no warning."""
    assert _VALID_ACTIONS == frozenset({
        'TAKEOFF',
        'HOVER',
        'RETURN',
        'TRACK',
        'INTERCEPT',
        'ATTACK',
        'PATROL',
    })
    rclpy.init()
    node = None
    try:
        node, _cmds, _offboards, _trajs = _setup_node(heartbeat_timeout=1.5)
        warnings = []
        logger = node.get_logger()
        orig_warn = logger.warn

        def _spy_warn(msg, *args, **kwargs):
            warnings.append(str(msg))
            return orig_warn(msg, *args, **kwargs)

        logger.warn = _spy_warn

        for valid_act in ('TAKEOFF', 'HOVER'):
            m = String()
            m.data = valid_act
            node._action_callback(m)
            assert node.current_action == valid_act
        assert len(warnings) == 0

        m_atk = String()
        m_atk.data = 'ATTACK'
        node._action_callback(m_atk)
        node.tgt_vel_ned = (1.5, -0.5, 0.0)
        assert math.isclose(node._select_max_speed(), 12.4, abs_tol=1e-6)

        for bad_act in ('patrol', 'PATROL ', 'PATROLx', 'RESUME_PATROL', 'IDLE', 'GROUND', ''):
            before_len = len(warnings)
            m_bad = String()
            m_bad.data = bad_act
            node._action_callback(m_bad)
            assert len(warnings) == before_len + 1
            assert node.current_action == 'ATTACK'
            assert math.isclose(node._select_max_speed(), 12.4, abs_tol=1e-6)
            assert node.tgt_vel_ned == (1.5, -0.5, 0.0)

        m_patrol = String()
        m_patrol.data = 'PATROL'
        node._action_callback(m_patrol)
        assert node.current_action == 'PATROL'
        assert math.isclose(node._select_max_speed(), 4.5, abs_tol=1e-6)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_nonfinite_target_gimbal_and_velocity_are_guarded():
    """Verify NaN/Inf targets, gimbal cmds, and unaligned vx/vy do not corrupt bridge outputs."""
    rclpy.init()
    node = None
    try:
        node, _cmds, _offboards, trajs = _setup_node(heartbeat_timeout=1.5)
        node._status_callback(
            _make_status(VehicleStatus.ARMING_STATE_ARMED, VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        )
        node.flight_phase = 'AIRBORNE'
        node._local_pos_callback(_make_lpos(0.0, 0.0, -20.0, vx=float('nan'), vy=float('inf')))
        node._target_callback(_make_target(0.0, 20.0, 20.0))
        node._heartbeat_callback(Empty())

        # NaN/Inf target must be dropped while preserving previous valid target
        node._target_callback(_make_target(float('nan'), 10.0, 20.0))
        assert math.isclose(node.latest_target.pose.position.y, 20.0, abs_tol=1e-6)

        # NaN/Inf GimbalSetpoint must be rejected without corrupting ENU->NED yaw/pitch
        g_ok = GimbalSetpoint(azimuth=0.0, elevation=math.radians(-18.0))
        g_bad = GimbalSetpoint(azimuth=float('inf'), elevation=float('nan'))
        node._gimbal_callback(g_ok)
        node._gimbal_callback(g_bad)
        assert math.isclose(node.gimbal_target_pitch_rad, math.radians(-18.0), abs_tol=1e-6)
        assert math.isclose(node.gimbal_target_yaw_ned, math.pi / 2.0, abs_tol=1e-6)

        # Switching ATTACK -> PATROL and stepping with NaN vx/vy must produce finite TrajectorySetpoint
        m_atk = String()
        m_atk.data = 'ATTACK'
        node._action_callback(m_atk)
        m_pat = String()
        m_pat.data = 'PATROL'
        node._action_callback(m_pat)
        assert all(math.isfinite(v) for v in node._reg_vel_ned_xy)

        trajs.msgs.clear()
        node._control_loop()
        assert len(trajs.msgs) == 1
        sp = trajs.msgs[0]
        assert all(math.isfinite(v) for v in (*sp.position, *sp.velocity, *sp.acceleration))
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _extract_launch_defaults_and_bridge_params(launch_filename: str, overrides=None):
    pkg_root = Path(__file__).resolve().parent.parent
    launch_path = pkg_root / 'launch' / launch_filename
    spec = importlib.util.spec_from_file_location(launch_filename.replace('.', '_'), launch_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ld = mod.generate_launch_description()
    ctx = LaunchContext()
    defaults = {}
    bridge_params = {}

    def _eval_key(raw_key):
        if isinstance(raw_key, str):
            return raw_key
        if isinstance(raw_key, (list, tuple)):
            return ''.join(sub.perform(ctx) if hasattr(sub, 'perform') else str(sub) for sub in raw_key)
        return raw_key.perform(ctx) if hasattr(raw_key, 'perform') else str(raw_key)

    def _eval_val(raw_val):
        if hasattr(raw_val, 'evaluate'):
            return raw_val.evaluate(ctx)
        if isinstance(raw_val, (list, tuple)):
            text = ''.join(sub.perform(ctx) if hasattr(sub, 'perform') else str(sub) for sub in raw_val)
            return yaml.safe_load(text)
        val = raw_val.perform(ctx) if hasattr(raw_val, 'perform') else raw_val
        return yaml.safe_load(val) if isinstance(val, str) else val

    for entity in ld.entities:
        if hasattr(entity, 'name') and hasattr(entity, 'default_value') and entity.default_value is not None:
            defaults[entity.name] = ''.join(sub.perform(ctx) for sub in entity.default_value)
            ctx.launch_configurations[entity.name] = defaults[entity.name]
            if overrides and entity.name in overrides:
                ctx.launch_configurations[entity.name] = str(overrides[entity.name])
        elif entity.__class__.__name__ == 'Node':
            params_tuple = entity.__dict__.get('_Node__parameters') or ()
            for p_entry in params_tuple:
                if not isinstance(p_entry, dict):
                    continue
                resolved = {_eval_key(k): _eval_val(v) for k, v in p_entry.items()}
                if 'drone_id' in resolved and 'min_track_alt' in resolved:
                    bridge_params[str(resolved['drone_id'])] = float(resolved['min_track_alt'])
    return defaults, bridge_params


def test_min_track_alt_defaults_to_zero_across_node_and_launches():
    """Verify min_track_alt defaults to 0.0 (disabled) in node and both launch files (R1)."""
    rclpy.init()
    node = None
    try:
        node = Px4BridgeNode()
        node.timer.cancel()
        assert math.isclose(node.min_track_alt, 0.0, abs_tol=1e-9)
        assert math.isclose(float(node.get_parameter('min_track_alt').value), 0.0, abs_tol=1e-9)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    single_def, single_params = _extract_launch_defaults_and_bridge_params('flight_ctrl_single.launch.py')
    assert single_def['min_track_alt'] == '0.0'
    assert single_params == {'drone_1': 0.0}

    swarm_def, swarm_params = _extract_launch_defaults_and_bridge_params('flight_ctrl_swarm.launch.py')
    assert swarm_def['min_track_alt'] == '0.0'
    assert swarm_params == {'drone_1': 0.0, 'drone_2': 0.0, 'drone_3': 0.0}

    _, swarm_over = _extract_launch_defaults_and_bridge_params(
        'flight_ctrl_swarm.launch.py', overrides={'min_track_alt': '3.1'}
    )
    assert swarm_over == {'drone_1': 3.1, 'drone_2': 3.1, 'drone_3': 3.1}


def test_track_and_hover_preserve_commanded_altitudes_below_8m():
    """Verify default min_track_alt=0.0 passes 5.5m/6.0m/7.5m TRACK and HOVER setpoints without 8m clamping."""
    rclpy.init()
    node = None
    try:
        node, _cmds, _offboards, trajs = _setup_node(heartbeat_timeout=1.5)
        warnings = []
        orig_warn = node.get_logger().warn
        node.get_logger().warn = lambda msg, **kw: warnings.append(msg) or orig_warn(msg, **kw)
        node._status_callback(
            _make_status(VehicleStatus.ARMING_STATE_ARMED, VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        )
        node.flight_phase = 'AIRBORNE'
        node._heartbeat_callback(Empty())

        for action, target_z in [('TRACK', 5.5), ('TRACK', 6.0), ('TRACK', 7.5), ('HOVER', 5.5), ('HOVER', 7.5)]:
            m_act = String()
            m_act.data = action
            node._action_callback(m_act)
            node._local_pos_callback(_make_lpos(0.0, 0.0, -target_z))
            node.shadow_n, node.shadow_e, node.shadow_d = 0.0, 0.0, -target_z
            node._target_callback(_make_target(0.0, 0.0, target_z))
            trajs.msgs.clear()
            node._control_loop()
            assert len(trajs.msgs) == 1
            assert math.isclose(-trajs.msgs[0].position[2], target_z, abs_tol=1e-4)

        assert not any('min_track_alt' in w for w in warnings)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_min_track_alt_runtime_param_set_warn_and_bypass():
    """Verify runtime ros2 param set updates min_track_alt, warns on clamp, and bypasses non-TRACK/HOVER."""
    rclpy.init()
    node = None
    try:
        node, _cmds, _offboards, trajs = _setup_node(heartbeat_timeout=1.5)
        warnings = []
        orig_warn = node.get_logger().warn
        node.get_logger().warn = lambda msg, **kw: warnings.append(msg) or orig_warn(msg, **kw)
        node._status_callback(
            _make_status(VehicleStatus.ARMING_STATE_ARMED, VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        )
        node.flight_phase = 'AIRBORNE'
        node._heartbeat_callback(Empty())
        node._local_pos_callback(_make_lpos(0.0, 0.0, -4.0))
        node.shadow_n, node.shadow_e, node.shadow_d = 0.0, 0.0, -4.0

        # Invalid runtime values must be rejected without modifying active threshold
        for bad_param in [
            Parameter('min_track_alt', Parameter.Type.DOUBLE, -1.0),
            Parameter('min_track_alt', Parameter.Type.DOUBLE, float('nan')),
            Parameter('min_track_alt', Parameter.Type.BOOL, True),
        ]:
            res = node.set_parameters([bad_param])
            assert not res[0].successful
            assert math.isclose(node.min_track_alt, 0.0, abs_tol=1e-9)

        # Enable 3.1m clamp at runtime
        res_ok = node.set_parameters([Parameter('min_track_alt', Parameter.Type.DOUBLE, 3.1)])
        assert res_ok[0].successful
        assert math.isclose(node.min_track_alt, 3.1, abs_tol=1e-6)

        m_trk = String()
        m_trk.data = 'TRACK'
        node._action_callback(m_trk)
        node._target_callback(_make_target(0.0, 0.0, 2.0))
        node._control_loop()
        assert node.shadow_d < -2.0  # climbing toward -3.1, not hovering at -2.0
        assert any('min_track_alt=3.10m' in w and '2.00m' in w for w in warnings)

        # PATROL, INTERCEPT, ATTACK must still bypass min_track_alt even when enabled
        warnings.clear()
        for bypass_act in ('PATROL', 'INTERCEPT', 'ATTACK'):
            m_act = String()
            m_act.data = bypass_act
            node._action_callback(m_act)
            node._local_pos_callback(_make_lpos(0.0, 0.0, -2.0))
            node.shadow_n, node.shadow_e, node.shadow_d = 0.0, 0.0, -2.0
            node._target_callback(_make_target(0.0, 0.0, 2.0))
            trajs.msgs.clear()
            node._control_loop()
            assert math.isclose(-trajs.msgs[0].position[2], 2.0, abs_tol=1e-4)
        assert not any('min_track_alt' in w for w in warnings)

        # Disabling back to 0.0 at runtime immediately stops clamping TRACK
        res_zero = node.set_parameters([Parameter('min_track_alt', Parameter.Type.DOUBLE, 0.0)])
        assert res_zero[0].successful
        node._action_callback(m_trk)
        node._local_pos_callback(_make_lpos(0.0, 0.0, -2.0))
        node.shadow_n, node.shadow_e, node.shadow_d = 0.0, 0.0, -2.0
        node._target_callback(_make_target(0.0, 0.0, 2.0))
        trajs.msgs.clear()
        node._control_loop()
        assert math.isclose(-trajs.msgs[0].position[2], 2.0, abs_tol=1e-4)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_gimbal_setpoint_drives_px4_without_target_ref_alt_override():
    """Verify GimbalSetpoint azimuth/elevation directly control PX4 gimbal without target_ref_alt override."""
    rclpy.init()
    node = None
    try:
        node, cmds, _offboards, _trajs = _setup_node(heartbeat_timeout=1.5)
        node._status_callback(
            _make_status(VehicleStatus.ARMING_STATE_ARMED, VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        )
        node.flight_phase = 'AIRBORNE'
        node.gimbal_configured = True
        node._local_pos_callback(_make_lpos(0.0, 0.0, -25.0))
        node._target_callback(_make_target(10.0, 0.0, 5.5))
        node._heartbeat_callback(Empty())

        # Send ENU East (0 rad -> +90 deg NED yaw), +8 deg up (should NOT be overridden by target_ref_alt=5.5)
        g = GimbalSetpoint()
        g.header.frame_id = 'world'
        g.azimuth = 0.0
        g.elevation = math.radians(8.0)
        node._gimbal_callback(g)

        cmds.msgs.clear()
        node.last_gimbal_sent_time = 0.0
        node._update_px4_gimbal(time.time())
        gimbal_cmds = [
            c for c in cmds.msgs if c.command == VehicleCommand.VEHICLE_CMD_DO_GIMBAL_MANAGER_PITCHYAW
        ]
        assert len(gimbal_cmds) == 1
        assert math.isclose(gimbal_cmds[0].param1, 8.0, abs_tol=1e-4)
        assert math.isclose(gimbal_cmds[0].param2, 90.0, abs_tol=1e-4)

        # After gimbal_timeout_s expires, fall back cleanly to target PoseStamped tracking
        node.last_gimbal_recv_time = time.time() - (node.gimbal_timeout_s + 0.5)
        node.last_gimbal_sent_time = 0.0
        cmds.msgs.clear()
        node._update_px4_gimbal(time.time())
        fallback_cmds = [
            c for c in cmds.msgs if c.command == VehicleCommand.VEHICLE_CMD_DO_GIMBAL_MANAGER_PITCHYAW
        ]
        assert len(fallback_cmds) == 1
        assert fallback_cmds[0].param1 < 0.0  # target z=5.5 < drone alt=25.0 -> looking down
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_fc_status_reports_heartbeat_age_ms():
    """Verify fc_status DiagnosticStatus exposes heartbeat_age_ms for center_node health tracking."""
    rclpy.init()
    node = None
    try:
        node, _cmds, _offboards, _trajs = _setup_node(heartbeat_timeout=1.5)
        diags = _CapturePub()
        node.fc_status_pub = diags
        node._local_pos_callback(_make_lpos(0.0, 0.0, 0.0))

        # Before any heartbeat arrives: -1.0 ms
        node.last_diag_pub_time = 0.0
        node._publish_fc_diagnostics(time.time())
        assert len(diags.msgs) == 1
        assert isinstance(diags.msgs[0], DiagnosticStatus)
        kv_map = {kv.key: kv.value for kv in diags.msgs[0].values}
        assert 'heartbeat_age_ms' in kv_map
        assert math.isclose(float(kv_map['heartbeat_age_ms']), -1.0, abs_tol=1e-6)

        # After receiving heartbeat: non-negative age in ms
        node._heartbeat_callback(Empty())
        node.last_heartbeat_time -= 0.12
        node.last_diag_pub_time = 0.0
        node._publish_fc_diagnostics(time.time())
        assert len(diags.msgs) == 2
        kv_map2 = {kv.key: kv.value for kv in diags.msgs[1].values}
        age_ms = float(kv_map2['heartbeat_age_ms'])
        assert 100.0 <= age_ms <= 500.0
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_launch_v2_tri_cam_and_v1_legacy_profiles_and_model_sdf():
    """Verify v2_tri_cam (omni_0/omni_1/camera_high) and v1_legacy launch profiles plus x500_v2_cam_test SDF."""
    import xml.etree.ElementTree as ET

    pkg_root = Path(__file__).resolve().parent.parent
    sdf_path = pkg_root / 'sim' / 'models' / 'x500_v2_cam_test' / 'model.sdf'
    assert sdf_path.is_file()
    root = ET.fromstring(sdf_path.read_text(encoding='utf-8'))
    sensors = {s.attrib['name']: s.attrib['type'] for s in root.findall('.//sensor')}
    assert sensors == {
        'omni_0': 'wideanglecamera',
        'omni_1': 'wideanglecamera',
        'camera_high': 'camera',
    }

    def _collect_relays(launch_file, overrides=None):
        lpath = pkg_root / 'launch' / launch_file
        spec = importlib.util.spec_from_file_location(f'mod_{launch_file}', lpath)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ld = mod.generate_launch_description()
        ctx = LaunchContext()
        relays = []
        for ent in ld.entities:
            if hasattr(ent, 'name') and hasattr(ent, 'default_value') and ent.default_value is not None:
                ctx.launch_configurations[ent.name] = ''.join(sub.perform(ctx) for sub in ent.default_value)
                if overrides and ent.name in overrides:
                    ctx.launch_configurations[ent.name] = str(overrides[ent.name])
            elif ent.__class__.__name__ == 'Node':
                if ent.condition is not None and not ent.condition.evaluate(ctx):
                    continue
                for p_entry in (ent.__dict__.get('_Node__parameters') or ()):
                    if not isinstance(p_entry, dict):
                        continue
                    resolved = {}
                    for k, v in p_entry.items():
                        if isinstance(k, str):
                            key = k
                        elif isinstance(k, (list, tuple)):
                            key = ''.join(s.perform(ctx) if hasattr(s, 'perform') else str(s) for s in k)
                        else:
                            key = k.perform(ctx)
                        if hasattr(v, 'evaluate'):
                            resolved[key] = v.evaluate(ctx)
                        elif isinstance(v, (list, tuple)):
                            text = ''.join(s.perform(ctx) if hasattr(s, 'perform') else str(s) for s in v)
                            resolved[key] = yaml.safe_load(text)
                        else:
                            raw = v.perform(ctx) if hasattr(v, 'perform') else v
                            resolved[key] = yaml.safe_load(raw) if isinstance(raw, str) else raw
                    if 'out_namespace' in resolved:
                        relays.append(resolved)
        return relays

    single_v2 = _collect_relays('flight_ctrl_single.launch.py', {'qos_reliability': 'reliable'})
    assert [(r['drone_id'], r['out_namespace'], r['gz_model'], r['qos_reliability']) for r in single_v2] == [
        ('drone_1', 'omni_0', 'blackbird_0', 'reliable'),
        ('drone_1', 'omni_1', 'blackbird_0', 'reliable'),
        ('drone_1', 'camera_high', 'blackbird_0', 'reliable'),
    ]

    single_x500 = _collect_relays('flight_ctrl_single.launch.py', {'vehicle_profile': 'x500_v2_cam_test'})
    assert all(r['gz_model'] == 'x500_v2_cam_test_0' for r in single_x500)

    swarm_v2 = _collect_relays('flight_ctrl_swarm.launch.py')
    assert len(swarm_v2) == 9
    assert {r['out_namespace'] for r in swarm_v2} == {'omni_0', 'omni_1', 'camera_high'}
    assert all(r['gz_model'].startswith('blackbird_') for r in swarm_v2)

    swarm_v1 = _collect_relays('flight_ctrl_swarm.launch.py', {'camera_profile': 'v1_legacy'})
    assert [(r['drone_id'], r['out_namespace'], r['gz_model']) for r in swarm_v1] == [
        ('drone_1', 'camera', 'x500_down_cam_0'),
        ('drone_2', 'camera', 'x500_down_cam_1'),
        ('drone_3', 'camera', 'x500_down_cam_2'),
    ]

    # Verify blackbird model SDF sensors & arena 2km ground plane
    bb_sdf = pkg_root / 'sim' / 'models' / 'blackbird' / 'model.sdf'
    assert bb_sdf.is_file()
    bb_root = ET.fromstring(bb_sdf.read_text(encoding='utf-8'))
    bb_cams = {s.attrib['name']: s.attrib['type'] for s in bb_root.findall('.//sensor') if 'camera' in s.attrib['type']}
    assert bb_cams == {'omni_0': 'wideanglecamera', 'omni_1': 'wideanglecamera', 'camera_high': 'camera'}
    world_sdf = (pkg_root / 'sim' / 'worlds' / 'moving_target_arena.sdf').read_text(encoding='utf-8')
    assert '<size>2000 2000</size>' in world_sdf


def test_blackbird_so3_offboard_high_speed_failsafe_decel_and_handoff():
    """Verify Blackbird uses VehicleAttitudeSetpoint airborne, 0.5s high-speed HB, and decels before RTL."""
    rclpy.init()
    node = None
    try:
        node, cmds, offboards, _trajs = _setup_node(
            heartbeat_timeout=1.5, vehicle_profile='blackbird', legacy_steps=False
        )
        att_sps = node.att_sp_pub
        node.offset_y = 3.0
        node._status_callback(
            _make_status(VehicleStatus.ARMING_STATE_ARMED, VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        )
        att = VehicleAttitude()
        att.q = [1.0, 0.0, 0.0, 0.0]
        node._attitude_callback(att)

        # Airborne at 20m altitude, ATTACK @ 150 m/s East (NED +vy=150)
        node.flight_phase = 'AIRBORNE'
        node.current_action = 'ATTACK'
        node._local_pos_callback(_make_lpos(0.0, 500.0, -20.0, vx=0.0, vy=150.0, vz=0.0))
        node._target_callback(_make_target(1200.0, 3.0, 20.0))
        node._heartbeat_callback(Empty())

        offboards.msgs.clear()
        att_sps.msgs.clear()
        node._control_loop()
        assert len(offboards.msgs) == 1
        assert offboards.msgs[0].attitude is True
        assert offboards.msgs[0].position is False
        assert len(att_sps.msgs) == 1
        assert isinstance(att_sps.msgs[0], VehicleAttitudeSetpoint)
        assert -1.0 < att_sps.msgs[0].thrust_body[2] < 0.0

        # At 150 m/s (>= 100 m/s threshold), 0.7s heartbeat loss triggers FAILSAFE_DECEL (NOT instant RTL!)
        node.last_heartbeat_time = time.time() - 0.7
        cmds.msgs.clear()
        att_sps.msgs.clear()
        node._control_loop()
        assert node.flight_phase == 'FAILSAFE_DECEL'
        assert not any(c.command == VehicleCommand.VEHICLE_CMD_NAV_RETURN_TO_LAUNCH for c in cmds.msgs)
        assert len(att_sps.msgs) == 1

        # Once decelerated below 18 m/s, transitions cleanly to FAILSAFE_RTL and invokes NAV_RETURN_TO_LAUNCH
        node._local_pos_callback(_make_lpos(0.0, 200.0, -25.0, vx=0.0, vy=15.0, vz=0.0))
        node._control_loop()
        assert node.flight_phase == 'FAILSAFE_RTL'
        assert any(c.command == VehicleCommand.VEHICLE_CMD_NAV_RETURN_TO_LAUNCH for c in cmds.msgs)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
