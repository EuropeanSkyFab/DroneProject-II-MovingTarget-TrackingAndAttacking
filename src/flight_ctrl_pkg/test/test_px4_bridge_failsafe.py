# -*- coding: utf-8 -*-
"""Unit tests for minimal PX4 failsafe RTL behavior in Px4BridgeNode."""

import importlib.util
import math
import re
import time
from pathlib import Path

from geometry_msgs.msg import PoseStamped
from launch import LaunchContext
from px4_msgs.msg import VehicleCommand, VehicleLocalPosition, VehicleStatus
import rclpy
from std_msgs.msg import Empty, String
import yaml

from flight_ctrl_pkg.px4_bridge_node import Px4BridgeNode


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


def _setup_node(heartbeat_timeout: float = 1.0):
    node = Px4BridgeNode()
    node.timer.cancel()
    node.heartbeat_timeout = float(heartbeat_timeout)
    cmds = _CapturePub()
    offboards = _CapturePub()
    trajs = _CapturePub()
    node.cmd_pub = cmds
    node.offboard_mode_pub = offboards
    node.traj_pub = trajs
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
    """Verify px4-rc.params configures COM_OBL_RC_ACT=3 (Return mode)."""
    params_path = Path(__file__).resolve().parent.parent / 'scripts' / 'px4-rc.params'
    text = params_path.read_text(encoding='utf-8')
    m_act = re.search(r'^param\s+set\s+COM_OBL_RC_ACT\s+(\d+)', text, re.MULTILINE)
    assert m_act is not None and int(m_act.group(1)) == 3


def test_speed_tiers_and_heartbeat_defaults():
    """Verify three-tier speed caps (4.5 / 7.6 / 12.4 m/s) and 1.5s heartbeat timeout."""
    rclpy.init()
    node = None
    try:
        node = Px4BridgeNode()
        node.timer.cancel()
        assert math.isclose(node.heartbeat_timeout, 1.5, abs_tol=1e-6)
        assert math.isclose(node.max_step_default, 0.225, abs_tol=1e-6)
        assert math.isclose(node.max_step_intercept, 0.38, abs_tol=1e-6)
        assert math.isclose(node.max_step_attack, 0.62, abs_tol=1e-6)

        for action, expected_speed in [
            ('TRACK', 4.5),
            ('HOVER', 4.5),
            ('RETURN', 4.5),
            ('TAKEOFF', 4.5),
            ('IDLE', 4.5),
            ('INTERCEPT', 7.6),
            ('ATTACK', 12.4),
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
    assert '"0,0,0.5,0,0,0" "0,3,0.5,0,0,0" "0,6,0.5,0,0,0"' in script_text
