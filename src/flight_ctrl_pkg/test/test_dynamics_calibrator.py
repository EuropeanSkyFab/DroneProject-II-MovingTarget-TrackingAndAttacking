# -*- coding: utf-8 -*-
"""Unit tests for dynamics_calibrator analysis helpers and launch defaults."""

import importlib.util
import math
from pathlib import Path

from launch import LaunchContext

from flight_ctrl_pkg.dynamics_calibrator import (
    analyze_lpos_segment,
    analyze_odom_segment,
    compute_rolling_steady_speed,
    find_px4_params_file,
    parse_px4_params_file,
)


def test_compute_rolling_steady_speed():
    # Startup ramp 0->4.5 m/s then 2.5s cruise at 4.5 m/s then decel
    times = [i * 0.1 for i in range(45)]
    speeds = [min(4.5, 0.5 * i) for i in range(10)] + [4.5] * 25 + [3.0 - 0.2 * i for i in range(10)]
    steady = compute_rolling_steady_speed(times, speeds, window_s=2.0)
    assert math.isclose(steady, 4.5, abs_tol=1e-6)


def test_analyze_odom_segment_vector_accel_and_yaw_wrap():
    # Turning maneuver crossing +/-pi yaw while holding speed 7.6 m/s (centripetal accel counts)
    samples = []
    # t=0.0s: vx=7.6, vy=0.0, yaw=175 deg
    # t=0.2s: vx=0.0, vy=7.6, yaw=-175 deg (10 deg shortest arc -> 50 deg/s)
    # t=3.0s: steady cruise at (0.0, 7.6)
    samples.append((0.0, 0.0, 0.0, 8.0, 7.6, 0.0, math.radians(175.0)))
    samples.append((0.2, 1.0, 1.0, 8.0, 0.0, 7.6, math.radians(-175.0)))
    for k in range(1, 28):
        t = 0.2 + k * 0.1
        samples.append((t, 1.0, 1.0 + 7.6 * (t - 0.2), 8.0, 0.0, 7.6, math.radians(-175.0)))

    stats = analyze_odom_segment(samples, 0.0, 3.0, steady_window_s=2.0)
    expected_vec_acc = math.hypot(-7.6, 7.6) / 0.2
    assert math.isclose(stats['max_speed'], 7.6, abs_tol=1e-6)
    assert math.isclose(stats['steady_speed'], 7.6, abs_tol=1e-6)
    assert math.isclose(stats['max_acc_odom'], expected_vec_acc, abs_tol=1e-5)
    assert math.isclose(math.degrees(stats['max_yaw_rate']), 50.0, abs_tol=1e-4)


def test_analyze_lpos_segment_and_params_parser():
    lpos = [
        (1.0, 6.0, 8.0, 5.0, 0.0),   # norm = 10.0
        (1.1, 3.0, 4.0, 6.0, 0.0),   # norm = 5.0
        (1.2, 0.0, 8.0, 7.6, 0.0),   # norm = 8.0
    ]
    res = analyze_lpos_segment(lpos, 1.0, 1.2)
    assert math.isclose(res['max_acc_lpos'], 10.0, abs_tol=1e-6)
    assert math.isclose(res['max_speed_lpos'], 7.6, abs_tol=1e-6)
    assert res['sample_count'] == 3.0

    params_path = Path(__file__).resolve().parent.parent / 'scripts' / 'px4-rc.params'
    snap = parse_px4_params_file(params_path)
    assert snap['MPC_XY_VEL_MAX'] == '30.0'
    assert snap['MPC_ACC_HOR'] == '15.0'
    assert snap['MPC_ACC_HOR_MAX'] == '20.0'
    assert snap['GF_MAX_HOR_DIST'] == '1500.0'

    bb_path = Path(__file__).resolve().parent.parent / 'scripts' / 'px4-blackbird.params'
    bb_snap = parse_px4_params_file(bb_path)
    assert bb_snap['GF_MAX_HOR_DIST'] == '1500.0'
    assert bb_snap['MPC_XY_VEL_MAX'] == '30.0'
    assert find_px4_params_file('blackbird').name == 'px4-blackbird.params'
    assert find_px4_params_file('x500').name == 'px4-rc.params'


def test_dynamics_calibrator_launch_default_dist():
    pkg_root = Path(__file__).resolve().parent.parent
    launch_path = pkg_root / 'launch' / 'dynamics_calibrator.launch.py'
    spec = importlib.util.spec_from_file_location('dynamics_calibrator_launch', launch_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ld = mod.generate_launch_description()
    ctx = LaunchContext()
    defaults = {}
    for entity in ld.entities:
        if hasattr(entity, 'name') and hasattr(entity, 'default_value') and entity.default_value is not None:
            defaults[entity.name] = ''.join(sub.perform(ctx) for sub in entity.default_value)
    assert defaults['step_dist'] == '45.0'
    assert defaults['px4_ns'] == ''
    assert defaults['vehicle_profile'] == 'blackbird'
    assert defaults['attack_target_speed'] == '200.0'
