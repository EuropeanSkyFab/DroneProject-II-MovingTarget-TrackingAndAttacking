# -*- coding: utf-8 -*-
import math
import time

import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

from flight_ctrl_pkg.camera_relay_node import CameraRelayNode, build_camera_qos


def test_camera_relay_aligns_sim_timestamp():
    rclpy.init()
    node = CameraRelayNode()
    try:
        # 模拟 Gazebo 仿真零点开始第 12.5 秒的图像时间戳
        img = Image()
        img.header.stamp.sec = 12
        img.header.stamp.nanosec = 500_000_000
        aligned = node._align_stamp(img.header.stamp)
        now_s = node.get_clock().now().nanoseconds / 1e9
        aligned_s = aligned.sec + aligned.nanosec / 1e9
        assert abs(now_s - aligned_s) < 0.2

        # 真实墙钟经过 0.1s 后，仿真时间第 12.6 秒帧保留 0.1s 的真实时间间隔
        time.sleep(0.1)
        img2 = Image()
        img2.header.stamp.sec = 12
        img2.header.stamp.nanosec = 600_000_000
        aligned2 = node._align_stamp(img2.header.stamp)
        dt = (aligned2.sec - aligned.sec) + (aligned2.nanosec - aligned.nanosec) / 1e9
        assert abs(dt - 0.1) < 1e-3

        # 验证 CameraInfo 同样生效
        info = CameraInfo()
        info.header.stamp.sec = 12
        info.header.stamp.nanosec = 600_000_000
        aligned_info = node._align_stamp(info.header.stamp)
        assert aligned_info.sec == aligned2.sec
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_camera_relay_qos_and_equidistant_intrinsics_override():
    assert build_camera_qos('best_effort').reliability == ReliabilityPolicy.BEST_EFFORT
    assert build_camera_qos('reliable').reliability == ReliabilityPolicy.RELIABLE

    rclpy.init()
    node = None
    try:
        node = CameraRelayNode()
        node.qos_reliability = 'reliable'
        node.distortion_model = 'equidistant'
        node.override_equidistant_intrinsics = True
        node.horizontal_fov_rad = math.pi
        node.out_ns = 'omni_0'

        published = []
        node.pub_info.publish = lambda m: published.append(m)

        # Gazebo Harmonic 8.6 wideanglecamera emits 320x240 pinhole placeholder [277,0,160, 0,277,120]
        raw_info = CameraInfo()
        raw_info.width = 640
        raw_info.height = 640
        raw_info.k = [277.0, 0.0, 160.0, 0.0, 277.0, 120.0, 0.0, 0.0, 1.0]
        raw_info.p = [277.0, 0.0, 160.0, 0.0, 0.0, 277.0, 120.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        node._info_cb(raw_info)

        assert len(published) == 1
        out = published[0]
        expected_f = 640.0 / math.pi
        assert out.distortion_model == 'equidistant'
        assert out.header.frame_id == 'drone_1_omni_0_optical_link'
        assert math.isclose(out.k[0], expected_f, rel_tol=1e-6)
        assert math.isclose(out.k[4], expected_f, rel_tol=1e-6)
        assert math.isclose(out.k[2], 320.0, abs_tol=1e-6)
        assert math.isclose(out.k[5], 320.0, abs_tol=1e-6)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
