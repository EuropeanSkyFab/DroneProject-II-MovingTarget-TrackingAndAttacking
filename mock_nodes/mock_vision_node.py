#!/usr/bin/env python3
"""假视觉节点：把注入的目标按"接口 A"格式发布给中枢与规划。

话题：
  /vision/target_pose_cov  (PoseWithCovarianceStamped) —— 规划优先订阅
  /vision/target_pose      (PoseStamped)               —— 兼容旧话题（publish_legacy）
  ~/vision_inject          (PoseStamped)               —— 注入目标位置
  ~/vision_inject_cov      (PoseWithCovarianceStamped) —— 注入（可带测距模式标志）

参数：
  target_x / target_y / target_z  初始目标位置（默认 15, 15, 10）
  vx / vy / vz                    匀速运动速度 (m/s)，默认 0（静止）
  mode                            测距模式标志：1.0=地面投影，0.5=尺寸估距
  publish_legacy                  是否同时发旧话题（默认 True）
  rate_hz                         发布频率（默认 10）
  cov_xy / cov_z                  协方差对角元（默认 1.0 / 4.0，需 < max_var）
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped


class MockVisionNode(Node):
    def __init__(self):
        super().__init__('mock_vision_node')
        p = self.get_parameter

        self.declare_parameter('target_x', 15.0)
        self.declare_parameter('target_y', 15.0)
        self.declare_parameter('target_z', 10.0)
        self.declare_parameter('vx', 0.0)
        self.declare_parameter('vy', 0.0)
        self.declare_parameter('vz', 0.0)
        self.declare_parameter('mode', 1.0)
        self.declare_parameter('publish_legacy', True)
        self.declare_parameter('rate_hz', 10.0)
        self.declare_parameter('cov_xy', 1.0)
        self.declare_parameter('cov_z', 4.0)
        self.declare_parameter('cov_topic', '/vision/target_pose_cov')
        self.declare_parameter('legacy_topic', '/vision/target_pose')

        self.x = float(p('target_x').value)
        self.y = float(p('target_y').value)
        self.z = float(p('target_z').value)
        self.vx = float(p('vx').value)
        self.vy = float(p('vy').value)
        self.vz = float(p('vz').value)
        self.mode = float(p('mode').value)
        self.publish_legacy = bool(p('publish_legacy').value)
        self.cov_xy = float(p('cov_xy').value)
        self.cov_z = float(p('cov_z').value)

        # 注入
        self.create_subscription(PoseStamped, '~/vision_inject', self._on_inject, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, '~/vision_inject_cov', self._on_inject_cov, 10)

        # 发布：新话题（协方差）优先 + 旧话题兼容
        self.cov_pub = self.create_publisher(
            PoseWithCovarianceStamped, str(p('cov_topic').value), 10)
        self.legacy_pub = None
        if self.publish_legacy:
            self.legacy_pub = self.create_publisher(
                PoseStamped, str(p('legacy_topic').value), 10)

        rate = max(1.0, float(p('rate_hz').value))
        self._dt = 1.0 / rate
        self.timer = self.create_timer(self._dt, self._tick)
        self.get_logger().info(
            f'假视觉已就绪：目标 ({self.x:.1f}, {self.y:.1f}, {self.z:.1f}) '
            f'v=({self.vx},{self.vy},{self.vz}) mode={self.mode} '
            f'-> {p("cov_topic").value}' +
            (f' + {p("legacy_topic").value}' if self.publish_legacy else ''))

    # ---------------- 注入 ----------------
    def _on_inject(self, msg: PoseStamped):
        self.x = float(msg.pose.position.x)
        self.y = float(msg.pose.position.y)
        self.z = float(msg.pose.position.z)
        self.get_logger().info(f'收到视觉注入: ({self.x:.2f}, {self.y:.2f}, {self.z:.2f})')

    def _on_inject_cov(self, msg: PoseWithCovarianceStamped):
        self.x = float(msg.pose.pose.position.x)
        self.y = float(msg.pose.pose.position.y)
        self.z = float(msg.pose.pose.position.z)
        w = float(msg.pose.pose.orientation.w)
        if w > 0.0:
            self.mode = w
        self.get_logger().info(
            f'收到视觉注入(cov): ({self.x:.2f}, {self.y:.2f}, {self.z:.2f}) mode={self.mode}')

    # ---------------- 发布 ----------------
    def _tick(self):
        self.x += self.vx * self._dt
        self.y += self.vy * self._dt
        self.z += self.vz * self._dt
        stamp = self.get_clock().now().to_msg()

        cov_msg = PoseWithCovarianceStamped()
        cov_msg.header.stamp = stamp
        cov_msg.header.frame_id = 'world'
        cov_msg.pose.pose.position.x = self.x
        cov_msg.pose.pose.position.y = self.y
        cov_msg.pose.pose.position.z = self.z
        cov_msg.pose.pose.orientation.w = self.mode   # 复用为测距模式标志
        cov = [0.0] * 36
        cov[0] = self.cov_xy
        cov[7] = self.cov_xy
        cov[14] = self.cov_z
        cov_msg.pose.covariance = cov
        self.cov_pub.publish(cov_msg)

        if self.legacy_pub is not None:
            legacy = PoseStamped()
            legacy.header.stamp = stamp
            legacy.header.frame_id = 'world'
            legacy.pose.position.x = self.x
            legacy.pose.position.y = self.y
            legacy.pose.position.z = self.z
            legacy.pose.orientation.w = 1.0
            self.legacy_pub.publish(legacy)


def main(args=None):
    rclpy.init(args=args)
    node = MockVisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
