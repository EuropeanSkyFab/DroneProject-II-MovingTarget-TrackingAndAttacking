"""单节点冒烟：假 state/视觉/指令，观察 /planning/target_pose。

场景：TAKEOFF -> TRACK -> ATTACK（目标远离）-> 非法指令 -> RESUME_PATROL（废弃）-> PATROL。
预期：TRACK 发预测点；ATTACK 无解发己方保持点；非法指令与废弃 RESUME_PATROL 被忽略并保持 ATTACK；切 PATROL 后停发。
"""

from __future__ import annotations

import json
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String
from vision_pkg_interfaces.msg import Target, TargetArray

PHASE = [
    (0.30, "TAKEOFF"),
    (0.80, "TRACK"),
    (2.30, "ATTACK"),
    (3.60, "BOGUS"),
    (4.00, "RESUME_PATROL"),
    (4.50, "PATROL"),
]
END_AT = 5.80


class Smoke(Node):
    def __init__(self) -> None:
        super().__init__("p4_smoke")
        self.state_pub = self.create_publisher(Odometry, "/drone_1/state", 10)
        self.vision_pub = self.create_publisher(
            TargetArray, "/vision/targets", 10
        )
        self.cmd_pub = self.create_publisher(String, "/strategy/cmd", 10)
        self.create_subscription(
            String, "/planning/target_pose", self._on_plan, 50
        )
        self.messages: list[tuple[float, float, dict]] = []
        self.start = time.monotonic()
        self.sent: set[int] = set()
        self.create_timer(0.02, self._tick)

    def _now_msg_stamp(self):
        return self.get_clock().now().to_msg()

    def _tick(self) -> None:
        elapsed = time.monotonic() - self.start

        state = Odometry()
        state.header.stamp = self._now_msg_stamp()
        state.header.frame_id = "world"
        state.pose.pose.position.x = 0.0
        state.pose.pose.position.y = 0.0
        state.pose.pose.position.z = 10.0
        self.state_pub.publish(state)

        stamp = self._now_msg_stamp()
        arr = TargetArray()
        arr.header.stamp = stamp
        arr.header.frame_id = "world"
        target = Target()
        target.id = 1
        target.class_id = Target.CLASS_MULTIROTOR
        target.source = Target.SOURCE_HIGH
        target.position.x = 10.0 + 14.0 * elapsed
        target.position.y = 0.0
        target.position.z = 10.0
        target.confidence = 0.95
        cov = [0.0] * 36
        cov[0] = cov[7] = cov[14] = 1.0
        target.covariance = cov
        target.stamp = stamp
        arr.targets.append(target)
        self.vision_pub.publish(arr)

        for index, (at, action) in enumerate(PHASE):
            if elapsed >= at and index not in self.sent:
                self.sent.add(index)
                cmd = String()
                cmd.data = json.dumps(
                    {"drone_id": "drone_1", "action": action}
                )
                self.cmd_pub.publish(cmd)

    def _on_plan(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        self.messages.append((time.monotonic() - self.start, time.time(), data))


def window(msgs, low, high):
    return [(t, w, d) for t, w, d in msgs if low <= t <= high]


def main() -> int:
    rclpy.init()
    node = Smoke()
    end = time.monotonic() + END_AT
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.02)
    node.destroy_node()
    rclpy.shutdown()

    checks: list[tuple[str, bool, str]] = []

    track = window(node.messages, 0.9, 2.2)
    checks.append(
        (
            "TRACK 发受限预测点(own+0.09 @ 50Hz)",
            len(track) >= 10
            and all(d.get("action") == "TRACK" for _, _, d in track)
            and all(abs(float(d.get("x", 0.0)) - 0.09) < 0.03 for _, _, d in track)
            and all(abs(float(d.get("z", 0.0)) - 10.0) < 0.05 for _, _, d in track),
            f"count={len(track)}, sample={track[-1][2] if track else None}",
        )
    )

    attack = window(node.messages, 2.4, 3.5)
    ok_attack = len(attack) >= 5 and all(
        d.get("action") == "ATTACK"
        and abs(float(d.get("x", 999.0))) < 1.0
        and abs(float(d.get("y", 999.0))) < 1.0
        and abs(float(d.get("z", 0.0)) - 10.0) < 0.5
        for _, _, d in attack
    )
    checks.append(
        (
            "ATTACK 无解发己方保持点",
            ok_attack,
            f"count={len(attack)}, sample={attack[-1][2] if attack else None}",
        )
    )

    ignored = window(node.messages, 3.65, 4.40)
    checks.append(
        (
            "非法与废弃 RESUME_PATROL 指令被拒绝且保持 ATTACK",
            len(ignored) >= 5
            and all(d.get("action") == "ATTACK" for _, _, d in ignored),
            f"count={len(ignored)}",
        )
    )

    after_patrol = window(node.messages, 4.65, END_AT)
    checks.append(
        (
            "PATROL 后停发",
            len(after_patrol) == 0,
            f"count={len(after_patrol)}",
        )
    )

    stamps_ok = True
    for t, wall, d in node.messages:
        if abs(float(d.get("stamp", 0.0)) - wall) > 2.0:
            stamps_ok = False
            break
    checks.append(
        (
            "stamp 接近发布时刻",
            stamps_ok,
            f"messages={len(node.messages)}",
        )
    )

    print("=== 单节点冒烟 ===")
    failed = 0
    for name, ok, evidence in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {evidence}")
        failed += 0 if ok else 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
