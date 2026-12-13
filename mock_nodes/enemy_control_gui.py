#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""敌机控制台

一个窗口完成敌机的全部操作与评测：

  1. 生成 / 删除：把 red_target_uav 放进正在运行的 Gazebo 世界（或删掉）
  2. 位姿显示：实时显示敌机世界坐标、速度、数据新鲜度
  3. 起飞 / 悬停 / 降落：垂直爬升到目标高度、原地悬停、降回地面
  4. 随机漫游：在矩形区域内随机选点飞行，到点短暂悬停
  5. 圆盘旋：绕指定圆心做切向巡航（融合自 driver 的 --pattern circle）
  6. 脱靶量评测：订阅我方 /<drone>/state，按**航迹线段**求最小脱靶量并判定命中
  7. 发布位姿：把敌机位姿发到 /planning/target_pose（冒充规划模块，供中枢 ATTACK 使用）

为什么命中要靠几何判定而不是碰撞：
  靶机模型 red_target_uav 里没有任何 <collision>（注释写明"无碰撞，确保 5.5~8.5m
  立体缠斗安全"），撞上去会直接穿过去，物理引擎不产生接触事件。只能按距离判定。

为什么脱靶量用"点到线段距离"而不是采样点：
  /<drone>/state 只有 20Hz，攻击末段速度可达 10~23 m/s，相邻两帧相隔 0.5~1.2 米。
  若只比较采样点，真实最近点很可能落在两帧之间，测出的脱靶量会偏大且不稳定。

坐标系说明：
  中枢/桥接输出的 ENU 是**相对出生点**的，而 Gazebo pose/info 是**世界坐标**。
  x500 出生在 (0, 0, 0.5)，故世界 z = 桥接 z + 0.5，用 --drone-spawn-z 校正。

依赖：gz.transport13 / gz.msgs10（主机环境可用，**不要放进 P5 容器**，那边 protobuf 7.x）。

用法：
  python3 enemy_control_gui.py
  python3 enemy_control_gui.py --world default --enemy-model omnicopter
  python3 enemy_control_gui.py --enemy-model px4vision    # 换外形，动力学不变
"""

import argparse
import json
import math
import os
import random
import re
import subprocess
import threading
import time

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import String

from gz.transport13 import Node as GzNode
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.twist_pb2 import Twist
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.boolean_pb2 import Boolean


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _point_segment_distance(p, a, b):
    """点 p 到线段 ab 的最短距离（三维）。"""
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    apx, apy, apz = p[0] - a[0], p[1] - a[1], p[2] - a[2]
    l2 = abx * abx + aby * aby + abz * abz
    if l2 < 1e-9:
        return math.dist(p, a)
    t = (apx * abx + apy * aby + apz * abz) / l2
    t = max(0.0, min(1.0, t))
    q = (a[0] + t * abx, a[1] + t * aby, a[2] + t * abz)
    return math.dist(p, q)


class EnemyBackend:
    """敌机的全部非界面逻辑：Gazebo 读位姿/发速度/生成删除 + ROS 脱靶量统计。"""

    MODE_IDLE = "idle"        # 地面或悬停保持（零速度）
    MODE_TAKEOFF = "takeoff"
    MODE_HOVER = "hover"
    MODE_RANDOM = "random"
    MODE_CIRCLE = "circle"
    MODE_LAND = "land"

    def __init__(self, world, model, drone, log, seed=None,
                 hit_radius=0.5, drone_spawn_z=0.5, plan_topic="/planning/target_pose",
                 enemy_model="px4vision"):
        self.world = world
        self.model = model                 # 生成到世界里的实体名（用于 cmd_vel / pose）
        self.enemy_model = enemy_model     # 实体用哪个模型的外形（model:// 下的名字）
        self.drone = drone
        self._log = log
        self.hit_radius = float(hit_radius)
        self.drone_spawn_z = float(drone_spawn_z)
        self.plan_topic = plan_topic

        self.lock = threading.Lock()
        # 停止标志必须在启动任何线程之前创建：_spin_ros 会读它
        self._stop = threading.Event()
        self.pose = None            # (x, y, z) 世界坐标
        self.vel = (0.0, 0.0, 0.0)
        self.pose_time = 0.0

        # 脱靶量统计（点到线段距离，20Hz 位姿也能还原真实最近点）
        self.drone_pos = None       # 我方世界坐标（已做出生点校正）
        self.prev_drone = None
        self.min_dist = float("inf")
        self.hit = False
        self.hit_time = None
        self.odom_count = 0
        self._start_time = time.time()

        self.mode = self.MODE_IDLE
        self.alt = 8.0
        self.speed = 2.0
        self.roam_x = 20.0
        self.roam_y = 12.0
        self.center_x = 0.0
        self.center_y = 0.0
        self.circle_radius = 10.0
        self.dwell = 1.5
        self.wp_tolerance = 0.8

        self._wp = None
        self._reach_t = 0.0
        self._hover_pt = None
        self._rng = random.Random(seed)
        self.spawned_by_us = False   # 关窗时只删自己生成的，不动世界里自带的敌机

        # ---------------- Gazebo 侧 ----------------
        self.gz = GzNode()
        pose_topic = f"/world/{world}/pose/info"
        if self.gz.subscribe(Pose_V, pose_topic, self._pose_cb):
            self._log("info", f"已订阅 Gazebo 真值：{pose_topic}")
        else:
            self._log("err", f"订阅失败：{pose_topic}（Gazebo 没启动？）")

        self.cmd_topic = f"/model/{model}/cmd_vel"
        self.pub_cmd = self.gz.advertise(self.cmd_topic, Twist)
        self._log("info", f"速度指令话题：{self.cmd_topic}")

        # ---------------- ROS 侧 ----------------
        self.ros = None
        self.pub_plan = None
        self.publish_enabled = True      # 与 driver 一致：默认就发
        if rclpy.ok():
            self.ros = rclpy.create_node("enemy_control_gui")
            self.pub_plan = self.ros.create_publisher(String, plan_topic, 10)
            self.ros.create_subscription(Odometry, f"/{drone}/state", self._state_cb, 10)
            self._ros_thread = threading.Thread(target=self._spin_ros, daemon=True)
            self._ros_thread.start()
            self._log("info", f"ROS 就绪：订阅 /{drone}/state，发布 {plan_topic}")
        else:
            self._ros_thread = None
            self._log("err", "ROS 未初始化，脱靶量统计与位姿发布不可用")

        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    # ---------------- Gazebo 回调 ----------------
    def _pose_cb(self, msg):
        for p in msg.pose:
            if p.name == self.model:
                now = time.time()
                pos = (p.position.x, p.position.y, p.position.z)
                with self.lock:
                    # pose/info 里没有速度字段，用相邻两帧位置差分估一个显示值
                    if self.pose is not None:
                        dt = now - self.pose_time
                        if dt > 1e-3:
                            self.vel = ((pos[0] - self.pose[0]) / dt,
                                        (pos[1] - self.pose[1]) / dt,
                                        (pos[2] - self.pose[2]) / dt)
                    self.pose = pos
                    self.pose_time = now
                return

    # ---------------- ROS 回调 ----------------
    def _spin_ros(self):
        """用 spin_once 轮询而不是 spin()：关闭时可以干净退出，不会抛外部 shutdown 异常。"""
        while not self._stop.is_set() and rclpy.ok():
            try:
                rclpy.spin_once(self.ros, timeout_sec=0.1)
            except Exception:      # noqa: BLE001
                break

    def _state_cb(self, msg):
        """我方位姿（20Hz）：在这里做线段法脱靶量统计，比定时器采样准得多。"""
        pos = msg.pose.pose.position
        cur = (pos.x, pos.y, pos.z + self.drone_spawn_z)

        with self.lock:
            prev = self.prev_drone
            self.prev_drone = cur
            self.drone_pos = cur
            self.odom_count += 1
            tgt = self.pose
            if tgt is None:
                return
            d = (_point_segment_distance(tgt, prev, cur)
                 if prev is not None else math.dist(tgt, cur))
            if d < self.min_dist:
                self.min_dist = d
            first_hit = (not self.hit) and d <= self.hit_radius
            if first_hit:
                self.hit = True
                self.hit_time = time.time() - self._start_time

        if first_hit:
            self._log("hit", f"★ 命中！最近距离 {d:.3f}m <= {self.hit_radius:.2f}m，"
                             f"用时 {self.hit_time:.1f}s")

    # ---------------- 状态查询 ----------------
    def has_pose(self, stale_after=2.0):
        with self.lock:
            return self.pose is not None and (time.time() - self.pose_time) < stale_after

    def snapshot(self):
        with self.lock:
            return self.pose, self.vel, self.pose_time, self.mode

    def stats(self):
        with self.lock:
            return self.min_dist, self.hit, self.hit_time, self.odom_count

    def reset_stats(self):
        with self.lock:
            self.min_dist = float("inf")
            self.hit = False
            self.hit_time = None
            self.prev_drone = None
            self._start_time = time.time()
        self._log("info", "脱靶量统计已复位")

    # ---------------- 生成 / 删除 ----------------
    def list_worlds(self):
        """列出当前真正在跑的 Gazebo 世界名。

        注意：`gz service --list` 里只有 create/control 这类**服务**，
        pose/info 是话题不在其中，所以必须按 `/world/<name>/create` 精确匹配。
        """
        try:
            out = subprocess.run(["gz", "service", "--list"], capture_output=True,
                                 text=True, timeout=8).stdout
        except Exception:      # noqa: BLE001
            return []
        worlds = set()
        for line in (out or "").splitlines():
            m = re.fullmatch(r"/world/([^/]+)/create", line.strip())
            if m:
                worlds.add(m.group(1))
        return sorted(worlds)

    def _model_dirs(self):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return [
            os.path.join(repo, "src", "flight_ctrl_pkg", "sim", "models"),
            os.path.join(repo, "install", "flight_ctrl_pkg", "share",
                         "flight_ctrl_pkg", "sim", "models"),
        ]

    def _models_roots(self):
        """搜索 model:// 的根目录：PX4 自带模型 + 桥接包 sim/models。"""
        roots = []
        px4 = os.environ.get("PX4_DIR") or os.path.join(
            os.path.expanduser("~"), "PX4-Autopilot")
        roots.append(os.path.join(px4, "Tools", "simulation", "gz", "models"))
        roots.extend(self._model_dirs())
        return [r for r in roots if os.path.isdir(r)]

    def _build_enemy_sdf(self):
        """把任意多旋翼模型改造成"不参与物理"的靶机。

        改三项，保证动力学行为与 red_target_uav 完全一致：
          1. 删掉所有 <collision> —— 不产生接触力（撞上去穿过）
          2. 所有 <link> 的 <gravity> 置 false —— 不自由落体，靠速度指令保持
          3. 剥离 MulticopterMotorModel / LiftDrag / MotorFailure 等需要 PX4 的插件，
             换成 VelocityControl（纯运动学驱动）
        另外把 model:// 改写成绝对 file://，不依赖 Gazebo 启动时的资源路径。
        """
        import xml.etree.ElementTree as ET

        path = root_dir = None
        for root in self._models_roots():
            p = os.path.join(root, self.enemy_model, "model.sdf")
            if os.path.isfile(p):
                path, root_dir = p, root
                break
        if path is None:
            return None, f"找不到模型 {self.enemy_model}/model.sdf（搜索目录：{self._models_roots()}）"

        try:
            tree = ET.parse(path)
        except Exception as exc:      # noqa: BLE001
            return None, f"解析 {path} 失败：{exc}"
        r = tree.getroot()
        top = r.find("model")
        if top is None:
            return None, f"{path} 里没有 <model>"

        n_col = 0
        n_plug = 0
        for link in r.iter("link"):
            for ch in list(link):
                if ch.tag == "collision":
                    link.remove(ch)
                    n_col += 1
            g = link.find("gravity")
            if g is None:
                g = ET.SubElement(link, "gravity")
            g.text = "false"

        for model in r.iter("model"):
            for ch in list(model):
                if ch.tag == "plugin":
                    tag = (ch.get("name", "") + " " + ch.get("filename", ""))
                    if ("MulticopterMotorModel" in tag or "MotorFailure" in tag
                            or "LiftDrag" in tag):
                        model.remove(ch)
                        n_plug += 1

        plug = ET.SubElement(top, "plugin")
        plug.set("filename", "gz-sim-velocity-control-system")
        plug.set("name", "gz::sim::systems::VelocityControl")

        xml = ET.tostring(r, encoding="unicode")
        xml = xml.replace("model://", "file://" + root_dir + "/")
        note = (f"模型 {self.enemy_model} 已改造：去碰撞体 {n_col} 个、"
                f"去飞控插件 {n_plug} 个、重力全关 —— 不产生接触力，"
                f"运动学行为与 red_target_uav 一致")
        return xml, note

    def _send_create(self, x, y, z, sdf_filename=None, sdf=None):
        req = EntityFactory()
        if sdf_filename:
            req.sdf_filename = sdf_filename
        if sdf:
            req.sdf = sdf
        req.name = self.model
        req.allow_renaming = False
        req.pose.position.x = float(x)
        req.pose.position.y = float(y)
        req.pose.position.z = float(z)
        try:
            ok, rep = self.gz.request(
                f"/world/{self.world}/create", req, EntityFactory, Boolean, 5000)
            # 注意：返回值和模型是否真的出现没有必然关系，调用方必须自己验证
            return bool(ok and rep.data)
        except Exception as exc:      # noqa: BLE001
            self._log("err", f"create 调用异常：{exc}")
            return False

    def _wait_pose(self, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.has_pose():
                return True
            time.sleep(0.1)
        return False

    def spawn(self, x, y, z, wait=4.0):
        """生成敌机。

        一律使用**改造后的内联 SDF**：直接 `model://<enemy_model>` 会加载原模型
        ——带碰撞体、带 MulticopterMotorModel、受重力——那会改变物理行为，
        可能与我方无人机产生接触力。改造后它与 red_target_uav 完全等价：
        无碰撞、无重力、纯速度驱动。

        另外两个坑：
          - 世界名填错 -> create 服务不存在，请求直接失败；
          - create 的返回值不可信 -> 一律以"位姿是否出现"判定成败。
        """
        if self.has_pose():
            return False, f"{self.model} 已经在了，无需重复生成"

        worlds = self.list_worlds()
        if worlds and self.world not in worlds:
            if len(worlds) == 1:
                self._log("info", f"世界名 {self.world} 不存在，自动改用 {worlds[0]}")
                self.set_world(worlds[0])
            else:
                return False, f"世界 {self.world} 不存在；当前在跑：{', '.join(worlds)}"

        inline, note = self._build_enemy_sdf()
        if inline is None:
            return False, note
        self._log("info", note)
        self._log("info", f"生成敌机 @ ({x:.1f}, {y:.1f}, {z:.1f})，世界 {self.world}")

        # 清掉可能残留的同名实体，避免名字冲突
        try:
            rem = Entity()
            rem.name = self.model
            self.gz.request(f"/world/{self.world}/remove", rem, Entity, Boolean, 3000)
        except Exception:      # noqa: BLE001
            pass

        self._send_create(x, y, z, sdf=inline)
        if self._wait_pose(wait):
            self.spawned_by_us = True
            self._log("info", f"已生成敌机 {self.model} @ ({x:.1f}, {y:.1f}, {z:.1f})"
                              f"（外形 {self.enemy_model}）")
            return True, "生成成功"
        return False, (f"生成失败：{self.enemy_model} 的 create 请求已发出，"
                       f"但世界里没有出现模型")

    def remove(self):
        req = Entity()
        req.name = self.model
        try:
            ok, rep = self.gz.request(
                f"/world/{self.world}/remove", req, Entity, Boolean, 3000)
        except Exception as exc:      # noqa: BLE001
            return False, f"调用 remove 服务异常：{exc}"
        if ok and rep.data:
            self.mode = self.MODE_IDLE
            self._log("info", f"已删除敌机 {self.model}")
            return True, "删除成功"
        return False, "删除失败（模型名不对，或它已经不存在）"

    # ---------------- 参数设置 ----------------
    def set_alt(self, alt):
        self.alt = float(alt)

    def set_speed(self, spd):
        self.speed = float(spd)

    def set_area(self, cx, cy, rx, ry):
        self.center_x, self.center_y = float(cx), float(cy)
        self.roam_x, self.roam_y = float(rx), float(ry)

    def set_circle(self, cx, cy, radius):
        self.center_x, self.center_y = float(cx), float(cy)
        self.circle_radius = max(1.0, float(radius))

    def set_hit_radius(self, r):
        self.hit_radius = max(0.05, float(r))

    # ---------------- 模式控制 ----------------
    def takeoff(self):
        with self.lock:
            p = self.pose
        if p is None:
            return False, "还没有收到敌机位姿"
        self._hover_pt = (p[0], p[1], self.alt)
        self.mode = self.MODE_TAKEOFF
        self._log("info", f"起飞 → 目标高度 {self.alt:.1f} m")
        return True, "起飞中"

    def hover(self):
        with self.lock:
            p = self.pose
        if p is None:
            return False, "还没有收到敌机位姿"
        self._hover_pt = (p[0], p[1], p[2])
        self.mode = self.MODE_HOVER
        self._log("info", "悬停")
        return True, "悬停"

    def land(self):
        self.mode = self.MODE_LAND
        self._log("info", "降落")
        return True, "降落中"

    def random_on(self):
        with self.lock:
            p = self.pose
        if p is None:
            return False, "还没有收到敌机位姿"
        self._wp = None
        self._reach_t = 0.0
        self.mode = self.MODE_RANDOM
        self._log("info", "开始随机漫游")
        return True, "随机漫游中"

    def circle_on(self):
        with self.lock:
            p = self.pose
        if p is None:
            return False, "还没有收到敌机位姿"
        self.mode = self.MODE_CIRCLE
        self._log("info", f"开始圆盘旋：圆心 ({self.center_x:.1f}, {self.center_y:.1f})，"
                          f"半径 {self.circle_radius:.1f} m")
        return True, "圆盘旋中"

    def stop_motion(self):
        self.hover()
        return True, "已停止"

    # ---------------- 控制循环（10Hz） ----------------
    def _loop(self):
        period = 0.1
        while not self._stop.is_set():
            t0 = time.time()
            try:
                tw = self._compute_twist()
                if tw is not None:
                    self.pub_cmd.publish(tw)
                self._publish_plan()
            except Exception as exc:      # noqa: BLE001
                self._log("err", f"控制循环异常：{exc}")
            dt = period - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)

    def _compute_twist(self):
        with self.lock:
            p = self.pose
        if p is None:
            return None
        x, y, z = p
        tw = Twist()

        if self.mode == self.MODE_TAKEOFF:
            tw.linear.z = _clamp((self.alt - z) * 0.8, -1.0, 1.5)
            if abs(self.alt - z) < 0.35:
                self.mode = self.MODE_HOVER
                self._hover_pt = (x, y, z)
                self._log("info", f"已到达 {z:.1f} m，转悬停")

        elif self.mode == self.MODE_HOVER:
            hx, hy, hz = self._hover_pt or (x, y, z)
            tw.linear.x = _clamp((hx - x) * 0.6, -self.speed, self.speed)
            tw.linear.y = _clamp((hy - y) * 0.6, -self.speed, self.speed)
            tw.linear.z = _clamp((hz - z) * 0.8, -1.5, 1.5)

        elif self.mode == self.MODE_RANDOM:
            tw.linear.x, tw.linear.y = self._random_velocity(x, y)
            tw.linear.z = _clamp((self.alt - z) * 0.8, -1.5, 1.5)

        elif self.mode == self.MODE_CIRCLE:
            tw.linear.x, tw.linear.y = self._circle_velocity(x, y)
            tw.linear.z = _clamp((self.alt - z) * 0.8, -1.5, 1.5)

        elif self.mode == self.MODE_LAND:
            tw.linear.z = _clamp((0.25 - z) * 0.8, -1.5, 1.5)
            if z < 0.5:
                self.mode = self.MODE_IDLE
                self._log("info", "已落地")

        return tw

    def _random_velocity(self, x, y):
        now = time.time()
        if self._wp is None:
            self._wp = (
                self._rng.uniform(self.center_x - self.roam_x, self.center_x + self.roam_x),
                self._rng.uniform(self.center_y - self.roam_y, self.center_y + self.roam_y),
            )
            self._reach_t = 0.0
            self._log("info", f"新航点 ({self._wp[0]:.1f}, {self._wp[1]:.1f})")

        ex, ey = self._wp[0] - x, self._wp[1] - y
        if math.hypot(ex, ey) < self.wp_tolerance:
            if self._reach_t == 0.0:
                self._reach_t = now
                self._log("info", f"到达航点，悬停 {self.dwell:.1f}s")
            if now - self._reach_t >= self.dwell:
                self._wp = None
                self._reach_t = 0.0
            return 0.0, 0.0

        return (_clamp(ex * 0.8, -self.speed, self.speed),
                _clamp(ey * 0.8, -self.speed, self.speed))

    def _circle_velocity(self, x, y):
        """绕圆心逆时针切向巡航，并做轻微径向修正以维持半径。"""
        rx, ry = x - self.center_x, y - self.center_y
        r = math.hypot(rx, ry)
        if r < 1e-6:
            return self.speed, 0.0
        ux, uy = rx / r, ry / r
        vx = -uy * self.speed + ux * (self.circle_radius - r) * 0.5
        vy = ux * self.speed + uy * (self.circle_radius - r) * 0.5
        mag = math.hypot(vx, vy)
        if mag > self.speed and mag > 1e-9:
            vx *= self.speed / mag
            vy *= self.speed / mag
        return vx, vy

    # ---------------- 发布位姿到 /planning/target_pose ----------------
    def _publish_plan(self):
        if not self.publish_enabled or self.pub_plan is None:
            return
        with self.lock:
            p = self.pose
        if p is None:
            return
        msg = String()
        msg.data = json.dumps({
            "drone_id": self.drone,
            "stamp": self.ros.get_clock().now().nanoseconds / 1e9,   # 必须刷新，否则被保鲜期丢弃
            "x": round(p[0], 3),
            "y": round(p[1], 3),
            "z": round(p[2], 3),
            "action": "ATTACK",
        })
        self.pub_plan.publish(msg)

    def set_world(self, world):
        """切换世界：重新订阅该世界的 pose/info（Gazebo 的 create 服务也随 self.world 变）。"""
        world = str(world).strip().strip("/")
        if not world or world == self.world:
            return
        self.world = world
        try:
            self.gz.subscribe(Pose_V, f"/world/{world}/pose/info", self._pose_cb)
            self._log("info", f"已切换到世界 {world}（重新订阅 pose/info）")
        except Exception as exc:      # noqa: BLE001
            self._log("err", f"切换世界失败：{exc}")

    def stop(self):
        self._stop.set()

    def stop_vehicle(self, times=3, gap=0.05):
        """把速度指令清零并多pub几次。

        Gazebo 的 VelocityControl 插件会**保持最后一帧速度**：发布者消失后它照旧飞。
        所以关窗/退出前必须显式发零速，否则敌机会一直飞下去。
        """
        for _ in range(max(1, times)):
            try:
                self.pub_cmd.publish(Twist())
            except Exception:      # noqa: BLE001
                break
            time.sleep(gap)

    def shutdown(self):
        """有序关闭：先停飞机、再停线程并 join、最后销毁 ROS 节点。"""
        self.stop()
        self.stop_vehicle()
        for th in (getattr(self, "_th", None), getattr(self, "_ros_thread", None)):
            if th is not None and th.is_alive():
                th.join(timeout=1.0)
        try:
            if self.ros is not None:
                self.ros.destroy_node()
        except Exception:      # noqa: BLE001
            pass
        self.ros = None
        self.pub_plan = None


class EnemyGUI:
    BG = "#2b2b2b"
    FG = "#dddddd"
    LOG_BG = "#1a1a1a"
    ACCENT = "#a0e0a0"
    DANGER = "#f41b1b"
    HIT_COLOR = "#ff5050"

    def __init__(self, root, args):
        import tkinter as tk
        from tkinter import scrolledtext
        self.tk = tk
        self.scrolledtext = scrolledtext
        self.root = root
        self.args = args

        # 日志队列必须先于 backend 创建：backend 构造期间就会写日志
        self._q = []
        self._lock = threading.Lock()
        self.backend = EnemyBackend(
            args.world, args.model, args.drone,
            lambda k, m: self._emit(k, m),
            seed=args.seed, hit_radius=args.hit_radius,
            drone_spawn_z=args.drone_spawn_z,
            enemy_model=args.enemy_model)

        root.title("敌机控制台 — 生成 / 位姿 / 起飞 / 降落 / 漫游 / 脱靶量")
        root.geometry("1240x760")
        root.configure(bg=self.BG)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._build()
        self.root.after(100, self._drain)
        self.root.after(200, self._refresh)

    # ---------- 线程 → UI ----------
    def _emit(self, kind, msg):
        with self._lock:
            self._q.append((kind, msg))

    def _drain(self):
        with self._lock:
            items, self._q = self._q, []
        for kind, msg in items:
            self._log_line(kind, msg)
        self.root.after(100, self._drain)

    def _log_line(self, kind, msg):
        tag = {"info": "", "err": "ERR ", "ok": "OK  ", "hit": "HIT "}.get(kind, "")
        self.txt_log.configure(state="normal")
        self.txt_log.insert("end", f"[{time.strftime('%H:%M:%S')}] {tag}{msg}\n")
        self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

    # ---------- 界面 ----------
    def _build(self):
        tk = self.tk
        fbtn = ("WenQuanYi Micro Hei", 10, "bold")
        fmono = ("Consolas", 9)
        fbig = ("Consolas", 12, "bold")

        top = tk.Frame(self.root, bg=self.BG)
        top.pack(side="top", fill="x", padx=10, pady=8)

        tk.Label(top, text="世界名", fg=self.FG, bg=self.BG).pack(side="left")
        self.var_world = tk.StringVar(value=self.args.world)
        tk.Entry(top, textvariable=self.var_world, width=20, font=fmono).pack(side="left", padx=(4, 12))

        tk.Label(top, text="模型名", fg=self.FG, bg=self.BG).pack(side="left")
        self.var_model = tk.StringVar(value=self.args.model)
        tk.Entry(top, textvariable=self.var_model, width=18, font=fmono).pack(side="left", padx=(4, 12))

        tk.Button(top, text="检测仿真", width=10, bg="#4a4a4a", fg="white",
                  relief="flat", font=fbtn, command=self.on_check).pack(side="left", padx=4)
        tk.Button(top, text="清空日志", width=10, bg="#4a4a4a", fg="white",
                  relief="flat", font=fbtn, command=self.on_clear).pack(side="left", padx=4)

        self.lbl_status = tk.Label(top, text="就绪", fg="#87ceeb", bg=self.BG,
                                   font=("WenQuanYi Micro Hei", 10))
        self.lbl_status.pack(side="right", padx=8)

        mid = tk.Frame(self.root, bg=self.BG)
        mid.pack(side="top", fill="x", padx=10)
        for i in range(3):
            mid.grid_columnconfigure(i, weight=1, uniform="m")

        # ① 生成 / 删除
        f1 = tk.LabelFrame(mid, text=" ① 生成 / 删除 ", fg="#87ceeb", bg=self.BG,
                           font=("WenQuanYi Micro Hei", 10, "bold"))
        f1.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        # 默认生成点 (30, 0, 0)：z=0 表示直接放在地面上，再用「起飞」爬升
        self.var_x, self.var_y, self.var_z = (
            tk.StringVar(value="30"), tk.StringVar(value="0"), tk.StringVar(value="0"))
        for label, var in (("x", self.var_x), ("y", self.var_y), ("z", self.var_z)):
            row = tk.Frame(f1, bg=self.BG)
            row.pack(fill="x", padx=8, pady=3)
            tk.Label(row, text=label, width=3, fg=self.FG, bg=self.BG).pack(side="left")
            tk.Entry(row, textvariable=var, width=12, font=fmono).pack(side="left")

        row = tk.Frame(f1, bg=self.BG)
        row.pack(fill="x", padx=8, pady=8)
        tk.Button(row, text="生成敌机", width=10, bg=self.ACCENT, relief="flat",
                  font=fbtn, command=self.on_spawn).pack(side="left", padx=(0, 6))
        tk.Button(row, text="删除敌机", width=10, bg=self.DANGER, fg="white",
                  relief="flat", font=fbtn, command=self.on_remove).pack(side="left")

        # ② 位姿 + 脱靶量
        f2 = tk.LabelFrame(mid, text=" ② 位姿 / 脱靶量 ", fg="#87ceeb", bg=self.BG,
                           font=("WenQuanYi Micro Hei", 10, "bold"))
        f2.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)

        self.lbl_pose = {}
        for key, cap in (("x", "X"), ("y", "Y"), ("z", "Z"), ("v", "速度")):
            row = tk.Frame(f2, bg=self.BG)
            row.pack(fill="x", padx=8, pady=1)
            tk.Label(row, text=f"{cap:>4}", width=5, fg="#888888", bg=self.BG,
                     font=fmono).pack(side="left")
            lb = tk.Label(row, text="--", fg=self.FG, bg=self.BG, font=fbig)
            lb.pack(side="left")
            self.lbl_pose[key] = lb

        row = tk.Frame(f2, bg=self.BG)
        row.pack(fill="x", padx=8, pady=(4, 1))
        tk.Label(row, text="数据", width=5, fg="#888888", bg=self.BG,
                 font=fmono).pack(side="left")
        self.lbl_fresh = tk.Label(row, text="--", fg="#87ceeb", bg=self.BG, font=fmono)
        self.lbl_fresh.pack(side="left")

        row = tk.Frame(f2, bg=self.BG)
        row.pack(fill="x", padx=8, pady=1)
        tk.Label(row, text="脱靶", width=5, fg="#888888", bg=self.BG,
                 font=fmono).pack(side="left")
        self.lbl_miss = tk.Label(row, text="--", fg=self.FG, bg=self.BG, font=fbig)
        self.lbl_miss.pack(side="left")

        row = tk.Frame(f2, bg=self.BG)
        row.pack(fill="x", padx=8, pady=(1, 4))
        tk.Label(row, text="命中", width=5, fg="#888888", bg=self.BG,
                 font=fmono).pack(side="left")
        self.lbl_hit = tk.Label(row, text="否", fg=self.FG, bg=self.BG, font=fbig)
        self.lbl_hit.pack(side="left")

        row = tk.Frame(f2, bg=self.BG)
        row.pack(fill="x", padx=8, pady=(2, 4))
        tk.Label(row, text="目标机", fg=self.FG, bg=self.BG).pack(side="left")
        self.var_drone = tk.StringVar(value=self.args.drone)
        tk.Entry(row, textvariable=self.var_drone, width=9, font=fmono).pack(side="left", padx=(2, 8))
        tk.Label(row, text="命中半径", fg=self.FG, bg=self.BG).pack(side="left")
        self.var_hit_radius = tk.StringVar(value=f"{self.args.hit_radius:g}")
        tk.Entry(row, textvariable=self.var_hit_radius, width=6, font=fmono).pack(side="left", padx=2)

        row = tk.Frame(f2, bg=self.BG)
        row.pack(fill="x", padx=8, pady=(2, 2))
        tk.Button(row, text="复位统计", width=10, bg="#4a4a4a", fg="white",
                  relief="flat", font=fbtn, command=self.on_reset_stats).pack(side="left", padx=(0, 8))
        self.var_publish = tk.BooleanVar(value=True)
        tk.Checkbutton(row, text="发布位姿", variable=self.var_publish,
                       bg=self.BG, fg=self.FG, selectcolor="#4a4a4a",
                       activebackground=self.BG, activeforeground="#ffffff",
                       font=("WenQuanYi Micro Hei", 9),
                       command=self.on_toggle_publish).pack(side="left")

        # ③ 运动控制
        f3 = tk.LabelFrame(mid, text=" ③ 运动控制 ", fg="#87ceeb", bg=self.BG,
                           font=("WenQuanYi Micro Hei", 10, "bold"))
        f3.grid(row=0, column=2, sticky="nsew", padx=4, pady=4)

        row = tk.Frame(f3, bg=self.BG)
        row.pack(fill="x", padx=8, pady=3)
        tk.Label(row, text="高度", width=5, fg=self.FG, bg=self.BG).pack(side="left")
        self.var_alt = tk.StringVar(value="8.0")
        tk.Entry(row, textvariable=self.var_alt, width=7, font=fmono).pack(side="left", padx=(0, 8))
        tk.Label(row, text="速度", width=5, fg=self.FG, bg=self.BG).pack(side="left")
        self.var_speed = tk.StringVar(value="2.0")
        tk.Entry(row, textvariable=self.var_speed, width=7, font=fmono).pack(side="left")

        row = tk.Frame(f3, bg=self.BG)
        row.pack(fill="x", padx=8, pady=3)
        tk.Label(row, text="漫游", width=5, fg=self.FG, bg=self.BG).pack(side="left")
        self.var_rx = tk.StringVar(value="20")
        self.var_ry = tk.StringVar(value="12")
        tk.Label(row, text="X±", fg="#888888", bg=self.BG).pack(side="left")
        tk.Entry(row, textvariable=self.var_rx, width=5, font=fmono).pack(side="left", padx=(2, 6))
        tk.Label(row, text="Y±", fg="#888888", bg=self.BG).pack(side="left")
        tk.Entry(row, textvariable=self.var_ry, width=5, font=fmono).pack(side="left", padx=2)

        row = tk.Frame(f3, bg=self.BG)
        row.pack(fill="x", padx=8, pady=3)
        tk.Label(row, text="盘旋", width=5, fg=self.FG, bg=self.BG).pack(side="left")
        self.var_radius = tk.StringVar(value="10")
        tk.Label(row, text="半径", fg="#888888", bg=self.BG).pack(side="left")
        tk.Entry(row, textvariable=self.var_radius, width=6, font=fmono).pack(side="left", padx=(2, 2))

        row = tk.Frame(f3, bg=self.BG)
        row.pack(fill="x", padx=8, pady=(10, 4))
        tk.Button(row, text="起飞", width=7, bg=self.ACCENT, relief="flat",
                  font=fbtn, command=self.on_takeoff).pack(side="left", padx=(0, 5))
        tk.Button(row, text="悬停", width=7, bg="#4a4a4a", fg="white", relief="flat",
                  font=fbtn, command=self.on_hover).pack(side="left", padx=(0, 5))
        tk.Button(row, text="降落", width=7, bg="#c08030", relief="flat",
                  font=fbtn, command=self.on_land).pack(side="left")

        row = tk.Frame(f3, bg=self.BG)
        row.pack(fill="x", padx=8, pady=(8, 8))
        self.btn_random = tk.Button(row, text="随机漫游", width=11, bg="#4a7ab5", fg="white",
                                    relief="flat", font=fbtn, command=self.on_random_toggle)
        self.btn_random.pack(side="left", padx=(0, 5))
        self.btn_circle = tk.Button(row, text="圆盘旋", width=11, bg="#4a7ab5", fg="white",
                                    relief="flat", font=fbtn, command=self.on_circle_toggle)
        self.btn_circle.pack(side="left")
        self._random_on = False
        self._circle_on = False

        # 日志
        ff = tk.LabelFrame(self.root, text=" 日志 ", fg="#87ceeb", bg=self.BG,
                           font=("WenQuanYi Micro Hei", 10, "bold"))
        ff.pack(side="top", fill="both", expand=True, padx=10, pady=(4, 10))
        self.txt_log = self.scrolledtext.ScrolledText(ff, bg=self.LOG_BG, fg="#d4d4d4",
                                                      font=fmono, state="disabled", wrap="none")
        self.txt_log.pack(fill="both", expand=True, padx=3, pady=3)

    # ---------- 刷新 ----------
    def _refresh(self):
        pose, vel, t, mode = self.backend.snapshot()
        if pose is None:
            for k in ("x", "y", "z", "v"):
                self.lbl_pose[k].configure(text="--")
            self.lbl_fresh.configure(text="无数据", fg="#c08030")
        else:
            self.lbl_pose["x"].configure(text=f"{pose[0]:7.2f} m")
            self.lbl_pose["y"].configure(text=f"{pose[1]:7.2f} m")
            self.lbl_pose["z"].configure(text=f"{pose[2]:7.2f} m")
            v = math.sqrt(vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2)
            self.lbl_pose["v"].configure(text=f"{v:7.2f} m/s")
            age = time.time() - t
            color = "#a0e0a0" if age < 0.5 else ("#c08030" if age < 2.0 else "#f41b1b")
            self.lbl_fresh.configure(text=f"{age:.1f}s 前  [{mode}]", fg=color)

        md, hit, hit_t, n = self.backend.stats()
        if n == 0:
            self.lbl_miss.configure(text="等待我方位姿", fg="#888888")
        else:
            txt = "---" if md == float("inf") else f"{md:.3f} m"
            self.lbl_miss.configure(text=txt, fg=self.FG)
        if hit:
            self.lbl_hit.configure(text=f"★ 是（{hit_t:.1f}s）", fg=self.HIT_COLOR)
        else:
            self.lbl_hit.configure(text="否", fg=self.FG)
        self.root.after(200, self._refresh)

    # ---------- 回调 ----------
    def _num(self, var, default):
        try:
            return float(var.get())
        except ValueError:
            return default

    def on_check(self):
        gz_ok = subprocess.run(["pgrep", "-f", "gz sim"], capture_output=True).returncode == 0
        world = self.var_world.get().strip() or "moving_target_arena"
        worlds = self.backend.list_worlds()
        world_ok = world in worlds

        # 世界名填错时自动纠正（只有一个世界在跑的情况下）
        if not world_ok and len(worlds) == 1 and worlds[0] != world:
            self._log_line("info", f"世界名 {world} 不存在，自动切换为 {worlds[0]}")
            world = worlds[0]
            self.var_world.set(world)
            self.backend.set_world(world)
            world_ok = True

        self._log_line("info", f"Gazebo 进程：{'在跑' if gz_ok else '未发现'}")
        if worlds:
            self._log_line("info", f"检测到的世界：{', '.join(worlds)}")
        self._log_line("info", f"世界 /world/{world}/create：{'存在' if world_ok else '不存在'}")
        self._log_line("info", f"敌机模型：{'已存在' if self.backend.has_pose() else '未检测到'}")
        if gz_ok and world_ok and not self.backend.has_pose():
            self._log_line("info", "提示：若生成失败，多半是 Gazebo 启动时 "
                                   "GZ_SIM_RESOURCE_PATH 没包含 flight_ctrl_pkg/sim/models")
        self._set_status("自检完成" if (gz_ok and world_ok) else "自检有问题")

    def on_spawn(self):
        ok, msg = self.backend.spawn(self._num(self.var_x, 30.0),
                                     self._num(self.var_y, 0.0),
                                     self._num(self.var_z, 0.0))
        self._log_line("ok" if ok else "err", msg)
        self._set_status(msg)

    def on_remove(self):
        ok, msg = self.backend.remove()
        self._log_line("ok" if ok else "err", msg)
        self._set_status(msg)

    def on_takeoff(self):
        self.backend.set_alt(self._num(self.var_alt, 8.0))
        self.backend.set_speed(self._num(self.var_speed, 2.0))
        ok, msg = self.backend.takeoff()
        self._log_line("ok" if ok else "err", msg)
        self._set_status(msg)

    def on_hover(self):
        ok, msg = self.backend.hover()
        self._log_line("ok" if ok else "err", msg)
        self._set_status(msg)

    def on_land(self):
        ok, msg = self.backend.land()
        self._log_line("ok" if ok else "err", msg)
        self._set_status(msg)

    def on_random_toggle(self):
        if not self._random_on:
            if self._circle_on:
                self._circle_on = False
                self.btn_circle.configure(text="圆盘旋", bg="#4a7ab5")
            self.backend.set_area(0.0, 0.0,
                                  self._num(self.var_rx, 20.0),
                                  self._num(self.var_ry, 12.0))
            self.backend.set_alt(self._num(self.var_alt, 8.0))
            self.backend.set_speed(self._num(self.var_speed, 2.0))
            ok, msg = self.backend.random_on()
            if ok:
                self._random_on = True
                self.btn_random.configure(text="停止漫游", bg="#c08030")
        else:
            self.backend.stop_motion()
            self._random_on = False
            self.btn_random.configure(text="随机漫游", bg="#4a7ab5")
            msg = "已停止漫游"
        self._log_line("ok", msg)
        self._set_status(msg)

    def on_circle_toggle(self):
        if not self._circle_on:
            if self._random_on:
                self._random_on = False
                self.btn_random.configure(text="随机漫游", bg="#4a7ab5")
            self.backend.set_circle(0.0, 0.0, self._num(self.var_radius, 10.0))
            self.backend.set_alt(self._num(self.var_alt, 8.0))
            self.backend.set_speed(self._num(self.var_speed, 2.0))
            ok, msg = self.backend.circle_on()
            if ok:
                self._circle_on = True
                self.btn_circle.configure(text="停止盘旋", bg="#c08030")
        else:
            self.backend.stop_motion()
            self._circle_on = False
            self.btn_circle.configure(text="圆盘旋", bg="#4a7ab5")
            msg = "已停止盘旋"
        self._log_line("ok", msg)
        self._set_status(msg)

    def on_reset_stats(self):
        self.backend.set_hit_radius(self._num(self.var_hit_radius, 0.5))
        self.backend.reset_stats()
        self._log_line("info", f"命中半径已设为 {self.backend.hit_radius:.2f} m")
        self._set_status("统计已复位")

    def on_toggle_publish(self):
        self.backend.publish_enabled = bool(self.var_publish.get())
        self._log_line("info",
                       "开始发布位姿到 " + self.backend.plan_topic
                       if self.backend.publish_enabled else "已停止发布位姿")

    def on_clear(self):
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        self.txt_log.configure(state="disabled")

    def _set_status(self, text):
        self.lbl_status.configure(text=text)

    def on_close(self):
        if getattr(self, "_closing", False):
            return
        self._closing = True
        try:
            if self.backend.spawned_by_us:
                self.backend.remove()   # 只清理自己生成的，不动世界里自带的敌机
        except Exception:               # noqa: BLE001
            pass
        try:
            self.backend.shutdown()     # 内部会先把速度清零，避免敌机继续飞
        except Exception:               # noqa: BLE001
            pass
        self.root.destroy()


def build_parser():
    ap = argparse.ArgumentParser(description="敌机控制台（生成/位姿/起降/漫游/脱靶量）")
    ap.add_argument("--world", default="moving_target_arena",
                    help="Gazebo 世界名（改装配方用的 arena 世界，含 sensors-system）")
    ap.add_argument("--model", default="red_moving_target", help="敌机在世界里的实体名")
    ap.add_argument("--enemy-model", default="px4vision",
                    help="用哪个四旋翼的外形（PX4 的 model:// 名：px4vision / x500 / omnicopter 等）")
    ap.add_argument("--drone", default="drone_1", help="脱靶量统计与位姿发布所用的我方机 ID")
    ap.add_argument("--hit-radius", type=float, default=0.5, help="命中判定半径（米）")
    ap.add_argument("--drone-spawn-z", type=float, default=0.5,
                    help="我方出生点高度，用于把桥接 ENU 校正到世界坐标（默认 0.5）")
    ap.add_argument("--seed", type=int, default=None, help="随机漫游种子；固定后轨迹可复现")
    return ap


def main():
    args = build_parser().parse_args()

    import signal
    import tkinter as tk

    rclpy.init(args=None)
    root = tk.Tk()
    gui = EnemyGUI(root, args)

    # Ctrl+C / kill 也要走清理流程，否则敌机会保持最后一帧速度继续飞
    def _sig_handler(signum, frame):        # noqa: ARG001
        try:
            root.after_idle(gui.on_close)
        except Exception:                   # noqa: BLE001
            pass

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _sig_handler)
        except Exception:                   # noqa: BLE001
            pass

    try:
        root.mainloop()
    finally:
        try:
            gui.backend.shutdown()
        except Exception:      # noqa: BLE001
            pass
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
