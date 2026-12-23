# -*- coding: utf-8 -*-
"""
vision_node.py —— 机载视觉节点（第二版）

架构：球面全向光流搜索 + 高精云台外形/敌我识别（双摄两级）。

  全向(omni_0/omni_1) ──光流运动检测──► 候选方位(az/el) ──云台指向──► 高精(camera_high) ──外形识别+敌我IFF+测距──► /vision/targets
        (低分辨率/低帧率)                     (gimbal_setpoint)              (高帧/高分辨率)

接口：
  订阅  /{drone}/omni_0/image_raw + camera_info   全向鱼眼 0（光流）
        /{drone}/omni_1/image_raw + camera_info   全向鱼眼 1（光流）
        /{drone}/camera_high/image_raw + camera_info  高精相机（外形识别）
        /{drone}/state                            Odometry 己方 ENU 位姿（必需，敌我 IFF 依赖）
  发布  /vision/targets                           vision_pkg_interfaces/TargetArray 多目标
        /{drone}/fmu/in/gimbal_setpoint           vision_pkg_interfaces/GimbalSetpoint 云台指向(ENU 视线方位)

时间戳铁律：header.stamp 一律用图像采集原始时间（无戳才 fallback now()）。
坐标系：ENU（东-北-天，Z 向上），frame_id="world"，严禁模块内做 NED 转换。
"""

import math
import threading

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor

from cv_bridge import CvBridge

from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Odometry
from std_msgs.msg import Header

from vision_pkg_interfaces.msg import Target, TargetArray, GimbalSetpoint

from vision_pkg.detector import ShapeClassifier
from vision_pkg.optical_flow import OpticalFlowDetector
from vision_pkg import geo_utils as geo


def _k_to_np(k_list):
    # 保持一维 9 元素，geo_utils 内部用 k[0]/k[4]/k[2]/k[5] 索引 fx/fy/cx/cy
    return np.array(k_list, dtype=float)


class VisionNode(Node):
    def __init__(self):
        super().__init__('vision_node')

        # ---------------- 参数 ----------------
        p = lambda name, default: self.declare_parameter(name, default)

        self.drone_ids = p('drone_ids', ['drone_1', 'drone_2', 'drone_3']).value

        # 高精外形识别
        self.model_path = p('model_path', 'uav_cls.pt').value
        self.conf_thres = p('conf_thres', 0.4).value
        # 类别 -> 目标真实宽度(米)，用于尺寸估距（按类别查表，见方案 §3）
        self.class_width = {
            ShapeClassifier.CLASS_FIXED_WING: p('fixed_wing_width', 1.39).value,
            ShapeClassifier.CLASS_MULTIROTOR: p('multirotor_width', 0.4).value,
        }
        self.max_distance = p('max_distance', 200.0).value

        # 高精相机安装外参（ZYX 欧拉角，弧度）
        self.R_bc_high = geo.camera_mount_matrix(
            p('camera_high_roll', 0.95993109).value,
            p('camera_high_pitch', 0.0).value,
            p('camera_high_yaw', -1.57079633).value)

        # 全向鱼眼 0/1 安装外参（视觉组定死：omni_0 前视、omni_1 后视，yaw 相差 π，按实际安装微调 roll/pitch）
        self.R_bc_omni = {
            0: geo.camera_mount_matrix(
                p('omni_0_roll', 0.0).value,
                p('omni_0_pitch', 0.0).value,
                p('omni_0_yaw', 0.0).value),
            1: geo.camera_mount_matrix(
                p('omni_1_roll', 0.0).value,
                p('omni_1_pitch', 0.0).value,
                p('omni_1_yaw', math.pi).value),
        }

        # 敌我 IFF：己方投影邻域半径（像素）
        self.iff_radius_px = p('iff_radius_px', 30.0).value

        # 光流
        self.flow_cfg = {
            'flow_thresh': p('flow_thresh', 2.0).value,
            'cluster_eps': p('cluster_eps', 35.0).value,
            'min_cluster_pts': p('min_cluster_pts', 4).value,
        }

        # 云台（视觉组接）
        self.gimbal_enabled = p('gimbal_enabled', True).value
        self.gimbal_topic = p('gimbal_topic', '/fmu/in/gimbal_setpoint').value

        # ---------------- 状态 ----------------
        self._bridge = CvBridge()
        self._lock = threading.Lock()

        # 检测器（单例，模型只加载一次）
        self.classifier = ShapeClassifier(self.model_path, self.conf_thres)
        if not self.classifier.available:
            self.get_logger().warn(
                f'[vision] 外形识别模型未就绪(model_path={self.model_path})，'
                f'请确认已 pip install ultralytics 且权重存在；期间仅光流候选、无外形/敌我输出')

        # 光流检测器：每全向相机一个（有状态）
        self._flow_detectors = {}

        # 位姿缓存：drone_id -> (position(np3), quat(np4 x,y,z,w))
        self._poses = {}

        # 相机内参缓存：cam_key -> np(3,3)
        self._K = {}

        # 目标缓存：drone_id -> [Target]（全向候选 / 高精确认，统一发布到 /vision/targets）
        self._omni_targets = {}
        self._high_targets = {}

        # 跟踪器状态：track_id -> {pos, last_pos, last_time, class_id, source}
        self._tracks = {}
        self._next_track_id = 0

        # ---------------- 发布 ----------------
        self.targets_pub = self.create_publisher(TargetArray, '/vision/targets', 10)
        self.gimbal_pubs = {}
        if self.gimbal_enabled:
            for drone_id in self.drone_ids:
                topic = f'/{drone_id}{self.gimbal_topic}'
                self.gimbal_pubs[drone_id] = self.create_publisher(GimbalSetpoint, topic, 10)

        # ---------------- 订阅 ----------------
        self._setup_subscriptions()

        # 检测器就绪状态（供 ros2 param 排查，沿用第一版约定）
        self.declare_parameter('detector_ready', self.classifier.available)

        self.get_logger().info(
            f'[vision] 第二版已启动 | 外形识别: {"就绪" if self.classifier.available else "未就绪"} '
            f'| 无人机: {self.drone_ids} | 双摄: omni_0/omni_1 + camera_high | 云台: {"接" if self.gimbal_enabled else "不接"}')

    # ------------------------------------------------------------------
    def _setup_subscriptions(self):
        for drone_id in self.drone_ids:
            # 全向鱼眼 0/1（光流）
            for i in (0, 1):
                cam_key = f'{drone_id}/omni_{i}'
                self._flow_detectors[cam_key] = OpticalFlowDetector(**self.flow_cfg)
                self.create_subscription(
                    Image, f'/{drone_id}/omni_{i}/image_raw',
                    lambda m, d=drone_id, c=cam_key: self._omni_cb(m, d, c), 5)
                self.create_subscription(
                    CameraInfo, f'/{drone_id}/omni_{i}/camera_info',
                    lambda m, c=cam_key: self._cinfo_cb(m, c), 5)
            # 高精相机（外形识别）
            cam_key = f'{drone_id}/camera_high'
            self.create_subscription(
                Image, f'/{drone_id}/camera_high/image_raw',
                lambda m, d=drone_id, c=cam_key: self._high_cb(m, d, c), 5)
            self.create_subscription(
                CameraInfo, f'/{drone_id}/camera_high/camera_info',
                lambda m, c=cam_key: self._cinfo_cb(m, c), 5)
            # 己方位姿
            self.create_subscription(
                Odometry, f'/{drone_id}/state',
                lambda m, d=drone_id: self._state_cb(m, d), 5)

    # ------------------------------------------------------------------
    def _cinfo_cb(self, msg, cam_key):
        with self._lock:
            self._K[cam_key] = _k_to_np(msg.k)

    def _state_cb(self, msg, drone_id):
        q = msg.pose.pose.orientation
        with self._lock:
            self._poses[drone_id] = (
                np.array([msg.pose.pose.position.x,
                          msg.pose.pose.position.y,
                          msg.pose.pose.position.z]),
                np.array([q.x, q.y, q.z, q.w]))

    # ------------------------------------------------------------------
    def _omni_cb(self, msg, drone_id, cam_key):
        """全向层：光流运动检测 -> 候选方位 -> 发布低置信候选(source=OMNI) + 云台指向。"""
        try:
            gray = self._bridge.imgmsg_to_cv2(msg, 'mono8')
        except Exception as e:
            self.get_logger().warn(f'[omni] 图像转换失败 {cam_key}: {e}', throttle_duration_sec=5.0)
            return

        flow = self._flow_detectors.get(cam_key)
        if flow is None:
            return
        candidates = flow.process(gray)

        omni_targets = []
        best_bearing = None  # (n_pts, az, el)：云台指向取运动点最多的候选
        if candidates:
            K = self._K.get(cam_key)
            R_bc = self.R_bc_omni.get(int(cam_key.rsplit('_', 1)[1]))
            pose = self._poses.get(drone_id)
            if K is None or R_bc is None or pose is None:
                # 内参/外参/位姿未就绪，只打印一次（throttle）
                self.get_logger().debug(f'[omni] 等待内参/位姿 {cam_key}', throttle_duration_sec=10.0)
            else:
                pos, quat = pose
                R_wb = geo.quat_to_matrix(*quat)
                for (cx, cy, mean_motion, n_pts) in candidates:
                    d_cam = geo.omni_pixel_to_ray(cx, cy, K)
                    if d_cam is None:
                        continue
                    d_world = R_wb @ (R_bc @ d_cam)
                    az, el = geo.ray_to_bearing(d_world)
                    if best_bearing is None or n_pts > best_bearing[0]:
                        best_bearing = (n_pts, az, el)
                    omni_targets.append(self._to_omni_target(n_pts, pos, d_world, msg.header.stamp))

        with self._lock:
            self._omni_targets[drone_id] = omni_targets

        if self.gimbal_enabled and best_bearing is not None:
            _, az, el = best_bearing
            self._publish_gimbal(drone_id, msg.header.stamp, az, el)

        self._publish_targets(msg.header.stamp)

    def _to_omni_target(self, n_pts, pos, d_world, stamp):
        """全向候选 -> Target（仅有方位、无距离；class=UNKNOWN，source=OMNI，低置信度）。"""
        t = Target()
        t.id = -1  # 全向候选不做跨帧关联，id 恒为未关联
        t.class_id = ShapeClassifier.CLASS_UNKNOWN
        t.source = Target.SOURCE_OMNI
        t.confidence = min(0.5, n_pts / 20.0)  # 点越多越可信，封顶 0.5（全向层不做外形/敌我分类）
        # 无距离信息：沿视线假设 100m 占位，巨大协方差表示"仅方位、位置不可靠"
        world = np.array(pos, dtype=float) + 100.0 * d_world
        t.position.x, t.position.y, t.position.z = float(world[0]), float(world[1]), float(world[2])
        t.velocity.x = t.velocity.y = t.velocity.z = 0.0
        cov = np.zeros((6, 6))
        cov[0, 0] = cov[1, 1] = cov[2, 2] = 1e6
        t.covariance = [float(cov[i, j]) for i in range(6) for j in range(6)]
        t.stamp = stamp
        return t

    def _publish_gimbal(self, drone_id, stamp, az, el):
        pub = self.gimbal_pubs.get(drone_id)
        if pub is None:
            return
        g = GimbalSetpoint()
        g.header.stamp = stamp
        g.header.frame_id = 'world'
        g.azimuth = float(az)
        g.elevation = float(el)
        pub.publish(g)

    def _publish_targets(self, stamp):
        """合并全向候选 + 高精确认，统一发布 /vision/targets（source 字段区分来源）。"""
        with self._lock:
            targets = [t for lst in self._omni_targets.values() for t in lst]
            targets += [t for lst in self._high_targets.values() for t in lst]
        arr = TargetArray()
        arr.header = Header()
        arr.header.stamp = stamp
        arr.header.frame_id = 'world'
        arr.targets = targets
        self.targets_pub.publish(arr)

    # ------------------------------------------------------------------
    def _high_cb(self, msg, drone_id, cam_key):
        """高精层：外形识别 + 敌我 IFF + 测距 + 跟踪 -> 更新高精目标并发布 /vision/targets。"""
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'[high] 图像转换失败 {cam_key}: {e}', throttle_duration_sec=5.0)
            return

        K = self._K.get(cam_key)
        pose = self._poses.get(drone_id)
        if K is None or pose is None:
            self.get_logger().debug(f'[high] 等待内参/位姿 {cam_key}', throttle_duration_sec=10.0)
            return
        pos, quat = pose

        dets = self.classifier.detect_all(bgr)
        out_targets = []
        stamp = msg.header.stamp

        for (cx, cy, w, h, cls_id, conf) in dets:
            own_id = None
            # 敌我 IFF：己方无人机位姿投影回本机图像，命中邻域则确定为己方并返回具体队友 id
            iff_id = self._apply_iff(drone_id, (cx, cy), K, pos, quat)
            if iff_id is not None:
                cls_id = ShapeClassifier.CLASS_OWN_UAV
                own_id = iff_id
            elif cls_id == ShapeClassifier.CLASS_OWN_UAV:
                # YOLO 判为己方但 IFF 几何未命中：敌我判定以 IFF 为准，降级为未知
                cls_id = ShapeClassifier.CLASS_UNKNOWN

            # 己方目标：直接用该队友的己方已知位姿，不做单目测距
            if cls_id == ShapeClassifier.CLASS_OWN_UAV:
                opos = self._poses[own_id][0] if own_id in self._poses else None
                if opos is None:
                    continue
                world = tuple(opos.tolist())
                cov = np.zeros((6, 6))
                cov[0, 0] = cov[1, 1] = cov[2, 2] = 1.0
            else:
                width = self.class_width.get(cls_id)
                if width is None or width <= 0.0:
                    continue  # 未知类别宽度，无法测距
                world = geo.pixel_size_to_world(cx, cy, w, K, tuple(pos), tuple(quat),
                                                self.R_bc_high, width, self.max_distance)
                if world is None:
                    continue
                # 粗略协方差：距离越远越大（骨架用简化估计）
                d = float(np.linalg.norm(np.array(world) - pos))
                cov = np.zeros((6, 6))
                cov[0, 0] = cov[1, 1] = cov[2, 2] = (0.05 * d) ** 2

            out_targets.append(self._to_target(cls_id, conf, world, cov, stamp))

        # 跟踪 + 速度估计
        self._update_tracks(out_targets, stamp)
        with self._lock:
            self._high_targets[drone_id] = out_targets
        self._publish_targets(stamp)

    def _apply_iff(self, drone_id, px, K, pos, quat):
        """敌我 IFF：检查 (cx,cy) 附近是否有己方无人机投影。返回队友 drone_id 或 None。"""
        for other_id, (opos, oquat) in self._poses.items():
            if other_id == drone_id:
                continue  # 不把自己（观测者）当目标
            u, v = geo.project_world_to_pixel(tuple(opos), K, tuple(pos), tuple(quat), self.R_bc_high) or (None, None)
            if u is None:
                continue
            if np.hypot(px[0] - u, px[1] - v) <= self.iff_radius_px:
                return other_id
        return None

    def _to_target(self, cls_id, conf, world, cov, stamp):
        t = Target()
        t.class_id = int(cls_id)
        t.source = Target.SOURCE_HIGH
        t.confidence = float(conf)
        t.position.x, t.position.y, t.position.z = float(world[0]), float(world[1]), float(world[2])
        t.velocity.x = t.velocity.y = t.velocity.z = 0.0
        t.covariance = [float(cov[i, j]) for i in range(6) for j in range(6)]
        t.stamp = stamp
        return t

    # ------------------------------------------------------------------
    def _update_tracks(self, targets, stamp):
        """简单 IOU/最近邻关联 + 位置差分速度估计。骨架级实现。"""
        now = stamp.sec + stamp.nanosec * 1e-9  # 用图像时间戳做 dt，避免 wall clock 与帧率不一致
        used = set()
        for t in targets:
            best_id, best_d = None, 1e9
            for tid, trk in self._tracks.items():
                if tid in used:
                    continue
                d = (trk['pos'][0] - t.position.x) ** 2 + (trk['pos'][1] - t.position.y) ** 2 + (trk['pos'][2] - t.position.z) ** 2
                if d < best_d:
                    best_d, best_id = d, tid
            if best_id is not None and best_d < 100.0:  # 10m 关联门限
                trk = self._tracks[best_id]
                dt = now - trk['last_time']
                if dt > 1e-3:
                    t.velocity.x = (t.position.x - trk['pos'][0]) / dt
                    t.velocity.y = (t.position.y - trk['pos'][1]) / dt
                    t.velocity.z = (t.position.z - trk['pos'][2]) / dt
                t.id = best_id
                trk.update(pos=(t.position.x, t.position.y, t.position.z), last_time=now, cls=t.class_id)
                used.add(best_id)
            else:
                t.id = self._next_track_id
                self._tracks[self._next_track_id] = {
                    'pos': (t.position.x, t.position.y, t.position.z), 'last_time': now, 'cls': t.class_id}
                self._next_track_id += 1

        # 清理超时轨迹
        stale = [tid for tid, trk in self._tracks.items() if now - trk['last_time'] > 2.0]
        for tid in stale:
            self._tracks.pop(tid, None)


def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    # 多线程 executor：图像/位姿多路回调并发，修第一版 T18 单线程丢帧问题
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
