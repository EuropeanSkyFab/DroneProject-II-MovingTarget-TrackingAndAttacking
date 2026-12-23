# -*- coding: utf-8 -*-
"""
optical_flow.py —— 球面全向相机的光流运动检测（第二版 · 全向搜索层）

思路（依据 ACM 3674746 光流无人机检测 + SDG-Track Observer 层）：
  1. 稀疏角点（Shi-Tomasi）+ Lucas-Kanade 光流跟踪；
  2. 用 RANSAC 估计"主导运动"（相机/机体自身运动引起的全局光流，鱼眼图上局部近似仿射）；
  3. 每个角点的"残差运动" = 实际位移 − 背景运动；残差显著的点属于"移动目标"；
  4. 残差点做距离聚类 → 输出运动候选（像素中心 + 运动幅值 + 点个数）。

空中敌机不在背景平面，运动残差天然突出，从而被检出；己方/静态背景被补偿掉。
全向层只做运动检测，外形/敌我识别交给高精层（像素不足，见方案 §2）。
"""

import cv2
import numpy as np


class OpticalFlowDetector:
    def __init__(self,
                 max_corners=300,
                 quality_level=0.01,
                 min_distance=12,
                 flow_thresh=2.0,       # 像素：残差位移超过该值视为运动前景
                 cluster_eps=35.0,      # 像素：聚类邻域半径
                 min_cluster_pts=4,     # 一个候选至少需要的运动点数
                 min_candidate_motion=4.0):
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.flow_thresh = flow_thresh
        self.cluster_eps = cluster_eps
        self.min_cluster_pts = min_cluster_pts
        self.min_candidate_motion = min_candidate_motion

        # 光流参数
        self._lk_params = dict(winSize=(21, 21), maxLevel=3,
                               criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

        self._prev_gray = None
        self._prev_pts = None

    def reset(self):
        self._prev_gray = None
        self._prev_pts = None

    def process(self, gray):
        """输入单通道灰度图，返回运动候选列表 [(cx, cy, mean_motion, n_pts), ...]。"""
        candidates = []
        if self._prev_gray is None:
            self._seed(gray)
            return candidates

        # 1) 光流跟踪上一帧角点
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._prev_pts, None, **self._lk_params)
        if next_pts is None or status is None:
            self._seed(gray)
            return candidates

        status = status.reshape(-1).astype(bool)
        p0 = self._prev_pts[status]
        p1 = next_pts[status].reshape(-1, 2)

        # 2) 估计背景主导运动（仿射，RANSAC 剔除外点）
        if len(p0) >= 4:
            M, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC,
                                                     ransacReprojThreshold=3.0)
        else:
            M, inliers = None, None

        if M is not None:
            inliers = inliers.reshape(-1).astype(bool)
            # 背景运动预测位移
            pred = cv2.transform(p0.reshape(-1, 1, 2), M).reshape(-1, 2)
            residual = p1 - pred
            motion_mag = np.linalg.norm(residual, axis=1)
        else:
            # 无法估计背景运动（点太少），退化：直接用相邻位移当运动
            motion_mag = np.linalg.norm(p1 - p0, axis=1)
            inliers = np.ones(len(p0), dtype=bool)

        # 3) 运动前景点 = 残差位移显著
        fg_mask = motion_mag >= self.flow_thresh
        fg_pts = p1[fg_mask]
        fg_mag = motion_mag[fg_mask]

        # 4) 距离聚类
        candidates = self._cluster(fg_pts, fg_mag)

        # 5) 重新播种角点（覆盖整幅，含新出现区域）
        self._seed(gray)
        return candidates

    # ------------------------------------------------------------------
    def _seed(self, gray):
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=self.max_corners,
                                      qualityLevel=self.quality_level,
                                      minDistance=self.min_distance,
                                      blockSize=7)
        if pts is None:
            self._prev_pts = np.empty((0, 2), dtype=np.float32)
        else:
            self._prev_pts = pts.reshape(-1, 2).astype(np.float32)
        self._prev_gray = gray

    def _cluster(self, pts, mags):
        """简单贪心聚类：距离 < cluster_eps 的点归为一簇。"""
        if len(pts) == 0:
            return []
        clusters = []  # [(center, total_mag, count, [idx...])]
        for i in range(len(pts)):
            p = pts[i]
            placed = False
            for c in clusters:
                cx, cy = c[0]
                if np.hypot(p[0] - cx, p[1] - cy) < self.cluster_eps:
                    n = c[2]
                    c[0] = ((cx * n + p[0]) / (n + 1), (cy * n + p[1]) / (n + 1))
                    c[1] += mags[i]
                    c[2] += 1
                    c[3].append(i)
                    placed = True
                    break
            if not placed:
                clusters.append([[float(p[0]), float(p[1])], float(mags[i]), 1, [i]])

        out = []
        for c in clusters:
            if c[2] >= self.min_cluster_pts:
                mean_motion = c[1] / c[2]
                if mean_motion >= self.min_candidate_motion:
                    out.append((c[0][0], c[0][1], mean_motion, c[2]))
        return out
