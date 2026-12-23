# -*- coding: utf-8 -*-
"""
detector.py —— 检测/识别后端（第二版）

- ShapeClassifier   ：外形识别 + 敌我类别（YOLO 三分类，硬要求）。输出
                      敌方固定翼 / 敌方多旋翼 / 己方无人机 / 未知。
- ColorBlobDetector ：HSV 颜色块检测。【已退役】仅保留作兜底；颜色不能作为
                      识别依据（需求 2026-12-23 §1.1），默认不启用。

统一输出格式（高精确认层使用）：
    detect_all(bgr) -> [(cx, cy, w, h, class_id, conf), ...]
"""

import cv2
import numpy as np


class ShapeClassifier:
    """外形识别（YOLO 三分类）：敌方固定翼 / 敌方多旋翼 / 己方无人机 / 未知。"""

    CLASS_FIXED_WING = 0
    CLASS_MULTIROTOR = 1
    CLASS_OWN_UAV = 2
    CLASS_UNKNOWN = 3

    def __init__(self, model_path='uav_cls.pt', conf_thres=0.4, class_map=None):
        self.conf_thres = conf_thres
        # class_map: {yolo 类别索引 -> 我们的 class_id}，默认按标注顺序 0/1/2
        self.class_map = class_map if class_map is not None else {
            0: self.CLASS_FIXED_WING,
            1: self.CLASS_MULTIROTOR,
            2: self.CLASS_OWN_UAV,
        }
        self._model = None
        try:
            from ultralytics import YOLO
            self._model = YOLO(model_path)
        except Exception:
            # 未装 ultralytics 或模型缺失：静默降级，由节点层打日志并置 detector_ready=False
            self._model = None

    @property
    def available(self):
        return self._model is not None

    def detect_all(self, bgr):
        """返回 [(cx, cy, w, h, class_id, conf), ...]，按置信度降序。"""
        if self._model is None:
            return []
        results = self._model.predict(bgr, verbose=False, conf=self.conf_thres)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []
        boxes = results[0].boxes
        hits = []
        for i in range(len(boxes)):
            yolo_cls = int(boxes.cls[i].item())
            cls_id = self.class_map.get(yolo_cls, self.CLASS_UNKNOWN)
            conf = float(boxes.conf[i].item())
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            hits.append((float((x1 + x2) / 2.0), float((y1 + y2) / 2.0),
                         float(x2 - x1), float(y2 - y1), cls_id, conf))
        hits.sort(key=lambda h: h[5], reverse=True)
        return hits


class ColorBlobDetector:
    """【已退役】HSV 颜色块检测，仅保留作兜底。颜色不能作为识别依据。"""

    def __init__(self,
                 hsv_lower1=(0, 120, 70), hsv_upper1=(10, 255, 255),
                 hsv_lower2=(170, 120, 70), hsv_upper2=(180, 255, 255),
                 min_area=50):
        self.lower1 = np.array(hsv_lower1, dtype=np.uint8)
        self.upper1 = np.array(hsv_upper1, dtype=np.uint8)
        self.lower2 = np.array(hsv_lower2, dtype=np.uint8)
        self.upper2 = np.array(hsv_upper2, dtype=np.uint8)
        self.min_area = min_area
        self._kernel = np.ones((5, 5), np.uint8)

    def detect_all(self, bgr_image):
        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower1, self.upper1)
        mask |= cv2.inRange(hsv, self.lower2, self.upper2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        results = []
        for c in contours:
            if cv2.contourArea(c) < self.min_area:
                continue
            m = cv2.moments(c)
            if abs(m["m00"]) < 1e-9:
                continue
            x, y, w, h = cv2.boundingRect(c)
            results.append((float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]),
                            float(w), float(h), ShapeClassifier.CLASS_UNKNOWN,
                            float(cv2.contourArea(c))))
        results.sort(key=lambda r: r[5], reverse=True)
        return results
