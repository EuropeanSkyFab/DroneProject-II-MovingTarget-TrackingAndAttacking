# vision_pkg —— 机载视觉模块（第二版 · 双摄两级）

课题二机载视觉模块。**颜色识别已退役**，改为「球面全向光流搜索 + 高精云台外形/敌我识别」两级架构。

```
全向(omni_0/omni_1) ──光流运动检测──► 候选方位 ──云台指向──► 高精(camera_high) ──外形+敌我+测距──► /vision/targets
```

> 配套方案详见仓库根目录《视觉组第二版技术方案-2026-12-23.md》。

## 接口

### 订阅（对 `drone_ids` 每架飞机）

| 话题 | 类型 | 说明 |
|---|---|---|
| `/{drone}/omni_0/image_raw` + `camera_info` | Image / CameraInfo | 全向鱼眼 0（光流搜索） |
| `/{drone}/omni_1/image_raw` + `camera_info` | Image / CameraInfo | 全向鱼眼 1（光流搜索） |
| `/{drone}/camera_high/image_raw` + `camera_info` | Image / CameraInfo | 高精相机（外形/敌我识别） |
| `/{drone}/state` | Odometry | **己方 ENU 位姿（必需，敌我 IFF 依赖）** |

### 发布

| 话题 | 类型 | 说明 |
|---|---|---|
| `/vision/targets` | `vision_pkg_interfaces/TargetArray` | 接口 A 多目标 |
| `/{drone}/fmu/in/gimbal_setpoint` | `vision_pkg_interfaces/GimbalSetpoint` | 云台指向（ENU 视线方位：azimuth/elevation） |

### `TargetArray` 语义

每目标 `Target`：
- `class_id`：`0` 敌方固定翼 / `1` 敌方多旋翼 / `2` 己方无人机 / `3` 未知。
- `source`：`0` 全向候选 / `1` 高精确认（规划侧优先消费 `source=HIGH` 且 `class_id != OWN_UAV`）。
- `position/velocity/covariance/confidence`：ENU 坐标、速度、协方差、置信度。
- `id`：跨帧轨迹 ID（-1 未关联）。

⚠️ **时间戳铁律**：`stamp` 一律用图像采集原始时间；`frame_id="world"`（ENU，东-北-天）。

## 启动

```bash
colcon build --packages-select vision_pkg_interfaces vision_pkg
source install/setup.bash
ros2 launch vision_pkg vision_node.launch.py
```

常用参数（`key:=value` 覆盖）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `model_path` | `uav_cls.pt` | 三分类外形模型权重 |
| `conf_thres` | `0.4` | 识别置信度阈值 |
| `fixed_wing_width` | `1.39` | 敌方固定翼翼展(m)，尺寸估距 |
| `multirotor_width` | `0.4` | 敌方多旋翼轴距(m)，尺寸估距 |
| `camera_high_roll/pitch/yaw` | `0.95993109/0/-1.57079633` | 高精相机安装外参（ZYX 弧度） |
| `iff_radius_px` | `30.0` | 敌我 IFF：己方投影邻域半径(px) |
| `gimbal_enabled` | `true` | 云台是否由视觉组接 |
| `flow_thresh/cluster_eps/min_cluster_pts` | `2.0/35.0/4` | 光流运动检测参数 |

## 敌我识别（IFF）

己方无人机有 `/drone_<id>/state` 已知位姿。高精识别候选若落在「己方位姿投影到本机图像」的 `iff_radius_px` 邻域内，直接标记 `OWN_UAV`，不进入敌方输出；外形分类作兜底。

## 关键约定（视觉组已定，非待定）

1. **相机话题名**：`/{drone}/camera_high`（高精）/ `/{drone}/omni_0` / `/{drone}/omni_1`（全向鱼眼），已按此实现。
2. **云台消息**：`vision_pkg_interfaces/GimbalSetpoint`，字段 `azimuth/elevation`（ENU 视线方位，弧度）。视觉组只发指向；`gimbal_state` 反馈非必需，若提供可后续订阅闭环。
3. **鱼眼畸变**：默认按**等距投影** `r = f·θ` 处理（`omni_pixel_to_ray`）。若桥接组提供标准 `camera_info` 畸变参数，替换内参即可，无需改代码。
4. **训练数据**：三分类（敌方固定翼 / 敌方多旋翼 / 己方无人机），标注与 `detector.ShapeClassifier.class_map` 的 0/1/2 对齐。

## 训练

```bash
# 数据：YOLO 检测格式，cls 0=固定翼 1=多旋翼 2=己方
python src/vision_pkg/scripts/train_cls.py --data data.yaml --epochs 100 --imgsz 640
# 训练后 best.pt 拷贝为 vision_pkg/uav_cls.pt（或 launch 里 model_path 指向它）
```

## 已知限制

- **workspace 路径含空格会导致 `rosidl` 接口生成失败**（ROS 2 已知限制）。若你的 `ros2_ws` 路径含空格，请迁移到无空格路径再 `colcon build`。
- 外形识别依赖 `ultralytics` + 权重 `uav_cls.pt`；未就绪时仅光流候选，`detector_ready=False`。
