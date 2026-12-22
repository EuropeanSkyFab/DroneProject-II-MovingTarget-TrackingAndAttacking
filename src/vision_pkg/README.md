# vision_pkg —— 机载视觉模块（课题二 · 接口A 提供方）

三机协同机载视觉节点：订阅多路相机图像，检测动态目标，反投影为 ENU 全局三维坐标发布。

## 接口

### 订阅（对 `drone_ids` 里每一架飞机各订阅三路）

| 话题 | 类型 | 说明 |
|---|---|---|
| `/{drone_id}/camera/image_raw` | `sensor_msgs/Image` | 接口J：相机图像 |
| `/{drone_id}/camera/camera_info` | `sensor_msgs/CameraInfo` | 接口K：相机内参 |
| `/{drone_id}/state` | `nav_msgs/Odometry` | **己方无人机 ENU 位姿（必需）** |

### 发布（唯一出口，接口A）

| 话题 | 类型 | 说明 |
|---|---|---|
| `/vision/target_pose` | `geometry_msgs/PoseWithCovarianceStamped` | 目标 ENU 绝对坐标 |

- 坐标：ENU（东-北-天，Z 向上），`frame_id = "world"`。
- 时间戳：**图像采集原始时间**（非推理结束时间）。
- 目标丢失即停发（不发零值/旧数据）。
- `pose.pose.orientation.w` 复用为**测距模式标志**：
  - `1.0` = 地面投影定位（目标在 `ground_z` 平面上）
  - `0.5` = 尺寸估距定位（空中目标，精度较低）
- `pose.covariance`（6×6 行优先）：位置不确定度，越远/射线越贴地误差越大。

## ⚠️ 启动前置条件

**节点必须收到 `/drone_<id>/state`（己方位姿）才能出检测结果。** 缺位姿时日志会持续刷
`等待无人机位姿 /state ...`，但不会输出任何坐标——这不是订阅没连上，是位姿还没到。
请确认上游（中枢/桥接）确实在发布 `/drone_<id>/state`。

## 启动与参数

```bash
colcon build --packages-select vision_pkg
source install/setup.bash
ros2 launch vision_pkg vision_node.launch.py
```

常用参数（`ros2 launch ... key:=value` 覆盖）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `detector_type` | `color` | `color`（HSV 颜色块，零依赖）/ `yolo` |
| `distance_mode` | `size` | 见下方"测距模式" |
| `target_real_width` | `1.39` | 目标真实宽度（米），见下方"标定" |
| `ground_z` | `0.0` | 地面投影时的目标平面高度 |
| `camera_mount_roll/pitch/yaw` | `0.95993109 / 0.0 / -1.57079633` | 相机安装外参，见下方 |
| `min_area` | `50` | 红色连通域最小面积，须小于另一侧机翼(~110px)以保留两侧机翼 |
| `min_box_px` | `8` | 尺寸估距最小像素框宽防护 |
| `process_mode` | `round_robin` | `round_robin`（省算力）/ `parallel` |
| `per_stream_hz` | `10.0` | round_robin 下每路处理频率 |

## 测距模式 `distance_mode`

| 值 | 适用场景 | 说明 |
|---|---|---|
| `size`（默认） | **空中目标** | `距离 = fx × target_real_width / w_px`，不依赖地面假设 |
| `ground` | 贴地目标 | 射线与 `z=ground_z` 平面求交，目标必须贴地 |
| `auto` | 兼容 | `target_real_width > 0` 走 size，否则 ground |

**本项目的靶机在空中飞行（如 5.5 m），默认必须用 `size` 模式。** `ground` 模式对空中目标会得到
`z=ground_z` 的错误结果（射线穿过目标打到地面，距离算成 ~2 倍）。

### `w_px` 的口径（重要，标定必须按同口径）

`size` 模式的公式是 `距离 = fx × target_real_width / w_px`，其中 `w_px` 是**检测器返回的像素宽度**：

- 颜色检测（`detector_type:=color`，默认）：`w_px` = **同一目标全部红色连通域合并后的外接框宽**
  （整机红框，非单侧机翼）。固定翼只有机翼是红色、左右机翼被机身隔开，检测器会把两侧机翼合并，
  质心取全部红色像素的质心。所以 `target_real_width` 应对应**整机翼展 1.39 m**。
- YOLO 检测（`detector_type:=yolo`）：`w_px` = 置信度最高目标框的宽，口径与训练标注一致。

> 若颜色检测只取"单个最大连通域"，会拿到单侧机翼宽度（实测 42 px），而 `target_real_width=1.39`
> 是整机翼展（74 px），距离会被高估约 1.66 倍（2026-12-22 §7 实测）。本实现已改为合并整机外框。

## 相机安装外参 `camera_mount_rpy` 语义

- 三个标量 `camera_mount_roll / pitch / yaw`，单位**弧度**，欧拉角顺序 **ZYX**
  （`R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`）。
- 含义：**相机相对机体的安装旋转**（机体 FLU → 相机光学系）。相机光学系约定：x 向右、y 向下、z 沿光轴向前。
- 默认 `[0.95993109, 0.0, -1.57079633]` 对齐仿真 `x500_down_cam`：前斜下视
  （光轴从"垂直朝下"再绕机体系前倾 35°，即 `roll=55°`，`yaw=-90°`）。
- 若真机/其他机型相机安装不同（如垂直朝下、45° 前视、云台），按实际安装改这三个值。

## `target_real_width` 标定方法

尺寸估距依赖目标真实宽度。红靶固定翼 `red_target_uav` 翼展约 **1.39 m**，但**只有机翼是红色**，
从不同航向看，图像里红色块的 bbox 宽度差别很大：

| 观测姿态 | 红色块对应 | 建议 `target_real_width` |
|---|---|---|
| 正对机头 / 正对机尾 | 翼展 | `1.39` |
| 俯视 | 翼展在水平面的投影 | `1.39`（近似） |
| 侧对机身 | 机身长（远小于翼展） | 需另测机身红段长度 |

**典型误差**：若目标从正对转为侧对而参数未更新，距离误差可达 50% 以上（因为 bbox 宽度对应的是
机身长而非翼展，约差一倍）。建议：先约定"靶机始终正对/背对来袭无人机"以稳定翼展视角，或按当前
观测姿态动态切换标定值。这是单目尺寸估距的固有局限，`orientation.w=0.5` 已标记该结果的低置信度，
规划/中枢侧可按需降低权重。

## 多机协同

- 同时订阅 `drone_1/2/3` 三路（`drone_ids` 可配），但**单实例**检测器。
- **主从切换**：任一飞机画面捕获目标，即用**该飞机**的内参+位姿反投影并发布。
- 无显卡机器用 `round_robin`（三路轮转，每路 10Hz）；有显卡可 `parallel`。

## 检测器

- `color`（默认）：HSV 双区间（默认红色）+ 形态学去噪 + 最大轮廓质心，零模型依赖，开箱联调。
- `yolo`：`ultralytics`，需 `pip install ultralytics` 并给 `yolo_model_path` 权重；未就绪时
  `detector_ready` 参数置 False 且每 30s 告警，可用 `ros2 param get /vision_node detector_ready` 排查。
