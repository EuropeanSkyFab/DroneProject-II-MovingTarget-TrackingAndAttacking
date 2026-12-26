# `flight_ctrl_pkg` — 课题二高速尾座飞控桥接与多机协同功能包

本功能包负责“课题二：移动目标跟踪与攻击”的飞控子系统，源码全部位于 `src/flight_ctrl_pkg/` 内，通过标准 ROS 2 话题与中枢模块（`center_node_pkg`）及视觉模块（`vision_pkg`）对接，保持既定话题名称与消息结构兼容。功能包默认启用高速尾座机型配置 `blackbird`（支持垂直起降、100 Hz 连续气动逆解姿态控制与 200 m/s 末端高速冲击），同时向下兼容第一阶段 `x500_v2_cam_test` 与 `x500_down_cam` 四旋翼构型。

---

## 一、核心功能

1. **100 Hz PX4 uXRCE-DDS 控制桥接**：
   - 直接订阅与发布 PX4 原生 DDS 话题，绕开 MAVROS 协议转发，默认以 `100.0 Hz` 下发控制指令。
2. **连续悬停至 200 m/s 气动逆解姿态控制（`blackbird` 构型）**：
   - 针对 `+X` 前拉尾座构型（控制器建模质量 `3.0 kg`、最大总推力 `117.72 N`、翼面积 `0.08 m²`），`coord_utils.compute_blackbird_so3_command()` 统一解算全包线期望姿态与推力，涵盖低速矢量悬停、协调大坡度转弯、诱导阻力泄能盘旋、滚转过渡升力限制、路径曲率迎角前馈及抬头气动制动；随后由 `px4_bridge_node` 周期发布 `OffboardControlMode(attitude=True)` 与 `VehicleAttitudeSetpoint`。
   - 启用 `blackbird` 构型后，当相对起飞高度达到 `aero_takeoff_handoff_alt_m = 1.5 m` 或三维合速度达到 `3.0 m/s` 时，节点自动切入连续气动逆解控制，由垂直爬升过渡至水平高速巡飞。
   - **PX4 参数上限补丁说明**：使用 `blackbird` 构型开展 `200 m/s` 飞行仿真前，需先合入 `scripts/px4_stage2_limits.patch` 放宽 PX4 `mc_pos_control` 的参数 `@max` 上限并重新编译 PX4 SITL，使 `px4-blackbird.params` 中的低速及返航限幅参数（如 `MPC_XY_VEL_MAX = 30.0 m/s`、`MPC_ACC_HOR_MAX = 20.0 m/s²`、`MPC_Z_VEL_MAX_DN = 5.0 m/s`）能够正常加载；同时配合 `EKF2_VEL_LIM = 300.0 m/s`，避免 EKF2 截断高速速度估计。
3. **三档速度限制与常规低空高度控制分工**：
   - `px4_bridge_node` 在 `100.0 Hz` 控制循环中，将按 `20.0 Hz` 基准定义的参考步长参数（`max_step_*`，单位：m）换算为速度上限，从而把档位划分为常规档 `30.0 m/s`、拦截档 `100.0 m/s` 与攻击档 `200.0 m/s`。
   - `TRACK` 与 `HOVER` 模式下默认关闭桥接侧最低高度限制（`min_track_alt = 0.0`），低空防撞高度保护统一由中枢模块负责。
4. **机身坐标转换与三轴云台逆运动学**：
   - 实时完成全局 ENU 与 PX4 局部 NED 互转，并在 `/{drone_id}/state` 中将 PX4 尾座悬停参考姿态通过 `quat_px4_hover_to_fuselage_flu_enu()` 转换为平飞前端朝前的机身 FLU 姿态。
   - 三机默认按照全局 ENU 水平坐标 `H1(0, 0)`、`H2(0, 3)`、`H3(0, 6)`（单位：m）补偿各自停机坪世界坐标偏移。
   - `blackbird` 构型通过 `coord_utils.compute_blackbird_gimbal_joints()` 将全局 ENU 视线期望反解为 Gazebo 三轴云台关节角，再由 Gazebo 关节位置控制器直接驱动，并关闭 PX4 原生 `MNT` 舵机覆盖；第一阶段 `x500` 构型仍保留 MAVLink Gimbal Manager v2 接管。
5. **三路高帧率图像转发（`camera_relay_node`）与大场地 PX4 硬件地理围栏**：
   - 默认 `v2_tri_cam` 配置通过 `gz.transport13` 直接订阅并转发前后双目鱼眼相机（`omni_0`、`omni_1`，`480×480` 等距投影）及三轴云台高清窄视场相机（`camera_high`，`1280×720`）；通过参数 `camera_profile:=v1_legacy` 可切换回第一阶段相机话题。
   - `moving_target_arena.sdf` 场地地面尺寸扩展至 `2000 × 2000 m`，对应 `px4-blackbird.params` 中的水平地理围栏上限 `GF_MAX_HOR_DIST = 1500.0 m` 与垂直上限 `GF_MAX_VER_DIST = 75.0 m`（第一阶段 `px4-rc.params` 中垂直上限为 `70.0 m`）。
6. **分档心跳失联保护与先减速后返航切换**：
   - 常规飞行心跳超时默认 `heartbeat_timeout = 1.5 s`；当三维合速度不低于 `high_speed_threshold_mps = 100.0 m/s` 时，心跳超时收紧至 `high_speed_heartbeat_timeout = 0.5 s`。
   - 如果在高速平飞时直接切入 PX4 原生位置返航模式，原生控制器会限制最大倾角并将机头拉平，剩余高速动能容易迅速转化为剧烈爬升。为此，`blackbird` 构型在三维合速度高于 `failsafe_decel_handoff_speed_mps = 18.0 m/s` 时触发失联后，桥接节点会先进入 `FAILSAFE_DECEL` 阶段执行大坡度盘旋泄能与抬头气动制动。待合速度降至 `18.0 m/s` 以下（或减速阶段超时 `25.0 s`）后，再移交 PX4 原生 `NAV_RETURN_TO_LAUNCH` 完成返航着陆。

---

## 二、标准接口与速度控制档位

### 1. 订阅话题（输入接口）

| 话题名称 | 消息类型 | 期望频率 | 功能说明 |
| :--- | :--- | :--- | :--- |
| `/{drone_id}/fmu/in/trajectory_setpoint` | `geometry_msgs/msg/PoseStamped` | 10 ~ 100 Hz | **期望目标点（全局 ENU）**：输入三维位置 `(x, y, z)`（单位：m）。空中阶段收到低于 `0.3 m` 的期望高度时，节点先执行水平制动再切入自动垂直着陆与触地停桨。回调会直接丢弃非有限数值；当相邻期望点跳变达到 `40.0 m` 时，位置目标照常更新，但目标速度前馈估计会重置为零（该前馈水平速度上限为 `220.0 m/s`，垂直速度上限为 `35.0 m/s`）。 |
| `/{drone_id}/action` | `std_msgs/msg/String` | 10 Hz | **机动模式指令**：仅接受 7 个全大写字符串（`TAKEOFF`、`HOVER`、`RETURN`、`TRACK`、`INTERCEPT`、`ATTACK`、`PATROL`）；收到未定义枚举或小写字符串时输出告警并保持原动作。 |
| `/{drone_id}/heartbeat` | `std_msgs/msg/Empty` | 10 Hz | **中枢心跳信号**：收到首帧心跳后开启看门狗。地面预流阶段断联则中止起飞退回待命；升空后若超时（三维合速度低于 `100.0 m/s` 时为 `1.5 s`，不低于 `100.0 m/s` 时收紧至 `0.5 s`）则触发分级保护。 |
| `/{drone_id}/fmu/in/gimbal_setpoint` | `vision_pkg_interfaces/msg/GimbalSetpoint` | 10 Hz | **云台指向期望**：输入全局 ENU 视线方位角 `azimuth` 与仰角 `elevation`（单位：rad）并阻断非有限数值。第一阶段 `x500` 构型在天顶、天底奇异处冻结偏航，并将俯仰限幅在 `gimbal_min_pitch_deg = -52.0°` 至 `gimbal_max_pitch_deg = 15.0°` 之间经 MAVLink 驱动；第二阶段 `blackbird` 构型将仰角限幅在 `±(π/2 - 1e-3) rad` 内，按关节物理行程（俯仰 `-2.50 ~ 1.05 rad`）直接解算 Gazebo 舵机转角。 |

### 2. 发布话题（输出接口）

| 话题名称 | 消息类型 | 典型配置 | 功能说明 |
| :--- | :--- | :--- | :--- |
| `/{drone_id}/state` | `nav_msgs/msg/Odometry` | 随 PX4 透传（典型 `50 ~ 100 Hz`） | **无人机实时状态**：输出全局 ENU 位置、机体 FLU 姿态四元数、线速度与角速度（`blackbird` 构型转换为机头朝 `+X` 的平飞语义 FLU）；可按停机坪初始偏移补偿世界坐标。 |
| `/{drone_id}/omni_0/image_raw` 与 `camera_info` | `sensor_msgs/msg/Image` / `CameraInfo` | `480×480`，`10 Hz`（仿真时间） | **前向全向鱼眼相机**（`v2_tri_cam` 默认启用，朝向机头 `+X`）：等距投影，`horizontal_fov = π rad`，`best_effort` QoS，`frame_id` 为 `{drone_id}_omni_0_optical_link`。 |
| `/{drone_id}/omni_1/image_raw` 与 `camera_info` | `sensor_msgs/msg/Image` / `CameraInfo` | `480×480`，`10 Hz`（仿真时间） | **后向全向鱼眼相机**（`v2_tri_cam` 默认启用，朝向机尾 `-X`）：等距投影，`horizontal_fov = π rad`，`best_effort` QoS，`frame_id` 为 `{drone_id}_omni_1_optical_link`。 |
| `/{drone_id}/camera_high/image_raw` 与 `camera_info` | `sensor_msgs/msg/Image` / `CameraInfo` | `1280×720`，`15 Hz`（仿真时间） | **三轴云台高清窄视场相机**（`v2_tri_cam` 默认启用，随三轴云台转动）：针孔模型 `plumb_bob`，`horizontal_fov = 0.82 rad`，`best_effort` QoS，`frame_id` 为 `{drone_id}_camera_high_optical_link`。 |
| `/{drone_id}/camera/image_raw`、`/{drone_id}/gimbal_cam/image_raw` 及各自 `camera_info` | `sensor_msgs/msg/Image` / `CameraInfo` | `640×480`（前斜下视）/ `800×450`（云台），`25 Hz`（仿真时间） | **第一阶段兼容视觉话题**：设置 `camera_profile:=v1_legacy` 时启用前斜下视相机；三机模式下另需设置 `enable_gimbal_cam_relay:=true` 方可同时转发云台相机。 |
| `/{drone_id}/fmu/out/battery_raw` | `sensor_msgs/msg/BatteryState` | 随 PX4 透传 | 电池电压、电流与剩余电量比（`remaining` 范围 `0.0 ~ 1.0`）。 |
| `/{drone_id}/fmu/out/fc_status` | `diagnostic_msgs/msg/DiagnosticStatus` | `2 Hz`（`0.5 s` 节流） | 飞控状态摘要，消息 `name` 字段形如 `PX4 Bridge ({phase}/{action})`，附带 `nav_state`、`arming_state`、`ekf_aligned`、`geofence_breached`、`gimbal_configured`、`acc_ff` 与 `heartbeat_age_ms` 共 7 个键值。 |

> 说明：`omni_0`、`omni_1` 与 `camera_high` 的 `10 Hz / 15 Hz` 均为 Gazebo 仿真时间帧率（多机降速渲染时墙钟帧率按实时倍速等比降低）；`camera_relay_node` 输出时间戳已对齐系统墙钟并保留仿真帧间间隔。

### 3. 三档速度控制参数对照表（第二阶段默认值）

| 控制档位 | 适用动作指令 | 20 Hz 参考步长 (`max_step_*`) | 目标速度上限 (`blackbird`) | 失联保护机制 |
| :--- | :--- | :--- | :--- | :--- |
| **常规非交战档** | `TAKEOFF`、`HOVER`、`RETURN`、`TRACK`、`PATROL` | `1.5 m`（`max_step_default`） | **`30.0 m/s`** | 心跳超时阈值 `1.5 s`；`blackbird` 构型在三维合速度低于 `18.0 m/s` 时直接切 PX4 自主返航，高于 `18.0 m/s` 时先气动减速至 `18.0 m/s` 以下再返航 |
| **快速拦截档** | `INTERCEPT` | `5.0 m`（`max_step_intercept`） | **`100.0 m/s`** | 合速度不低于 `100.0 m/s` 时超时为 `0.5 s`，低于 `100.0 m/s` 时为 `1.5 s`；合速度大于 `18.0 m/s` 时先气动泄能至 `18.0 m/s` 以下再返航 |
| **末端攻击档** | `ATTACK` | `10.0 m`（`max_step_attack`） | **`200.0 m/s`** | 合速度不低于 `100.0 m/s` 时超时为 `0.5 s`，低于 `100.0 m/s` 时为 `1.5 s`；合速度大于 `18.0 m/s` 时先气动泄能至 `18.0 m/s` 以下再返航 |

> 注：将 `vehicle_profile:=x500` 与 `camera_profile:=v1_legacy`（或 `gz_model_prefix:=x500_v2_cam_test`）配合使用可切回第一阶段多旋翼位置控制链路与对应相机模型；由于当前 launch 文件未声明 `max_step_*` 启动参数，若需恢复 `4.5 / 7.6 / 12.4 m/s` 第一阶段速度档位，需通过节点 YAML 参数文件，或使用 `ros2 run flight_ctrl_pkg px4_bridge_node --ros-args` 配合 `-p` 参数依次传入 `max_step_default:=0.225`、`max_step_intercept:=0.38`、`max_step_attack:=0.62` 与 `control_hz:=50.0`。

---

## 三、目录结构

```text
flight_ctrl_pkg/
├── package.xml                          # 包元信息与依赖声明 (v0.2.2)
├── setup.py                             # 安装脚本（包含 launch、sim 资源、scripts 脚本与参数文件）
├── setup.cfg
├── README.md                            # 功能包说明与实测报告文档
├── flight_ctrl_pkg/
│   ├── __init__.py
│   ├── px4_bridge_node.py               # 100Hz uXRCE-DDS 桥接、blackbird SO(3) 执行器、分段失联与云台控制
│   ├── camera_relay_node.py             # 基于 gz.transport13 的三路与兼容两路图像实时转发节点
│   ├── dynamics_calibrator.py           # 动力学阶跃响应标定与 PX4 参数对照工具
│   └── coord_utils.py                   # 坐标与四元数变换、200 m/s 气动逆解、云台逆运动学与常规水平调节器
├── launch/
│   ├── flight_ctrl_single.launch.py     # 单机启动文件（默认 vehicle_profile:=blackbird，camera_profile:=v2_tri_cam）
│   ├── flight_ctrl_swarm.launch.py      # 三机启动文件（默认 H1(0,0)、H2(0,3)、H3(0,6) 与 9 路相机中继）
│   └── dynamics_calibrator.launch.py    # 动力学阶跃标定启动文件
├── scripts/
│   ├── env.sh                           # 自动激活 px4_ros2 Conda 环境、px4_msgs 与工作空间
│   ├── px4-blackbird.params             # blackbird 尾座物理构型 PX4 参数集（含 300 m/s EKF 上限与 14S 电池）
│   ├── px4_stage2_limits.patch          # PX4 v1.17 位置控制器参数上限扩展补丁（支持 250 m/s 与 100 m/s²）
│   ├── px4-rc.params                    # 第一阶段 x500 默认 PX4 参数集
│   ├── px4-rc.mavlink                   # PX4 启动后置参数钩子
│   └── start_px4_swarm.sh               # 启动 MicroXRCEAgent、Gazebo（支持按编号绑定渲染 GPU）与 PX4 SITL
├── sim/
│   ├── worlds/moving_target_arena.sdf   # 2000×2000 m 试验场与静态斜向背景风场 (0.8, -0.4, 0.0) m/s
│   ├── config/gz_bridge_swarm.yaml      # Gazebo-ROS 桥接参考配置
│   └── models/
│       ├── blackbird/                   # blackbird 尾座物理模型、升阻力插件参数、三维网格与三相机传感器
│       ├── x500_v2_cam_test/            # 挂载三路新视觉传感器的四旋翼验证机型
│       ├── x500_down_cam/               # 第一阶段前斜相机四旋翼机型
│       ├── red_target_uav/              # 红色靶机模型
│       └── arena_assets/                # 场地纹理资源
└── test/
    ├── test_coord_utils.py              # 气动逆解、滚转升力抑制、安全抬头拉起与坐标系转换单元测试
    ├── test_camera_relay.py             # 相机时间戳校准、QoS 与等距内参覆写单元测试
    ├── test_px4_bridge_failsafe.py      # 三档速度、分段超时先减速再返航、动作校验与最低跟踪高度单元测试
    └── test_dynamics_calibrator.py      # 标定采样均值与矢量加速度单元测试
```

---

## 四、编译、PX4 补丁与启动方式

### 1. PX4 固件参数上限补丁（仅需部署一次）

在编译第二阶段高速 PX4 SITL 前，需将 `scripts/px4_stage2_limits.patch` 合入 `PX4-Autopilot` 仓库并重新构建：

```bash
cd "$PX4_AUTOPILOT_DIR"
git apply /home/hkw/flying/ros2_ws_patrol/src/flight_ctrl_pkg/scripts/px4_stage2_limits.patch
make px4_sitl_default
```

### 2. 编译功能包与运行单元测试

```bash
source ./src/flight_ctrl_pkg/scripts/env.sh
colcon build --packages-select flight_ctrl_pkg
source ./install/setup.bash

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -v src/flight_ctrl_pkg/test
```

### 3. 单机启动（可选指定渲染 GPU）

通过环境变量 `CUDA_VISIBLE_DEVICES` 与 `GZ_GPU_ID` 可指定 Gazebo 无头传感器渲染所绑定的显卡：

```bash
# 终端 1：启动单机无头 Gazebo 与 blackbird PX4 SITL，使用 2 号 GPU 渲染图像传感器
CUDA_VISIBLE_DEVICES=2 GZ_GPU_ID=2 ./src/flight_ctrl_pkg/scripts/start_px4_swarm.sh 1 1 0 blackbird

# 终端 2：启动单机 100 Hz 飞控桥接与三路相机中继
source ./src/flight_ctrl_pkg/scripts/env.sh
ros2 launch flight_ctrl_pkg flight_ctrl_single.launch.py vehicle_profile:=blackbird gz_model:=blackbird_0
```

### 4. 三机集群启动（2000 m 场地 + 9 路并发相机）

```bash
# 终端 1：生成 3 架 blackbird 并启动对应 PX4 实例（默认停机坪 y = 0, 3, 6 m）
CUDA_VISIBLE_DEVICES=2 GZ_GPU_ID=2 ./src/flight_ctrl_pkg/scripts/start_px4_swarm.sh 3 1 0 blackbird

# 终端 2：启动三机飞控桥接与 9 路图像转发节点
source ./src/flight_ctrl_pkg/scripts/env.sh
ros2 launch flight_ctrl_pkg flight_ctrl_swarm.launch.py vehicle_profile:=blackbird
```

---

## 五、第二阶段 `blackbird` 与 `200 m/s` GPU 2 实测结果

以下所有结果均于 `2026-12-26` 在服务器 `PX4 v1.17.0`（含 `px4_stage2_limits.patch`）+ `Gazebo Harmonic 8.6.0`（绑定 2 号 GPU `NVIDIA GeForce RTX 3090`，无头硬件加速渲染）+ `px4_bridge_node` 完整联合仿真中测得。

### 1. 单元测试统计

- 运行命令：`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -v src/flight_ctrl_pkg/test`。
- 实测结果：全部 `38` 项单元测试在 `1.18 s` 内执行完毕并通过，没有失败或跳过的用例，仅包含两项来自第三方库 `lark` 的模块弃用警告。测试用例覆盖坐标转换、`compute_blackbird_so3_command()` 气动逆解、入弯垂直升力抑制、高空超 `90°` 滚转压升与直飞负迎角稳态压头、分段心跳先减速再返航切换以及相机时间基准校准。

### 2. 单机全任务剖面与高速失联端到端实测

单机全流程按先后顺序连续执行：起飞至约 `25 m` → `TRACK` 向西巡航 → `INTERCEPT` 加速至 `100 m/s` → `HOVER` 盘旋减速至低速 → `ATTACK` 向东 `200 m/s` 全速冲刺 → `RETURN` 高速大机动泄能返航至原点 → 垂直着陆停桨；随后在地面自动重新解锁起飞，加速至 `122.9 m/s` 后主动切断全部中枢心跳与设定点输入。

| 验证阶段 | 实测关键指标与行为说明 |
| :--- | :--- |
| **`TAKEOFF`** | 起飞准备与解锁正常完成，进入 Offboard 后 `10.0 s` 墙钟时间内平稳爬升至 `z = 26.3 m`（合速度降至 `2.0 m/s`）。 |
| **`TRACK`（`30 m/s` 档）** | 稳定加速并维持在 `26.4 ~ 29.9 m/s` 区间巡飞，高度保持在 `20.0 ~ 28.5 m`。 |
| **`INTERCEPT`（`100 m/s` 档）** | 连续平飞加速至峰值 `100.0 m/s`，高度维持在 `19.6 ~ 20.8 m`，未出现高度跳变。 |
| **`HOVER`（高速盘旋制动）** | 从 `98.0 m/s` 倾转至大坡度执行怠速油门（最小油门 `0.02`，约 `2.35 N`）诱导阻力泄能盘旋，降至 `50.0 m/s` 后自动抬头拉起减速，速度于进入该阶段后的墙钟第 `16.0 s` 与 `17.0 s` 降至 `23.9 m/s` 与 `24.4 m/s`，随后以 `28.2 m/s` 切入下一阶段。 |
| **`ATTACK`（`200 m/s` 档）** | 从全局 ENU 坐标 `x = -629.9 m` 处向东冲刺，实际达到最高合速度 **`199.95 m/s`**；全程高度维持在 **`18.5 ~ 25.9 m`** 之间，水平航向平稳，未触发地理围栏。 |
| **`RETURN`（`200 -> 0 m/s` 全自主返航）** | 在 `x = +363.8 m` 处以 `200.0 m/s` 切入返航，先执行协调大坡度盘旋减速，并在合速度低于 `50 m/s` 后切换至直立抬头气动减速与平飞回归。历时 `62.1 s` 墙钟时间到达原点上方水平偏差 **`1.6 m`** 处（高度 `20.0 m`、合速度 `5.9 m/s`），全程未触发地理围栏越界；随后执行垂直着陆，`LAND` 阶段耗时 `24.53 s` 墙钟时间完成停桨并回到 `GROUND/RETURN` 状态。 |
| **三路相机实时并发流** | 飞行至着陆期间实收帧数为：`omni_0` 共 **`1057`** 帧（`480×480`），`omni_1` 共 **`1054`** 帧（`480×480`），`camera_high` 共 **`1563`** 帧（`1280×720`）。 |
| **高速失联分段保护** | 重新解锁起飞并加速至 **`122.9 m/s`** 后切断全部心跳输入。桥接节点在断联后 **`0.564 s`**（墙钟时间，此时惯性合速度升至 `132.9 m/s`）进入 `FAILSAFE_DECEL` 阶段执行独立气动盘旋泄能；于断联后第 **`21.314 s`**（墙钟时间，处于减速阶段时长 `20.750 s`）降至 **`16.9 m/s`** 后移交 PX4 `FAILSAFE_RTL`，最终在断联后 **`116.87 s`**（墙钟时间）垂直触地停桨（全局 ENU 位置 `(0.8, 0.5, 0.0) m`）。 |

### 3. 三机 `blackbird` 集群与 9 路相机 GPU 2 并发实测

三架 `blackbird` 分别部署于全局 ENU 坐标 `H1(0, 0)`、`H2(0, 3)`、`H3(0, 6)`（单位：m）停机坪，在任务阶段按 `4.0 m` 高度分层（巡航分层目标 `18 / 22 / 26 m`，起飞阶段高度见下表）同步完成集群任务验证（3 架 PX4 与 Gazebo 9 路相机无头渲染在 2 号 GPU 下实测实时倍速约 `0.4x`）：

| 验证项目 | 三机实测结果（`drone_1 / drone_2 / drone_3`） | 约束与安全状态 |
| :--- | :--- | :--- |
| **起飞与对齐就绪** | 全部 EKF 对齐就绪耗时 `24.81 s`（墙钟时间）；初始全局 ENU 水平坐标分别为 `[0.016, 0.027]`、`[-0.006, 2.984]`、`[0.003, 6.042] m`；起飞到达 `23.5 / 27.6 / 27.9 m` | 机间最小三维距离 `3.06 m` |
| **`TRACK`（`30 m/s` 档）** | 实飞峰值合速度 `29.0 / 29.7 / 28.1 m/s` | 机间最小三维距离 `3.02 m` |
| **`INTERCEPT`（`100 m/s` 档）** | 三机实飞峰值合速度均为 **`99.7 m/s`** | 机间最小三维距离 `3.02 m` |
| **`RETURN`（同步返航）** | 返航抵达各自停机坪水平偏差分别为 **`1.89 / 6.62 / 2.84 m`**（墙钟耗时 `89.8 s`） | 全程最小机间三维距离 **`2.97 m`**，三机均未触发地理围栏越界 |
| **`LAND`（同步着陆）** | 三机均安全降落停桨并进入 `PX4 Bridge (GROUND/RETURN)` 状态（墙钟耗时 `63.6 s`） | 三机均正常降落并回到地面待命状态，无碰撞发生 |
| **9 路相机并发数据流** | `omni_0`: **`666 / 661 / 671`** 帧（`480×480`）；`omni_1`: **`670 / 657 / 668`** 帧（`480×480`）；`camera_high`: **`870 / 878 / 880`** 帧（`1280×720`） | 全部 9 路视觉话题在 2 号 GPU 下持续输出图像与内参 |

---

## 六、第一阶段多旋翼仿真配置、兼容接口与历史基准

1. **第一阶段多旋翼仿真配置与历史基准**：
   - 通过配置 `vehicle_profile:=x500` 与 `camera_profile:=v1_legacy`（并按需传入上述第一阶段速度与控制频率参数 `control_hz:=50.0`、`max_step_default:=0.225`、`max_step_intercept:=0.38`、`max_step_attack:=0.62`），仍可完整运行第一阶段 `50 Hz` 多旋翼位置前馈控制、`regulate_regular_horizontal()`（常规 `4.5 m/s`、`INTERCEPT 7.6 m/s`、`ATTACK 12.4 m/s`）、`PATROL` 限幅以及 `min_track_alt = 0.0` 默认配置。
   - 在 `x500` 构型与 PX4 `v1.17.0` 下的前期实测基准中，三档阶跃测试的 `2 s` 稳态速度均值分别为 `4.15 m/s`、`8.90 m/s` 与 `13.02 m/s`；`PATROL` 单机稳态均值 `4.151 m/s`；三机停机坪 `RETURN` 落地偏差分别为 `0.309 m`、`0.194 m`、`0.206 m`。
2. **与中枢、视觉模块配合事项**：
   - 节点默认按全局 ENU 坐标 `(0, 0)`、`(0, 3)`、`(0, 6)` 计算三机停机坪偏移；与联合仿真启动器对接时需保持 `3.0 m` 间距一致，或通过 `offset_y_drone_*` 参数对齐。
   - 视觉节点接入第一阶段前斜 35° 相机（`camera_profile:=v1_legacy`）时，第一版视觉节点可保持原有 `-p camera_mount_rpy:="[0.95993109, 0.0, -1.57079633]"` 配置；接入第二阶段 `blackbird` 时可订阅 `/{drone_id}/omni_0/image_raw`、`/{drone_id}/omni_1/image_raw` 与 `/{drone_id}/camera_high/image_raw`，并按模型挂载几何同步校核 `vision_pkg` 中的相机外参。
3. **PX4 多版本适配与无地面站支持**：
   - `versioned_px4_topic()` 在运行时自动识别 `_v1`（`v1.17+`）与无后缀（`v1.15.4`）DDS 话题；`BatteryStatus` 读取逻辑已避开 `v1.17.0` 废弃字段。`start_px4_swarm.sh` 支持将 `PX4_PARAM_*` 环境变量与 `px4-rc.mavlink` 一同注入，确保无地面站环境下 `NAV_DLL_ACT = 0` 生效。

---

## 七、版本修订记录

| 版本 / 阶段 | 日期 | 主要修改与验证内容 |
| :--- | :--- | :--- |
| **`0.2.2`（第二阶段集成）** | 2026-12-26 | 1. 完成 `blackbird` 尾座构型建模、`px4-blackbird.params` 参数集、`px4_stage2_limits.patch` PX4 参数上限扩展、`2000 × 2000 m` 世界场地及单机三路、三机九路相机接入；<br>2. 在 `coord_utils.py` 与 `px4_bridge_node.py` 中接入 `100 Hz` 连续悬停至 `200 m/s` SO(3) 气动逆解控制、平飞语义 FLU 状态转换与 `compute_blackbird_gimbal_joints()` 云台逆运动学解算，实现 `30 / 100 / 200 m/s` 分档，并加入高速转弯防抬升、防跨零反滚、超 `90°` 压升防冲顶以及低空优先拉起保护；<br>3. 实现分段心跳保护（合速度不低于 `100 m/s` 时收紧至 `0.5 s`）与 `FAILSAFE_DECEL -> AUTO_RTL` 先气动减速后返航的完整保护流程；<br>4. 完成 2 号 GPU 联合仿真测试：38 项单元测试全部通过；单机实飞达到 `199.95 m/s`，以 `1.6 m` 的返航水平偏差完成全自主着陆停桨，并在 `122.9 m/s` 断链测试中安全降落；三机集群与九路相机同步完成 `100 m/s` 拦截、自主返航停桨与稳定图像流传输。 |
| **`0.2.2`（低空下限解耦）** | 2026-12-16 | 将节点及两份启动文件的 `min_track_alt` 默认值统一调整为 `0.0`，取消桥接侧在 `TRACK` 与 `HOVER` 模式下原有的 `8.0 m` 最低高度限制；新增 `ros2 param set` 动态参数支持与显式启用钳位时的 `WARN` 节流告警。 |
| **`0.2.1`** | 2026-12-04 | 保持 `PATROL` 复用常规档限幅（`4.5 m/s`），新增 `regulate_regular_horizontal()`、7 动作全大写白名单以及非有限数值坐标与视线输入拦截，完成多节点联合启动与动作切换测试。 |
| **`0.2.0`** | 2026-11-30 | 将第一阶段 `max_step_default` 调整为 `0.225`（`4.5 m/s`），统一三机 `0 / 3 / 6 m` 停机坪偏移，补全 `.mavlink` 安装规则与动力学标定节点扩展。 |
| **`0.1.0`** | — | 初始版本，完成 50 Hz PX4 uXRCE-DDS 桥接、速度加速度前馈、相机转发与心跳超时 `RTL` 保护。 |
