# `flight_ctrl_pkg` — 课题二高速尾座飞控桥接与多机协同功能包

本功能包负责“课题二：移动目标跟踪与攻击”的飞控子系统，源码全部位于 `src/flight_ctrl_pkg/` 内，通过标准 ROS 2 话题与中枢模块（`center_node_pkg`）及视觉模块（`vision_pkg`）对接，保持既定话题名称与消息结构兼容。功能包默认启用高速尾座机型配置 `blackbird`（支持垂直起降、100 Hz 连续气动逆解姿态控制与 200 m/s 末端高速冲击），同时向下兼容第一阶段 `x500_v2_cam_test` 与 `x500_down_cam` 四旋翼构型。

---

## 一、核心功能

1. **100 Hz PX4 uXRCE-DDS 控制桥接**：
   - 直接订阅与发布 PX4 原生 DDS 话题，绕开 MAVROS 协议转发，默认以 `100.0 Hz` 下发控制指令。
2. **连续悬停至 `200 m/s` 气动逆解姿态控制（`blackbird` 构型）**：
   - 针对 `+X` 前拉尾座构型（控制器建模质量 `3.0 kg`、最大总推力 `117.72 N`、翼面积 `0.08 m²`），`coord_utils.compute_blackbird_so3_command()` 统一解算全包线期望姿态与推力。该解算涵盖低速矢量悬停、协调大坡度转弯、诱导阻力泄能盘旋、滚转过渡升力限制、路径曲率迎角前馈以及抬头气动制动，并由 `px4_bridge_node` 周期发布 `OffboardControlMode(attitude=True)` 与 `VehicleAttitudeSetpoint`。
   - 启用 `blackbird` 构型后，当相对起飞高度达到 `aero_takeoff_handoff_alt_m = 1.5 m` 或三维合速度达到 `3.0 m/s` 时，节点自动从 PX4 位置控制切入连续姿态与推力联合控制器（`compute_blackbird_so3_command()`），先以矢量推力完成垂直爬升加速，待三维合速度达到气动切换阈值（`34.0 m/s`）后过渡至水平高速巡飞。
   - **PX4 参数上限补丁说明**：使用 `blackbird` 构型开展 `200 m/s` 飞行仿真前，需先合入 `scripts/px4_stage2_limits.patch` 放宽 PX4 `mc_pos_control` 的 `@max` 上限并重新编译 PX4 SITL，使 `px4-blackbird.params` 中的限幅参数（如 `MPC_XY_VEL_MAX = 30.0 m/s`、`MPC_ACC_HOR_MAX = 20.0 m/s²`、`MPC_Z_VEL_MAX_DN = 5.0 m/s`）能够正常加载。同时将 `EKF2_VEL_LIM` 设为 `300.0 m/s`，避免 EKF2 在高速飞行时截断速度估计。
3. **三档速度限制与常规低空高度控制分工**：
   - `px4_bridge_node` 在 `100.0 Hz` 控制循环中，将按 `20.0 Hz` 基准定义的参考步长参数（`max_step_*`，单位：m）换算为速度上限，从而把档位划分为常规档 `30.0 m/s`、拦截档 `100.0 m/s` 与攻击档 `200.0 m/s`。
   - `TRACK` 与 `HOVER` 模式下默认关闭桥接侧最低高度限制（`min_track_alt = 0.0`），低空防撞高度保护统一由中枢模块负责。
4. **机身坐标转换与三轴云台逆运动学**：
   - 实时完成全局 ENU 与 PX4 局部 NED 互转，并在 `/{drone_id}/state` 中将 PX4 尾座悬停参考姿态通过 `quat_px4_hover_to_fuselage_flu_enu()` 转换为平飞前端朝前的机身 FLU 姿态。
   - 三机默认按照全局 ENU 水平坐标 `H1(0, 0)`、`H2(0, 3)`、`H3(0, 6)`（单位：m）补偿各自停机坪世界坐标偏移。
   - `blackbird` 构型通过 `coord_utils.compute_blackbird_gimbal_joints()` 将全局 ENU 视线期望反解为 Gazebo 三轴云台关节角，再由 Gazebo 关节位置控制器直接驱动，并关闭 PX4 原生 `MNT` 舵机覆盖；第一阶段 `x500` 构型仍保留 MAVLink Gimbal Manager v2 接管。
5. **多路图像转发（`camera_relay_node`）与大场地 PX4 硬件地理围栏**：
   - 默认 `v2_tri_cam` 配置通过 `gz.transport13` 直接订阅并转发前向、后向全向鱼眼相机（`omni_0`、`omni_1`，`480×480` 等距投影）以及三轴云台高清窄视场相机（`camera_high`，`1280×720`）。在 `blackbird` 模型的竖直悬停参考系（`base_link`）下，`omni_0` 沿机鼻方向安装在 `z = +0.22 m` 处（超出 `+0.214 m` 鼻尖端点 `0.006 m`），消除正中心视野遮挡。通过参数 `camera_profile:=v1_legacy` 可切回第一阶段相机话题，通过 `qos_reliability` 可在 `best_effort` 与 `reliable` 之间切换。
   - `moving_target_arena.sdf` 场地地面尺寸扩展至 `2000 × 2000 m`，对应 `px4-blackbird.params` 中的水平地理围栏上限 `GF_MAX_HOR_DIST = 1500.0 m` 与垂直上限 `GF_MAX_VER_DIST = 75.0 m`（第一阶段 `px4-rc.params` 中垂直上限为 `70.0 m`）。同时该参数集显式配置了 `14S` 高压锂电参数（`BAT1_N_CELLS = 14`、单节满电 `BAT1_V_CHARGED = 4.20 V`、单节空电 `BAT1_V_EMPTY = 3.30 V`，整包满电 `58.80 V`）。
6. **分档心跳失联保护与先减速后返航切换**：
   - 常规飞行心跳超时默认 `heartbeat_timeout = 1.5 s`（系统墙钟时间）；当三维合速度不低于 `high_speed_threshold_mps = 100.0 m/s` 时，心跳超时收紧至 `high_speed_heartbeat_timeout = 0.5 s`（系统墙钟时间）。
   - 如果在高速平飞时直接切入 PX4 原生位置返航模式，原生控制器会限制最大倾角并将机头拉平，剩余高速动能容易迅速转化为剧烈爬升。为此，`blackbird` 构型在三维合速度高于 `failsafe_decel_handoff_speed_mps = 18.0 m/s` 时触发失联后，桥接节点会先进入 `FAILSAFE_DECEL` 阶段执行大坡度盘旋泄能与抬头气动制动。待三维合速度降至 `18.0 m/s` 及以下（或减速阶段墙钟超时 `25.0 s`）后，节点切入 `FAILSAFE_RTL` 并下发 PX4 `NAV_RETURN_TO_LAUNCH` 指令完成返航着陆。

---

## 二、标准接口与速度控制档位

### 1. 订阅话题（输入接口）

| 话题名称 | 消息类型 | 期望频率 | 功能说明 |
| :--- | :--- | :--- | :--- |
| `/{drone_id}/fmu/in/trajectory_setpoint` | `geometry_msgs/msg/PoseStamped` | 10 ~ 100 Hz | **期望目标点（全局 ENU）**：输入三维位置 `(x, y, z)`（单位：m），回调会直接丢弃非有限数值。空中阶段收到低于 `0.3 m` 的期望高度时，节点先执行水平制动，再切入自动垂直着陆与触地停桨。相邻期望点跳变达到 `40.0 m` 时，位置目标照常更新，但目标速度前馈估计重置为零（该估计器的水平速度上限为 `220.0 m/s`，垂直速度上限为 `35.0 m/s`）。 |
| `/{drone_id}/action` | `std_msgs/msg/String` | 10 Hz | **机动模式指令**：仅接受 7 个全大写字符串（`TAKEOFF`、`HOVER`、`RETURN`、`TRACK`、`INTERCEPT`、`ATTACK`、`PATROL`）；收到未定义枚举或小写字符串时输出告警并保持原动作。 |
| `/{drone_id}/heartbeat` | `std_msgs/msg/Empty` | 10 Hz | **中枢心跳信号**：收到首帧心跳后开启看门狗。地面预流阶段断联则中止起飞退回待命；升空后若墙钟超时（三维合速度低于 `100.0 m/s` 时为 `1.5 s`，不低于 `100.0 m/s` 时收紧至 `0.5 s`）则触发分级保护。 |
| `/{drone_id}/fmu/in/gimbal_setpoint` | `vision_pkg_interfaces/msg/GimbalSetpoint` | 10 Hz | **云台指向期望**：输入全局 ENU 视线方位角 `azimuth`（东向为 `0`，逆时针为正）与仰角 `elevation`（向上为正，单位：rad），非有限数值会被直接阻断。第一阶段 `x500` 构型在天顶、天底奇异处冻结偏航，并将俯仰限幅在 `gimbal_min_pitch_deg = -52.0°` 至 `gimbal_max_pitch_deg = 15.0°` 之间经 MAVLink 驱动。第二阶段 `blackbird` 构型将仰角限幅在 `±(π/2 - 1e-3) rad` 内，按关节限位（俯仰 `-2.50 ~ 1.05 rad`、横滚 `±1.55 rad`）直接解算 Gazebo 舵机转角。 |

### 2. 发布话题（输出接口）

| 话题名称 | 消息类型 | 典型配置 | 功能说明 |
| :--- | :--- | :--- | :--- |
| `/{drone_id}/state` | `nav_msgs/msg/Odometry` | 随 PX4 透传（典型 `50 ~ 100 Hz`） | **无人机实时状态**：输出全局 ENU 位置、机体 FLU 姿态四元数、全局 ENU 线速度与机体 FLU 角速度（`blackbird` 构型已转换为机头朝 `+X` 的平飞语义 FLU）；位置输出可按停机坪初始偏移补偿世界坐标。 |
| `/{drone_id}/omni_0/image_raw` 与 `camera_info` | `sensor_msgs/msg/Image` / `CameraInfo` | `480×480`，`10 Hz`（仿真时间） | **前向全向鱼眼相机**（`v2_tri_cam` 默认启用，朝向平飞机头 `+X`；`blackbird` 模型下位于 `base_link` 原点沿机鼻方向 `z = +0.22 m` 处，超出鼻尖 `0.006 m`）：等距投影，`horizontal_fov = π rad`，默认 `best_effort` QoS（支持 `qos_reliability:=reliable`），`frame_id` 为 `{drone_id}_omni_0_optical_link`。 |
| `/{drone_id}/omni_1/image_raw` 与 `camera_info` | `sensor_msgs/msg/Image` / `CameraInfo` | `480×480`，`10 Hz`（仿真时间） | **后向全向鱼眼相机**（`v2_tri_cam` 默认启用，朝向机尾 `-X`）：等距投影，`horizontal_fov = π rad`，默认 `best_effort` QoS（支持 `qos_reliability:=reliable`），`frame_id` 为 `{drone_id}_omni_1_optical_link`。 |
| `/{drone_id}/camera_high/image_raw` 与 `camera_info` | `sensor_msgs/msg/Image` / `CameraInfo` | `1280×720`，`15 Hz`（仿真时间） | **三轴云台高清窄视场相机**（`v2_tri_cam` 默认启用，随三轴云台转动）：针孔模型 `plumb_bob`，`horizontal_fov = 0.82 rad`，默认 `best_effort` QoS（支持 `qos_reliability:=reliable`），`frame_id` 为 `{drone_id}_camera_high_optical_link`。 |
| `/{drone_id}/camera/image_raw`、`/{drone_id}/gimbal_cam/image_raw` 及各自 `camera_info` | `sensor_msgs/msg/Image` / `CameraInfo` | `640×480`（前斜下视）/ `800×450`（云台），`25 Hz`（仿真时间） | **第一阶段兼容视觉话题**：设置 `camera_profile:=v1_legacy` 时启用前斜下视相机；三机模式下另需设置 `enable_gimbal_cam_relay:=true` 方可同时转发云台相机。 |
| `/{drone_id}/fmu/out/battery_raw` | `sensor_msgs/msg/BatteryState` | 随 PX4 透传 | 电池电压（单位：V）、电流（单位：A）与剩余电量比例（`BatteryState.percentage` 字段，映射自 PX4 `remaining`，范围 `0.0 ~ 1.0`）。 |
| `/{drone_id}/fmu/out/fc_status` | `diagnostic_msgs/msg/DiagnosticStatus` | `2 Hz`（`0.5 s` 节流） | 飞控状态摘要，消息 `name` 字段形如 `PX4 Bridge ({phase}/{action})`，附带 `nav_state`、`arming_state`、`ekf_aligned`、`geofence_breached`、`gimbal_configured`、`acc_ff` 与 `heartbeat_age_ms` 共 7 个键值。 |

> 说明：`omni_0`、`omni_1` 与 `camera_high` 的 `10 Hz / 15 Hz` 均为 Gazebo 仿真时间帧率（多机降速渲染时墙钟帧率按实时倍速等比降低）；`camera_relay_node` 输出时间戳已对齐系统墙钟并保留仿真帧间间隔。

### 3. 三档速度控制参数对照表（第二阶段默认值）

| 控制档位 | 适用动作指令 | 20 Hz 参考步长 (`max_step_*`) | 目标速度上限（第二阶段默认参数） | 失联保护机制 |
| :--- | :--- | :--- | :--- | :--- |
| **常规非交战档** | `TAKEOFF`、`HOVER`、`RETURN`、`TRACK`、`PATROL` | `1.5 m`（`max_step_default`） | **`30.0 m/s`** | 三维合速度低于 `100.0 m/s` 时墙钟超时为 `1.5 s`（从高速档切入后在减速期间若仍不低于 `100.0 m/s`，超时仍为 `0.5 s`）；`blackbird` 构型在合速度不高于 `18.0 m/s` 时直接切 PX4 自主返航，高于 `18.0 m/s` 时先气动减速至 `18.0 m/s` 及以下（或墙钟超时 `25.0 s`）再返航 |
| **快速拦截档** | `INTERCEPT` | `5.0 m`（`max_step_intercept`） | **`100.0 m/s`** | 合速度不低于 `100.0 m/s` 时墙钟超时为 `0.5 s`，低于 `100.0 m/s` 时为 `1.5 s`；`blackbird` 构型合速度大于 `18.0 m/s` 时先气动泄能至 `18.0 m/s` 及以下（或墙钟超时 `25.0 s`）再返航 |
| **末端攻击档** | `ATTACK` | `10.0 m`（`max_step_attack`） | **`200.0 m/s`** | 合速度不低于 `100.0 m/s` 时墙钟超时为 `0.5 s`，低于 `100.0 m/s` 时为 `1.5 s`；`blackbird` 构型合速度大于 `18.0 m/s` 时先气动泄能至 `18.0 m/s` 及以下（或墙钟超时 `25.0 s`）再返航 |

> 注：将 `vehicle_profile:=x500` 与 `camera_profile:=v1_legacy` 配合使用，可切回第一阶段多旋翼位置控制链路与前斜下视相机；若需保留三路新相机但使用多旋翼构型，应设置 `vehicle_profile:=x500`、`camera_profile:=v2_tri_cam` 与 `gz_model_prefix:=x500_v2_cam_test`。由于当前 launch 文件未声明 `max_step_*` 启动参数，若需恢复 `4.5 / 7.6 / 12.4 m/s` 第一阶段速度档位，需通过节点 YAML 参数文件加载，或使用 `ros2 run flight_ctrl_pkg px4_bridge_node --ros-args` 配合 `-p` 参数传入 `max_step_default:=0.225`、`max_step_intercept:=0.38`、`max_step_attack:=0.62` 与 `control_hz:=50.0`。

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

### 4. 三机集群启动（`2000 × 2000 m` 场地与 9 路并发相机）

```bash
# 终端 1：生成 3 架 blackbird 并启动对应 PX4 实例（默认停机坪 y = 0, 3, 6 m）
CUDA_VISIBLE_DEVICES=2 GZ_GPU_ID=2 ./src/flight_ctrl_pkg/scripts/start_px4_swarm.sh 3 1 0 blackbird

# 终端 2：启动三机飞控桥接与 9 路图像转发节点
source ./src/flight_ctrl_pkg/scripts/env.sh
ros2 launch flight_ctrl_pkg flight_ctrl_swarm.launch.py vehicle_profile:=blackbird
```

### 5. 动力学阶跃响应标定（`dynamics_calibrator`）

`dynamics_calibrator.launch.py` 默认使用 `vehicle_profile:=blackbird`（读取 `scripts/px4-blackbird.params` 参数快照），并提供 `track_target_speed:=30.0`、`intercept_target_speed:=100.0` 与 `attack_target_speed:=200.0` 启动参数。其中 `step_dist` 默认值为适应第一阶段多旋翼的 `45.0 m`，在 `blackbird` 高速工况下建议显式传入 `step_dist:=650.0`。考虑到方框对角航点距离原点为 `√2 × step_dist`（`950.0 m` 时对角距原点约 `1343.5 m`）且高速段存在一定过冲，建议 `step_dist` 不超过 `950.0 m`，以使全航段保留在 `2000 × 2000 m` 地面区域与 `1500.0 m` 水平地理围栏之内：

```bash
# 终端 3（在单机仿真与桥接节点就绪后启动标定）：
source ./src/flight_ctrl_pkg/scripts/env.sh
ros2 launch flight_ctrl_pkg dynamics_calibrator.launch.py vehicle_profile:=blackbird step_dist:=650.0 cruise_alt:=20.0
```

---

## 五、第二阶段 `blackbird` 与 `200 m/s` 联合仿真测试结果

以下结果均于 `2026-12-26` 在联合仿真环境与单元测试中测得。仿真平台包含 `PX4 v1.17.0`（已合入 `px4_stage2_limits.patch`）、`Gazebo Harmonic 8.6.0`（绑定 `NVIDIA GeForce RTX 3090` 的 `2` 号 GPU 执行无头硬件渲染）与 `px4_bridge_node`，对应当前集成版本（已包含 `omni_0` 沿 `base_link` 机鼻轴移至 `z = +0.22 m` 以及显式 `14S` 电池配置）。

### 1. 单元测试统计

- 运行命令：`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -v src/flight_ctrl_pkg/test`。
- 实测结果：全部 `38` 项单元测试均执行通过，没有失败或跳过的用例（仅包含两项来自第三方库 `lark` 的模块弃用告警）。测试用例覆盖坐标与四元数转换、`compute_blackbird_so3_command()` 气动逆解、入弯垂直升力抑制、高空超 `90°` 滚转压升与直飞负迎角稳态压头、分段心跳先减速再返航切换、动力学标定参数快照选择以及相机时间基准校准。

### 2. 单机全任务剖面与高速失联端到端实测

单机全流程按先后顺序连续执行：起飞至约 `24 m` → `TRACK` 向西巡航 → `INTERCEPT` 加速至 `100 m/s` → `HOVER` 盘旋减速至低速 → `ATTACK` 向东 `200 m/s` 全速冲刺 → `RETURN` 高速大机动泄能返航至原点 → 垂直着陆停桨；随后在地面自动重新解锁起飞，加速至 `125.0 m/s` 后主动切断全部中枢心跳与设定点输入。

| 验证阶段 | 实测关键指标与行为说明 |
| :--- | :--- |
| **`TAKEOFF`** | 起飞准备与解锁正常完成，进入 Offboard 后 `9.6 s` 墙钟时间内平稳爬升至 `z = 24.0 m`（合速度降至 `1.9 m/s`）。 |
| **`TRACK`（`30 m/s` 档）** | 稳定加速并维持在 `26.0 ~ 29.5 m/s` 合速度区间巡飞，高度保持在 `19.2 ~ 25.2 m`。 |
| **`INTERCEPT`（`100 m/s` 档）** | 连续平飞加速至峰值 `100.0 m/s`，高度维持在 `19.5 ~ 20.7 m`，未出现高度跳变。 |
| **`HOVER`（高速盘旋制动）** | 从 `98.0 m/s` 倾转至大坡度并降至怠速油门（归一化最小油门 `0.02`，约 `2.35 N`）以诱导阻力盘旋泄能，速度降至 `50.0 m/s` 后自动抬头拉起减速。进入该阶段后墙钟第 `16.0 s` 速度降至谷值 `23.1 m/s`（触发抬头气动制动释放），随后在 `HOVER` 速度调节下于第 `17.0 s` 回升至 `26.6 m/s`，最终以 `28.6 m/s` 切入下一阶段。 |
| **`ATTACK`（`200 m/s` 档）** | 从全局 ENU 坐标 `x = -632.1 m` 处向东冲刺，实际达到最高合速度 **`200.01 m/s`**（终点位置 `x = 376.1 m`）；全程高度维持在 **`17.8 ~ 24.8 m`** 之间，水平航向平稳，未触发地理围栏。 |
| **`RETURN`（`200 m/s` 减速至着陆）** | 在 `x = +376.1 m` 处以 `200.0 m/s` 切入返航，先执行协调大坡度盘旋减速，并在合速度低于 `50 m/s` 后切换至直立抬头气动减速与平飞回归。历时 `61.2 s` 墙钟时间到达原点上方水平偏差 **`1.8 m`** 处（高度 `20.0 m`、合速度 `5.9 m/s`），全程未触发地理围栏越界；随后执行垂直着陆，着陆阶段（`LANDING`）耗时 `24.74 s` 墙钟时间完成停桨，节点诊断状态回到 `GROUND/RETURN`。 |
| **三路相机实时并发流** | 飞行至着陆期间实收帧数为：`omni_0` 共 **`1058`** 帧（`480×480`），`omni_1` 共 **`1054`** 帧（`480×480`），`camera_high` 共 **`1565`** 帧（`1280×720`）。 |
| **高速失联分段保护** | 重新解锁起飞并加速至 **`125.0 m/s`** 后切断全部心跳输入。桥接节点在断联后 **`0.806 s`**（墙钟时间，此时惯性合速度升至 `134.5 m/s`）进入 `FAILSAFE_DECEL` 阶段执行独立气动盘旋泄能；于断联后第 **`21.546 s`**（墙钟时间，减速阶段持续 `20.740 s`）降至 **`15.7 m/s`** 后切入 `FAILSAFE_RTL` 并移交 PX4 执行 `AUTO_RTL`，最终在断联后 **`124.20 s`**（墙钟时间）垂直触地停桨（全局 ENU 位置 `(0.5, 0.4, 0.0) m`）。 |

### 3. 巡逻方框、动态移动目标追击、云台成像与动力学标定专项实测

1. **巡逻方框与移动目标远距追击（>`1 km`）**：
   - 在 `100 × 100 m` 巡逻区域内的航点方框（实际角点 `(±42, ±42, 20) m`，边长 `84 m`）测试中，节点在 `PATROL` 模式下稳定巡航（峰值合速度 `29.3 m/s`，单轴最大水平坐标绝对值 `53.6 m`）并按序完成拐点切换。
   - 在连续移动目标追击测试中，依次向节点注入三段动态目标：西向 `18 m/s` 移动目标（`TRACK` 阶段峰值合速度 `29.8 m/s`，最小三维追踪距离 `34.0 m`）、斜向 `40 m/s` 目标（`INTERCEPT` 阶段峰值合速度 `99.0 m/s`，最小三维距离 `13.0 m`）与东向 `45 m/s` 远离目标（`ATTACK` 阶段追至距原点水平半径 `1152.0 m` 处时合速度达到 **`200.3 m/s`**，最小三维追击距离 `14.2 m`，未触发地理围栏）。测试全程 ROS 2 日志没有产生 `[WARN]` 或 `[ERROR]`。
2. **三轴云台跟踪与相机无遮挡图像检查**：
   - 读取实时渲染画面确认，在 `blackbird` 的 `base_link` 坐标系中将 `omni_0` 沿机鼻方向移至 `z = +0.22 m` 处（超出 `+0.214 m` 鼻尖端点 `0.006 m`）后，原中心区域鼻尖遮挡已完全消除；同时，在尾座悬停与停机姿态下朝向正下方的后向鱼眼相机 `omni_1` 视野清晰覆盖停机坪与跑道。
   - 通过 `/drone_1/fmu/in/gimbal_setpoint` 发送指向机库 `hangar_1`（全局 ENU 坐标 `(22.0, 16.0, 2.1) m`）的视线角指令后，`compute_blackbird_gimbal_joints()` 驱动 `camera_high` 在悬停尾座姿态下准确对准目标并清晰成像。
3. **由静止加速至 `200 m/s` 的气动响应、`14S` 电池消耗与阶跃标定报告**：
   - PX4 ULog 飞行记录与气动平衡分析表明，`14S` 电池在起飞至冲刺结束期间电压由 **`58.80 V`** 降至 **`56.78 V`**，剩余电量比例由 `0.999` 降至 `0.842`（即 `99.9%` 降至 `84.2%`）。在空中加速性能方面，由静止加速至 `100 m/s` 用距 `149.4 m`，加速至 `200 m/s` 耗时 `8.07 s`（仿真时间）、空中加速距离为 `1000.1 m`。实测俯仰倾角在 `49.87 m/s` 时为 `+4.44°`，在 `99.90 m/s` 时降至 `+0.77°`，在 `199.90 m/s` 平飞巡航时稳定在 `+0.44°`（对应归一化油门推力比 `0.526`）。
   - 在单卡无头硬件渲染联合仿真（`NVIDIA GeForce RTX 3090`）中运行 `dynamics_calibrator.launch.py`（`vehicle_profile:=blackbird`、`step_dist:=650.0`），输出 `scripts/px4-blackbird.params` 参数快照与三档仿真指标：`TRACK` 2 秒稳态均值 **`28.35 m/s`**（峰值 `29.98 m/s`），`INTERCEPT` 2 秒稳态均值 **`99.54 m/s`**（峰值 `99.94 m/s`），`ATTACK` 2 秒稳态均值 **`201.84 m/s`**（峰值 `209.14 m/s`），并自动完成 `RETURN` 与安全着陆。

### 4. 三机 `blackbird` 集群、9 路相机及 `x500` 兼容实测

三架 `blackbird` 分别部署于全局 ENU 坐标 `H1(0, 0)`、`H2(0, 3)`、`H3(0, 6)`（单位：m）停机坪，在任务阶段按 `4.0 m` 高度分层同步完成集群任务验证（3 架 PX4 SITL 实例与 9 路 Gazebo 相机传感器在单张 GPU 无头硬件渲染下并行完成全流程验证）：

| 验证项目 | 三机实测结果（`drone_1 / drone_2 / drone_3`） | 约束与安全状态 |
| :--- | :--- | :--- |
| **起飞与对齐就绪** | 全部 `EKF2` 对齐就绪耗时 `26.82 s`（墙钟时间）；初始全局 ENU 水平坐标分别为 `(-0.01, -0.017) m`、`(-0.001, 3.002) m`、`(0.001, 6.016) m`；起飞稳定高度分别到达 `22.9 / 27.4 / 30.4 m` | 机间最小三维距离 `4.25 m` |
| **`TRACK`（`30 m/s` 档）** | 仿真峰值合速度 `27.8 / 29.5 / 29.8 m/s` | 机间最小三维距离 `4.24 m` |
| **`INTERCEPT`（`100 m/s` 档）** | 仿真峰值合速度分别为 **`99.6 / 99.7 / 99.7 m/s`** | 机间最小三维距离 `4.24 m` |
| **`RETURN`（同步返航）** | 返航抵达各自停机坪水平偏差分别为 **`4.00 / 2.85 / 0.82 m`**（墙钟耗时 `77.6 s`） | 全程最小机间三维距离 **`4.22 m`**，三机均未触发地理围栏越界 |
| **垂直着陆（同步 `LANDING` 阶段）** | 三机均安全降落停桨并进入 `PX4 Bridge (GROUND/RETURN)` 状态（墙钟耗时 `62.9 s`） | 三机均正常降落并回到地面待命状态，无碰撞发生 |
| **9 路相机并发数据流** | `omni_0`: **`649 / 648 / 658`** 帧（`480×480`）；`omni_1`: **`653 / 654 / 657`** 帧（`480×480`）；`camera_high`: **`832 / 890 / 837`** 帧（`1280×720`） | 全部 9 路视觉话题在无头硬件渲染下持续输出图像与内参 |

- **第一阶段多旋翼与 `RELIABLE` QoS 兼容验证**：使用 `./src/flight_ctrl_pkg/scripts/start_px4_swarm.sh 1 1 1 auto` 启动 `x500_v2_cam_test` 机型，并配合 `flight_ctrl_single.launch.py vehicle_profile:=x500 camera_profile:=v2_tri_cam gz_model_prefix:=x500_v2_cam_test qos_reliability:=reliable` 运行。在 `6S` 电池配置下（启动电压 `25.20 V`），无人机起飞至 `8.51 m` 以上并执行 `PATROL`。三路视觉话题均以 `RELIABLE` 与 `VOLATILE` 策略发布，在匹配 `vision_pkg` 的 `RELIABLE`（队列深度 `5`）订阅者后，共接收 `omni_0` `134` 帧、`omni_1` `134` 帧与 `camera_high` `202` 帧，节点日志未产生 `[WARN]` 或 `[ERROR]`。

---

## 六、第一阶段多旋翼仿真配置、兼容接口与历史基准

1. **第一阶段多旋翼仿真配置与历史基准**：
   - 通过向 launch 文件传入 `vehicle_profile:=x500` 与 `camera_profile:=v1_legacy`（同时通过节点参数或 YAML 传入 `control_hz:=50.0`、`max_step_default:=0.225`、`max_step_intercept:=0.38`、`max_step_attack:=0.62`），仍可完整运行第一阶段 `50 Hz` 多旋翼位置、速度、加速度前馈控制与常规档水平调节器 `regulate_regular_horizontal()`。对应三档上限为常规档 `4.5 m/s`、`INTERCEPT` 档 `7.6 m/s` 与 `ATTACK` 档 `12.4 m/s`，且保留 `PATROL` 限幅与 `min_track_alt = 0.0` 默认配置。
   - 在 `x500` 构型与 PX4 `v1.17.0` 下的前期联合仿真基准中，三档阶跃测试的 `2 s` 滑动窗口（墙钟时间）稳态速度均值分别为 `4.15 m/s`、`8.90 m/s` 与 `13.02 m/s`；`PATROL` 单机稳态均值 `4.151 m/s`；三机停机坪 `RETURN` 落地偏差分别为 `0.309 m`、`0.194 m`、`0.206 m`。
2. **与中枢、视觉模块配合事项**：
   - 节点默认按全局 ENU 坐标 `(0, 0)`、`(0, 3)`、`(0, 6)` 计算三机停机坪偏移；与联合仿真启动器对接时需保持 `3.0 m` 间距一致，或通过 `offset_y_drone_*` 参数对齐。
   - 中枢模块（`center_node_pkg`）在 `PATROL` 模式下通常在 `100 × 100 m` 区域内发布方框航点（角点约 `(±42, ±42) m`），当目标攻击失败触发回退时可能下发 `RETURN` 指令，本桥接包已在对应工况下验证动作切换与返航响应正常。
   - **视觉相机 QoS 对齐说明**：`flight_ctrl_single.launch.py` 与 `flight_ctrl_swarm.launch.py` 在 `v2_tri_cam` 模式下默认以 `best_effort` 策略发布三路相机话题。由于现阶段 `vision_pkg` 节点以 `RELIABLE`（队列深度 `5`）策略订阅 `/{drone_id}/omni_0/image_raw`、`/{drone_id}/omni_1/image_raw` 与 `/{drone_id}/camera_high/image_raw`，联调时可在桥接启动命令中显式传入 `qos_reliability:=reliable` 保持兼容；若后续视觉侧切换为 `best_effort`，则可直接使用默认配置。接入第一阶段前斜 35° 相机（`camera_profile:=v1_legacy`）时，第一版视觉节点可继续使用 `-p camera_mount_rpy:="[0.95993109, 0.0, -1.57079633]"`。
3. **PX4 多版本适配与无地面站支持**：
   - `versioned_px4_topic()` 在运行时自动识别 `_v1`（`v1.17+`）与无后缀（`v1.15.4`）DDS 话题；`BatteryStatus` 读取逻辑已避开 `v1.17.0` 废弃字段。`start_px4_swarm.sh` 支持将 `PX4_PARAM_*` 环境变量与 `px4-rc.mavlink` 一同注入，确保无地面站环境下 `NAV_DLL_ACT = 0` 生效。

---

## 七、版本修订记录

| 版本 / 阶段 | 日期 | 主要修改与验证内容 |
| :--- | :--- | :--- |
| **`0.2.2`（第二阶段集成）** | 2026-12-26 | 1. 完成 `blackbird` 尾座构型建模（其中 `omni_0` 在 `base_link` 系下沿机鼻移至 `z = +0.22 m` 以消除鼻尖遮挡）、`px4-blackbird.params` 参数集（含 `300 m/s` EKF2 上限与显式 `14S` 电池参数）、`px4_stage2_limits.patch` 参数上限扩展、`2000 × 2000 m` 世界场地及多机多路相机接入；<br>2. 在 `coord_utils.py`、`px4_bridge_node.py` 与 `dynamics_calibrator.py` 中接入 `100 Hz` 连续悬停至 `200 m/s` SO(3) 气动逆解控制、平飞语义 FLU 状态转换、`compute_blackbird_gimbal_joints()` 云台逆运动学解算以及 `blackbird` 动力学阶跃标定参数化支持。控制器支持 `30 / 100 / 200 m/s` 分档，并涵盖入弯阶段垂直升力抑制、横向过载过零时防止滚转符号突变、高空必要时允许超过 `90°` 滚转角以产生向下载荷抑制爬升，以及低空优先拉起保护；<br>3. 实现分段心跳保护（合速度不低于 `100 m/s` 时收紧至 `0.5 s` 墙钟超时）与桥接 `FAILSAFE_DECEL -> FAILSAFE_RTL` 并移交 PX4 `AUTO_RTL` 的保护流程；<br>4. 完成 `NVIDIA GeForce RTX 3090` 无头联合仿真与全量回归验证：全部 38 项单元测试通过；单机仿真在 `ATTACK` 与移动目标追击中均超过 `200 m/s`（`200.01 m/s` 与 `200.3 m/s`），以 `1.8 m` 返航误差完成垂直着陆，在 `125.0 m/s` 断链测试中安全降落；三机集群与九路相机同步完成 `100 m/s` 拦截与自主返航着陆，并验证了 `x500_v2_cam_test` 与 `RELIABLE` QoS 视觉接口兼容。 |
| **`0.2.2-dev`（低空下限解耦）** | 2026-12-16 | 将节点及两份飞控启动文件（`flight_ctrl_single.launch.py` 与 `flight_ctrl_swarm.launch.py`）的 `min_track_alt` 默认值统一调整为 `0.0`，取消桥接侧在 `TRACK` 与 `HOVER` 模式下原有的 `8.0 m` 最低高度限制；新增 `ros2 param set` 动态参数支持与显式启用钳位时的 `WARN` 节流告警。 |
| **`0.2.1`** | 2026-12-04 | 保持 `PATROL` 复用常规档限幅（`4.5 m/s`），新增 `regulate_regular_horizontal()`、7 种机动动作的全大写白名单，以及非有限数值坐标与视线输入拦截，完成多节点联合启动与动作切换测试。 |
| **`0.2.0`** | 2026-11-30 | 将第一阶段 `max_step_default` 调整为 `0.225`（`4.5 m/s`），统一三机 `0 / 3 / 6 m` 停机坪偏移，补全 `.mavlink` 安装规则与动力学标定节点扩展。 |
| **`0.1.0`** | — | 初始版本，完成 50 Hz PX4 uXRCE-DDS 桥接、速度加速度前馈、相机转发与心跳超时 `RTL` 保护。 |

---

## 八、当前已实现范围与待确认清单（供跨组对齐）

### 1. 本功能包（`src/flight_ctrl_pkg/`）已完成的第二阶段改动

- **黑鸟构型建模与姿态控制**：完成 `blackbird` 前拉尾座物理模型与升阻力参数建模，将 `omni_0` 沿 `base_link` 机鼻方向移至 `z = +0.22 m` 处（超出 `+0.214 m` 鼻尖端点 `0.006 m`）以消除中心遮挡，并在 `px4-blackbird.params` 中显式配置 `14S` 电池参数（`BAT1_N_CELLS = 14`）。桥接层接入 `100 Hz` 连续 `compute_blackbird_so3_command()` 姿态与推力控制，实现由竖直起飞过渡至水平高速巡飞，覆盖 `30 m/s`、`100 m/s` 与 `200 m/s` 三档，并在无头硬件渲染联合仿真中达到 `200.01 m/s`（动态目标追击达 `200.3 m/s`）。
- **PX4 参数上限补丁与大场地围栏**：提供 `scripts/px4_stage2_limits.patch` 放宽 `mc_pos_control` 参数上限；在 `px4-blackbird.params` 中配置 `EKF2_VEL_LIM = 300.0 m/s`、`GF_MAX_HOR_DIST = 1500.0 m` 与 `GF_MAX_VER_DIST = 75.0 m`，并将 `moving_target_arena.sdf` 地面尺寸扩建为 `2000 × 2000 m`。在 `ATTACK` 模式下，桥接侧不对水平目标坐标执行 `1 km` 软围栏截断，允许在 PX4 `1500.0 m` 水平地理围栏范围内执行远程追击。
- **分级断联保护与多机接口兼容**：保留 7 种机动动作的全大写白名单、非有限数值输入拦截与 `min_track_alt = 0.0` 默认设置。心跳看门狗支持常规段 `1.5 s` 与高速段（三维合速度不低于 `100.0 m/s`）`0.5 s` 的墙钟超时阈值；高速失联后先进入桥接 `FAILSAFE_DECEL` 阶段执行气动泄能减速，再切入 `FAILSAFE_RTL` 并移交 PX4 执行 `AUTO_RTL` 自动返航着陆。同时保持 `/{drone_id}/state`（全局 ENU 位置与线速度、平飞 FLU 姿态与角速度）、`fc_status` 中的 `heartbeat_age_ms` 以及三机 `3.0 m` 停机坪偏移补偿输出。
- **多路相机、云台逆解与标定扩展**：完成单机三路（三机九路并发）`omni_0`、`omni_1` 与 `camera_high` 图像及内参中继，订阅 `vision_pkg_interfaces/msg/GimbalSetpoint` 并解算 Gazebo 三轴云台关节角；扩展 `dynamics_calibrator.launch.py` 支持 `blackbird` 三档标定，同时保持第一阶段多旋翼构型（包括搭载三路相机的 `x500_v2_cam_test` 与对应 `x500_down_cam` 的 `camera_profile:=v1_legacy` 配置）向下兼容。

### 2. 目前尚未实现、待定或由其他模块负责的项目

- **需求中标注待定或暂未定稿的条目**：
  1. **场地尚未扩建至 `3 km × 3 km`**：当前仿真场地与 PX4 地理围栏分别按 `2000 × 2000 m`（`±1000 m`）及 `1500.0 m` 半径实现，尚未扩展至 `3 km × 3 km`。后续是否将世界场地及中枢节点 `MAX_XY_DIST` 上限同步扩展至 `3 km × 3 km`，待总体需求进一步明确后再作调整。
  2. **暂未新增 `ATTACK_FAILED` 动作枚举与 `gimbal_state` 话题反馈**：按接口变更说明，`ATTACK_FAILED` 状态机转移尚未最终冻结，当前暂不修改 7 种机动动作白名单（中枢目前通过下发 `RETURN` 切回 `30 m/s` 常规档）；`gimbal_state` 角度反馈目前作为视觉侧非必需可选项暂未发布。
  3. **固定翼靶机模型与包外脚本保持现状**：当前联合仿真中敌方靶机仍沿用既有的四旋翼模型 `red_target_uav`，尚未替换为固定翼靶机模型；位于 `flight_ctrl_pkg` 包外的 `mock_nodes/start_swarm_sim.py` 本轮保持原样未作修改。
- **跨组联调依赖与验证边界**：
  1. **视觉模块（`vision_pkg`）联调配合条件**：当前 `vision_pkg` 默认以队列深度 `5`（ROS 2 默认 `RELIABLE` QoS）订阅三路相机图像，开展联合测试时可在桥接启动命令中显式传入 `qos_reliability:=reliable` 保持通信策略匹配（待视觉侧后续改用 `best_effort` 后可直接使用默认配置）。此外，`vision_pkg` 的相机安装旋转矩阵 `R_bc`（`camera_mount_matrix()`）与默认外参仍对应第一阶段下视/固定相机约定，全向搜索联调前需按 `blackbird` 的 `omni_0`、`omni_1` 与 `camera_high` 实际安装方向完成外参校核；若需在全链路中一并验证目标外形分类，需同步挂载权重文件 `uav_cls.pt`。
  2. **中枢模块（`center_node_pkg`）联调配合条件**：针对第二阶段高速工况，中枢侧需同步对齐多处逻辑与参数阈值，包括结合高速余速调整 `RETURN` 降落切换门限（当前为 `horiz_dist > 0.5 m`）与两段式速度门控、将 `HEARTBEAT_TIMEOUT` 与 `link_status` 的断联判定在高速段与桥接 `0.5 s` 墙钟超时对齐，以及根据大场地需求重新标定交战夹回围栏（基于 `PATROL_SIZE = 100.0 m` 与 `FENCE_BACKOFF = 1.0 m` 形成的当前基线，及 `MAX_XY_DIST = 1000.0 m`）。
  3. **仿真与真机验证范围**：现阶段全部测试结论均在 PX4 SITL 与 Gazebo Harmonic 无头硬件渲染环境下测得，尚未开展物理真机试飞；第一阶段前斜下视相机配置（`camera_profile:=v1_legacy`，对应 `x500_down_cam`）本轮已通过单元测试与启动参数检查完成回归验证，尚未在 Gazebo 联合仿真中重新执行该构型的全流程飞行验证。
