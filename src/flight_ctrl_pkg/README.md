# `flight_ctrl_pkg` — 课题二多旋翼飞控桥接与多机协同功能包

本功能包实现“课题二：移动目标跟踪与攻击”的飞控子系统。全部源码封装在 `src/flight_ctrl_pkg/` 目录内，通过标准 ROS 2 话题与中枢模块（`center_node_pkg`）和视觉模块（`vision_pkg`）交互，双方对接时无需改动彼此的源码。

---

## 一、核心功能

1. **50 Hz uXRCE-DDS 控制桥接**：
   - 直接订阅并发布 PX4 原生 DDS 话题，绕开 MAVROS 协议栈的转发环节，保持高频率的姿态与位置指令下发。
2. **位置期望与速度、加速度前馈控制**：
   - 通过 `OffboardControlMode` 同时下发三维位置期望以及速度、加速度前馈，配合三档速度限制与末端减速阻尼，兼顾日常平稳跟踪和高速拦截响应。
3. **世界坐标系换算与停机坪偏移补偿**：
   - 负责全局 ENU（东-北-天）与 PX4 局部 NED（北-东-地）之间的实时互转。三机协同默认按停机坪 `H1(0, 0)`、`H2(0, 3)`、`H3(0, 6)`（单位：m）计算每架飞机的位置偏移（`offset_x`、`offset_y`），也支持在启动时通过参数重新指定。
4. **控制 PX4 原生三轴稳像云台**：
   - 使用 MAVLink Gimbal Manager v2 协议自动完成云台握手并取得控制权，同时配合机载前斜 35° 导航相机和三轴稳像光电吊舱完成目标观测。
5. **低延迟相机图像转发（`camera_relay_node`）**：
   - 通过 `gz.transport13` 接收 Gazebo 图像流并直接封装为 ROS 2 图像与相机内参消息发布。
6. **起飞前安全检查与失联保护**：
   - 起飞前先检查 EKF2 姿态与航向是否收敛，并提前持续发送静止设定点指令以激活 Offboard 模式。升空后如果中枢心跳超时，或桥接进程意外退出，飞控会自动切换到 PX4 原生返航模式（`NAV_RETURN_TO_LAUNCH`，对应参数 `COM_OBL_RC_ACT=3`）。

---

## 二、标准接口与速度控制档位

飞控模块与中枢、视觉节点通过以下 ROS 2 话题通信：

### 1. 订阅话题（输入接口）

| 话题名称 | 消息类型 | 期望频率 | 功能说明 |
| :--- | :--- | :--- | :--- |
| `/{drone_id}/fmu/in/trajectory_setpoint` | `geometry_msgs/msg/PoseStamped` | 10 ~ 50 Hz | **期望目标点（全局 ENU）**：输入三维坐标 `(x, y, z)`（单位：m）；当期望高度 `z < 0.3 m` 时触发水平刹车并切入自动降落。 |
| `/{drone_id}/action` | `std_msgs/msg/String` | 10 Hz | **机动模式指令**：仅接受 7 个全大写合法枚举（`TAKEOFF`、`HOVER`、`RETURN`、`TRACK`、`INTERCEPT`、`ATTACK`、`PATROL`）；收到未定义或大小写不符的字符串时输出告警并保持原有动作档位。 |
| `/{drone_id}/heartbeat` | `std_msgs/msg/Empty` | 10 Hz | **中枢心跳信号**：连续超过 `heartbeat_timeout`（默认 `1.5 s`）未收到心跳时，在地面阶段会安全退回待命，在空中则会交给 PX4 执行自动返航与降落。 |
| `/{drone_id}/fmu/in/gimbal_setpoint` | `geometry_msgs/msg/Vector3` | 10 Hz | **云台指向期望**：`x` 为俯仰角（弧度，向下为负），`y` 为偏航角（弧度）。 |

### 2. 发布话题（输出接口）

| 话题名称 | 消息类型 | 发布频率 | 功能说明 |
| :--- | :--- | :--- | :--- |
| `/{drone_id}/state` | `nav_msgs/msg/Odometry` | 20 Hz | **无人机实时状态**：位置与姿态映射回全局 ENU 世界坐标（自动补回停机坪偏移），并输出线速度与角速度。 |
| `/{drone_id}/camera/image_raw` | `sensor_msgs/msg/Image` | 25 Hz | **斜向下 35° 的导航相机**：输出 `640×480` 彩色图像，供视觉节点检测地面与低空目标。 |
| `/{drone_id}/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | 25 Hz | 输出前斜相机的内参矩阵；视觉节点拿到这些参数后，结合相机的安装角度与高度信息，就能把像素坐标换算到世界坐标里。 |
| `/{drone_id}/gimbal_cam/image_raw` | `sensor_msgs/msg/Image` | 25 Hz | **三轴稳像光电吊舱**：输出 `800×450` 窄视场高清画面，供末端精细跟踪使用。 |
| `/{drone_id}/gimbal_cam/camera_info` | `sensor_msgs/msg/CameraInfo` | 25 Hz | 输出光电吊舱的相机内参矩阵。 |
| `/{drone_id}/fmu/out/battery_raw` | `sensor_msgs/msg/BatteryState` | 10 Hz | 发布 6S 电池的电压、电流与剩余电量。 |
| `/{drone_id}/fmu/out/fc_status` | `diagnostic_msgs/msg/DiagnosticStatus` | 10 Hz | 发布飞控健康状态信息，包括当前导航模式、是否解锁、EKF 是否收敛以及是否触发地理围栏。 |

### 3. 三档速度与控制参数对照表

`px4_bridge_node` 在 `50 Hz` 控制循环中仍按 `20.0 Hz` 的基准来换算单周期推进步长（`max_step_tick = max_step_* * 20.0 / control_hz`），并根据收到的动作指令切换以下三档参数：

| 控制档位 | 适用动作指令 | 20 Hz 参考步长 (`max_step_*`) | 水平速度上限 | 比例增益 `gain_p` | 最大拉距上限（虚拟目标点超前机体的最大距离） | 末端死区 | 垂直速度上限（上升 / 下降） | 前馈加速度上限（水平 / 垂直） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **常规非交战档** | `TAKEOFF`、`HOVER`、`RETURN`、`TRACK`、`PATROL` | `0.225 m` | **`4.5 m/s`** | `0.40` | `0.9 m` | `0.22 m` | `3.0 / 2.5 m/s` | `5.0 / 3.5 m/s²` |
| **快速拦截档** | `INTERCEPT` | `0.380 m` | **`7.6 m/s`** | `1.80` | `2.4 m` | `0.12 m` | `3.8 / 4.0 m/s` | `8.0 / 4.5 m/s²` |
| **末端攻击档** | `ATTACK` | `0.620 m` | **`12.4 m/s`** | `3.20` | `3.8 m` | `0.06 m` | `4.5 / 5.5 m/s` | `10.0 / 5.5 m/s²` |

> 说明：在 `scripts/px4-rc.params` 中，PX4 固件层还设置了 `MPC_XY_VEL_MAX = 14.0`、`MPC_XY_CRUISE = 6.5`、`MPC_ACC_HOR = 8.0`、`MPC_ACC_HOR_MAX = 10.5`、`MPC_TILTMAX_AIR = 55.0` 和 `MPC_YAWRAUTO_MAX = 180.0`，用来限制 PX4 飞控底层的最大水平速度、加速度、机身倾角和偏航角速度。

---

## 三、目录结构

```text
flight_ctrl_pkg/
├── package.xml                          # 包元信息与依赖声明 (v0.2.2)
├── setup.py                             # 安装脚本（包含 scripts 下的 .sh、.params 和 .mavlink）
├── setup.cfg
├── README.md                            # 功能包说明与实测基准文档
├── flight_ctrl_pkg/
│   ├── __init__.py
│   ├── px4_bridge_node.py               # 50Hz 飞控桥接、动作白名单、常规档水平限幅、云台接管与心跳保护
│   ├── camera_relay_node.py             # 把 Gazebo 相机图像转发为 ROS 2 话题
│   ├── dynamics_calibrator.py           # 动力学阶跃响应标定节点（支持三档测速与 PX4 ax/ay 采样）
│   └── coord_utils.py                   # 坐标变换、偏航控制、前馈及常规档水平调节器与多版本话题适配工具
├── launch/
│   ├── flight_ctrl_single.launch.py     # 单机桥接与双路相机启动文件
│   ├── flight_ctrl_swarm.launch.py      # 三机协同启动文件（默认 offset_y 为 0.0 m、3.0 m 和 6.0 m）
│   └── dynamics_calibrator.launch.py    # 动力学标定启动文件（默认边长 step_dist 为 45.0 m）
├── scripts/
│   ├── env.sh                           # 激活 ROS 2 与 PX4 路径（优先加载 px4_ros2 Conda 环境）
│   ├── px4-rc.mavlink                   # PX4 v1.17+ 启动后置钩子（确保 NAV_DLL_ACT=0 与调优参数生效）
│   ├── px4-rc.params                    # PX4 安全与动力学参数配置表
│   └── start_px4_swarm.sh               # 启动 Gazebo + MicroXRCEAgent + PX4 SITL（三机出生点 0/3/6 m）
├── sim/
│   ├── worlds/
│   │   └── moving_target_arena.sdf      # 试飞场地世界模型（停机坪位于 (0,0)、(0,3) 和 (0,6) m）
│   └── models/
│       ├── x500_down_cam/               # 挂载前斜相机与三轴稳像云台的四旋翼模型
│       ├── red_target_uav/              # 红色靶机模型
│       └── arena_assets/                # 场地与停机坪纹理资源
└── test/
    ├── test_coord_utils.py              # 坐标转换、前馈控制与 4.5 m/s 常规档限幅单元测试
    ├── test_camera_relay.py             # 相机时间基准对齐单元测试
    ├── test_px4_bridge_failsafe.py      # 失联返航、地面中断、三档速度、动作校验与高度参数单测
    └── test_dynamics_calibrator.py      # 标定节点稳态均值、矢量加速度与参数解析单元测试
```

---

## 四、编译与运行步骤

请在 ROS 2 工作空间的根目录下运行下列命令：

### 1. 编译功能包

```bash
source ./src/flight_ctrl_pkg/scripts/env.sh
colcon build --packages-select flight_ctrl_pkg
source ./install/setup.bash
```

### 2. 运行全部单元测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 colcon test --packages-select flight_ctrl_pkg --event-handlers console_direct+
colcon test-result --verbose
# 预期结果：共运行 29 项测试，全部通过，无错误或跳过
```

### 3. 单机仿真与动力学标定

```bash
# 终端 1：启动单机无头 PX4 软件在环仿真（SITL）+ Gazebo + MicroXRCEAgent
./src/flight_ctrl_pkg/scripts/start_px4_swarm.sh 1 1 1

# 终端 2：启动单机飞控桥接
source ./src/flight_ctrl_pkg/scripts/env.sh
ros2 launch flight_ctrl_pkg flight_ctrl_single.launch.py

# 终端 3：运行动力学三档阶跃实测（默认矩形边长为 45.0 m）
source ./src/flight_ctrl_pkg/scripts/env.sh
ros2 launch flight_ctrl_pkg dynamics_calibrator.launch.py step_dist:=45.0
```

### 4. 三机协同仿真启动

```bash
# 终端 1：在 (0,0)、(0,3) 和 (0,6) m 停机坪生成 3 架无人机并启动 PX4 SITL
./src/flight_ctrl_pkg/scripts/start_px4_swarm.sh 3 1 1

# 终端 2：启动三机飞控桥接与图像转发（默认 offset_y 为 0.0 m、3.0 m 和 6.0 m）
source ./src/flight_ctrl_pkg/scripts/env.sh
ros2 launch flight_ctrl_pkg flight_ctrl_swarm.launch.py

# 如果需要临时兼容 2 m 间距的停机坪，可以通过下面两个参数覆盖：
# POSE_STEP=2 ./src/flight_ctrl_pkg/scripts/start_px4_swarm.sh 3 1 1
# ros2 launch flight_ctrl_pkg flight_ctrl_swarm.launch.py offset_y_drone_2:=2.0 offset_y_drone_3:=4.0
```

---

## 五、机型动力学与停机坪实测基准（`PX4 v1.17.0` 软件在环仿真）

下面所有数值均在独立启动的 **PX4 `v1.17.0` + Gazebo Harmonic `8.6.0`** 仿真环境中配合 `px4-rc.params` 实测得到。

### 1. 运行时 PX4 参数核查结果（通过 `px4-param show` 读取）

| PX4 参数名 | 运行时读取到的值 | 作用说明 |
| :--- | :--- | :--- |
| `MPC_XY_VEL_MAX` | `14.0000` m/s | 允许的最大水平飞行速度 |
| `MPC_XY_CRUISE` | `6.5000` m/s | 自动航线下的基准巡航速度 |
| `MPC_ACC_HOR` | `8.0000` m/s² | 常规自主航线下的水平加速度上限 |
| `MPC_ACC_HOR_MAX` | `10.5000` m/s² | PX4 位置控制环允许达到的最大水平加速度（含 Offboard 模式） |
| `MPC_JERK_AUTO` | `18.0000` m/s³ | 轨迹平滑时的加加速度上限 |
| `MPC_YAWRAUTO_MAX` | `180.0000` deg/s | 自动转弯时的偏航角速度上限 |
| `MC_YAWRATE_MAX` | `220.0000` deg/s | 机体系下的最大偏航角速率 |
| `MPC_TILTMAX_AIR` | `55.0000` deg | 飞行过程中允许的最大机身倾角 |
| `GF_MAX_HOR_DIST` | `150.0000` m | 地理围栏允许飞出的最大水平距离 |
| `COM_OBL_RC_ACT` | `3` | Offboard 断联后的动作（`3` 表示执行 PX4 自动返航） |

### 2. 三档阶跃响应与 PX4 机载估计加速度实测 (`step_dist:=45.0`)

测试时让飞机沿边长 `45 m` 的矩形航线依次切换三档飞行，记录里程计和 PX4 估计加速度响应：

| 测试工况与指标 | 实测结果 | 测量来源与物理说明 |
| :--- | :--- | :--- |
| **常规非交战档 `TRACK` (`max_step_default=0.225` → `4.5 m/s`)** | 连续 `2 s` 稳态均值 **`4.15 m/s`**；峰值 **`4.25 m/s`** | 在 `45 m` 矩形第一边测得（`v0.2.1`）。接入 `regulate_regular_horizontal()` 的 S 型速度斜坡与 PX4 位置比例环反补后，消除了 `0.2.0` 版本因叠加 `MPC_XY_P=1.6` 拉距引起的速度冲高（`4.97 m/s` / `5.51 m/s`），稳定保持在 `4.5 m/s` 稳态约束与 `5.0 m/s` 峰值约束以内。这一段的里程计水平合加速度峰值为 `4.79 m/s²`，PX4 `ax/ay` 估计加速度峰值为 `4.52 m/s²`（第 95 百分位为 `3.39 m/s²`）。 |
| **快速拦截档 `INTERCEPT` (`max_step_intercept=0.38` → `7.6 m/s`)** | 连续 `2 s` 稳态均值 **`8.90 m/s`**；峰值 **`10.07 m/s`** | 在直角转入第二边时测得（包含切换档位后最大拉距放宽到 `2.4 m` 所引起的短时反馈超调）。里程计（`Odometry`）水平合加速度峰值为 `11.57 m/s²`，直接采样 PX4 `/fmu/out/vehicle_local_position` 得到的 `ax/ay` 水平合加速度峰值达到 **`11.80 m/s²`**（第 95 百分位达到 **`9.49 m/s²`**）。 |
| **末端攻击档 `ATTACK` (`max_step_attack=0.62` → `12.4 m/s`)** | 连续 `2 s` 稳态均值 **`13.02 m/s`**；峰值 **`13.26 m/s`** | 在直角转入第三边时测得。里程计（`Odometry`）水平合加速度峰值为 `10.07 m/s²`，PX4 估计的 `ax/ay` 水平合加速度峰值为 **`9.33 m/s²`**（第 95 百分位为 `8.84 m/s²`）。 |
| **偏航角速度峰值 $\dot{\psi}_{\text{max}}$** | **`177.4 deg/s`** | 在直角切换航向的瞬间测得，接近 `MPC_YAWRAUTO_MAX=180.0 deg/s` 上限。 |
| **最小转弯半径近似估算 $R_{\text{min}}$** | **`1.46 m`** | 由 `TRACK` 档稳态平飞速度（`4.15 m/s`）的平方除以整次测试测得的最大瞬时水平加速度（`11.80 m/s²`）估算得到的理论下限（若按可持续的 `10.5 m/s²` 计算约为 `1.64 m`）。 |

> **关于 `MPC_ACC_HOR=8.0` 与 `MPC_ACC_HOR_MAX=10.5` 的实测结论**：
> 虽然飞控桥接节点在 `INTERCEPT` 档对前馈加速度 `acc_cmd` 做了 `8.0 m/s²` 限幅，但进入 Offboard 模式同时发送位置期望、速度和加速度指令后，PX4 `PositionControl` 会把位置与速度误差的反馈控制量叠加到前馈上，最终统一按 **`MPC_ACC_HOR_MAX`（`10.5 m/s²`）** 钳位，并不会被限制在 `MPC_ACC_HOR`（`8.0 m/s²`）。实测 `INTERCEPT` 阶段 PX4 估计的水平合加速度 `ax/ay` 第 95 百分位达到 `9.49 m/s²`、瞬时峰值达到 `11.80 m/s²`，证实 `px4-rc.params` 里预留的 `10.5 m/s²` 加速能力可以发挥出来。

### 3. `PATROL` 限幅、`4.0 m/s` 动态追踪与动作切换专项验证

| 测试项目 | 实测数值 | 验证情况说明 |
| :--- | :--- | :--- |
| **`PATROL` 单机直线长段巡逻（`36 s` + 双路相机）** | `[5, 36] s` 稳态均值 **`4.151 m/s`**（`2 s` 滚动稳态最大 **`4.208 m/s`**），全段峰值 **`4.237 m/s`**；起步加速后 `03~06 s` 短时回落至 `3.828 m/s`，`06~36 s` 稳定保持在 `4.06 ~ 4.20 m/s` | `v0.2.1` 实测（`640×480` 下视相机与 `800×450` 云台相机同时正常转发）；超出 `4.5 m/s` 与 `5.0 m/s` 采样数均为 `0`。另在 `32 s` 巡逻中直接向 `/fmu/in/trajectory_setpoint` 与 `/gimbal_setpoint` 注入 `NaN`/`Inf` 均拦截告警且状态保持有限（稳态 `4.141 m/s`、峰值 `4.262 m/s`）。 |
| **`PATROL` 三机同步巡逻（`36 s`，加 3 路下视相机）** | 三机滚动 `2 s` 稳态最大水平速度分别为 **`4.216 / 4.185 / 4.213 m/s`**，峰值 **`4.384 / 4.359 / 4.362 m/s`**；最小机间三维间距 `2.923 m` | `v0.2.1` 联合 `center_node` 巡逻子区实测，三机超出 `4.5 m/s` 与 `5.0 m/s` 的采样数均为 `0`；同步完成 `TAKEOFF -> HOVER`（`10.577 s`）且无未知动作告警。另已验证四包协同全栈同启通过（`flight_ctrl_pkg` + `center_node_pkg` + `vision_pkg` + `algorithm_pkg`）。 |
| **交战与常规档双向切换（`INTERCEPT`/`ATTACK` ↔ `PATROL`/`HOVER`）** | `PATROL -> INTERCEPT` 加速至 `8.064 m/s`，切回 `PATROL` 后 **`0.784 s`** 降至 `5.0 m/s` 以下（后续峰值 `4.810 m/s`）；`ATTACK (11.894 m/s) -> PATROL` 用时 **`1.095 s`**（后续峰值 `4.876 m/s`）；`ATTACK (11.817 m/s) -> HOVER` 用时 **`0.954 s`**（后续峰值 `4.961 m/s`） | `v0.2.1` 单机双向切换实测。从常规巡逻仍可立即加速到拦截与攻击速度；切回 `PATROL` 或 `HOVER` 均在 `2 s` 内退出高速并无反弹超标。 |
| **`TRACK` 追赶 `4.0 m/s` 直线移动目标** | 稳态均值 **`4.164 m/s`**（滚动 `2 s` 稳态最大 `4.181 m/s`，峰值 **`4.188 m/s`**），稳态水平间距均值 `22.15 m`（范围 `20.70 ~ 23.22 m`） | `v0.2.1` 复飞后测试。跟踪与巡逻期间向 `/{drone_id}/action` 注入 `'patrol'`、`'PATROL '`、`'PATROLx'`、`'RESUME_PATROL'` 均触发未知动作告警并保持原动作档位。 |
| **`TRACK` 跟随 `4.0 m/s` 圆轨迹绕飞（半径 `12 m`）** | 稳态均值 **`4.083 m/s`**（标准差 **`0.021 m/s`**，峰值 **`4.159 m/s`**），半径误差均值 **`0.186 m`**，高度 `15.00 m`（标准差 `0.006 m`） | `v0.2.1` 实测数据。连续转弯工况下速度波动较 `0.2.0`（标准差 `0.17 m/s`）显著减小，未出现超出 `4.5 m/s` 采样点。 |
| **空中失联触发 PX4 原生 `RTL` 保护** | 距起飞点 `35.21 m` 断开心跳后 **`1.658 s`** 切入 `FAILSAFE_RTL`（`nav_state=5`），`25.058 s` 完成自主返航触地并 disarm，落地距起飞点 **`0.103 m`** | `v0.2.1` 实测验证空中失联保护逻辑保持完整生效。 |

### 4. 三机停机坪校准与同步返航着陆实测结果（`start_px4_swarm.sh 3 1 1` + `flight_ctrl_swarm.launch.py`）

| 无人机编号 | 停机坪目标 ENU 坐标（单位：m） | 起飞前 `/state` 实测 `(x, y)` | 同步 `RETURN` 触地停机位置 `(x, y, z)` | 返航落地水平偏差 `err_xy` |
| :--- | :--- | :--- | :--- | :--- |
| `drone_1` | `(0.0, 0.0)` | `(-0.018, -0.042)` | `(0.217, -0.220, 0.004)` | **`0.309 m`** |
| `drone_2` | `(0.0, 3.0)` | `(0.024, 3.029)` | `(-0.191, 2.968, -0.061)` | **`0.194 m`** |
| `drone_3` | `(0.0, 6.0)` | `(0.000, 5.988)` | `(-0.099, 5.819, -0.002)` | **`0.206 m`** |

---

## 六、与中枢及视觉模块配合说明

1. **`TRACK` / `HOVER` 高度保护分工（`min_track_alt` 参数默认 `0.0`）**：
   - `px4_bridge_node` 及 `flight_ctrl_single.launch.py`、`flight_ctrl_swarm.launch.py` 默认均将 `min_track_alt` 设为 `0.0`（关闭桥接侧 `TRACK`/`HOVER` 最低高度钳位），由中枢 `center_node` 的 `MIN_ALT`（`3.1 m`）统一负责非起飞降落状态的最低高度保护。
   - 关闭该静默钳位后，中枢发出的目标高度加 `0.5 m` 环绕偏移（如 `5.5 m` 目标对应 `6.0 m` 环绕）及三机避碰 `COLLISION_CLIMB_STEP = 2.0 m` 战术拉升可按原值生效；其余模式（`ATTACK`/`INTERCEPT`/`PATROL`/`TAKEOFF`/`RETURN`）同样不经过 `min_track_alt` 钳位。
   - 如需在特定试飞场景临时启用桥接侧下限，可通过启动参数 `min_track_alt:=3.1` 或运行时执行 `ros2 param set /px4_bridge_drone_1 min_track_alt 3.1` 即时生效；当 `min_track_alt > 0` 且实际触发钳位时，节点会节流输出 `WARN` 告警（标明原目标高度与钳位阈值）。
2. **与中枢及启动器配合时需要注意的停机坪坐标**：
   - 中枢节点发布期望目标、机动动作和心跳话题后，飞控节点会按第二节的协议直接执行，双方不需要修改接口结构。
   - 飞控模块默认按 `(0, 0)`、`(0, 3)` 和 `(0, 6)`（单位：m）计算三架无人机在世界坐标系里的停机坪偏移（与场地模型 `moving_target_arena.sdf` 以及中枢返航坐标 `home_y = my_index * 3.0` 一致）。与仿真总启动器配合测试三机飞行时，需要确认启动器同样按照 `3.0 m` 的间距生成三架飞机，否则二号机和三号机的上报坐标会出现固定偏差。
3. **视觉节点参数配置**：
   - 在启动视觉节点配合机载 `35°` 前斜相机运行时，可以通过下面这组参数传入相机的安装姿态和参考目标高度：
     ```bash
     ros2 run vision_pkg vision_node --ros-args \
       -p camera_mount_rpy:="[0.95993109, 0.0, -1.57079633]" \
       -p ground_z:=5.8
     ```

---

## 七、PX4 版本兼容性要点 (`v1.17.0` / `v1.15.4`)

1. **自动适配不同 PX4 版本的 DDS 话题后缀**：`coord_utils.py` 里的 `versioned_px4_topic()` 会在运行时读取每类 PX4 消息的 `MESSAGE_VERSION`（例如 `v1.17.0` 为 `_v1`，`v1.15.4` 为无后缀），自动拼出实际需要订阅或发布的话题名。
2. **电池消息兼容**：`px4_bridge_node.py` 已经不再读取 `v1.17.0` 中已废弃的滤波电流和电压字段，可以同时兼容 `v1.15.4` 和 `v1.17.0` 两个版本的 `BatteryStatus` 消息。
3. **无地面站环境下的自检与参数配置**：`setup.py` 会把 `scripts/*.mavlink` 一并安装进 ROS 2 包目录；`start_px4_swarm.sh` 在启动时把 `scripts/` 加入 `PATH` 并设置 `PX4_RC_PARAMS_POST`，在默认机型脚本执行完毕后自动将 `NAV_DLL_ACT` 设为 `0`，确保在没有地面站时也能顺利通过起飞前自检。
4. **配套仓库版本**：建议保证 `PX4-Autopilot` 与 `px4_msgs` 的版本配对（如 `v1.17.0` 配 `release/1.17`）；如果升级了 `px4_msgs`，请重新编译一次 `flight_ctrl_pkg`。

---

## 八、版本修订说明

| 版本 | 日期 | 主要修改内容 |
| :--- | :--- | :--- |
| **`0.2.2`** | 2026-12-16 | 1. 将 `px4_bridge_node.py`、`flight_ctrl_single.launch.py` 与 `flight_ctrl_swarm.launch.py` 中的 `min_track_alt` 默认值统一调整为 `0.0`（关闭 `TRACK`/`HOVER` 下的 `8.0 m` 静默钳位，由中枢 `MIN_ALT` 统一负责低空高度保护），避免干扰 `target_z + 0.5 m` 环绕偏置与避碰 `+2.0 m` 战术拉升；<br>2. 在 `px4_bridge_node.py` 中新增动态参数回调 `_on_params_changed()`，支持运行时通过 `ros2 param set` 修改 `min_track_alt`（拒绝负数、布尔值与非有限数），并在显式启用且触发钳位时输出节流 `WARN` 告警（含原值与钳位值）；<br>3. 扩展至 29 项单元测试并在 `PX4 v1.17.0` + 最新 `center_node` 三机仿真中实测通过：`5.5 m` 目标单机 `TRACK` 实飞稳定在 `5.985 m`（`+0.5 m`）；`5.0 m` 目标三机并发 `TRACK` 下实飞分离为 `5.484 m`、`7.485 m` 与 `9.487 m`；运行时 `ros2 param set` 修改 `6.5` 与恢复 `0.0` 即时生效。 |
| **`0.2.1`** | 2026-12-04 | 1. 保持 `PATROL` 复用常规非交战档限幅（`max_step_default=0.225` 对应 `4.5 m/s`，`gain_p=0.40`，`max_tether=0.9 m`），不新增单独档位分支；<br>2. 在 `coord_utils.py` 中新增常规档水平参考调节器 `regulate_regular_horizontal()`（含非有限数过滤）并接入 `px4_bridge_node` 常规分支，通过一阶低通平滑、加速度限幅与 PX4 位置环反补消除超调，并在交战档切回常规档时对齐虚拟位置与速度初值；<br>3. 为 `/{drone_id}/action` 增加 7 动作全大写精确白名单校验，并对期望坐标与云台输入补充 `NaN` 与 `Inf` 拦截，异常输入下告警并保持原状态；<br>4. `PX4 v1.17.0` 全流程实测通过（26 项单元测试、单机双相机/标定/双向切档/圆轨迹绕飞/失联 `RTL`、三机加相机巡逻返航及四包全栈同启）：`PATROL` 单机与三机稳态 `4.15 ~ 4.22 m/s`、峰值 `4.24 ~ 4.38 m/s`（超出 `4.5 m/s` 采样均为 0），交战档切回 `PATROL` 或 `HOVER` 在 `0.78 ~ 1.10 s` 内回落至 `5.0 m/s` 以下。 |
| **`0.2.0`** | 2026-11-30 | 1. 将非交战状态 `max_step_default` 由 `0.14`（`2.8 m/s`）提高至 `0.225`（`4.5 m/s`），并保持 `INTERCEPT`（`7.6 m/s`）与 `ATTACK`（`12.4 m/s`）限幅及各档增益不变；<br>2. 将 `flight_ctrl_swarm.launch.py` 与 `start_px4_swarm.sh` 的三机停机坪 Y 轴偏移统一为 `0.0 m`、`3.0 m` 和 `6.0 m`，同时保留通过启动参数修改偏移量的接口；<br>3. 补齐 `setup.py` 对 `scripts/*.mavlink` 的安装规则；<br>4. 升级 `dynamics_calibrator.py` 支持三档测速、PX4 `ax/ay` 直接采样及参数读取，并根据 PX4 `v1.17.0` 软件在环仿真的实测结果更新了第五节的性能基准数据，同时修正 `heartbeat_timeout`（`1.5 s`）等接口参数与术语说明。 |
| **`0.1.0`** | — | 初始版本，包含 50 Hz uXRCE-DDS 桥接、位置期望与速度、加速度前馈控制、相机图像转发、心跳超时保护与基础标定节点。 |
