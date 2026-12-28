# algorithm_pkg 算法包

本包计算无人机编队的规划点。输入目标位置、己方状态和战术指令，输出一个 ENU 点和动作标签，发布到 `/planning/target_pose`。本包不控制飞行器，不处理避障、姿态、油门和速度闭环。

测试：302 项通过（unit 266、scenario 21、sim 13、能力 2），生成 32 张证据图（宿主机纯 Python 测试与 Humble 容器内 `colcon test` 均已通过，3 项 Humble 实测探针通过）。真实视觉链路和多机 Gazebo 联调不在本包验收范围，见“已知限制”。

## 1. 快速开始

### 依赖

- ROS 2 Humble，用于节点和 launch。
- 工作区接口包 `vision_pkg_interfaces`（提供 `/vision/targets` 所需的 `TargetArray` / `Target` 消息定义）。
- Python 3.10 或更高版本。
- 纯 Python 测试需要 `pytest`、`matplotlib`。图表中文需要 `fonts-noto-cjk`；缺失时图表会生成，但中文会缺字形。
- 从仓库根目录执行命令，包路径为 `src/algorithm_pkg`。

### 构建与运行

```bash
cd ~/ros2_ws
colcon build --packages-select vision_pkg_interfaces algorithm_pkg
source install/setup.bash
ros2 launch algorithm_pkg algorithm.launch.py
```

本 launch 只启动算法节点。中枢、视觉、桥接和飞控由其它包启动，整栈顺序见仓库根目录的 README。

节点启动后默认 `HOVER`。收到 `/strategy/cmd` 的 `TRACK`、`INTERCEPT` 或 `ATTACK` 后发布规划点；`TAKEOFF`、`RETURN`、`PATROL` 不发布规划点。典型顺序是先 `TAKEOFF`，再 `PATROL` / `TRACK` / `INTERCEPT` / `ATTACK`，最后 `RETURN`。

### 测试

纯 Python 测试不需要 ROS，不需要 launch，也不需要中枢在线。下面的 `/usr/bin/python3` 是本项目主机的系统解释器；换机器时，换成你环境里装了 pytest 的 `python3` 或 venv 的 `python`。

```bash
# 全部
PYTHONPATH=src/algorithm_pkg /usr/bin/python3 -m pytest -q src/algorithm_pkg/test

# 单元测试，不出图
PYTHONPATH=src/algorithm_pkg /usr/bin/python3 -m pytest -q \
    src/algorithm_pkg/test/unit

# 情景测试，出图
PYTHONPATH=src/algorithm_pkg /usr/bin/python3 -m pytest -q \
    src/algorithm_pkg/test/scenario \
    --scenario-chart-dir /tmp/algorithm_scenario_charts

# 多帧仿真，出图
PYTHONPATH=src/algorithm_pkg /usr/bin/python3 -m pytest -q \
    src/algorithm_pkg/test/sim \
    --scenario-chart-dir /tmp/algorithm_scenario_charts

# 单条用例
PYTHONPATH=src/algorithm_pkg /usr/bin/python3 -m pytest -q \
    src/algorithm_pkg/test/unit/test_safety_guard.py::test_step_limited
```

测试结束后终端会打印“算法实测结果”和证据图路径。默认图目录是 `/tmp/algorithm_scenario_charts`，可以用 `--scenario-chart-dir` 改。

## 2. 系统定位

本包只负责一件事：根据输入算出一个规划点。中枢负责状态机、限幅和下发，飞控负责动力学执行，视觉负责目标定位。

| 项目 | 来源或去向 | 说明 |
|---|---|---|
| 目标位置 | `/vision/targets`（`TargetArray`）或 `/external/target_detected` | 用于速度估计和位置外推；仅接收 `source=HIGH(1)` 且 `class_id∈{0,1}` 目标 |
| 己方位置 | `/drone_<id>/state` | 用于计算距离、方向和锚点 |
| 战术指令 | `/strategy/cmd` | 决定本帧使用的动作 |
| 规划点 | `/planning/target_pose` | ENU 坐标和动作标签 |

ENU 原点由上游约定。本包不做坐标变换，也不定义原点，只要求目标位置和己方位置在同一坐标系。

本包不处理避障、姿态、油门、中枢状态机、中枢模式切换和飞控加速度限制。

## 3. 数据流与单帧处理

```text
 视觉目标          己方状态          战术指令
 /vision/targets   /drone_1/state    /strategy/cmd
     │                  │                 │
     └────────┬─────────┴─────────┬───────┘
              ▼                   ▼
     algorithm_node.py ……………… P4 ROS 适配层
       订阅消息 · 50 Hz 定时 · 发布 JSON · 记录日志
              │  纯 Python 数据，不含 ROS 类型
              ▼
     adapter_core.py ………………… P4 适配核心
       时间戳过滤 · 目标筛选/缓存 · 每机运行状态 · 锚点与过靶锁存
              ▼
     degrade_policy.py …………… P3 降级调度
       判断输入是否可用，确定 L0/L1/L2/L3
              ▼
     plan_policy.py ………………… P2 动作策略
       判断本帧是否发点、发哪个点、给出原因
              ▼
     algorithm_core.py …………… P1 几何计算
       速度估计 · 位置外推 · 拦截求解 · 边界裁剪
              ▼
     safety_guard.py ……………… P3 输出约束
       非有限值 · XY 边界 · 高度 · 跳变 · 最小距离 · 时间戳
              ▼
     /planning/target_pose  →  规划点消息
```

单帧流程：

1. 接收 `/vision/targets` 批量目标。由 `vision_gate` 过滤出 `source=HIGH(1)`、`class_id∈{0,1}`（排除 `OWN_UAV` / `UNKNOWN`）、`confidence ≥ vision_min_confidence`、方差/高度合法的目标，按最新 `stamp`、粘性 `target_id`、最高 `confidence` 择优选出单目标；若关联 `target_id` 切换，自动清空旧目标缓存后再过滤时间戳入队。时间戳为零、超前、倒退或含非有限值的帧被丢弃，不进入缓存，也不参与降级计数。
2. 50 Hz 定时器选择目标源。视觉在 `target_timeout=0.5 s` 内有新帧时优先使用视觉，否则使用 `/external/target_detected` 外部引导。
3. 每架飞机执行一次 `plan_drone()`：输入校验、更新降级级别、按级别规划、输出约束。
4. `point` 非空时发布 JSON。`stamp` 取发布时刻（输出护栏保证严格单调递增）；另带 `source_stamp` 表示该帧所用数据的源头时刻，没有来源时不带。
5. 中枢按自身模式和限幅执行。`/strategy/cmd` 的 `action` 决定中枢模式，并由中枢转发给桥接选择限幅档；接口 C 回显的 `action` 只用于 HOVER 点筛选和日志对照，不驱动模式，也不改变限幅。

只有 `algorithm_node.py` 依赖 ROS，其余模块可以在无 ROS 环境运行 pytest。

## 4. 代码分层

| 层 | 文件 | 职责 | 边界 |
|---|---|---|---|
| P4 | `algorithm_node.py` | 订阅、50 Hz 定时、发布 JSON、记录日志、废弃指令 warn | 不包含判断逻辑 |
| P4 | `adapter_core.py` | 时间戳过滤、目标缓存、ID 切换清缓存、视觉/外部选源、每机运行状态、HOVER/L2 锚点、ATTACK 过靶方向锁存、payload | 不执行降级和裁剪 |
| P3 | `degrade_policy.py` | 串联输入校验、状态机、分级规划、输出约束 | 不定义动作语义 |
| P3 | `validators.py` | 将输入分类为新鲜、过期、非法、倒退、丢失 | 不决定降级级别 |
| P3 | `degrade_fsm.py` | L0～L3 迁移、滞回、恢复计数 | 不发布点 |
| P3 | `safety_guard.py` | 六步输出约束，顺序固定 | 不修改 action，不重新规划 |
| P2 | `plan_policy.py` | 七种动作的发布规则与原因 | 不执行几何计算 |
| P2 | `plan_types.py` | `PlanResult` 类型与动作分组 | 不包含业务判断 |
| P2 | `plan_params.py` | 参数、默认值、合法性校验 | 其它模块不得硬编码参数 |
| P1 | `algorithm_core.py` | 预测、拦截求解、末段三维穿透点、转弯半径判定、边界裁剪，纯函数 | 不依赖 ROS，不包含动作策略 |
| P4 | `vision_gate.py` | `TargetArray` 来源/类别/置信度/协方差筛选与单目标择优 | 不修改坐标 |
| - | `launch/algorithm.launch.py` | 44 个启动参数 | 不得隐藏参数 |

ROS 依赖约束：`src/algorithm_pkg/algorithm_pkg/` 下，`import rclpy` 只允许出现在 `algorithm_node.py`。检查命令：

```bash
grep -rn "import rclpy" src/algorithm_pkg/algorithm_pkg/
```

`scripts/p4/`、`scripts/p5/`、`scripts/p7/` 是联调和仿真脚本，可以启动 ROS，不受该约束。

修改参数时的四处同步点：`plan_params.py`、`launch/algorithm.launch.py`、节点 `declare_parameter`、测试断言。只改一处会造成语义不一致。

## 5. 七种动作

`action` 有 7 个枚举值，来自 `/strategy/cmd`。

| 动作 | 处理方式 | 是否发点 |
|---|---|---|
| `TAKEOFF` | 坐标由中枢生成 | 否 |
| `RETURN` | 坐标由中枢生成 | 否 |
| `PATROL` | 坐标由中枢按 100 m × 100 m（高 20 m）生成，规划停发；速度沿用常规档 4.50 m/s | 否 |
| `HOVER` | 进入时捕获己方位置，之后持续发布固定锚点 | 是 |
| `TRACK` | 发布目标预测点（含 0.5 s 前向引导与 5 s 重捕获），不做 5 m standoff | 是 |
| `INTERCEPT` | 发布拦截点；不可达时发布尾随点 | 是 |
| `ATTACK` | >20 m 发布拦截点，≤20 m 发布三维射线穿透点（含近距过靶方向锁存）；无解时由适配层补保持点 | 视解算结果 |
| `RESUME_PATROL`（已废弃） | 校验层拒绝并告警提示改用 `PATROL`，保持原模式 | 否 |
| 未知动作 | 拒绝并记录告警，不修改当前模式 | 否 |

### HOVER

适配层在进入 HOVER 的第一帧捕获己方位置，之后每帧发同一个点，`reason=hover_hold`，`reachable=True`。锚点高度按 `[min_alt, max_alt]` 收边：低于 3 m 抬到 3 m，高于 50 m 压到 50 m。切出 HOVER 时清空锚点，下次进入重新捕获。

这样做的原因：中枢收不到新规划点时会保留上一帧最多 2 s。HOVER 持续发固定点可以覆盖中枢保留的上一帧点。中枢侧需要支持 HOVER 读规划点；本包不含中枢代码，联调前确认系统侧已实现。

### TRACK

目标身份未确认，或还没到攻击时机。TRACK 不做 standoff 偏移，避免与中枢 5 m 环绕叠加产生双重偏移。

- **可见阶段（NORMAL / 短丢失 L1）**：当目标速度已有效估计且非静止时，在预测位置基础上沿目标速度前向引导 `track_lead_sec=0.5` s（`reason="track_lead_point"`），帮助跟飞提前对准运动方向；单帧或静止目标自动退化为当前位置/预测位置（`reason="track_target_point"`）。
- **重捕获阶段（L2 `HOLDING` 前 5 s）**：中枢在视觉断流满 `VISION_EXPIRE=2.0` s 后切到重捕获档并用规划点直飞不环绕。为跨越中枢 2.0 s 切换窗并提供 3.0 s 连续追踪，`TRACK` 在进入 L2 后若距最后有效目标观测仍未超过 `track_recapture_sec=5.0` s，不立刻锁死入 L2 时的旧己方位置，而是继续按最后有效目标速度外推重捕获引导点（`reason="track_recapture_point"`，仍保留目标源头 `source_stamp`）；超时后回落 `l2_hold`。
- **步长与限幅**：`max_step_track=0.09` m/帧（50 Hz 下 4.5 m/s，由 20 Hz 时的 `0.225` ÷2.5 换算）；`v_max=4.50` 作兜底和巡航参考。视觉跟飞时中枢发给桥接的是视觉点，规划步长不参与；重捕获及纯规划点驱动时段按 `0.09` m/帧推进。

### INTERCEPT

计算目标未来位置。做法是解二次方程，取 `(0, t_go_max]` 内的正根，从早到晚逐个检查动力学可达性，输出第一个可达的拦截点。早根转不过来时继续试晚根。没有任何可达根时输出尾随点：目标运动方向后方 `d_tail=4 m` 处。尾随点 `reachable=False`，也要发布，因为目标下一帧改变方向后可能重新可达。

动力学可达性判定：

```text
R_min(v) = max(v² / a_max, v / omega_max)          # 最小转弯半径
R_req    = |d| / (2·sin(θ/2))                      # 到拦截点的等半径圆弧
R_req < R_min  →  动力学不可达
```

θ 是己方当前速度方向到拦截方向的转向角，`d` 是到拦截点的位移。所有根都不可达时按无解处理，输出尾随点，`reason=dynamic_infeasible_tail`。

边界条件：

- 调用方没传己方速度时跳过判定。
- 己方速度小于 0.5 m/s 时跳过判定。低速时 `R_min` 趋 0，强行判定会放过所有转弯。
- 判定只对 INTERCEPT 生效。

### ATTACK

远段（水平距离 > `attack_pass_distance=20.0 m`）与 INTERCEPT 使用同一拦截方程，速度上限取 `v_max_attack=12.40`；且不退化为尾随点，无解时策略层返回 `attack_no_solution`、适配层补当前位置保持点 `hold_attack_no_solution`。

末段（水平距离 ≤ `20.0 m`）按课题三物理撞击定义输出三维射线穿透点：优先以拦截交会点 `P_hit` 作为穿越基准（消除高速横穿靶切纯当前位置丢提前量的问题；单帧/静止目标退回 `P_target`），沿三维视线射线延伸 `10.0 m`（`P_cmd = base_point + u_3d × 10.0`，既保横穿精度也避免俯冲/爬升从目标下方偏离，`reason="attack_pass_through"`）；进入 `≤ 3.0 m` 近距时在适配层锁存三维穿出方向与基准锚点，过靶后单向穿出至穿透锚点，避免 180° 锯齿回折。同步放开两项此前会阻断撞击的限制：

- **放开 `0.5 m` 最小距离检查**：末段穿入目标 0.5 m 内不拒发，避免撞击瞬间急刹；
- **P2 不再把点先裁回 `own + max_step_attack`（50 Hz 下 `0.248 m`）**：仅保留演习区 XY 与 `z ∈ [3, 50]` 边界保护（穿越分支同样跳过护栏 `p_prev` 步长拉拽），让桥接 `gain_p=3.2` 获得足够拉距（实测待 Humble 闭环确认）。

ATTACK 暂不做动力学可达性判定（需先核对《第二版》撤回的 `a_max` 及不可达退避口径）。

### PATROL、已废弃动作与未知动作

`PATROL` 于 2026-12-04 替代 `RESUME_PATROL` 成为 7 个合法枚举之一：中枢在 100 m × 100 m、高 20 m 区域自主生成航点，规划侧按中枢动作处理——停止发布 `/planning/target_pose` 并清空保持锚点；`v_max_for("PATROL")` 返回常规档 `4.50 m/s`、`max_step_for("PATROL")` 沿用常规档 `0.09 m/帧`（50 Hz 下等效 `4.5 m/s`），禁止单开档位或沿用交战档限幅。中枢在 `TAKEOFF` 达标后内部自动切 `HOVER`，规划侧继续保持 `TAKEOFF` 不发点即可。

原 `RESUME_PATROL` 已从 `DEFERRED_ACTIONS` 与合法枚举移除，归入 `DEPRECATED_ACTIONS`：收到后校验层返回 `CMD_INVALID / cmd_deprecated_action`，节点打 warn 告警提示改用 `PATROL` 并维持原模式；策略层直接调用返回 `resume_patrol_deprecated`。

未知动作（拼写错误、空字符串、`None`）返回 `unknown_action` 并记录 warn 日志。不得把未知动作修正为 HOVER。

### 判定顺序

`plan_policy.plan()` 的内部顺序如下，在降级级别确定之后执行：

```text
 1. 归一化：strip + upper
 2. 已废弃（RESUME_PATROL） → resume_patrol_deprecated；不在 7 个枚举内 → unknown_action
 3. HOVER 且有己方位置       → 固定锚点，reason=hover_hold
 4. HOVER 且无己方位置/越界  → own_invalid / hover_out_of_envelope
 5. TAKEOFF / RETURN / PATROL → *_center_generated（停止发点）
 6. 未定占位动作（若有）     → deferred_action_unspecified
 7. 无目标                   → target_missing
 8. 目标无效                 → target_invalid
 9. 预测年龄 > max_pred_age  → target_too_old
10. 己方位置非法             → own_invalid
11. INTERCEPT/ATTACK 无速度  → velocity_unavailable
12. 拦截方程无解或不可达     → 尾随点（INTERCEPT）或 attack_no_solution（ATTACK）
13. 边界裁剪后无有效点       → constraint_rejected
14. 输出约束拒绝             → guard_* 原因
```

两个年龄参数含义不同：

- `max_age=1.0 s`：目标采样超过该年龄后不用于速度估计。
- `max_pred_age=0.45 s`：预测点超过该年龄后不发布。

目标年龄在 0.45～1.0 s 之间时进入 L1 外推。L1 把目标按匀速模型外推到当前时刻，再把当前时刻的目标快照交给策略层。

## 6. 降级与安全约束

| 级别 | 触发条件 | 输出 | 说明 |
|---|---|---|---|
| L0 `NORMAL` | 输入新鲜且合法 | 正常规划点 | 正常追踪 |
| L1 `EXTRAPOLATING` | 目标短期丢失，时长不超过 `t_extrap_max` | 外推点，沿用原动作 | 目标可能被遮挡 |
| L2 `HOLDING` | 外推超时，己方状态正常 | 固定锚点 | 停在进入 L2 时的位置 |
| L3 `NO_PLAN` | 己方状态中断、输入非法、无法降级 | 默认不发布；目标坏且己方有效时补固定保持点 | 规划失效，由中枢接管 |

L1 继续发外推点。L2 在进入时捕获己方位置，之后发同一个固定点，不跟目标点。L3 默认不发布；如果异常来自目标且己方状态有效，适配层补一个固定保持点，用来覆盖中枢保留的上一帧攻击或拦截点。己方状态失效时不补。

```text
                连续 n_enter=5 帧异常
  NORMAL ───────────────────────────► EXTRAPOLATING
     ▲  │                                   │
     │  │ 连续 5 帧异常且丢失 > 1.0s          │ 丢失 > t_extrap_max=1.0s
     │  └──────────────────────────► HOLDING ◄┘
     │                                   │
     │                                   │ 己方断流 / 目标非法
     │ 连续 n_recover=8 帧有效             ▼
     └──────────────────────────── NO_PLAN
         HOLDING ◄── 连续 n_exit=3 帧有效 ──┘
```

恢复不可跳级。回到 L0 的第一帧，跳变上限临时收紧为 `max_step_recover=0.08 m`，随后用 `n_recover_step=13` 帧逐步放开。

己方异常优先于目标异常：没有己方位置时，即使目标新鲜，也不计算拦截点。

时间戳过滤：

| 情况 | 原因 | 处理 |
|---|---|---|
| `stamp <= 0` | 发布端未填写时间戳 | 丢弃，`stamp_zero` |
| `stamp > now + 1e-6` | 时钟不同步 | 丢弃，`stamp_future` |
| `stamp < 上一帧` | 乱序或回灌 | 丢弃，`stamp_reversed` |

被丢弃的帧不进入缓存，也不参与降级计数。己方状态例外：没有时间戳时退回接收时刻判断新鲜度，并记录 warn。

## 7. 参数

全部参数在 `launch/algorithm.launch.py`，共 44 个。下表是关键运行值。

| 参数 | 默认值 | 单位 | 含义 | 来源 |
|---|---:|---|---|---|
| `v_max` | 4.50 | m/s | 兜底和巡航速度 | 本机实测 5.49，保守取 4.50 |
| `v_max_intercept` | 7.60 | m/s | 拦截速度上限 | 桥接 INTERCEPT 档 |
| `v_max_attack` | 12.40 | m/s | 攻击速度上限 | 桥接 ATTACK 档 |
| `a_max` | 9.79 | m/s² | 最大水平加速度 | 保持 9.79；PX4 v1.17 实测 P95=9.72、瞬时峰值 11.50（`MPC_ACC_HOR_MAX=10.5`）。若局部机动只跑到 `MPC_ACC_HOR=8.0`，`R_min` 会低估约 18% |
| `yaw_rate_max` | 3.009 | rad/s | 最大偏航角速度 | 本机实测 172.4°/s（飞控 README 实测 174.4°/s） |
| `t_go_max` | 8.0 | s | 最大拦截时间 | 初值 |
| `max_age` | 1.0 | s | 目标采样最大年龄 | 初值 |
| `max_pred_age` | 0.45 | s | 预测点最大年龄 | 0.5 s 边界会抖进 L1，取 0.45 |
| `t_extrap_max` | 1.0 | s | L1 外推上限 | 与 `max_age` 对齐 |
| `track_lead_sec` | 0.5 | s | TRACK 可见前向引导时间 | 沿目标速度外推；单帧/静止退化为纯目标点 |
| `track_recapture_sec` | 5.0 | s | TRACK 重捕获外推上限 | 覆盖中枢 `VISION_EXPIRE=2.0` s + 3.0 s 重捕获；超时后回落 `l2_hold` |
| `attack_pass_distance` | 20.0 | m | ATTACK 末段穿越水平切换距离 | 水平 ≤20 m 切穿越点 |
| `attack_pass_lead` | 10.0 | m | ATTACK 末段穿越点延伸距离 L | 满足 L ≥ 1.2×刹车距离 |
| `ego_timeout` | 1.0 | s | 己方状态最大年龄 | 刻意早于系统 failsafe 1.5 s，属安全侧降级 |
| `publish_rate_hz` | 50.0 | Hz | 规划定时器频率 | 与桥接 / 中枢 50 Hz 试点对齐，不要单独改 |
| `min_distance` | 0.5 | m | 目标最小距离 | 实测无抽搐或过冲 |
| `d_tail` | 4.0 | m | 尾随距离 | 实测可用 |
| `min_alt` / `safe_alt` / `max_alt` | 3 / 5 / 50 | m | 高度边界 | 与中枢一致 |
| `max_xy` | 1000 | m | 水平边界 | 与中枢 `MAX_XY_DIST` 一致 |
| `max_step` | 0.12 | m/帧 | 单帧位移兜底 | 50 Hz 下 6.0 m/s 换算（动作专用值优先） |
| `max_step_track` | 0.09 | m/帧 | TRACK 单帧位移 | 50 Hz 下等效 `4.5 m/s`（由 20 Hz `0.225` ÷2.5） |
| `max_step_intercept` | 0.152 | m/帧 | INTERCEPT 单帧位移 | 50 Hz 下等效 `7.6 m/s`（由 20 Hz `0.38` ÷2.5） |
| `max_step_attack` | 0.248 | m/帧 | ATTACK 单帧位移 | 50 Hz 下等效 `12.4 m/s`（由 20 Hz `0.62` ÷2.5） |
| `max_step_recover` | 0.08 | m/帧 | 恢复第一帧的跳变上限 | 50 Hz 下由 20 Hz `0.2` ÷2.5 |
| `n_enter` / `n_exit` / `n_recover` / `n_recover_step` | 5 / 3 / 8 / 13 | 帧 | P3 迟滞与恢复帧数 | 50 Hz 等时长缩放（分别约 100/60/160/260 ms） |
| `vision_topic` | `/vision/targets` | - | 视觉目标数组话题 | 与 `vision_pkg` 接口 A 一致 |
| `vision_max_var` | 100.0 | m² | 允许的最大位置方差 | 超过视为不可信 |
| `vision_min_z` | -1e-3 | m | 目标最低高度 | 地面目标可为 0；1 mm 容差吸收负零 |
| `vision_min_confidence` | 0.0 | - | 视觉目标最低置信度 | 默认 0.0（仅校验有限且在 `[0, 1]`） |

代码兜底值和 launch 不同：`PlanParams` 的 `v_max` / `v_max_intercept` / `v_max_attack` 兜底是 6.0，`a_max` 是 2.0，`yaw_rate_max` 是 90°/s，`track_lead_sec` / `track_recapture_sec` / `attack_pass_distance` / `attack_pass_lead` 代码兜底是 `0.0`。这些只用于单元测试和未加载 launch 的调试，不要拿来验收。

单帧位移按动作分档（50 Hz）：TRACK 0.09、INTERCEPT 0.152、ATTACK 0.248，`max_step=0.12` 只作兜底。层级顺序是：动作专用值优先，没有时用 `max_step`。`0` 表示不限幅，只用于调试。

## 8. 接口

订阅：

| 话题 | 类型 | 说明 |
|---|---|---|
| `/vision/targets` | `vision_pkg_interfaces/msg/TargetArray` | 新版视觉多目标数组（接口 A）；旧话题 `/vision/target_pose_cov` 与 `/vision/target_pose` 已废弃并移除订阅 |
| `/external/target_detected` | `geometry_msgs/PoseStamped` | 外部引导，视觉不新鲜时启用 |
| `/strategy/cmd` | `std_msgs/String` | JSON：`{"drone_id", "action"}` |
| `/drone_<id>/state` | `nav_msgs/Odometry` | 己方 ENU 位置和速度 |

视觉消息约定：

- 仅接收 `source == SOURCE_HIGH(1)` 且 `class_id ∈ {CLASS_FIXED_WING(0), CLASS_MULTIROTOR(1)}` 的目标；`SOURCE_OMNI(0)`、`CLASS_OWN_UAV(2)` 与 `CLASS_UNKNOWN(3)` 直接忽略。
- 使用每个 `Target.stamp` 作为目标观测时间戳（不直接用 `TargetArray.header.stamp` 覆盖）。
- `confidence` 非有限或超出 `[vision_min_confidence, 1.0]`、位置方差超过 `vision_max_var`、`position_covariance` 长度不为 36 或协方差/位置含非有限值直接丢弃。
- 同批多个合格目标按“最新 `stamp` → 粘性 `target_id ≥ 0` → 最高 `confidence`”择优选取单目标供当前单目标跟踪链路消费；关联 `target_id` 切换时清空旧目标缓存，避免跨目标计算虚假速度。
- 地面目标 `z=0` 可以进算法；发点由 `apply_constraints` 按动作最低高度处理。

发布：

| 话题 | 类型 | 字段 |
|---|---|---|
| `/planning/target_pose` | `std_msgs/String` | `drone_id`、`stamp`、`x`、`y`、`z`、`action`；有来源时附 `source_stamp` |

单话题，多机通过 `drone_id` 区分。每架飞机各有一个 publisher，均发布到同一话题。接口 C 即该话题。

`stamp` 取发布时刻，由 `safety_guard` 第 6 步保证严格单调递增；中枢用它判断消息新鲜度，它不表示数据有多旧。

`source_stamp` 取该帧规划实际使用的数据源头时刻，只用于联调溯源：

- 跟踪、拦截、攻击用目标采样的 `stamp`。
- HOVER、L2 固定点、L3 保持点和 ATTACK 保持点用当前己方状态的 `stamp`。
- 没有来源时不带这个字段。

2026-11-30 联控对接说明要求接口 C 的 `stamp` 改为发送时刻；本包按此实现，接口规范文本已同步。中枢如果仍要判断“数据有多旧”，应读 `source_stamp`；只读 `stamp` 会把 L1 外推点当成新数据。

JSON 只包含上述字段（`source_stamp` 有来源时才带）。`reason`、`level`、`reachable`、`guard_notes` 只出现在节点日志，不随消息发布。未发点时，通过日志 `本帧不发点：level=… reason=…` 查原因。

## 9. 已知限制与未决项

### 外部系统限制

1. 中枢收不到新规划点时会保留上一帧最多 2 s，实测 1.98 s。本包的 L3 保持点只能覆盖上一帧点，不能取消中枢的保留逻辑。`no_plan` 不等于立即停止。
2. 中枢 TRACK 是两态：视觉跟飞时用视觉点，并在 5 m 内做切向环绕；视觉丢失满 2 s 后切重捕获，改用规划点、直飞不环绕。丢失后的前 2 s 仍沿用最后一帧视觉点，距离近时也会绕这个位置，这段时间不能作为算法验收依据。
3. 接口 C 的 `action` 不驱动中枢模式，也不影响中枢限幅。中枢只在 HOVER 时用它筛选规划点（W-02）。驱动桥接限幅的是 `/strategy/cmd` 的 `action`，由中枢转发。
4. 常规动作下两层 `max_step` 同时生效：策略层以己方当前位置为基准限制一次，输出约束再以上一帧发布的点为基准限制一次，取更保守结果；仅 `ATTACK ≤ 20 m` 末段穿透分支为保障加速穿飞跳过这两层步长裁切与 `0.5 m` 拒发检查（仍保留 XY 与高度边界）。
5. mock 环境的实际限幅是 10 / 6 / 3 m/s，低于配置值。mock 实测速度不代表飞行器能力。

### 跨模块未决项

| ID | 状态 | 说明 |
|---|---|---|
| W-02 | 已完成 | 中枢 HOVER 分支已用 `resolve_hover_point` 优先读规划点（带 action 与 0.8 s 时效筛选），已合入 main。 |
| W-05 | 已统一 | 断联 failsafe 统一为 1.5 s：桥接 `heartbeat_timeout=1.5`，中枢 `link_status` 的 LOST 阈值也是 1.5。规划 `ego_timeout=1.0 s` 刻意早于 failsafe。 |
| W-06 | 已统一 | 停机坪统一为 (0,0)/(0,3)/(0,6)：world、`flight_ctrl_swarm.launch.py`、`start_px4_swarm.sh`、中枢 RETURN 与接口规范都已对齐。 |
| W-08 | 部分 | 算法已切换到 `/vision/targets`（`TargetArray` 接口 A，含协方差、`class_id`、`source` 与单目标择优）；真实视觉全链路未交付，目标高度方案与接口 §4 细节待视觉组确认。 |
| W-09 | 部分 | 中枢有动作白名单、`PATROL` 地面门禁及 `RESUME_PATROL` 废弃提示；算法已同步拒收 `RESUME_PATROL` 并接入 `PATROL`，但仍没有 GROUND 状态门。 |
| W-11 | 已说明风险 | `v_max_attack=12.40`、50 Hz 分档步长 `0.09/0.152/0.248` 已与桥接及中枢 50 Hz 试点对齐；`a_max=9.79` / `yaw_rate_max=172.4°/s` 与飞控 README PX4 v1.17 实测（`ax/ay` P95 `9.72`、瞬时峰值 `11.50`、`MPC_ACC_HOR_MAX=10.5`、yaw `174.4°/s`）基本一致。风险：若局部段受限于 `MPC_ACC_HOR=8.0`，`R_min` 会被低估约 18%。 |
| W-12 | 部分 | 非 TRACK 动作在 L2 发固定锚点；TRACK 在 `track_recapture_sec=5.0` s 内持续外推重捕获、超时后发 `l2_hold`；`action` 不切 HOVER，恢复时由谁切回原动作未定。 |

### 不在本包范围

- camera relay：因 protobuf 7.x 与 `gz.msgs10` 不兼容，接口 J/K 未交付。本包不修。
- `ATTACK` 6 m/s 横穿在旧版“纯拦截步长裁切 + 20 m 切纯当前位置”口径下会脱靶；目前通过 20 m 内三维拦截延伸穿透与过靶锁存已在纯 Python 滞后仿真中验证通过（最小脱靶 `0.003 m`），物理飞控/桥接实测仍待 Humble/Gazebo 闭环确认。
- ATTACK 暂不做动力学可达性判定（需先核对《第二版》撤回的 `a_max` 及不可达退避口径）；Humble 实机侧 `ATTACK` 飞行测速（≥8 m/s）待验证。
- 多机同目标的搜索扇区与重捕获队形（14 m 三角队形）由中枢负责，本包只输出目标点并保证同一目标下多机的模式、状态、FSM、锚点与过靶锁存互不串；多机 Gazebo 联调由系统集成方执行。
- 不做风模型、风速估计和风扰补偿。没有强风测试数据。
- 不恢复 Gazebo GUI。数据有三个方向的变化时，用 3D 路径图和 x-y 顶视图；Gazebo 截图不能代替过程图。

## 10. 测试

测试分五层，详细命令、图表规范和排障方法见 [docs/算法测试基本方法.md](docs/算法测试基本方法.md)。

| 层 | 数量 | 内容 |
|---|---:|---|
| 单元测试 | 266 | 几何、策略、降级、护栏、适配、参数、视觉门 |
| 情景测试 | 21 | 单点行为 7、场景定义 8、视觉门 6 |
| 多帧仿真 | 13 | 追逃降级、L3 保持、3 条多帧场景、级别覆盖汇总、3D 爬升、双机主攻/警戒、TRACK 跨切换窗重捕获、PATROL 交接与废弃拒收、ATTACK 横穿提前量穿透与过靶锁存（4/6 m/s 横穿与静止锁存） |
| 极限能力 | 2 | 能力基线（14.80 / 0.74）追逃命中与 ATTACK 速度对照，不是交付验收 |
| 联调脚本 | 3 个 | 节点冒烟、失效注入、多机隔离，需要 ROS |
| 物理仿真 | 4 个场景 + 探针 | PX4/Gazebo 闭环，需要容器 |

情景和多帧测试通过 `scenario_chart` 生成 32 张证据图，unit 测试不加载 matplotlib。图型选择、标题、标注和 3D 规则见测试方法第 5 节。

场景与仿真的行为测试使用 50 Hz 生产基线，参数从 `launch/algorithm.launch.py` 解析（`test/support/params.py`），不再手写第二份副本：`v_max_attack=12.40`、分档步长 `0.09/0.152/0.248`、`track_lead_sec=0.5`、`track_recapture_sec=5.0`、`max_pred_age=0.45`。另有一套能力基线（`v_max_attack=14.80`、`max_step=0.74`），只用于 `test/sim/test_capability_baseline.py`，说明速度和单帧位移的上限，不是交付验收结论。生产基线不能只看条数：改 launch 参数后，行为测试的期望值也要同步重算。

视觉门禁用 `test/support/vision_mock.py` 注入延迟、噪声和丢帧。mock 参数是假设值，不能把 mock 通过写成真实视觉通过。

## 11. 文档与本地复现材料

- 本文件：架构、接口、参数、已知限制。
- [docs/算法测试基本方法.md](docs/算法测试基本方法.md)：测试分层、调试、图表、Gazebo 验收。
- [docs/代码注释规范.md](docs/代码注释规范.md)：中文注释、术语和边界写法。
- [scripts/p4/README.md](scripts/p4/README.md)：ROS 联调脚本。
- [文档/课题二内部接口规范.md](../../文档/课题二内部接口规范.md)、[课题二-课题三-接口规范.md](../../文档/课题二-课题三-接口规范.md)：上下游接口。
- [文档/内部分工细节.md](../../文档/内部分工细节.md)：团队分工和物理参数依据。
- [docs/Jazzy开发与Humble交付指南.md](docs/Jazzy开发与Humble交付指南.md)：Docker/Humble 环境和 PX4 SITL。
- `docs/figures/`：4 张参考图，手工出图，不参与测试。

`.p5/` 是本地仿真工作区，不随包交付。当前证据图在 `.p5/evidence/charts`，验收日志在 `.p5/evidence/clean_env`，旧材料归档在 `.p5/archive`。文档里的 `.p5/` 路径只用于本机复现；拿到包后按交付版命令准备环境。

## 12. 未完成事项

1. **已对齐最新主线并落地本包适配。** 当前分支已合入 `origin/main`（`db048ff`）及 `origin/algorithm_pkg`（`7b28153`），并在 `algorithm_pkg` 内完成 50 Hz 定时器/分档步长（`0.09/0.152/0.248` m/帧）与 P3 迟滞帧数（`5/3/8/0.08/13`）换算、以及视觉接口 A `/vision/targets`（`TargetArray`）订阅与 `vision_gate` 适配；200 m/s 新机型参数、加权编队及三机协同攻击仍按需求挂起待联调确认。
2. **双机正式配置未落库。** 中枢、桥接和算法仍按 `drone_1..3` 启动；双机基线是用临时 2 架 PX4、2 路桥接和 3 机节点（drone_3 静默）跑通的，还没有正式的 2 机 launch 和双机探针。
3. **TRACK 本包改动与新需求跟进见汇总文档。** 算法侧已保持 `max_step_track=0.09`（50 Hz 等效 `4.5 m/s`）、`track_lead_sec=0.5`（可见前向引导）、`track_recapture_sec=5.0`（跨越中枢 `VISION_EXPIRE=2.0` s 切换窗连续重捕获，超时回落 `l2_hold`），以及 `a_max=9.79` 的实测依据与风险注释。最新跨包问题、接口 A §4 确认项与 200 m/s 新需求背景同步见 [联调测试与跨包问题汇总-2026-12-27.md](docs/联调测试与跨包问题汇总-2026-12-27.md)。
4. **真实视觉未打通。** camera relay（P5-01）仍因 protobuf 与 `gz.msgs10` 不兼容而阻塞；视觉门测试用 mock，真实视觉下的双机不能验收。
5. **三机/多机 Gazebo 不在本包范围。** 三机由中枢负责；本包只保证同一目标下各机的模式、状态、FSM、锚点和发布互不串。
