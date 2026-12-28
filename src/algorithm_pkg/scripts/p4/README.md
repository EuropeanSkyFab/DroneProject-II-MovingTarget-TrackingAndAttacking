# ROS 联调脚本

这些脚本不参与 `colcon test`，用于验证 ROS 节点之间的话题、字段、时间戳和多机隔离。全部在 Humble 容器中运行，宿主机只编辑。

由于 `algorithm_pkg` 已接入 `vision_pkg_interfaces/TargetArray`（`/vision/targets`）与 50 Hz 定时器，运行脚本前必须先编译 `vision_pkg_interfaces` 和 `algorithm_pkg` 并 `source install/setup.bash`：

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select vision_pkg_interfaces algorithm_pkg
source install/setup.bash
export ROS_DOMAIN_ID=0
```

在 `p5_sitl` 容器里时，直接进容器，source 对应工作区的 `install/setup.bash` 后运行。

| 脚本 | 用途 |
|---|---|
| `smoke_node.py` | 单节点冒烟：以 50 Hz 发 `/vision/targets`（`TargetArray`）/B/D/E，断言接口 C 字段、时间戳、50 Hz `TRACK` 步长 `0.09`、动作、ATTACK 保持点 |
| `fault_injection.py` | 7 类失效注入（50 Hz 频率），断言 L1/L2/L3 与恢复；日志写到 `$INTEGRATION_LOG`（默认 `algo.log`） |
| `three_drone.py` | 三机隔离：1 个节点、3 个 `drone_id`（`/vision/targets` + 50 Hz），断言不同飞机之间互不影响 |

所有脚本都需要先在另一终端通过 `ros2 launch algorithm_pkg algorithm.launch.py` 启动被测节点，且每次测试建议针对新启动的节点运行（避免上一轮 `HOVER` 状态残留干扰）。测试分层见 [算法测试基本方法](../../docs/算法测试基本方法.md)。
