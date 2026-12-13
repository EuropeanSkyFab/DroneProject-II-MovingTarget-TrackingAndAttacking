#!/usr/bin/env bash
# 在 p5_sitl 容器内一键拉起无头三机整栈，执行 P-1 ～ P-8 采集并安全清理进程。
set -euo pipefail

WS=/root/ros2_ws
LOG_DIR=/tmp/p1_p8_logs
DATE_TAG="${DATE_TAG:-2026-12-11}"
P1_DURATION="${P1_DURATION:-300}"

set +u
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
source "$WS/.p5/main_ws/install/px4_msgs/share/px4_msgs/local_setup.bash"
set -u

export PX4_AUTOPILOT_DIR="$WS/.p5/px4_v117/PX4-Autopilot"
export PATH="$WS/.p5/third_party/uxrce_agent_install/bin:$PATH"
export LD_LIBRARY_PATH="$WS/.p5/third_party/uxrce_agent_install/lib:${LD_LIBRARY_PATH:-}"
export ROS_DOMAIN_ID=0
export PYTHONUNBUFFERED=1
export RCUTILS_LOGGING_BUFFERED_STREAM=0

PIDS=()
cleanup() {
    echo "[CLEANUP] 停止整栈与残留仿真进程..."
    for pid in "${PIDS[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
    for pat in \
        'px4_sitl_default/bin/px4' \
        'gz sim' \
        'MicroXRCEAgent' \
        'px4_bridge_node' \
        'camera_relay_node' \
        'center_node' \
        'algorithm_node'; do
        pkill -TERM -f "$pat" 2>/dev/null || true
    done
    sleep 2
    for pat in \
        'px4_sitl_default/bin/px4' \
        'gz sim' \
        'MicroXRCEAgent' \
        'px4_bridge_node' \
        'camera_relay_node' \
        'center_node' \
        'algorithm_node'; do
        pkill -KILL -f "$pat" 2>/dev/null || true
    done
    chown -R 1000:1000 "$WS/src/algorithm_pkg/docs" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 清理陈旧实例与上一次残留进程
cleanup >/dev/null 2>&1 || true
rm -rf /tmp/px4_sitl_instances "$LOG_DIR"
mkdir -p "$LOG_DIR"

echo "[1/5] 启动无头 PX4 SITL x3 + Gazebo + MicroXRCEAgent..."
"$WS/src/flight_ctrl_pkg/scripts/start_px4_swarm.sh" 3 1 1 \
    > "$LOG_DIR/start_px4_swarm.log" 2>&1 &
PIDS+=($!)

echo "[2/5] 等待三机 PX4 uXRCE-DDS 状态话题..."
for i in $(seq 1 90); do
    topics=$(ros2 topic list 2>/dev/null || true)
    if echo "$topics" | grep -q '^/fmu/out/vehicle_status' \
       && echo "$topics" | grep -q '^/px4_1/fmu/out/vehicle_status' \
       && echo "$topics" | grep -q '^/px4_2/fmu/out/vehicle_status'; then
        echo "  PX4 DDS 就绪 (${i}s)"
        break
    fi
    if [ "$i" -eq 90 ]; then
        echo "ERROR: 等待 PX4 DDS 话题超时" >&2
        exit 1
    fi
    sleep 1
done

echo "[3/5] 启动 flight_ctrl_swarm (关闭云台相机转发)..."
ros2 launch flight_ctrl_pkg flight_ctrl_swarm.launch.py enable_gimbal_cam_relay:=false \
    > "$LOG_DIR/flight_ctrl_swarm.log" 2>&1 &
PIDS+=($!)

echo "[4/5] 启动 center_node 与 algorithm_node..."
ros2 launch center_node_pkg center_node.launch.py \
    > "$LOG_DIR/center_node.log" 2>&1 &
PIDS+=($!)

ros2 launch algorithm_pkg algorithm.launch.py \
    > "$LOG_DIR/algorithm_node.log" 2>&1 &
PIDS+=($!)

echo "[5/5] 运行 P-1 ～ P-8 自动化采集脚本..."
python3 "$WS/src/algorithm_pkg/scripts/integration/p1_p8_collector.py" \
    --out-dir "$WS/src/algorithm_pkg/docs/联调-${DATE_TAG}" \
    --date-tag "$DATE_TAG" \
    --center-log "$LOG_DIR/center_node.log" \
    --algo-log "$LOG_DIR/algorithm_node.log" \
    --p1-duration "$P1_DURATION"
