import rclpy
import time
import copy
import math
import json
import random
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry # 订阅己方无人机位置
from std_msgs.msg import Empty # 心跳发布
from std_msgs.msg import String
from sensor_msgs.msg import BatteryState
from diagnostic_msgs.msg import DiagnosticStatus, KeyValue

from center_node_pkg.hover_target import resolve_hover_point
from center_node_pkg.vision_target import select_vision_target
from center_node_pkg.attack_failed import (
    ATTACK_FAILED_RANGE_HALF_M,
    ATTACK_FAILED_SPEED_MPS,
    is_out_of_attack_range,
    tactical_inside_target,
    attack_failed_ready,
)
from vision_pkg_interfaces.msg import TargetArray



class CenterNode(Node):
    def __init__(self):
        super().__init__('center_node')
        
        # 存放多机集群的列表
        self.swarm_config = ["drone_1","drone_2","drone_3"]  # 可根据实际情况修改无人机 ID 列表
        # 方案 A（上行链路）：桥接 fc_status 里读 heartbeat_age_ms；字段未提供时只用下行 /state
        self.fc_heartbeat_age_ms = {drone_id: None for drone_id in self.swarm_config}
        self.last_fc_status_time = {drone_id: 0.0 for drone_id in self.swarm_config}
        
        # --------------------------- 发布器 --------------------------------
        # 内部发布
        self.heartbeat_pubs = {}    # 给每架无人机发送心跳 
        self.fmu_pubs = {}   # 给每架无人机发送轨迹指令
        self.action_pubs = {}   # 给每架无人机发送动作标签（解除限幅）
        self.drone_modes = {}   # 记录每架飞机的状态
        for drone_id in self.swarm_config:
            self.drone_modes[drone_id] = "GROUND"
        
        # 外部发布
        # 注意：位姿态势（/{drone_id}/state）由飞控桥接直接发布，中枢不再转发。
        # 原转发会把中枢自己订阅到的同一条 Odometry 又发回同一话题（自我回环），
        # 导致 last_state_time 被自己的消息刷新、链路监控永远 GOOD。见 README 避坑 6。
        self.battery_pubs = {}  # 给中控发送每架无人机发送电池信息
        self.link_status_pubs = {} # 给中控发送每架无人机发送链路状态信息
        
        # --------------------------- 订阅信息 --------------------------------
        # 1. 订阅规划目标（ENU）
        self.plan_sub = self.create_subscription(
            String, 
            '/planning/target_pose', 
            self.plan_callback, 
            10
            )
            
        # 2. 订阅视觉第二版目标数组（接口 A：/vision/targets，TargetArray）
        #    只消费 source=HIGH 的敌方目标（固定翼/多旋翼）；OWN_UAV/UNKNOWN/OMNI 由 helper 过滤。
        self.vision_targets_sub = self.create_subscription(
            TargetArray,
            '/vision/targets',
            self.vision_targets_callback,
            10,
        )

        # 3. 订阅课题三的战术指令
        self.strategy_sub = self.create_subscription(
            String, 
            '/strategy/cmd',
            self.strategy_callback,
            10
            )
        
        # 4. 订阅己方无人机状态
        for drone_id in self.swarm_config:
            topic_name = f'/{drone_id}/state'
            self.create_subscription(
                Odometry,
                topic_name,
                lambda msg, d_id=drone_id: self.drone_state_callback(msg, d_id),
                10
                )
            
        # 4b. 订阅桥接的 fc_status（读取 heartbeat_age_ms；方案A字段未提供时退化为仅下行）
        for drone_id in self.swarm_config:
            self.create_subscription(
                DiagnosticStatus,
                f'/{drone_id}/fmu/out/fc_status',
                lambda msg, d_id=drone_id: self.fc_status_callback(msg, d_id),
                10,
            )

        # 5. 发布给飞控（升级为集群命名空间）
        for drone_id in self.swarm_config:
            topic_name = f'/{drone_id}/fmu/in/trajectory_setpoint'
            self.fmu_pubs[drone_id] = self.create_publisher(
                PoseStamped, 
                topic_name,
                10
                )
            
        # 6. 云台指令已由视觉节点直接发布（接口 I：GimbalSetpoint，2026-12-24 起）；中枢不再发布。
        # 7.发布动作标签给桥接（用于解除限幅）
        for drone_id in self.swarm_config:
            self.action_pubs[drone_id] = self.create_publisher(
                String, 
                f'/{drone_id}/action',
                10
                )

        # 8. 发布给课题三的态势信息（位姿态势不再由中枢转发）
        #    课题三直接订阅桥接发布的 /{drone_id}/state，中枢只上报派生的链路健康度与电量。
        for drone_id in self.swarm_config:
            # 发布此时无人机的电池状态
            self.battery_pubs[drone_id] = self.create_publisher(
                BatteryState, 
                f'/{drone_id}/battery', 
                10
                ) 
            # 发布此时无人机的信号状态
            self.link_status_pubs[drone_id] = self.create_publisher(
                DiagnosticStatus, 
                f'/{drone_id}/link_status', 
                10
                )
            
        # --------------------------- 变量/字典 --------------------------------
        
        # ======================= 状态机变量 ========================
        self.current_mode = "GROUND"    # 初始模式为 GROUND，表示无人机在地面上待命
        # ==========================================================
        
        # 初始化多机状态字典
        self.drone_states = {} 
        for drone_id in self.swarm_config:
            self.drone_states[drone_id] = None 
            
        # 专属字典
        self.latest_plan_targets = {} 
        self.last_plan_times = {}  # 每个飞机的规划时间戳
        self.latest_plan_actions = {}  # 最近规划点对应的动作标签
        self.plan_drop_count = {}      # 每个飞机因时间戳问题被丢弃的规划点累计次数
        for d_id in self.swarm_config:
            self.latest_plan_targets[d_id] = None
            self.last_plan_times[d_id] = 0.0
            self.latest_plan_actions[d_id] = ""
            self.plan_drop_count[d_id] = 0
        
        # 基础变量
        self.last_vision_time = 0.0 # 计时变量
        self.latest_vision_target = None # 
        self.last_vision_stamp = None    # 已处理的目标 stamp，用于同帧去重（全向数组会带上一次高精目标）
        self.last_battery_time = 0.0    # 记录电量
        
        # ===== 视觉跟飞的"进入确认"（切出仍用下方保鲜期） =====
        # 只看 latest_vision_target 是否为空是不够的：单帧杂散视觉到达后，
        # 它会在 2s 内一直非空，于是中枢跟飞 2s → 过期切重捕获 2s → 再来一帧再跟飞，
        # 形成反复横跳。所以进入方向用「连续帧数」确认：
        # 必须连续收到 VISION_ENTER_FRAMES 帧（中途断流超过 VISION_FLOW_GAP 就重新计数），
        # 才认为视觉可信并切到跟飞模式。
        self.vision_tracking = False         # 当前是否处于"视觉跟飞"模式
        self.vision_hit_count = 0            # 本轮连续收到的视觉帧数
        self.VISION_ENTER_FRAMES = 10        # 连续收到多少帧才进入视觉跟飞
        self.VISION_FLOW_GAP = 0.15          # 超过该间隔没有新帧，视为断流（秒）
        self.VISION_EXPIRE = 2.0             # 视觉保鲜期：超过该时长判定为丢失（安全门限）
        
        #  物理安全边界配置（按需修改）
        self.MAX_XY_DIST = 1000.0   # 水平最大允许坐标（米），超过则丢弃；世界 2 km（±1000 m），1 km 战术区 ±500 m
        self.MAX_ALT = 50.0        # 最大相对高度（米），比如上限 100 米
        self.MIN_ALT = 3.0     # 最低相对高度（米，因为向下为负，比如限制最低到 -50 米）
        # 目标高度下限（与飞行器最低高度无关）：地面/低空目标允许；
        # 原来输入过滤复用了 MIN_ALT，导致 z<3 的目标被当成"超出安全围栏"丢弃。
        self.TARGET_MIN_Z = -1.0
        
        # 落地判定阈值（用于 RETURN 后自动回 GROUND）
        self.LAND_ALT_THRESHOLD = 0.3      # 高度低于此值视为落地（米）
        self.LAND_SPEED_THRESHOLD = 0.2    # 速度低于此值视为静止（m/s）
        
        # 追踪模式安全距离：己方与目标水平距离小于此值，绕圈跟随
        self.TRACK_SAFE_DIST = 7.0   # 环绕半径（米）：5.0 实测偏小，三机环绕时邻机距只有 8.7 m，落进 10 m 预警圈；7.0 时邻机距约 12.1 m，正好出避碰撤销阈值
        # 环绕高度偏移（相对目标）：相机 35° 下视 + 7 m 环绕半径，
        # 目标必须比相机低至少 0.5 m 才落进垂直视场上沿（atan(0.5/7)≈4.1°，
        # 下视 FOV 上沿约 4°）；比目标高 0.5 m 就能稳定把目标放进画面。
        self.TRACK_ORBIT_ALT_OFFSET = 0.5
        # 重捕获队形边长：必须大于避碰撤销阈值 12 m，留 2 m 余量。
        # 这样三机在正常队形下永远不会触发避碰，队形与避障解耦。
        self.RECAPTURE_SPACING = 14.0

        # ===== 巡逻（PATROL）参数 =====
        # 区域：边长 PATROL_SIZE 的方形，中心 PATROL_CENTER；高度 PATROL_ALT。
        # 多机同时巡逻时按"当前巡逻机数"动态划分子区（见 _patrol_subarea）。
        self.PATROL_CENTER = (0.0, 0.0)
        self.PATROL_SIZE = 100.0
        # 战术区（ATTACK/INTERCEPT 的水平围栏）与巡逻区解耦：
        # 世界按 2 km × 2 km（±1000 m）布局，1 km 战术区（±500 m）+ 四周 500 m 缓冲。
        self.FENCE_CENTER = (0.0, 0.0)
        self.FENCE_SIZE = 1000.0
        self.PATROL_ALT = 20.0
        self.PATROL_WP_TOL = 2.0
        self.PATROL_DWELL = 2.0
        self.PATROL_MIN_SEP = 14.0
        # 子区边界缓冲：子区是首尾相接的，若不留空隙，相邻两机的采样点可能
        # 落在同一条边界上（实测出现过 2.9 m 间距，落在 6 m 危险圈内）。
        # 对每条含邻居的边界让出该距离，相邻子区之间因此留出 2×8 = 16 m。
        self.PATROL_BAND_MARGIN = 8.0
        # ATTACK / INTERCEPT 的水平围栏：1 km 战术区（FENCE_SIZE × FENCE_SIZE，
        # 中心 FENCE_CENTER），与 100 m 巡逻区解耦。目标点越出围栏时夹回「围栏内 1 m」，
        # 让飞机回到围栏内；目标重新进围栏后再继续攻击，避免一路追出去触发 PX4 geofence。
        self.FENCE_BACKOFF = 1.0
        # ===== ATTACK_FAILED（2026-12-25 决定）=====
        # ATTACK 状态下完全取消水平围栏（send_single_target 不再夹回目标）。
        # 进入条件：ATTACK 中脱靶（由 /strategy/cmd action=ATTACK_FAILED 触发），
        #           或位置超出 3 km × 3 km（原点居中 ±1500 m）。
        # 行为：自动返回战术区（±499 m，内缩 FENCE_BACKOFF），同时减速到 30 m/s；
        #       两个条件同时满足 → HOVER（锚定当前位置）。
        self.ATTACK_FAILED_RANGE_HALF = ATTACK_FAILED_RANGE_HALF_M
        self.ATTACK_FAILED_SPEED = ATTACK_FAILED_SPEED_MPS
        self.ATTACK_FAILED_TACTICAL_HALF = self.FENCE_SIZE / 2.0 - self.FENCE_BACKOFF
        # 桥接当前 VALID_ACTIONS 没有 ATTACK_FAILED；先发 RETURN 让桥接切常规 30 m/s 档，
        # 否则桥接会忽略未知动作并保持 ATTACK（200 m/s 档）。桥接支持后可改此常量。
        self.ATTACK_FAILED_BRIDGE_ACTION = "RETURN"
        self._patrol_wp = {}          # {drone_id: (x, y, z)}
        self._patrol_reach_t = {}     # {drone_id: 到达航点时刻}
        self._patrol_log_t = {}       # {drone_id: 上次状态行时刻}

        # ===== HOVER 锚点（TODO-3）=====
        # HOVER 语义应是"保持进入时的那一点"。原来 resolve_hover_point() 每帧
        # 回退到"当前位置"（无状态），叠加避碰推力后锚点随飞机漂移，实测起飞后
        # 可漂出 ~16 m。这里在进入 HOVER 时捕获一次锚点，之后固定使用；
        # 避碰偏移只作为该锚点上的临时偏置，不写回锚点。
        self._hover_anchor = {}       # {drone_id: (x, y, z)}
        # 悬停避碰的"有界偏移"（相对锚点，只水平面），避免每帧叠推力把飞机推走
        self._hover_offset = {}       # {drone_id: (dx, dy)}
        # ATTACK_FAILED 进入时刻：只在进入之后收到的新 /state 上判定 HOVER，
        # 避免用进入前的旧状态（例如旧的区内/低速）立刻误切 HOVER。
        self._attack_failed_entry_t = {}
        self.HOVER_OFFSET_MAX = 10.0  # 相对锚点的最大偏移（米）

        # ===== 起飞完成判定（自动转 HOVER）=====
        # 条件：高度到位（|z - TAKEOFF_ALT| < TAKEOFF_DONE_TOL）
        #       且竖直速度收敛（|vz| < TAKEOFF_DONE_VZ），持续 TAKEOFF_DONE_HOLD 秒。
        self.TAKEOFF_ALT = 10.0
        self.TAKEOFF_DONE_TOL = 0.3
        self.TAKEOFF_DONE_VZ = 0.5
        self.TAKEOFF_DONE_HOLD = 2.0
        self._takeoff_done_t = {}     # {drone_id: 首次满足条件的时刻}
        
        # ===== 防撞距离参数 =====
        self.COLLISION_WARN_DIST = 10.0     # 预警开始侧滑的距离：小于它开始避让
        self.COLLISION_CANCEL_DIST = 12.0   # 拉开到该距离以上才撤销避让（滞回，防边界抖动）
        self.COLLISION_DANGER_DIST = 6.0    # 危险紧急排斥的距离
        # 低权限机遇到对方平飞时的单次战术拉升高度（多邻居可叠加）。
        self.COLLISION_CLIMB_STEP = 2.0
        self._avoid_active = {}             # {(me, other): 当前是否处于避让状态}
        
        # 延迟阈值（秒），用于检测数据的时效与可信度（按需修改）
        self.max_vision_delay = 0.5     # 视觉模块数据的时效
        self.max_plan_delay = 0.8      # 规划模块数据的时效（判"过期"：数据是否已失真）
        # 规划数据"超前"阈值（判"时钟是否可信"）。两者性质不同：
        #   过期 = 数据本身旧了，坐标可能已经偏，容忍度是链路延迟，可以放宽到秒级；
        #   超前 = 时间标签比现在还新，同机同钟下正常只可能是亚毫秒抖动，
        #          一旦超过几十毫秒，就说明时钟跳变、单位换算错误或时钟域不一致。
        # 因此超前阈值应比过期阈值严得多，并与它相互独立。
        self.max_plan_future = 0.2     # 允许的超前量（秒）
        # 链路失效（Failsafe）统一口径：与桥接的 heartbeat_timeout 一致（接口规范 §4.2）
        self.HEARTBEAT_TIMEOUT = 1.5   # 与桥接断联判定一致，全系统统一 1.5s
        
        # 检测内存的老数据，以便后续清出
        self.last_plan_time = 0.0 # 记录最后一次收到规划数据的时间
        # ----------------------------------------------------------------


        # 创建心跳发布器，给每架无人机发送心跳
        for drone_id in self.swarm_config:
            self.heartbeat_pubs[drone_id] = self.create_publisher(
                Empty, 
                f'/{drone_id}/heartbeat', 
                10
                )
        # 启动定时器（50Hz，2026-12-23 由 20Hz 提上来）    
        # 2026-12-23：控制周期由 20 Hz（0.05 s）提到 50 Hz（0.02 s）
        self.timer = self.create_timer(0.02, self.timer_callback)
        self.get_logger().info("中枢节点已启动，等待数据...")
        

    # -----------------------------------辅助函数------------------------------------
    def _publish_action(self, drone_id, action):
        """向桥接发布动作标签（限幅档位）。"""
        pub = self.action_pubs.get(drone_id)
        if pub is None:
            return
        act_msg = String()
        act_msg.data = action
        pub.publish(act_msg)

    def _enter_attack_failed(self, drone_id, reason):
        """ATTACK -> ATTACK_FAILED（只允许从 ATTACK 进入）。"""
        if self.drone_modes.get(drone_id) != "ATTACK":
            return False
        self.drone_modes[drone_id] = "ATTACK_FAILED"
        self._attack_failed_entry_t[drone_id] = time.time()
        self._hover_anchor.pop(drone_id, None)
        self._hover_offset.pop(drone_id, None)
        self._takeoff_done_t.pop(drone_id, None)
        # 桥接不识别 ATTACK_FAILED；发 RETURN 使其切回常规 30 m/s 档并开始减速。
        self._publish_action(drone_id, self.ATTACK_FAILED_BRIDGE_ACTION)
        self.get_logger().warn(
            f"{drone_id} ATTACK -> ATTACK_FAILED：{reason}；"
            f"桥接动作标签发 {self.ATTACK_FAILED_BRIDGE_ACTION}（常规 30 m/s 档）",
            throttle_duration_sec=1.0)
        return True

    def _attack_failed_target(self, drone_id, my_state):
        """ATTACK_FAILED 返回目标：战术区内原地；区外取最近内点（内缩 FENCE_BACKOFF）。"""
        pos = my_state.pose.pose.position
        tx, ty, tz = tactical_inside_target(
            pos.x, pos.y, pos.z,
            center=self.FENCE_CENTER,
            half_m=self.ATTACK_FAILED_TACTICAL_HALF)
        target = PoseStamped()
        target.header.stamp = self.get_clock().now().to_msg()
        target.header.frame_id = "world"
        target.pose.position.x = tx
        target.pose.position.y = ty
        target.pose.position.z = tz
        target.pose.orientation.w = 1.0
        return target

    # 根据当前中控指定的无人机，发送单机目标点
    def send_single_target(self, drone_id, target_msg):
        if target_msg is None or drone_id not in self.fmu_pubs:
            return
        
        out_msg = copy.deepcopy(target_msg)
        out_msg.header.frame_id = "world"
        
        # =================【全局安全限幅：绝对电子围栏】=================
        current_mode = self.drone_modes.get(drone_id, "GROUND")
        
        # 1. 无条件限制最高高度（带 1.0 米的回差缓冲）
        if out_msg.pose.position.z > self.MAX_ALT + 1.0:
            out_msg.pose.position.z = self.MAX_ALT
            self.get_logger().warn(f"[{drone_id}] 警告：目标高度超过上限，强制拦截在 {self.MAX_ALT}m！", throttle_duration_sec=2.0)

        # 2. 最低高度：除起飞、返航/降落外，所有状态都不得低于 MIN_ALT。
        #    HOVER 的固定点也走这里；HOVER 允许固定在 3 m 及以上。
        if current_mode not in ["TAKEOFF", "RETURN"]:
            # 跌破 3.0 m 就拉回 3.1 m；加 0.1 m 即可，不要加 0.5 m，
            # 否则飞控会因为设定点跳变向上冲。
            if out_msg.pose.position.z < self.MIN_ALT:
                out_msg.pose.position.z = self.MIN_ALT + 0.1
                
                # 这里用 warn，且加 throttle
                self.get_logger().warn(f"[{drone_id}] 目标高度过低，强制拉高至 {self.MIN_ALT + 0.1:.1f}m", throttle_duration_sec=2.0)
        # ================================================================

        # 3. INTERCEPT 的水平围栏：越过就夹回围栏内
        #    （1 km 战术区：中心 FENCE_CENTER，边长 FENCE_SIZE；夹回边界内 FENCE_BACKOFF 米）
        #    ★ 2026-12-25：ATTACK 状态完全取消围栏，不再夹回；超 3km×3km 由 ATTACK_FAILED 接管。
        if current_mode == "INTERCEPT":
            cx, cy = self.FENCE_CENTER
            half = self.FENCE_SIZE / 2.0 - self.FENCE_BACKOFF
            px = out_msg.pose.position.x
            py = out_msg.pose.position.y
            nx = min(max(px, cx - half), cx + half)
            ny = min(max(py, cy - half), cy + half)
            if (nx, ny) != (px, py):
                out_msg.pose.position.x = nx
                out_msg.pose.position.y = ny
                self.get_logger().warn(
                    f"[{drone_id}] {current_mode} 目标越出围栏 ({px:.1f}, {py:.1f})，"
                    f"夹回 ({nx:.1f}, {ny:.1f})，回围栏内继续攻击",
                    throttle_duration_sec=2.0)

        self.fmu_pubs[drone_id].publish(out_msg)


    # 返回当前的无人机状态
    def drone_state_callback(self, msg, drone_id):
        self.drone_states[drone_id] = copy.deepcopy(msg)
        # 【新增】：记录收到这架飞机状态的时间，用于算延迟
        setattr(self, f'last_state_time_{drone_id}', time.time()) 
        
        
    # 方案A：桥接 fc_status 里取上行心跳年龄（heartbeat_age_ms）
    def fc_status_callback(self, msg, drone_id):
        self.last_fc_status_time[drone_id] = time.time()
        values = {kv.key: kv.value for kv in msg.values}
        raw_age = values.get('heartbeat_age_ms')
        if raw_age is None:
            self.fc_heartbeat_age_ms[drone_id] = None
            return
        try:
            age_ms = float(raw_age)
        except (TypeError, ValueError):
            self.fc_heartbeat_age_ms[drone_id] = None
            return
        if not math.isfinite(age_ms) or age_ms < 0.0:
            self.fc_heartbeat_age_ms[drone_id] = None
            return
        self.fc_heartbeat_age_ms[drone_id] = age_ms


    # 视觉帧统一入口：连续帧计数 + 切入判定（只由 /vision/targets 的高精确认目标触发）
    def _accept_vision_frame(self, stamped_target):
        now = time.time()
        # 断流（间隔超过 FLOW_GAP）则从头计数，断续到达的帧不算连续
        if now - self.last_vision_time > self.VISION_FLOW_GAP:
            self.vision_hit_count = 1
        else:
            self.vision_hit_count += 1

        self.latest_vision_target = stamped_target
        self.last_vision_time = now

        # 切入判定：连续帧数达标且当前不在跟飞状态
        if (not self.vision_tracking
                and self.vision_hit_count >= self.VISION_ENTER_FRAMES):
            self.vision_tracking = True
            self.get_logger().info(
                f"视觉连续 {self.vision_hit_count} 帧稳定，进入跟飞（环绕）模式")

    # 视觉保鲜期检查：超过 VISION_EXPIRE 判定丢失（由定时器调用，因为"没有数据"不会有回调）
    def _expire_stale_vision(self, now):
        if (self.latest_vision_target is not None
                and now - self.last_vision_time > self.VISION_EXPIRE):
            if self.vision_tracking:
                self.get_logger().warn("视觉丢失超过 2s，切换到规划重捕获")
            self.latest_vision_target = None
            self.vision_tracking = False
            self.vision_hit_count = 0

    # 距离滞回判定：避免避让在边界处反复开关
    def _avoid_should_engage(self, drone_id, other_id, dist):
        """距离滞回：小于 COLLISION_WARN_DIST 开始避让，
        拉开到 COLLISION_CANCEL_DIST 以上才撤销，避免飞机爬升把距离顶过
        进入阈值后立刻撤销、又掉回去，形成一上一下的自激震荡。"""
        key = (drone_id, other_id)
        if dist < self.COLLISION_WARN_DIST:
            self._avoid_active[key] = True
        elif dist > self.COLLISION_CANCEL_DIST:
            self._avoid_active[key] = False
        return self._avoid_active.get(key, False)

    # 重捕获队形分配算法
    def _recapture_formation_target(self, drone_id, my_state, plan_point, apex_id=None):
        """重捕获阶段的阵位分配。
        与避障算法共用同一套优先级：``swarm_config`` 索引越小权限越高。
          - 顶点机（默认最高权限机，可用 ``apex_id`` 指定）：直接飞规划点
          - 其余机：落在顶点后方的等边三角两翼，边长 RECAPTURE_SPACING
        追击方向 u 取「顶点机当前位置 → 规划点」；顶点状态缺失或距离过近
        （< 1 m）时退回本机位置，再退回 +x，保证方向始终有定义。

        ★ 2026-12-13 修 P-8：``plan_point`` 必须是**顶点机的规划点**。
          规划包对每架机是各自出点的（各自从自己当前位置步进 0.225 m），
          若把各机自己的点传进来，两翼会在"自己的点"上再后退 12.1 m，
          形成双重后退——实测三机间距 23.8 / 16.3 / 7.6 m，队形不成立。
        """
        if plan_point is None:
            return None
        if len(self.swarm_config) < 2:
            return plan_point

        apex = apex_id if apex_id in self.swarm_config else self.swarm_config[0]
        idx = self.swarm_config.index(drone_id) if drone_id in self.swarm_config else 1
        if drone_id == apex:
            return plan_point

        px = plan_point.pose.position.x
        py = plan_point.pose.position.y

        leader_state = self.drone_states.get(apex)
        ref = leader_state if leader_state is not None else my_state
        ux, uy = 1.0, 0.0
        if ref is not None:
            dx = px - ref.pose.pose.position.x
            dy = py - ref.pose.pose.position.y
            norm = math.hypot(dx, dy)
            if norm > 1.0:
                ux, uy = dx / norm, dy / norm

        nx, ny = -uy, ux       # 右法向

        # 后翼方向 = 相对追击方向 150°：后 0.866、侧 ±0.5，边长即 RECAPTURE_SPACING
        back = 0.8660254037844387 * self.RECAPTURE_SPACING
        lateral = 0.5 * self.RECAPTURE_SPACING * (1.0 if idx % 2 == 1 else -1.0)

        target = copy.deepcopy(plan_point)
        target.pose.position.x = px - back * ux + lateral * nx
        target.pose.position.y = py - back * uy + lateral * ny
        return target

    # 巡逻子区动态划分
    def _patrol_subarea(self, drone_id):
        """按"当前处于 PATROL 的飞机"动态划分子区，返回本机的矩形范围。

        为什么要动态：同时巡逻的机数会变（1~3 架），每个机数下每机负责的范围
        应当随之变化，不能写死三等分。

        当前实现：把方形区域沿 y 轴等分成 N 条横带（N = 当前巡逻机数），
        按 swarm_config 顺序分配；N = 1 时整块区域归该机。
        """
        patrolling = [d for d in self.swarm_config
                      if self.drone_modes.get(d) == "PATROL"]
        if drone_id not in patrolling:
            patrolling.append(drone_id)
        n = max(1, len(patrolling))
        idx = patrolling.index(drone_id)

        cx, cy = self.PATROL_CENTER
        half = self.PATROL_SIZE / 2.0
        band = self.PATROL_SIZE / n
        y0 = cy - half + band * idx
        y1 = y0 + band
        return (cx - half, cx + half, y0, y1)

    def _patrol_sample_span(self, drone_id):
        """本机可用的采样范围（子区 + 边界缓冲），返回 (x0, x1, y0, y1)。

        子区是首尾相接的，只有"有邻居的那一侧"需要让出 PATROL_BAND_MARGIN；
        区域最外侧边界（没有邻居）保持原样，避免无谓缩小搜索面积。
        """
        x0, x1, y0, y1 = self._patrol_subarea(drone_id)

        patrolling = [d for d in self.swarm_config
                      if self.drone_modes.get(d) == "PATROL"]
        if drone_id not in patrolling or len(patrolling) < 2:
            return x0, x1, y0, y1

        n = len(patrolling)
        idx = patrolling.index(drone_id)
        lo = y0 + (self.PATROL_BAND_MARGIN if idx > 0 else 0.0)
        hi = y1 - (self.PATROL_BAND_MARGIN if idx < n - 1 else 0.0)

        if hi - lo < 2.0:          # 子区被缓冲挤窄：退化为中心线附近的小带
            mid = (y0 + y1) / 2.0
            lo, hi = mid - 1.0, mid + 1.0
        return x0, x1, lo, hi

    def _sample_patrol_point(self, drone_id, tries=20):
        """在本机子区内采样航点；尽量与其它飞机保持 PATROL_MIN_SEP。"""
        x0, x1, y0, y1 = self._patrol_sample_span(drone_id)
        best, best_sep = None, -1.0
        for _ in range(max(1, tries)):
            x = random.uniform(x0, x1)
            y = random.uniform(y0, y1)
            sep = float("inf")
            for other in self.swarm_config:
                if other == drone_id:
                    continue
                st = self.drone_states.get(other)
                if st is None:
                    continue
                sep = min(sep, math.hypot(st.pose.pose.position.x - x,
                                          st.pose.pose.position.y - y))
            if sep >= self.PATROL_MIN_SEP:
                return (x, y, self.PATROL_ALT)
            if sep > best_sep:
                best, best_sep = (x, y, self.PATROL_ALT), sep
        if best is not None:
            return best
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0, self.PATROL_ALT)

    def _patrol_target(self, drone_id, my_state):
        """巡逻状态机：采样 → 飞往 → 到达后悬停 PATROL_DWELL 秒 → 再采样。"""
        now = time.time()
        pos = my_state.pose.pose.position
        wp = self._patrol_wp.get(drone_id)

        if wp is not None:
            dist = math.hypot(wp[0] - pos.x, wp[1] - pos.y)
            if dist < self.PATROL_WP_TOL:
                reach = self._patrol_reach_t.get(drone_id, 0.0)
                if reach == 0.0:
                    self._patrol_reach_t[drone_id] = now
                elif now - reach >= self.PATROL_DWELL:
                    wp = None

        if wp is None:
            wp = self._sample_patrol_point(drone_id)
            self._patrol_wp[drone_id] = wp
            self._patrol_reach_t[drone_id] = 0.0
            # 换航点是低频事件（每 10~20 s 一次），不加节流：
            # rclpy 的 throttle 上下文按调用点共享，三机共用同一行会互相压制。
            self.get_logger().info(
                f"{drone_id} 新巡逻航点 ({wp[0]:.1f}, {wp[1]:.1f}) "
                f"高度 {wp[2]:.1f}m")

        # 每 5 s 一条状态行，便于确认飞机确实在推进（不受节流影响）
        last_log = self._patrol_log_t.get(drone_id, 0.0)
        if now - last_log >= 5.0:
            self._patrol_log_t[drone_id] = now
            x0, x1, y0, y1 = self._patrol_sample_span(drone_id)
            dist = math.hypot(wp[0] - pos.x, wp[1] - pos.y)
            self.get_logger().info(
                f"{drone_id} 巡逻中 目标({wp[0]:.1f}, {wp[1]:.1f}) "
                f"距 {dist:.1f}m 子区 y[{y0:.0f},{y1:.0f}]")

        target = PoseStamped()
        target.header.stamp = self.get_clock().now().to_msg()
        target.header.frame_id = "world"
        target.pose.position.x = float(wp[0])
        target.pose.position.y = float(wp[1])
        target.pose.position.z = float(wp[2])
        target.pose.orientation.w = 1.0
        return target

    # 基于速度预测与动态优先级的切向势场法（3D战术版）
    def apply_collision_avoidance(self, drone_id, my_state, target, my_mode):
        my_index = self.swarm_config.index(drone_id)

        for other_id in self.swarm_config:
            if other_id == drone_id:
                continue

            other_state = self.drone_states.get(other_id)
            other_mode = self.drone_modes.get(other_id, "GROUND")

            if other_state is not None and other_mode != "GROUND":
                odx = my_state.pose.pose.position.x - other_state.pose.pose.position.x
                ody = my_state.pose.pose.position.y - other_state.pose.pose.position.y
                odz = my_state.pose.pose.position.z - other_state.pose.pose.position.z

                dist = math.sqrt(odx**2 + ody**2 + odz**2)

                # ★ 唯一的改动：距离判定加滞回（进入 10m / 撤销 12m）
                if self._avoid_should_engage(drone_id, other_id, dist) and dist > 0.01:

                    # 1. 算权限
                    is_higher_priority = False
                    if my_mode == "ATTACK" and other_mode != "ATTACK":
                        is_higher_priority = True
                    elif my_mode != "ATTACK" and other_mode == "ATTACK":
                        is_higher_priority = False
                    elif my_mode == "ATTACK" and other_mode == "ATTACK":
                        is_higher_priority = my_index < self.swarm_config.index(other_id)
                    else:
                        is_higher_priority = my_index < self.swarm_config.index(other_id)

                    # 2. 高权限机
                    if is_higher_priority:
                        if dist < 3.0:
                            repel_x = odx / dist
                            repel_y = ody / dist
                            target.pose.position.x += repel_x * 2.0
                            target.pose.position.y += repel_y * 2.0
                        continue

                    # 3. 低权限机
                    else:
                        # 获取对方当前的垂直速度
                        other_vz = other_state.twist.twist.linear.z

                        # 如果对方在平飞（垂直速度很小）
                        if abs(other_vz) < 0.5:
                            # 战术拉升：单次拉高 COLLISION_CLIMB_STEP（多邻居可叠加）
                            target.pose.position.z += self.COLLISION_CLIMB_STEP
                            # 限高：必须跟随 MAX_ALT，不能写死 25。
                            target.pose.position.z = min(target.pose.position.z, self.MAX_ALT)
                            self.get_logger().warn(f"{drone_id} 对方平飞，战术拉升躲避！", throttle_duration_sec=1.0)
                            continue

                        # 如果对方在斜向爬升/俯冲，直接走下面的水平切向避让，不再垂直机动
                        # 危险圈：超大反向推力
                        if dist < self.COLLISION_DANGER_DIST:
                            repel_x = odx / dist
                            repel_y = ody / dist

                            push_force = 6.0

                            target.pose.position.x += repel_x * push_force
                            target.pose.position.y += repel_y * push_force
                            self.get_logger().warn(f"{drone_id} 遭受长机逼近，紧急弹开！", throttle_duration_sec=1.0)
                            continue

                        # 预警区：切向滑步
                        ux = odx / dist
                        uy = ody / dist
                        tangent_x = -uy
                        tangent_y = ux

                        push_force = (self.COLLISION_WARN_DIST - dist) * 0.8
                        target.pose.position.x += tangent_x * push_force
                        target.pose.position.y += tangent_y * push_force
                        self.get_logger().warn(f"{drone_id} 切向避让长机", throttle_duration_sec=1.0)

    # 路径规划的回调函数
    def plan_callback(self, msg):
        try:
            data = json.loads(msg.data)
            drone_id = data.get("drone_id", "drone_1")
            
            # ★ 安全门：如果发了不存在的无人机 ID，直接丢弃
            if drone_id not in self.swarm_config:
                return
                
            msg_time = data.get("stamp", 0.0)
            current_time = self.get_clock().now().nanoseconds / 1e9

            # ★ 时间戳安检：原来这里静默 return，规划点被丢掉时没有任何线索。
            #   现在分三种情况留日志：缺时间戳、过期、超前（时钟不同步）。
            #   约定：规划发的 stamp 应是「它把这条消息发出来」的时刻（发布时刻），
            #   中枢只关心消息新鲜度，不再把「数据源头时刻」当作新鲜度使用。
            if not isinstance(msg_time, (int, float)) or not math.isfinite(msg_time) or msg_time <= 0.0:
                self.plan_drop_count[drone_id] = self.plan_drop_count.get(drone_id, 0) + 1
                self.get_logger().warn(
                    f"[规划] {drone_id} 时间戳无效（stamp={msg_time}），已丢弃；"
                    f"累计 {self.plan_drop_count[drone_id]} 次",
                    throttle_duration_sec=2.0)
                return

            age = current_time - msg_time
            if age > self.max_plan_delay:
                self.plan_drop_count[drone_id] = self.plan_drop_count.get(drone_id, 0) + 1
                self.get_logger().warn(
                    f"[规划] {drone_id} 数据过期 {age:.2f}s > {self.max_plan_delay}s，已丢弃；"
                    f"累计 {self.plan_drop_count[drone_id]} 次",
                    throttle_duration_sec=1.0)
                return
            if age < -self.max_plan_future:
                self.plan_drop_count[drone_id] = self.plan_drop_count.get(drone_id, 0) + 1
                self.get_logger().warn(
                    f"[规划] {drone_id} 时间戳超前 {-age:.2f}s > {self.max_plan_future}s"
                    f"（时钟跳变/单位错误/时钟域不一致？），已丢弃；"
                    f"累计 {self.plan_drop_count[drone_id]} 次",
                    throttle_duration_sec=2.0)
                return
                
            x = float(data.get("x", 0.0))
            y = float(data.get("y", 0.0))
            z = float(data.get("z", 0.0))
            
            # 物理边界过滤
            if math.isnan(x) or math.isnan(y) or math.isnan(z) or math.isinf(x) or math.isinf(y) or math.isinf(z):
                self.get_logger().warn("规划数据非法 (NaN 或 Inf)！已丢弃。", throttle_duration_sec=1.0)
                return
            _plan_mode = self.drone_modes.get(drone_id, "GROUND")
            _xy_bad = (_plan_mode != "ATTACK"
                       and (abs(x) > self.MAX_XY_DIST or abs(y) > self.MAX_XY_DIST))
            if _xy_bad or z > self.MAX_ALT or z < self.TARGET_MIN_Z:
                self.get_logger().warn(
                    f"规划目标超出安全围栏（mode={_plan_mode}）！已丢弃。",
                    throttle_duration_sec=1.0)
                return

            # 重新打包成 PoseStamped 存起来
            target = PoseStamped()
            target.header.stamp = self.get_clock().now().to_msg()
            target.header.frame_id = "world"
            target.pose.position.x = x
            target.pose.position.y = y
            target.pose.position.z = z
            
            # ★ 核心：存入专属字典、专属时间和动作标签。
            # ! 动作标签只用于 HOVER 筛选，不驱动模式；模式仍由 /strategy/cmd 决定。
            self.latest_plan_targets[drone_id] = target
            self.last_plan_times[drone_id] = time.time()
            self.latest_plan_actions[drone_id] = str(data.get("action", ""))
            
        except Exception as e:
            self.get_logger().error(f"解析规划 JSON 失败: {e}")
        
        
    # 视觉第二版回调：/vision/targets（vision_pkg_interfaces/TargetArray，多目标）
    def vision_targets_callback(self, msg):
        target = select_vision_target(
            msg.targets,
            min_z=self.TARGET_MIN_Z,
            max_z=self.MAX_ALT,
        )
        if target is None:
            return

        stamp_key = (int(target.stamp.sec), int(target.stamp.nanosec))
        if stamp_key == self.last_vision_stamp:
            return  # 同一帧（全向数组也会带上一次高精目标），不重复计数

        current_time = self.get_clock().now()
        msg_time = rclpy.time.Time.from_msg(target.stamp)
        delay = (current_time - msg_time).nanoseconds / 1e9
        if delay > self.max_vision_delay:
            self.get_logger().warn(
                f"[视觉] 数据延迟过高 ({delay:.3f}s)，已丢弃！",
                throttle_duration_sec=1.0,
            )
            return

        target_pose = PoseStamped()
        target_pose.header.stamp = target.stamp
        target_pose.header.frame_id = 'world'
        target_pose.pose.position.x = float(target.position.x)
        target_pose.pose.position.y = float(target.position.y)
        target_pose.pose.position.z = float(target.position.z)
        target_pose.pose.orientation.w = 1.0

        self.last_vision_stamp = stamp_key
        self._accept_vision_frame(target_pose)
        self.get_logger().debug(
            f"[视觉] HIGH 目标 class={target.class_id} id={target.id} conf={target.confidence:.2f}",
            throttle_duration_sec=2.0,
        )

    #  中控（课题三）回调函数 
    def strategy_callback(self, msg):
        try:
            data = json.loads(msg.data)
            new_drone_id = data.get("drone_id", "drone_1")
            action = data.get("action", "HOVER")

            # ★ 动作白名单：接口规范要求 action 必须是全大写枚举值。
            #   不加校验时，拼错的动作（如 "trakc"）会被直接写进 drone_modes，
            #   而 timer_callback 里没有对应分支，该机会静默停发指令并悬停。
            # RESUME_PATROL 已于 2026-12-04 废弃，改用 PATROL（区域内随机巡逻）
            VALID_ACTIONS = {"TAKEOFF", "HOVER", "RETURN", "TRACK",
                             "INTERCEPT", "ATTACK", "PATROL", "ATTACK_FAILED"}
            if action == "RESUME_PATROL":
                self.get_logger().warn(
                    f"拒绝执行：{new_drone_id} 的 RESUME_PATROL 已废弃，"
                    f"请改用 PATROL（区域内随机巡逻）。")
                return
            if action not in VALID_ACTIONS:
                self.get_logger().warn(
                    f"拒绝执行：{new_drone_id} 收到未知动作 {action!r}，"
                    f"合法值为 {sorted(VALID_ACTIONS)}")
                return
            
            # 1. 安全拦截：校验无人机 ID 是否存在
            if new_drone_id not in self.swarm_config:
                self.get_logger().warn(f"拒绝执行：系统中不存在 {new_drone_id}！")
                return
                
            # 2. 获取这架无人机当前的状态
            current_drone_mode = self.drone_modes.get(new_drone_id, "GROUND")

            # 3. 【状态安检门】基于该无人机的当前状态进行拦截
            if current_drone_mode == "GROUND":
                if action != "TAKEOFF":
                    self.get_logger().warn(f"拒绝执行 {action}：{new_drone_id} 在地上，请先发送 TAKEOFF！")
                    return
            else:
                if action == "TAKEOFF":
                    self.get_logger().warn(f"拒绝执行 TAKEOFF：{new_drone_id} 已在空中，请勿重复起飞！")
                    return
            
            # 3.5 ATTACK_FAILED 只允许从 ATTACK 进入（脱靶事件由 /strategy/cmd 发来）
            if action == "ATTACK_FAILED" and current_drone_mode != "ATTACK":
                self.get_logger().warn(
                    f"拒绝执行 ATTACK_FAILED：{new_drone_id} 当前为 {current_drone_mode}，"
                    f"只有 ATTACK 中才能进入 ATTACK_FAILED。")
                return

            # 4. 通过安检，更新该无人机的专属状态
            self.drone_modes[new_drone_id] = action
            # 进出 PATROL 都清空航点状态，避免沿用上一次巡逻的旧点
            self._patrol_wp.pop(new_drone_id, None)
            self._patrol_reach_t.pop(new_drone_id, None)
            self._patrol_log_t.pop(new_drone_id, None)
            self._hover_anchor.pop(new_drone_id, None)
            self._hover_offset.pop(new_drone_id, None)
            self._takeoff_done_t.pop(new_drone_id, None)
            if action == "ATTACK_FAILED":
                # 外部脱靶事件：同样记录进入时刻，等待进入后的新状态再判 HOVER。
                self._attack_failed_entry_t[new_drone_id] = time.time()
            else:
                self._attack_failed_entry_t.pop(new_drone_id, None)
            
            # （可选）如果你代码里还有遗留的全局 active_drone_id，为了方便兼容单机逻辑，可以同步一下，但多机核心看 drone_modes
            # self.active_drone_id = new_drone_id 
            
            # 5. 给底层桥接发动作标签
            #    ATTACK_FAILED 桥接不认识；发 RETURN（常规 30 m/s 档）让桥接开始减速。
            bridge_action = (self.ATTACK_FAILED_BRIDGE_ACTION
                             if action == "ATTACK_FAILED" else action)
            if new_drone_id in self.action_pubs:
                act_msg = String()
                act_msg.data = bridge_action
                self.action_pubs[new_drone_id].publish(act_msg)
                
            self.get_logger().warn(
                f"收到指令：{new_drone_id} 执行 {action}！"
                + (f"（桥接标签 {bridge_action}）" if action == "ATTACK_FAILED" else ""))

        except Exception as e:
            self.get_logger().error(f"解析中控指令失败: {e}")
    # ------------------------------------------------------------------------------
            
            
    # ------------------------------ 状态机代码 -----------------------------------
    def timer_callback(self):
        
        # 遍历列表，给所有在线飞机发心跳
        for drone_id in self.heartbeat_pubs:
            self.heartbeat_pubs[drone_id].publish(Empty())
        
        # 全局数据保鲜期检查
        # 无论当前是什么模式，只要数据断供超时，必须强制清空（防幽灵变量）
        # 视觉数据过期检查
        self._expire_stale_vision(time.time())
            
        # 2. 规划保鲜（多机专属，分机独立结算）
        for d_id in self.swarm_config:
            if time.time() - self.last_plan_times[d_id] > 2.0:
                self.latest_plan_targets[d_id] = None
                self.latest_plan_actions[d_id] = ""

        # 3. 己方位姿保鲜（多机专属，分机独立结算）
        #    桥接断流后必须清掉僵尸位姿，否则状态机会拿过期坐标继续算目标点并发指令。
        #    清空后 my_state 为 None，对应分支不再下发；且 last_state_time 停止刷新，
        #    下面的链路监控才能真正报出 WEAK / LOST。
        for d_id in self.swarm_config:
            if time.time() - getattr(self, f'last_state_time_{d_id}', 0.0) > self.HEARTBEAT_TIMEOUT:
                self.drone_states[d_id] = None
        
# ========================= 单层扁平化状态机分发（多机并发版） ===========================
        for drone_id in self.swarm_config:
            # 1. 获取该飞机的专属状态（如果字典里没有，默认在地面）
            mode = self.drone_modes.get(drone_id, "GROUND")
            if mode != "HOVER":
                # 不在 HOVER 就不保留锚点：下次进 HOVER 重新捕获
                self._hover_anchor.pop(drone_id, None)
                self._hover_offset.pop(drone_id, None)
            
            # 2. 获取该飞机的实时状态（可能还没收到，是 None）
            my_state = self.drone_states.get(drone_id)

            # ★ 2026-12-25：ATTACK 中超出 3km×3km（±1500 m）→ 自动 ATTACK_FAILED
            if mode == "ATTACK" and my_state is not None:
                _pos = my_state.pose.pose.position
                if is_out_of_attack_range(_pos.x, _pos.y, self.ATTACK_FAILED_RANGE_HALF):
                    self._enter_attack_failed(
                        drone_id,
                        f"位置 ({_pos.x:.1f}, {_pos.y:.1f}) 超出 3km×3km（±{self.ATTACK_FAILED_RANGE_HALF:.0f} m）")
                    mode = "ATTACK_FAILED"

            # 地面待命
            if mode == "GROUND":
                continue 
                
            # 起飞
            elif mode == "TAKEOFF":
                if my_state is not None:
                    current_x = my_state.pose.pose.position.x
                    current_y = my_state.pose.pose.position.y
                    
                    target = PoseStamped()
                    target.header.stamp = self.get_clock().now().to_msg()
                    target.header.frame_id = "world"
                    # 原地拔高到 TAKEOFF_ALT
                    target.pose.position.x = current_x
                    target.pose.position.y = current_y
                    target.pose.position.z = self.TAKEOFF_ALT
                    
                    # ★ 起飞阶段不做水平避碰（2026-12-04 修）。
                    #   原因：避碰是"每帧以当前位置重建目标 + 叠加固定推力"，三机坪间距
                    #   只有 3 m，落在 6 m 危险圈内；高权限机每帧被水平推开 2 m、低权限机
                    #   被推开 6 m，目标点越推越远，形成追不上的正反馈，实测可漂 40 m。
                    #   起飞时三机各自在坪上、只做垂直爬升，水平已分开 3 m，无需水平排斥。
                    # self.apply_collision_avoidance(drone_id, my_state, target, mode)
                    
                    self.send_single_target(drone_id, target)

                    # ★ 起飞完成自动切 HOVER（2026-12-04 新增）
                    #   原先起飞后一直停在 TAKEOFF，导致避碰每帧都在跑、且状态永远不收敛。
                    now_t = time.time()
                    vz_abs = abs(my_state.twist.twist.linear.z)
                    if (abs(my_state.pose.pose.position.z - self.TAKEOFF_ALT) < self.TAKEOFF_DONE_TOL
                            and vz_abs < self.TAKEOFF_DONE_VZ):
                        t0 = self._takeoff_done_t.get(drone_id, 0.0)
                        if t0 == 0.0:
                            self._takeoff_done_t[drone_id] = now_t
                        elif now_t - t0 >= self.TAKEOFF_DONE_HOLD:
                            self.drone_modes[drone_id] = "HOVER"
                            self._takeoff_done_t.pop(drone_id, None)
                            self.get_logger().info(
                                f"{drone_id} 起飞完成（高度 "
                                f"{my_state.pose.pose.position.z:.1f} m），自动切 HOVER")
                            if drone_id in self.action_pubs:
                                act_msg = String()
                                act_msg.data = "HOVER"
                                self.action_pubs[drone_id].publish(act_msg)
                    else:
                        self._takeoff_done_t.pop(drone_id, None)

            # 悬停
            elif mode == "HOVER":
                if my_state is not None:
                    own_xyz = (
                        my_state.pose.pose.position.x,
                        my_state.pose.pose.position.y,
                        my_state.pose.pose.position.z,
                    )

                    # 算法接入固定点后，HOVER 优先用规划点；没有新的 HOVER 点
                    # 才回退当前位置。只认 HOVER 标签，避免刚切模式时拿
                    # 上一帧 TRACK/INTERCEPT 的旧点冲一下。
                    my_plan = self.latest_plan_targets.get(drone_id)
                    plan_xyz = None
                    if my_plan is not None:
                        plan_xyz = (
                            my_plan.pose.position.x,
                            my_plan.pose.position.y,
                            my_plan.pose.position.z,
                        )
                    base, source = resolve_hover_point(
                        own_xyz,
                        plan_xyz,
                        self.latest_plan_actions.get(drone_id, ""),
                        time.time() - self.last_plan_times[drone_id],
                        self.max_plan_delay,
                    )
                    # ★ TODO-3：锚点语义
                    #   - 规划给了新鲜 HOVER 点：以规划点为锚点并记住；
                    #   - 否则用进入 HOVER 时捕获的锚点；还没有就此刻捕获一次。
                    if source == "plan":
                        self._hover_anchor[drone_id] = base
                    else:
                        anchor = self._hover_anchor.get(drone_id)
                        if anchor is None:
                            anchor = own_xyz
                            self._hover_anchor[drone_id] = anchor
                            self.get_logger().info(
                                f"{drone_id} 进入 HOVER，锚定悬停点 "
                                f"({anchor[0]:.2f}, {anchor[1]:.2f}, {anchor[2]:.2f})")
                        base = anchor
                    if source == "plan":
                        self.get_logger().debug(
                            f"{drone_id} HOVER 使用规划固定点",
                            throttle_duration_sec=2.0,
                        )

                    # ★ 悬停避碰（2026-12-16 重做，配合 TODO-3 锚点）
                    #   旧写法：每帧把推力叠加在锚点上（(6-d)*1.5），三机停机坪只隔 3 m，
                    #   锚点天然在 6 m 危险圈内，于是每帧都推 → 顺着推出 8~16 m 不收敛。
                    #   新写法：把目标点"重定位"到距对方 6.5 m 处，结果记成相对锚点的
                    #   【有界偏移】(≤ HOVER_OFFSET_MAX) 并保持；冲突解除后不再变化，
                    #   飞机就稳定停在该点。
                    hoff_x, hoff_y = self._hover_offset.get(drone_id, (0.0, 0.0))
                    tx = base[0] + hoff_x
                    ty = base[1] + hoff_y
                    adjusted = False
                    for other_id in self.swarm_config:
                        if other_id == drone_id:
                            continue
                        other_state = self.drone_states.get(other_id)
                        other_mode = self.drone_modes.get(other_id, "GROUND")
                        if other_state is None or other_mode == "GROUND":
                            continue
                        ox = other_state.pose.pose.position.x
                        oy = other_state.pose.pose.position.y
                        dx, dy = tx - ox, ty - oy
                        hd = math.hypot(dx, dy)
                        oz = base[2] - other_state.pose.pose.position.z
                        dist3 = math.sqrt(dx * dx + dy * dy + oz * oz)
                        if hd < 1e-3:
                            dx, dy, hd = 1.0, 0.0, 1.0
                        if dist3 < 6.0:
                            # 目标点沿远离方向推到距对方 6.5 m（水平面内）
                            tx = ox + dx / hd * 6.5
                            ty = oy + dy / hd * 6.5
                            adjusted = True

                    off_x, off_y = tx - base[0], ty - base[1]
                    off_mag = math.hypot(off_x, off_y)
                    if off_mag > self.HOVER_OFFSET_MAX:
                        off_x *= self.HOVER_OFFSET_MAX / off_mag
                        off_y *= self.HOVER_OFFSET_MAX / off_mag
                    self._hover_offset[drone_id] = (off_x, off_y)
                    if adjusted:
                        self.get_logger().warn(
                            f"{drone_id} 悬停避碰：偏移 ({off_x:.1f}, {off_y:.1f}) m",
                            throttle_duration_sec=1.0)

                    target_x = base[0] + off_x
                    target_y = base[1] + off_y
                    target_z = base[2]
                    target = PoseStamped()
                    target.header.stamp = self.get_clock().now().to_msg()
                    target.header.frame_id = "world"
                    target.pose.position.x = target_x
                    target.pose.position.y = target_y
                    target.pose.position.z = target_z
                    
                    self.send_single_target(drone_id, target)

            # 返航
            elif mode == "RETURN":
                if my_state is not None:
                    current_x = my_state.pose.pose.position.x
                    current_y = my_state.pose.pose.position.y
                    current_z = my_state.pose.pose.position.z
                    
                    # ★ 核心防叠罗汉：按 ID 分配专属停机坪
                    # 1号机回 (0,0)，2号机回 (0, 3)，3号机回 (0, 6)
                    my_index = self.swarm_config.index(drone_id)
                    home_x = 0.0
                    home_y = my_index * 3.0  
                    
                    target = PoseStamped()
                    target.header.stamp = self.get_clock().now().to_msg()
                    target.header.frame_id = "world"
                    
                    # 计算距离自己专属原点的水平距离
                    horiz_dist = math.sqrt((current_x - home_x)**2 + (current_y - home_y)**2)
                    
                    if horiz_dist > 0.5:
                        # 阶段 1：离自己的停机坪还远，先平飞回去（保持当前高度）
                        target.pose.position.x = home_x
                        target.pose.position.y = home_y
                        target.pose.position.z = current_z
                        
                        self.apply_collision_avoidance(drone_id, my_state, target, mode)
                        self.send_single_target(drone_id, target)
                        self.get_logger().info(f"{drone_id} 返航：飞向专属停机坪 ({home_x}, {home_y})", throttle_duration_sec=1.0)
                    else:
                        # 阶段 2：已经在专属停机坪正上方，开始垂直降落
                        target.pose.position.x = current_x
                        target.pose.position.y = current_y
                        target.pose.position.z = 0.0 
                        
                        self.apply_collision_avoidance(drone_id, my_state, target, mode)
                        self.send_single_target(drone_id, target)
                        self.get_logger().info(f"{drone_id} 返航：正在专属停机坪垂直降落", throttle_duration_sec=1.0)

                    # ================= 落地检测 =================
                    alt = current_z
                    vx = my_state.twist.twist.linear.x
                    vy = my_state.twist.twist.linear.y
                    vz = my_state.twist.twist.linear.z
                    speed = math.sqrt(vx*vx + vy*vy + vz*vz)
                    
                    if alt < self.LAND_ALT_THRESHOLD and speed < self.LAND_SPEED_THRESHOLD:
                        self.drone_modes[drone_id] = "GROUND"
                        
                        if drone_id in self.action_pubs:
                            act_msg = String()
                            act_msg.data = "TRACK" 
                            self.action_pubs[drone_id].publish(act_msg)

                        self.get_logger().info(f"{drone_id} 已落地，状态机回到 GROUND")

            # 巡逻：区域内随机飘飞（子区按当前巡逻机数动态划分）
            elif mode == "PATROL":
                if my_state is not None:
                    target = self._patrol_target(drone_id, my_state)
                    self.apply_collision_avoidance(drone_id, my_state, target, mode)
                    self.send_single_target(drone_id, target)

            # 追踪（视觉跟飞做极限环环绕；视觉丢失则直飞规划重捕获点，不绕圈）
            elif mode == "TRACK":
                # ★ 先从字典里拿自己的专属规划点
                my_plan = self.latest_plan_targets.get(drone_id)

                # 跟踪源判定：
                #   有视觉 → 用视觉点跟飞，并做切向环绕保持安全距离
                #   无视觉 → 用规划点重捕获，直飞，不做环绕（绕圈会拖慢重新捕获）
                # 视觉可信度与切入切出由 vision_targets_callback / _expire_stale_vision 维护，
                # 这里只读结果。
                using_vision = self.vision_tracking
                if using_vision:
                    target = self.latest_vision_target
                else:
                    # 重捕获：队形顶点必须用【领机规划点】。
                    # 取"当前处于 TRACK 的最高权限机"的规划点作为公共顶点；
                    # 取不到才回退本机自己的规划点（单机 TRACK 时就是自己的点）。
                    anchor, apex = my_plan, None
                    for _did in self.swarm_config:
                        if self.drone_modes.get(_did) != "TRACK":
                            continue
                        _p = self.latest_plan_targets.get(_did)
                        if _p is not None:
                            anchor, apex = _p, _did
                            break
                    target = self._recapture_formation_target(
                        drone_id, my_state, anchor, apex)
                
                if target is not None and my_state is not None:
                    # 必须深拷贝，防止污染全局/字典变量
                    target = copy.deepcopy(target)
                    
                    # ★ 环绕高度比目标高 0.5 m（只对视觉跟飞；重捕获按规划点走不加）
                    #   35° 下视相机 + 7 m 环绕半径：目标低于相机 0.5 m 时
                    #   俯角 atan(0.5/7)≈4.1°，刚好进垂直视场上沿。
                    if using_vision:
                        target.pose.position.z += self.TRACK_ORBIT_ALT_OFFSET
                    
                    # 计算与目标的相对位置
                    dx = target.pose.position.x - my_state.pose.pose.position.x
                    dy = target.pose.position.y - my_state.pose.pose.position.y
                    horiz_dist = math.sqrt(dx * dx + dy * dy)

                    # 只有跟飞视觉点时才做切向环绕；重捕获阶段直飞规划点
                    if using_vision and horiz_dist < self.TRACK_SAFE_DIST and horiz_dist > 0.01:
                        # 计算连线单位向量
                        ux = dx / horiz_dist
                        uy = dy / horiz_dist
                        
                        # ★ 垂直于连线的切向向量（产生逆时针环绕力）
                        tangent_x = -uy
                        tangent_y = ux
                        
                        # 距离越近，环绕的向心力越强
                        push_force = (self.TRACK_SAFE_DIST - horiz_dist) * 1.5
                        
                        # 将原本要去的目标点，沿着切向偏移
                        target.pose.position.x += tangent_x * push_force
                        target.pose.position.y += tangent_y * push_force
                        
                        self.get_logger().info(f"{drone_id} 正在环绕目标", throttle_duration_sec=2.0)
                    elif not using_vision:
                        self.get_logger().info(
                            f"{drone_id} 视觉丢失，按重捕获阵位追击（直飞，不环绕）",
                            throttle_duration_sec=2.0)

                    # 然后再应用友军防撞（防止环绕的时候撞到队友）
                    self.apply_collision_avoidance(drone_id, my_state, target, mode)
                    
                    # 发送最终偏移后的目标点
                    self.send_single_target(drone_id, target)
                    

            # ATTACK_FAILED（2026-12-25）：返回战术区 + 减速到 30 m/s；两者同时满足 → HOVER
            elif mode == "ATTACK_FAILED":
                if my_state is not None:
                    _pos = my_state.pose.pose.position
                    _tw = my_state.twist.twist.linear
                    _speed = math.sqrt(
                        float(_tw.x) ** 2 + float(_tw.y) ** 2 + float(_tw.z) ** 2)
                    # 只用进入 ATTACK_FAILED 之后收到的新状态判定，避免旧状态误切 HOVER。
                    _entered_at = self._attack_failed_entry_t.get(drone_id, 0.0)
                    _state_t = getattr(self, f'last_state_time_{drone_id}', 0.0)
                    _fresh_after_entry = _state_t > _entered_at
                    if _fresh_after_entry and attack_failed_ready(
                            _pos.x, _pos.y, _speed,
                            center=self.FENCE_CENTER,
                            half_m=self.ATTACK_FAILED_TACTICAL_HALF,
                            speed_limit_mps=self.ATTACK_FAILED_SPEED):
                        # 两个条件同时满足：切 HOVER，锚定当前位置
                        self._hover_anchor[drone_id] = (_pos.x, _pos.y, _pos.z)
                        self._hover_offset[drone_id] = (0.0, 0.0)
                        self.drone_modes[drone_id] = "HOVER"
                        self._publish_action(drone_id, "HOVER")
                        self.get_logger().warn(
                            f"{drone_id} ATTACK_FAILED -> HOVER：已回战术区且速度 "
                            f"{_speed:.1f} m/s ≤ {self.ATTACK_FAILED_SPEED:.0f} m/s",
                            throttle_duration_sec=1.0)
                    else:
                        target = self._attack_failed_target(drone_id, my_state)
                        self.apply_collision_avoidance(drone_id, my_state, target, mode)
                        self.send_single_target(drone_id, target)

            # 拦截/攻击
            elif mode in ["INTERCEPT", "ATTACK"]:
                # ★ 核心修改 2：从字典拿专属的规划撞击点/拦截点
                my_plan = self.latest_plan_targets.get(drone_id)
                
                if my_plan is not None and my_state is not None:
                    # 深拷贝
                    target = copy.deepcopy(my_plan)
                    
                    # 攻击时也要加防撞（长机全速冲，僚机切向避开）
                    self.apply_collision_avoidance(drone_id, my_state, target, mode)
                    
                    self.send_single_target(drone_id, target)
                
        # =================【上报给课题三的链路健康度】=================
        # 位姿由飞控桥接直接发布 /{drone_id}/state，中枢不再转发（原转发会自我回环）。
        # 链路状态无条件发布：即使从未收到位姿，课题三也应看到 LOST，而不是冻结在旧值。
        # 契约要求（《课题二-课题三-接口规范》第四节）：values 必须含 delay_ms 与 rssi 两个键。
        # 下行：/state 接收年龄；上行：桥接 fc_status 的 heartbeat_age_ms（方案 A）。
        # rssi 仍按契约允许的模拟值给出（当前 DDS 无真实射频 RSSI）。
        for drone_id in self.swarm_config:
            status = DiagnosticStatus()
            status.hardware_id = drone_id
            now = time.time()
            delay = now - getattr(self, f'last_state_time_{drone_id}', 0.0)
            # 上行心跳年龄（桥接 heartbeat_age_ms）。字段未提供时退化为仅下行。
            hb_age_ms = self.fc_heartbeat_age_ms.get(drone_id)
            fc_time = self.last_fc_status_time.get(drone_id, 0.0)
            if hb_age_ms is not None and fc_time > 0.0:
                uplink_age = hb_age_ms / 1000.0
                # fc_status 本身断供超过心跳超时，则按断供时间计
                if now - fc_time > self.HEARTBEAT_TIMEOUT:
                    uplink_age = max(uplink_age, now - fc_time)
                delay = max(delay, uplink_age)

            # 阈值口径：GOOD->WEAK 在 0.2s，WEAK->LOST 在 HEARTBEAT_TIMEOUT（1.5s），
            # 与桥接断联 failsafe 同源。LOST 必须与真正的失控保护同时发生，
            # 否则课题三会看到「已报 LOST 但飞机仍可控」的矛盾状态，误判该换机。
            if delay < 0.2:
                status.level = DiagnosticStatus.OK
                status.name = "Link Status: GOOD"
                status.message = "All systems nominal"
                rssi = -55
            elif delay < self.HEARTBEAT_TIMEOUT:
                status.level = DiagnosticStatus.WARN
                status.name = "Link Status: WEAK"
                status.message = "Link degraded"
                rssi = -72
            else:
                status.level = DiagnosticStatus.ERROR
                status.name = "Link Status: LOST"
                status.message = "Link lost"
                rssi = -95

            kv_delay = KeyValue(key="delay_ms", value=str(round(delay * 1000, 1)))
            kv_rssi = KeyValue(key="rssi", value=str(rssi))
            status.values = [kv_delay, kv_rssi]
            self.link_status_pubs[drone_id].publish(status)
                
        # 降频转发：电量数据
        if time.time() - getattr(self, 'last_battery_time', 0.0) > 2.0:
            self.last_battery_time = time.time()
            
            batt_msg = BatteryState()
            batt_msg.header.stamp = self.get_clock().now().to_msg()
            batt_msg.percentage = 1.0
            batt_msg.voltage = 24.0
            batt_msg.power_supply_status = BatteryState.POWER_SUPPLY_STATUS_DISCHARGING
            
            for drone_id in self.swarm_config:
                self.battery_pubs[drone_id].publish(batt_msg)
    # ------------------------------------------------------------------------------------


def main(args=None):
    rclpy.init(args=args)
    node = CenterNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()