# 单个视觉目标（接口 A 元素）
int32 id                          # 跨帧轨迹 ID，-1 表示未关联

# 类别/阵营
uint8 CLASS_FIXED_WING=0          # 敌方固定翼
uint8 CLASS_MULTIROTOR=1          # 敌方多旋翼
uint8 CLASS_OWN_UAV=2             # 己方无人机（规划侧不得当敌方）
uint8 CLASS_UNKNOWN=3             # 未知
uint8 class_id

# 来源相机（全向候选 / 高精确认）
uint8 SOURCE_OMNI=0
uint8 SOURCE_HIGH=1
uint8 source

geometry_msgs/Point position      # ENU 绝对坐标 (m)
geometry_msgs/Vector3 velocity    # ENU 速度 (m/s)，未知为 0

float64[36] covariance            # 位置协方差 6x6 行优先
float64 confidence                # 0~1 综合置信度

builtin_interfaces/Time stamp     # 图像采集原始时刻
