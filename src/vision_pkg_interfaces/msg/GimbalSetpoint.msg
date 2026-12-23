# 云台指向指令（视觉组定义，用于把云台转向全向层发现的候选方位）
# 坐标系：ENU 视线方向，frame_id="world"；云台驱动侧据此换算成自身舵机/万向节角度。
std_msgs/Header header

float64 azimuth      # 视线方位角（东起算，逆时针为正，弧度，范围 [0, 2π)）
float64 elevation    # 视线仰角（水平面起算，向上为正，弧度，范围 [-π/2, π/2]）
