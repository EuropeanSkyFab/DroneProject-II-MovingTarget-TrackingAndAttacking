# Blackbird 低模校验记录（v2 前拉式修正）

日期：2026-12-25
环境：Windows Python 3.11（trimesh 5.2.6 / pycollada 0.9.3）；WSL Ubuntu-22.04 + Gazebo Harmonic 8.15.0。

> v2 修正：按用户指出 + 公开照片，四桨改为**前拉式、桨轴沿机体 +X**（v1 误为 +Z 垂直升力桨）。以下为 v2 校验结果。

## 1. trimesh 加载校验

| 文件 | geometry 数 | 顶点 | 面 | 包围盒 min → max (m) |
|---|---:|---:|---:|---|
| blackbird_body.dae | 2 | 2,552 | 4,984 | [−0.205, −0.151, −0.151] → [0.214, 0.151, 0.151] |
| blackbird_body.obj | 2 | 2,552 | 4,984 | 同上 |
| blackbird_prop.dae | 2 | 284 | 552 | [−0.015, −0.076, −0.019] → [0.050, 0.076, 0.016] |
| blackbird_prop.obj | 2 | 284 | 552 | 同上（轴 +X，桨帽 +X） |
| blackbird_full.dae | 3 | 3,688 | 7,192 | [−0.205, −0.196, −0.151] → [0.214, 0.196, 0.151] |
| blackbird_full.obj | 3 | 3,688 | 7,192 | 同上 |

- DAE 与 OBJ 的几何/面数/包围盒一致；
- 3 个 DAE 均通过 XML 解析；
- 材质分组：`blackbird_carbon`、`blackbird_prop`、`blackbird_metal`。

## 2. Gazebo Harmonic 8.15 headless 加载

测试世界：`/tmp/blackbird_gz_test/world.sdf`（ground + light + static model；模型中同时用 `blackbird_full.dae` 和 `blackbird_full.obj` 作为两个 visual，分别放在 (0,0,1) 与 (1.2,0,1)）。

命令：`gz sim -s -r -v 3 world.sdf`（约 18 s 后 timeout 结束；无 GUI）。

结果：**日志中无 error / fail / warn / mesh 相关报错**；Gazebo 正常启动 world、Physics、SceneBroadcaster。日志片段：

```
[Msg] Serving graph information on [/world/blackbird_test/scene/graph]
[Msg] Serving full state on [/world/blackbird_test/state]
[Msg] Publishing scene information on [/world/blackbird_test/scene/info]
```

> 说明：headless server 模式未渲染截图；外观由 `blackbird_preview.png`（PIL 软件渲染）确认；实际渲染器材质/阴影需在带相机/图形界面的桥接模型中再检查。

## 3. 未覆盖项（需桥接联调）

- 与 PX4 动力学模型、rotor joint、三路相机、云台一起的完整加载/渲染；
- **桨的旋转轴/转向（+X）、桨-机身/尾翼间隙**；
- **构型/动力学**：四桨为前拉式，低速起飞/悬停为竖直/尾坐姿态，高速为水平前飞；桥接需按此确认动力学（不能直接套常规 +Z 升力四旋翼）；
- Gazebo 图形界面/ogre2 下的材质、阴影、LOD/性能；
- 碰撞体/惯量（本交付为 visual mesh，不提供物理参数）。

## 4. 复现

```bash
pip install trimesh pycollada
python tools/validate_models.py
# Gazebo 测试：把 blackbird_full.dae/obj 复制到临时 world 目录，用上述命令运行
```
