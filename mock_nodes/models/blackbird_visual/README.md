# Blackbird 低模外观网格（程序化生成，DAE + OBJ）

> 2026-12-25 ｜ 供桥接组接入仿真；静态外观 mesh，不含碰撞/惯量/电机动力学/相机。
> 基于公开照片与参数调研所做的**近似外观**，不是 Blackbird 官方模型，也不是照片级高模。

## 1. 交付文件

| 文件 | 内容 | 面数 |
|---|---|---:|
| `blackbird_full.dae` / `.obj` + `.mtl` | 整机：机身 + 4 电机舱 + 4 桨（含桨帽/整流罩） | 5,596 |
| `blackbird_body.dae` / `.obj` + `.mtl` | 只有机体（不含可旋转的桨） | 3,388 |
| `blackbird_prop.dae` / `.obj` + `.mtl` | 单个 2 叶桨 + 桨帽/轮毂；原点在桨毂中心，旋转轴 +Z | 552 |
| `blackbird_preview.png` | 整机三视图（软件渲染预览） | — |
| `blackbird_prop_preview.png` | 单桨预览 | — |
| `tools/generate_blackbird.py` | 参数化生成脚本（可调尺寸/造型） | — |
| `tools/render_preview.py` | 预览渲染脚本 | — |
| `tools/validate_models.py` | 面数/包围盒/加载校验脚本 | — |
| `VALIDATION.md` | 校验记录（trimesh + Gazebo Harmonic 8.15） | — |

- 尺寸：单位 **米**；整机包围盒约 **x[−0.233, +0.230]、y[−0.246, +0.246]、z[−0.054, +0.153]**。
- 坐标：**+X 机头向前，+Y 向左，+Z 向上**；原点在质心/机身中心（与我们的仿真动力学基线一致）。
- 材质：仅颜色材质，无贴图/UV；`blackbird_carbon`（机体/臂/尾翼）、`blackbird_prop`（桨叶）、`blackbird_metal`（桨毂/桨帽/电机轴）。

## 2. 关键尺寸与安装点（给桥接模型用）

| 项目 | 数值 |
|---|---:|
| 机身（鱼雷体）长度 | 0.40 m（x −0.20 … +0.20；尾翼延伸到 −0.233） |
| 机身最大直径 | 0.104 m |
| 电机舱/电机中心 | (±0.17, ±0.17, +0.04) m |
| **桨毂中心（建议 rotor 安装点）** | **(±0.17, ±0.17, +0.10) m** |
| 桨直径 | **0.1524 m（6 in）**；2 叶；旋转轴 **+Z** |
| 桨叶：高距桨、锯齿前缘 | 近似：根 0.016 m → 中 0.033 m → 尖 0.007 m；螺距角约 24°→48°；锯齿在 +X 前缘 |
| 整机带桨宽度 | 约 0.492 m（y ±0.246） |
| 整机高度 | 约 0.207 m（z −0.054 … +0.153） |

**使用方式（二选一）**

1. **独立桨（推荐给动力学/多旋翼）**
   - 把 `blackbird_body.dae` 放到 body link 的 visual；原点在质心；
   - 在 4 个 rotor link 上各放一个 `blackbird_prop.dae`，局部原点在桨毂中心，旋转轴 +Z；位置按上表 **(±0.17, ±0.17, +0.10)**（若桥接的 rotor link 位置不同，按实际位置，不要硬套此表）；
   - 2 叶桨轴对称，CW/CCW 可共用同一 mesh，转向由 joint 决定；桨帽/整流罩在 +Z 方向。
2. **整机静态（快速占位/预览）**
   - 直接使用 `blackbird_full.dae`（或 `.obj`），原点在质心；适合先看外观/相机视场，不适合单独驱动桨。

示例（Gazebo / SDF 片段）：

```xml
<!-- body visual -->
<visual name="blackbird_body">
  <geometry><mesh><uri>model://blackbird_visual/blackbird_body.dae</uri></mesh></geometry>
</visual>
<!-- 每个 rotor link 上 -->
<visual name="prop_visual">
  <pose>0 0 0 0 0 0</pose>
  <geometry><mesh><uri>model://blackbird_visual/blackbird_prop.dae</uri></mesh></geometry>
</visual>
```

> 仓库副本：`mock_nodes/models/blackbird_visual/`（与本目录同结构；桥接可直接取用）。

> 桨的旋转动画/关节由桥接模型控制；`blackbird_prop` 的原点已在桨毂，无需额外平移（放在 rotor link 原点即可；`+Z` 为轴）。

## 3. 包含 / 不包含

**包含**
- 鱼雷形机身（鼻锥/尾椎）；
- 4 个前拉式整流电机舱 + 细碳臂 + 电机轴；
- 4 个高距 2 叶碳桨，前缘带简化锯齿，带大桨帽/整流罩；
- 4 片后掠尾翼（X 形布局；照片可见尾翼，具体片数/角度为近似）。

**不包含**
- 相机/云台（双鱼眼 + 高精相机）——桥接按其相机 link 方案另加；如需我方可加安装座/球罩；
- 碰撞体/惯量/质量/电机/桨推力/电池——这是纯 visual mesh；桥接用自己的简化碰撞/动力学；
- 贴图/UV/磨损/编号/高精度倒角/真实锯齿细节；
- 靶机模型——现有 `red_target_uav` 的 X8 飞翼 mesh 可继续用；若需要新的固定翼/多旋翼靶机外形，见可行性文档。

## 4. 校验

- `trimesh` 加载 DAE/OBJ 均成功；DAE/OBJ 的几何、面数、包围盒一致；
- **Gazebo Harmonic 8.15 headless** 加载 `blackbird_full.dae` 与 `blackbird_full.obj` 无 mesh 报错（测试世界/日志见 `VALIDATION.md`）；
- 三视图预览见 `blackbird_preview.png`；单桨预览见 `blackbird_prop_preview.png`。

> 尚未在桥接完整 PX4/Gazebo 动态模型 + 三路相机下联调；需桥接接上后检查桨的旋转轴/转向、桨-机身/尾翼间隙、相机遮挡与渲染性能。

## 5. 已知限制与近似

- 公开资料没有官方三视图/CAD；外形（尾翼片数/角度、电机舱形状、桨毂/桨帽大小、桨叶锯齿）是按照片与参数调研的**近似重构**，不是精确复刻；
- 机身长 40 cm、桨 6×15 in、电机 (±0.17, ±0.17)、34,000 rpm 来自 12-24 参数调研的参考值；最终以桥接标定为准；
- 相机/云台质量/阻力未计入；实际任务载荷约 0.2 kg 应在动力学/模型里另加；
- 颜色材质在不同渲染器下可能有差异；如需特定 PBR/贴图，建议 Blender 精修；
- 细节/精度提升见《模型文件可行性方案-2026-12-25.md》。

## 6. 重新生成

```bash
# Windows / 任意 Python 3
pip install trimesh pycollada   # scipy 可选（仅影响法线计算加速）
python tools/generate_blackbird.py
python tools/render_preview.py
python tools/validate_models.py
```

脚本里可直接改 `HUB_X/HUB_Y/HUB_Z`、机身 profile、桨叶 stations 等参数；改后重新生成。

## 7. 版权/来源

- 由课题二（中枢/系统集成）按公开照片与参数调研程序化生成，供本课题仿真使用；
- 不包含第三方模型/纹理；“Blackbird”名称与外观参考来自公开报道，非官方授权/官方模型；
- 若需对外展示，建议注明“参考 Blackbird 外观的低模近似，非官方模型”。
