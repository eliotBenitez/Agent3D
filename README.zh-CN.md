<div align="center">

# Agent3D Studio

**面向 AI 智能体的事务型、可验证 3D 工作室、原生 CPU 路径追踪器与 MCP 引擎。**<br/>
基于 Python 3.12+、WebGL 2、Bob 1.2.1、Embree 4 + OIDN 2 与 MuJoCo 构建，零 Blender 依赖。

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-2E7D32?style=flat-square)](LICENSE)
[![Format: glTF 2.0](https://img.shields.io/badge/Format-glTF%202.0%20(.glb)-4A5568?style=flat-square)](#structure)
[![Protocol: MCP + Code Mode](https://img.shields.io/badge/Protocol-MCP%20%2B%20Code%20Mode-6B46C1?style=flat-square)](#code-mode)
[![Path Tracer: Embree 4 + OIDN 2](https://img.shields.io/badge/Path%20Tracer-Embree%204%20%2B%20OIDN%202-0D9488?style=flat-square)](#showcases)

[English](README.md) · [Русский](README.ru.md) · **简体中文** · [Español](README.es.md)

[快速开始](#quick-start) · [场景展示](#showcases) · [Code Mode 与 MCP](#code-mode) · [核心能力](#capabilities) · [仓库结构](#structure) · [文档](#documentation) · [测试与基准](#verification)

<br/>

<img src="renders/lodge_v4_lake.png" alt="使用 Agent3D Studio 原生 CPU 路径追踪器渲染的湖畔木屋" width="100%" />

*湖畔木屋（`707,416` 个三角形），由原生 C++ CPU 路径追踪器渲染（`AgX`、HDRI、Snell/Fresnel 玻璃折射、体积雾、`64 spp`，对比 Cycles 的 RGB MAE 为 **5.43**）。*

</div>

## 核心亮点

| 领域 | Agent3D Studio 提供的能力 |
|---|---|
| **事务型 glTF 2.0 版本控制** | 以 `.glb` 作为规范修订格式，提供 SHA-256 校验历史、`expected` 乐观锁、自动几何与拓扑校验、文件锁以及一键回滚。 |
| **原生 AI 接口** | MCP stdio 服务器（`assembly`、`run_code`、`desk`）、Code Mode Python SDK（`Scene`）、CLI 以及本地回环 Studio HTTP API。 |
| **零 Blender 依赖** | 参数化 CSG（`mode=solid`）、程序化资产、网格导入、UV/Edit/Sculpt/Shape Keys 与动画全部由 Bob 1.2.1 编译执行（可通过 `BOB` 覆盖路径）。 |
| **原生 CPU 与 Vulkan GPU 路径追踪器** | 可选 C++ CPU 渲染器（`render.engine = "agent3d"`，Embree 4 + OIDN 2：`AgX`、HDRI、玻璃、雾效、焦散）与跨平台 Vulkan 1.1+ Compute GPU 渲染器（`render.engine = "agent3d_gpu"`）。 |
| **Geometry Nodes、雕刻与蒙皮** | 纯 Python JSON DAG（`geo_nodes`：21 种节点、6 种程序化场）、10 笔刷雕刻（对称、遮罩、无缝局部细分 `detail_size`）以及 glTF 2.0 `skins`（`JOINTS_0`、`WEIGHTS_0`、2-bone pole IK、FABRIK 与约束），零 Blender/Bob 依赖。 |
| **实时 MuJoCo 机器人物理** | 在 Studio 中以 576 Hz 实时运行伺服驱动与接触仿真，支持限位堵转测试以及阻力、摩擦力和重力交互滑块。 |
| **交互式 WebGL 2 Studio** | 本地浏览器界面（`http://127.0.0.1:8796/`），提供 Three.js PBR 着色、相机预设、分屏渲染对比以及 GLB/GIF/MP4 导出。 |

---

<a id="quick-start"></a>
## 快速开始

```sh
# 1. 创建环境并安装依赖
uv venv --python 3.12 .venv
uv pip install -r requirements-dev.txt

# 2. 启动 Studio（自动打开 http://127.0.0.1:8796/）
./start.sh               # Linux / macOS
# .\start.ps1            # Windows (PowerShell)
# uv run agent3d-studio  # 安装 `uv pip install -e .` 后任意平台通用
# 或无浏览器模式启动：
./start.sh --no-browser
```

直接打开内置演示项目：

```sh
./start.sh demos/lodge
./start.sh demos/valley
./start.sh demos/factory
```

**可选依赖与系统工具**

- **实时 MuJoCo 物理**（用于机器人工厂实时模式）：`uv pip install -e '.[contacts]'`
- **原生 CPU 路径追踪器**（`render.engine = "agent3d"`）：首次运行时会自动将 `src/agent3d/native_photo.cpp` 编译到用户缓存（Linux 为 `$XDG_CACHE_HOME/agent3d` / `~/.cache/agent3d`，macOS 为 `~/Library/Caches/agent3d`，Windows 为 `%LOCALAPPDATA%\agent3d\cache`）。
  - Linux：`g++`/`clang++`（支持 OpenMP）、`glm`、`embree4` 与 `OpenImageDenoise 2`。
  - macOS：`brew install libomp glm embree open-image-denoise`。
  - Windows：MSVC（`cl.exe`）或 MSYS2/MinGW（`clang++`/`g++`）、`glm`、`embree4` 与 `OpenImageDenoise 2`（按需设置 `EMBREE_DIR` / `OIDN_DIR`）。
  - 自定义编译器与参数：`CXX`、`AGENT3D_CXXFLAGS`、`AGENT3D_LDFLAGS`。
- **MP4 视频导出**：需要 `ffmpeg`。
- **Bob 可执行文件**：按 `BOB` 环境变量、平台路径 `.runtime/bob/dist/bob-<os>-<arch>`（Windows 为 `.exe`）、`PATH` 中的 `bob` 顺序查找。

---

<a id="showcases"></a>
## 场景展示

### Geometry Nodes、雕刻与 Vulkan GPU 路径追踪器

<table>
  <tr>
    <td width="50%"><img src="renders/geo_nodes_garden_gpu.png" alt="使用 Agent3D Vulkan GPU 路径追踪器渲染的 Geometry Nodes 花园" width="100%" /><br/><sub><b>Geometry Nodes 花园</b> · Vulkan GPU · 960×600 · 48 spp</sub></td>
    <td width="50%"><img src="renders/sculpted_bust_gpu.png" alt="使用 Agent3D Vulkan GPU 路径追踪器渲染的雕刻胸像" width="100%" /><br/><sub><b>雕刻胸像</b> · clay/crease/snake_hook + 对称 · 48 spp</sub></td>
  </tr>
</table>

全程零 Blender、零 Bob 依赖构建与渲染：

- **Geometry Nodes**（[examples/geo_nodes_garden.json](examples/geo_nodes_garden.json)）：21 种节点（基础图元、贝塞尔/Catmull-Rom 扫掠、修改器、泊松分布与实例化）以及 6 种支持 `$param` 的程序化场。
- **雕刻升级**（[examples/sculpted_bust.json](examples/sculpted_bust.json)）：10 种笔刷（`inflate`、`grab`、`smooth`、`flatten`、`pinch`、`draw`、`clay`、`crease`、`scrape`、`snake_hook`）、X/Y/Z 对称、顶点遮罩、`spacing` 插值与无缝局部细分（`detail_size`）。
- **glTF 2.0 蒙皮与绑定**（[examples/rigged_arm.json](examples/rigged_arm.json)）：原生 `skins`、`JOINTS_0`/`WEIGHTS_0`、`inverseBindMatrices`、胶囊/刚体自动权重、解析 2-bone pole IK、FABRIK 与骨骼约束。
- **Vulkan GPU 路径追踪器**（`render.engine = "agent3d_gpu"`）：跨平台 Vulkan 1.1+ 计算着色器（`src/agent3d/gpu_photo.comp`），支持 BVH、PBR 金属/粗糙度、Snell/Fresnel 玻璃、自发光材质、`point`/`sun`/`area` NEE 直接光、渐进 SPP 分批渲染与 `AgX`/`ACES`/`Filmic` 色调映射。

---

### 湖畔木屋与原生 CPU 路径追踪器

<table>
  <tr>
    <td width="50%"><img src="renders/lodge_v4_deck.png" alt="湖畔木屋露台视角，64 spp" width="100%" /><br/><sub><b>露台视角</b> · 64 spp · 对比 Cycles MAE 4.98</sub></td>
    <td width="50%"><img src="renders/lodge_v4_dock.png" alt="湖畔木屋码头视角，64 spp" width="100%" /><br/><sub><b>码头视角</b> · 64 spp · 对比 Cycles MAE 5.19</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="renders/lodge_studio.png" alt="WebGL 2 Studio 中的湖畔木屋" width="100%" /><br/><sub><b>WebGL 2 Studio 界面</b> · 实时湖面反射与视角预设</sub></td>
    <td width="50%"><img src="renders/glass_caustic.png" alt="光子映射渲染的玻璃球焦散" width="100%" /><br/><sub><b>光子映射焦散</b> · 单点光源穿过玻璃球</sub></td>
  </tr>
</table>

运行 `./start.sh demos/lodge`。窗口底部的三个按钮可在全景和细节视角间切换，湖面会随视角变化实时反射木屋与森林。场景包含 **707,416 个三角形**、**21 个材质分组**以及 **28 张内置 PBR 贴图**（最高 2048 × 2048），涵盖颜色、法线、环境光遮蔽、粗糙度与植被透明遮罩。编辑分组时会同步移动其中的所有元素。Studio 使用本地全景图、动态阴影、雾效与平面镜面相机，浏览时无需联网、Blender 或 MuJoCo。迁移可编辑项目时请将 `assets/` 目录与 GLB 文件和历史记录一并保留。

> [!NOTE]
> 大体积二进制文件（`demos/lodge/*.glb`、`demos/lodge/assets/` 与 `renders/*.mp4`）未纳入 Git。全新克隆后请在本地重建该场景：
> ```sh
> .venv/bin/python examples/lodge.py demos/lodge .runtime/lodge --fetch
> ```
> 若 Bob 不在默认路径 `.runtime/bob/dist/bob-linux-x86_64`，请设置 `BOB=/path/to/bob`。

**与 Cycles 的对比（RGB MAE，0–255 色阶）** —— 由 [examples/lodge_compare.py](examples/lodge_compare.py) 在使用 Lanczos 将 Agent3D 帧缩放到对应 Cycles 参考分辨率后计算（数值越小越接近，受曝光影响）：

| 视角 | Cycles 参考分辨率 | v1 | v2 | v3 | v3 + 焦散 | v4 |
|---|---:|---:|---:|---:|---:|---:|
| 湖面全景 | 1920 × 1200 | 14.10 | 15.57 | 13.20 | 13.20 | **5.43** |
| 露台 | 1440 × 900 | 15.73 | 11.92 | 13.89 | 13.83 | **4.98** |
| 码头 | 1280 × 800 | 18.16 | 17.10 | 11.79 | 11.85 | **5.19** |

[交互式 Cycles 对比页](renders/lodge_compare.html) · [三视角对比图](renders/lodge_v4_comparison.png) · [Studio 对比面板](renders/lodge_comparison_preview.png) · [旧版 Bob 渲染](renders/lodge_bob_before.png) · [Cycles 参考图](renders/lodge.png) · 本地生成的 GLB：`demos/lodge/assembly-004.glb`

<details>
<summary><b>路径追踪器架构、v1–v4 全部渲染对比与重建命令</b></summary>

<br/>

在 Studio 中任选视角并点击 **Photo**，即可以 `1920 × 1200` 分辨率、`48 spp` 渲染当前视图；上方 v4 PNG 为 `64 spp` 离线渲染结果。

- **植被透明遮罩。** 启用 `render.engine = "agent3d"` 后，渲染器直接读取 GLB。对于 `MASK` 材质，每次光线求交都会将贴图 Alpha 与基础色不透明度相乘并与 `alphaCutoff` 比较，松针间隙会在画面、阴影和反射中自然呈现。对比同一视角的[无遮罩](renders/lodge_needles_opaque.png)与[有遮罩](renders/lodge_needles_mask.png)效果。照明来自 Misty Pines 全景图、面光源和点光源。
- **介质玻璃。** 前窗（含山墙三角窗）厚度 21 mm、折射率 1.48。光线在每个界面按斯涅尔定律折射，按菲涅尔系数及全内反射决定反射或透射，并通过 GGX 微表面分布采样法线。体积吸收支持 `KHR_materials_volume` 中的 `attenuationColor` 与 `attenuationDistance`，介质追踪要求法线朝外的闭合几何体。
- **体积雾。** 在 `scene.world.mist`（`center`、`size`）定义的包围盒内，渲染器采样自由程距离，使用衰减系数 `density`（m⁻¹）、散射反照率 `color` 以及 Henyey–Greenstein 各向异性参数 `anisotropy`（0 为各向同性，正值增强前向散射）。
- **直接光与焦散。** 点光源和面光源为整帧构建一张光子图，按灯功率、距离和投影面积对玻璃三角形进行重要性采样。光子穿越真实玻璃界面并在首个漫反射表面或雾散射点记录通量。直接阴影射线仅计算不经过玻璃的路径，避免能量重复叠加。平板玻璃两侧折射几乎抵消，聚焦效果在[玻璃球](renders/glass_caustic.png)上最直观；[tests/test_caustics.py](tests/test_caustics.py) 验证了即使玻璃球位于相机后方，移动光源仍会使焦散斑点随之移动。`scene.render` 支持设置 `caustic_photons`（`10,000`–`4,000,000`）和 `caustic_radius`（`0.001`–`2 m`，雾中使用 6 倍半径）。最大弹射次数为 16；全景图与自发光网格光线仅由相机路径计算。
- **版本演进。** 四个 Agent3D 修订版的相机位置、视场角与对焦完全一致。v2 补齐了三角窗背面并封闭了边缘；v3 与 v4 的几何体与 v2 逐字节一致。v3 将雾边界移到后墙之后，在森林上方添加了宽面积补光，并对码头视角应用 `+0.45 EV` 的 `exposure_bias`（补偿前码头 MAE 为 `18.71`，见[无偏置码头 v3](renders/lodge_dock_neutral.png)）。v3 加入焦散后，露台 MAE 降低 `0.06`、码头升高 `0.06`、全景变化小于 `0.01`。v4 恢复原始光照、雾效（`volume_bounces = 0`）和统一的 `+0.08 EV` Cycles 曝光，接入带 2D CDF 采样的 `web/misty_pines.hdr`、精确 sRGB EOTF、`AgX - Medium High Contrast`、带金属多重散射的 VNDF-GGX、MIS、自发光网格 NEE 与 `visible_glossy`/`visible_transmission` 标志，并移除了基础色上的烘焙 AO 乘法。

| 版本 | 湖面全景 | 露台 | 码头 |
|---|---|---|---|
| v1 · 旧版渲染器 | [PNG](renders/lodge_agent3d_lake.png) | [PNG](renders/lodge_agent3d_deck.png) | [PNG](renders/lodge_agent3d_dock.png) |
| v2 · 新光学，原光照 | [PNG](renders/lodge_optics_lake.png) | [PNG](renders/lodge_optics_deck.png) | [PNG](renders/lodge_optics_dock.png) |
| v3 · 调整光照与屋后雾 | [PNG](renders/lodge_final_lake.png) | [PNG](renders/lodge_final_deck.png) | [PNG](renders/lodge_final_dock.png) |
| v3 · 同光照含焦散 | [PNG](renders/lodge_caustics_lake.png) | [PNG](renders/lodge_caustics_deck.png) | [PNG](renders/lodge_caustics_dock.png) |
| v4 · AgX、HDRI 与新材质 | [PNG](renders/lodge_v4_lake.png) | [PNG](renders/lodge_v4_deck.png) | [PNG](renders/lodge_v4_dock.png) |
| Cycles · 保存的参考帧 | [PNG](renders/lodge.png) | [PNG](renders/lodge_deck.png) | [PNG](renders/lodge_dock.png) |

<img src="renders/lodge_v4_comparison.png" alt="Agent3D v4 与 Cycles 三视角对比" width="100%" />

**重渲染与重建命令**（快速预览可加 `--size 800x500 --spp 8`；从 [examples/lodge_sources.json](examples/lodge_sources.json) 经 SHA-256 校验下载缓存后可去掉 `--fetch`）：

```sh
for view in lake deck dock; do
  .venv/bin/python examples/lodge_photo.py "$view" "renders/lodge_v4_${view}.png" --revision 4
done
.venv/bin/python examples/caustics.py renders/glass_caustic.png
.venv/bin/python examples/lodge_compare.py

# 构建独立项目副本
.venv/bin/python examples/lodge.py projects/lodge_copy .runtime/lodge --fetch
.venv/bin/python examples/lodge_photo.py lake renders/lodge_copy.png --project projects/lodge_copy
```

</details>

---

### 山谷微缩景观

<img src="renders/valley.png" alt="Bob 渲染的山谷微缩景观" width="100%" />

在 Studio 中打开 **Mountain Valley** 或运行 `./start.sh demos/valley`。景观中央是一条带木桥的河流，两岸分布着六座房屋、一座风车、农田、牧场和码头。GLB 内置的 12 秒 `valley` 剪辑驱动风车叶片旋转、帆船摇摆以及五只飞鸟的飞行。

- **规模：** 544 个对象、265,921 个三角形（房屋与风车部件支持单独选中，重复地形元素按材质合批）。
- **文件：** [GLB 模型](demos/valley/assembly-001.glb) · [生成脚本](examples/valley.py) · 本地生成视频：`renders/valley.mp4`
- **定制：** 修改 [examples/valley.py](examples/valley.py) 后执行 `.venv/bin/python examples/valley.py projects/valley_copy`。迁移可编辑项目时请将 `assets/` 与 GLB 文件和历史记录一起保存。

---

### 机器人工厂与实时 MuJoCo 物理

<table>
  <tr>
    <td width="50%"><img src="renders/factory_live.png" alt="Studio 中的实时 MuJoCo 机器人工厂物理仿真" width="100%" /><br/><sub><b>实时 576 Hz 物理</b> · Studio 中的伺服驱动与接触仿真</sub></td>
    <td width="50%"><img src="renders/factory_jam.png" alt="Studio 中压力机撞击限位后的堵转停机" width="100%" /><br/><sub><b>限位堵转测试</b> · 压力机触碰红色限位块停机</sub></td>
  </tr>
</table>

在 Studio 中选择 **Robot Factory** 或运行 `./start.sh demos/factory`。项目包含两个 20 秒、24 fps 的版本：

- **v1 (`production`)**：关键帧驱动与二连杆机械臂运动学（本地生成视频：`renders/factory.mp4`）。
- **v2 (`contacts`)**：滚筒托盘、707 个部件与 126,312 个三角形，MuJoCo 物理仿真结果已烘焙到 [demos/factory/assembly-002.glb](demos/factory/assembly-002.glb)，回放无需额外依赖（本地生成视频：`renders/factory_contacts.mp4`）。

数据文件：[5 次运行遥测 JSON](renders/factory_contacts.json) · [驱动测试结果 JSON](renders/factory_drives.json)

**实时物理基准**（`examples/benchmark_factory_drives.py`，完整 18.75 秒周期，不含模型编译、网络与渲染）：

| 求解频率 | 18.75 s 周期计算耗时 | 相对实时加速比 | 最大穿透 |
|---|---:|---:|---:|
| 288 Hz | 0.82 s | 22.9× | 1.39 mm |
| 576 Hz | 1.43 s | 13.1× | 0.52 mm |
| 1152 Hz | 2.86 s | 6.6× | 0.42 mm |

<details>
<summary><b>实时物理控件、堵转阈值与重新仿真命令</b></summary>

<br/>

在烘焙版 **v2** 中，MuJoCo 在重力、驱动与接触力下仿真机身、双脚、头部和天线。夹爪靠摩擦夹持头部，磁铁和两个连接件在接触时锁定：`7.85 s` 压力机固定头部，`11.38 s` 天线卡扣就位，`12.5 s` 机器人转移到小车，`18.75 s` 卷帘关闭后开始程序化复位。接触面经过简化，工具、托盘和小车轨迹为预设轨迹，内置 `rigid_body` 求解器未被改动。

**交互式实时模式**：安装 `uv pip install -e '.[contacts]'`，运行 `./start.sh demos/factory`，切换到 `contacts` 版本后点击时间轴旁的 **Live Physics**。本地服务器以固定 `1/576 s` 步长运行 MuJoCo，并实时回传位姿、单次更新峰值力、自重置以来的最大穿透以及锁止时间：

- **12 个限力伺服驱动**：左右臂肩、肘、腕、双夹爪、压力机、传送带托盘、升降台与小车（带重力补偿；34 个滚筒按托盘实际行程转动）。机构之间的自碰撞已关闭。
- **驱动阻力滑块**：统一调节各轴粘性阻力（在 100% 且速度为 1 m/s 或 1 rad/s 时等于该轴最大力/力矩）。悬停任意指示行可查看出力与跟踪误差。
- **限位堵转测试**：在传送带、任一机械臂或压力机前放置红色限位块（间隙 1 mm 起触发接触）。当出力达到限值的 **≥ 98%**、误差超过 **20 mm / 0.02 rad** 且持续 **≥ 0.1 s**（期间位移不超过 **20 mm / 0.02 rad**）时触发堵转停机。
- **滑块与预设场景**：夹爪摩擦、脚底摩擦、重力与阻力从下一步生效（例如在第 2 秒将夹爪摩擦降至 `0.005`）。**Nudge** 向平台边缘施加冲量（暂停时同时推进 1 帧）；**+1 frame** 执行 24 个求解步；**Reset** 保留参数；预设含标准、滑爪、滑脚与月球重力。**Exit** 返回原剪辑位置，不修改历史与 GLB。

加入驱动前 576 Hz 周期耗时 `1.22 s`（3 次运行中位数）。阻力 25% 时装配完成；阻力 70% 时压力机在 `8.10 s` 无额外限位即堵转停机。四项限位测试均准确停住目标机构（JSON 中 `passed: false`，堵转详情在 `stall`，平动轴单位为 `N`/`m`，转动轴为 `N·m`/`rad`）。

```sh
# 不写入修订版的情况下测试驱动性能
.venv/bin/python examples/benchmark_factory_drives.py /tmp/factory_drives.json

# Chromium Playwright UI 校验
.venv/bin/python tests/factory_live_ui_test.py

# 重新生成包含双版本与基准报告的独立工厂项目
uv pip install -e '.[contacts]'
.venv/bin/python examples/factory.py projects/factory_copy
.venv/bin/python examples/factory_contacts.py projects/factory_copy --expected 1 --benchmark projects/contacts.json
```

`--benchmark` 通过条件：三处锁止全部触发、双脚与两个支撑面均发生接触、交付中心偏差 `< 30 mm`、最大穿透 `< 2 mm`、无倒地且无求解器警告。失败运行仍保留在报告中。

</details>

---

<a id="code-mode"></a>
## AI 智能体集成：Code Mode、Python SDK 与 MCP

| 接口 | 适用场景 | 入口 |
|---|---|---|
| **MCP `run_code`** | 单轮内执行多步构建、循环、计算、导入网格与渲染 | `agent3d-mcp <project_dir>` |
| **MCP `assembly`** | 单次原子操作（`catalog`、`patch`、`material`、`render_photo`） | `agent3d-mcp <project_dir>` |
| **Python SDK (`Scene`)** | 脚本、测试与程序化演示生成器 | `from agent3d.sdk import Scene` |
| **CLI** | 一次性终端与 CI 命令，输出 JSON | `.venv/bin/python -m agent3d.assembly` |
| **Studio HTTP API** | 交互式查看、历史、对比与 GLB/GIF/MP4 导出 | `./start.sh --no-browser` |

```python
from agent3d.sdk import Scene

with Scene("demos/my_scene") as s:
    s.apply(spec)
    s.add_asset("arch_frame", id="arch", at=[0, 0.28, 0.18], material={"preset": "titanium"})
    s.import_mesh("/path/to/prop.glb", id="prop", at=[0.11, -0.02, 0.11])
    s.set_lighting("gallery")
    s.set_params(orb_r=0.095)
    photo = s.render_photo("640x480", spp=16)
    print(s.summary(), photo["file"])
```

没有 shell 权限的 MCP 客户端可通过 `run_code(code)` 调用同一套接口（预置 `scene`、`math`、`json`、`print(...)` 与返回值 `result = ...`；文件读写与模块导入已禁用）。使用 `agent3d-mcp <project_dir>` 或 `.venv/bin/python -m agent3d.server <project_dir>` 启动 stdio 服务器。

---

<a id="capabilities"></a>
## Studio 2.1 核心能力

| 能力 | 说明 |
|---|---|
| **29 种 PBR 材质预设** | 包含 `anodized_black`、`titanium`、`frosted_glass`、`carbon_fiber`、`matte_plastic`、`velvet`、`terracotta`、`obsidian`、`emissive_cyan` 等。 |
| **8 种摄影棚光照预设** | 包含 `product_white`、`cyberpunk`、`gallery` 等。 |
| **程序化资产库（`add_asset`）** | `pedestal_round`、`display_plinth`、`studio_backdrop`、`crate_beveled`、`hex_tile`、`arch_frame`、`lamp_spot`、`gear_blank`。 |
| **网格生成网关（`generate_mesh`）** | 支持内置离线生成器或外部 HTTP 端点（`MESH_GEN_URL`，可选 `MESH_GEN_API_KEY`），统一接入 `import_mesh` 与 `glb_tools` 校验流水线。 |
| **能力目录 API** | `GET /api/presets` 返回全部材质、光照预设、资产以及可用网格生成器。 |

---

<a id="structure"></a>
## 仓库结构

```text
src/agent3d/
├── desk.py               # 旧版 desk CLI 与根目录常量（HERE, WORK, DEMOS, EXAMPLES, WEB）
├── assembly.py           # 事务操作、SHA-256 修订历史、文件锁与回滚
├── solid.py / graph.py / model.py
│                         # 参数化 CSG（mode=solid）、支撑图与求解器
├── glb_tools.py / mesh_io.py / mesh_stage.py / physics.py
│                         # 原生 glTF 2.0 读写与校验、UV/Edit/Sculpt/Shape Keys、刚体与布料
├── materials.py          # 29 种 PBR 预设、8 种光照预设、程序化着色器与 Bob 照片渲染
├── assets.py             # 程序化工作室资产库（add_asset）
├── mesh_gateway.py       # 离线与 HTTP 网格生成网关（generate_mesh）
├── bob_fx.py / bob_views.py / bob_common.py / animate.py
│                         # 程序化场景、正交/等轴测视图、动画与视频导出
├── native_photo.py / native_photo.cpp
│                         # 可选 CPU 路径追踪器（Embree 4 + OIDN 2 + OpenMP）
├── gpu_photo.py / gpu_photo.cpp / gpu_photo.comp
│                         # 可选跨平台 Vulkan Compute GPU 路径追踪器（agent3d_gpu）
├── geo_nodes.py          # 纯 Python Geometry Nodes DAG 引擎与程序化场
├── rigging.py            # glTF 2.0 蒙皮、自动权重、2-bone pole IK、FABRIK 与约束
├── sculpt.py             # 10 笔刷雕刻、对称、遮罩与无缝局部细分
├── platform_utils.py     # 跨平台文件锁、Bob 查找、缓存目录与进程组管理
├── factory_live.py / factory_physics.py / factory_drives.py
│                         # 实时 MuJoCo 会话管理、物理世界与伺服驱动模型
├── studio.py             # 本地 HTTP 服务器（项目、预设、历史、预览、GLB/GIF/MP4）
├── sdk.py                # Code Mode Python SDK（Scene）与沙箱 run_code_snippet
└── server.py             # MCP stdio 服务器（assembly, run_code, desk）

demos/                    # joint, flange, enclosure, rack, lamp, character, showcase, factory,
                          # valley, lodge, physics, lidar_scan, lidar_pointnet_hag,
                          # lidar_diorama_conflict, demo
examples/                 # JSON 场景规范、演示生成脚本与基准脚本
docs/                     # 面向 AI 智能体的英文精简参考文档
tests/                    # 单元测试、Playwright E2E 脚本与 LLM/VLM 基准套件
web/                      # Studio 浏览器前端（WebGL 2 / Three.js）
```

> JSON 模式字段 `blender_ops` 与动作 `blender_op` 为保持向后兼容而保留，实际完全由 Python + Bob 执行。

---

<a id="documentation"></a>
## 文档

[docs/](docs/README.md) 目录下提供了面向开发者与 AI 智能体的英文精简参考文档：

| 文档 | 内容 |
|---|---|
| [docs/README.md](docs/README.md) | 概览、接口选型、核心不变量与典型智能体工作流 |
| [docs/mcp-and-sdk.md](docs/mcp-and-sdk.md) | MCP 工具（`assembly`、`run_code`、`desk`）、Python SDK `Scene`、CLI 与 HTTP API |
| [docs/scene-spec.md](docs/scene-spec.md) | `mode: "solid"` 模式、基础图元、`ops`、资产、导入与 `blender_ops` |
| [docs/materials-lighting-render.md](docs/materials-lighting-render.md) | PBR 预设、着色器、光照、雾效、`agent3d` 路径追踪器、AgX、HDRI、焦散 |
| [docs/animation-and-physics.md](docs/animation-and-physics.md) | 关键帧、骨骼绑定、IK、`jiggle`、GIF/MP4 导出、`rigid_body`/`cloth`、实时 MuJoCo |
| [docs/verification-and-troubleshooting.md](docs/verification-and-troubleshooting.md) | 自动几何校验、`faces`/`preview`/`diff`、Cycles MAE 基准与常见错误 |

---

<a id="verification"></a>
## 测试与基准

```sh
# 全部单元测试
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v

# Playwright E2E UI 测试
.venv/bin/python tests/studio_test.py
.venv/bin/python tests/v07_ui_test.py
.venv/bin/python tests/v08_ui_test.py
.venv/bin/python tests/v09_ui_test.py
.venv/bin/python tests/v10_ui_test.py
.venv/bin/python tests/factory_live_ui_test.py
.venv/bin/python tests/lodge_ui_test.py

# 规划器提供商基准测试
.venv/bin/python tests/benchmark_llm.py --provider local
.venv/bin/python tests/benchmark_llm.py --provider mock
# 配置实时 API 密钥后：
# OPENAI_MODEL=gpt-4.1 OPENAI_API_KEY=... .venv/bin/python tests/benchmark_llm.py --provider openai
# .venv/bin/python tests/benchmark_llm.py --provider all-configured
```

在未配置密钥的默认环境中，不会发起真实的云端大模型、Codex CLI 或 Ollama 请求；HTTP 循环与 JSON 规划流程已通过 `tests/benchmark_llm.py --provider mock` 在回环模拟器上验证。

---

## 许可证与致谢

Agent3D Studio 基于 **[GPL-3.0-or-later](LICENSE)** 许可证发布。

湖畔木屋演示场景使用了来自 [Poly Haven](https://polyhaven.com/license) 的 CC0 资产：
[Rough Wood](https://polyhaven.com/a/rough_wood) · [Stained Pine](https://polyhaven.com/a/stained_pine) · [Black Painted Planks](https://polyhaven.com/a/black_painted_planks) · [Weathered Brown Planks](https://polyhaven.com/a/weathered_brown_planks) · [Forest Ground 04](https://polyhaven.com/a/forest_ground_04) · [Mossy Rock](https://polyhaven.com/a/mossy_rock) · [Rock Moss Set 01](https://polyhaven.com/a/rock_moss_set_01) · [Pine Bark](https://polyhaven.com/a/pine_bark) · [Fir Tree 01](https://polyhaven.com/a/fir_tree_01) · [Fern 02](https://polyhaven.com/a/fern_02) · [Misty Pines](https://polyhaven.com/a/misty_pines)。
