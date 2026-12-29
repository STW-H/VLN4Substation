# VLN4Substation

这个项目使用 220 kV 二妃山变电站的点云和 3D Gaussian 场景研究机器狗语义巡视。全局导航根据设备和通行约束选择停靠位姿。局部导航研究如何利用多视角记忆找到设备部件。

目前第一阶段（改进 A* 全局导航与 Habitat-GS 回放）和第二阶段（3DGS RGB-D 渲染、0.5x–5.0x 连续光学变焦、SAM 3.1 感知、局部 3D-Mem 记忆、人工部位标注先验与 Qwen3.5-9B 决策精拍）均已实现并完成单元验证。

> **代码边界说明**：本项目自研代码全部位于 `substation_vln/`；依赖的 3 个第三方开源仓库（`3D-Mem`、`sam3`、`habitat-gs`）通过 Git Submodule 锁定在 [external/](external/README.md)（见 [.gitmodules](.gitmodules)），仅通过 `substation_vln/patches/` 应用最小兼容补丁。

## 按任务找代码

每个业务模块在自己的 `src/` 下实现算法，`tools/` 提供入口，`tests/` 保存测试；全部配置已集中到 `substation_vln/configs/`（`sites/220kv_erfeishan.yaml` 统一管理站点路径与硬件，`mapping.yaml`、`global_navigation.yaml`、`local_navigation.yaml`、`inspection.yaml` 及 `modes/` 分别管理各阶段参数）。以下路径相对于 `substation_vln/`。

| 模块 | 职责 | 常用入口 |
|---|---|---|
| [common](substation_vln/common/README.md) | 项目路径、配置加载、[本地 Qwen 图文推理](substation_vln/common/models/README.md) | `config/loader.py`、`models/vlm_client.py` |
| [mapping](substation_vln/mapping/README.md) | 离线前置工作：点云校正、配准、2D/3DGS 标注、建图、前置检查 | `tools/check_prerequisites.py`、`tools/annotate_equipment_parts.py` |
| [global_navigation](substation_vln/global_navigation/README.md) | 第一阶段，观测位姿生成、基线和改进 A* | `tools/run_region_goal_astar.py` |
| [local_navigation](substation_vln/local_navigation/README.md) | 第二阶段，SAM 3.1 感知和 3D-Mem 快照选择 | `tools/check_3d_mem.py` |
| [inspection](substation_vln/inspection/README.md) | 指令解析、任务校验、路线编排 | `tools/run_natural_language_route.py` |
| [simulation](substation_vln/simulation/README.md) | Gaussian 渲染、坐标变换和轨迹回放 | `tools/play_planned_route.py` |

全部技术设计与操作指南集中在 [docs/](substation_vln/docs/README.md)（含[算法总览](substation_vln/docs/algorithm_overview.md)、[3DGS 部位标注指南](substation_vln/docs/part_annotation_guide.md)、[第一阶段改进 A* 设计](substation_vln/docs/global_navigation_design.md)与[第二阶段局部巡视设计](substation_vln/docs/local_navigation_design.md)）。共享的 `data/`、`outputs/`、`patches/` 保持原位，模型权重放在 `checkpoints/`，上游源码放在仓库根目录的 `external/`。

## 在已配置的工作区运行

下列命令都在仓库根目录执行。单元测试和快照检查无需联网、图形窗口或模型密钥。

```bash
conda activate vln
python -m unittest discover -s substation_vln -t .
python substation_vln/local_navigation/tools/check_3d_mem.py
```

如果本地已有二妃山的地图、正射图和设备候选位姿，可直接离线运行全局导航。

```bash
python substation_vln/global_navigation/tools/run_region_goal_astar.py \
  --equipment '1#duanluqi_1' --start-point suijiqishidian_1 --no-display
```

## 从零复现路径规划与 Habitat-GS 可视化

下面的步骤用于在一台新电脑上从原始 LAS 点云和原始 3D Gaussian 开始，重新生成校正点云、标注、规划地图、巡视目标区域和路线，最后在 Habitat-GS 中播放机器人第一人称画面。命令默认使用 `220kv_erfeishan` 的 YAML 配置，并应在仓库根目录执行。

完整数据流为：

```text
LAS + Gaussian
  → 点云真实坐标恢复与坐标轴校正
  → Gaussian/点云配准
  → 俯视正射图
  → 道路、障碍物、设备、起点等二维标注
  → normal/fast/safe 三套离线代价地图
  → 相机可观测目标位姿区域
  → DeepSeek 自然语言任务解析
  → 矩形机器人区域目标位姿 A*
  → Habitat-GS 第一人称定速播放
```

### 1. 系统准备

本机验证配置为 Ubuntu 22.04、NVIDIA GPU、可用的 CUDA 工具链以及 Miniconda/Anaconda。先确认驱动和 OpenGL：

```bash
nvidia-smi
nvcc --version
glxinfo | grep "OpenGL version"
```

如果没有 `glxinfo`：

```bash
sudo apt update
sudo apt install -y mesa-utils git build-essential
```

Habitat-GS 对 NVIDIA 驱动、CUDA、PyTorch 和编译器版本较敏感。两台机器如需尽量一致，应使用相同的驱动、CUDA、PyTorch、Habitat-GS commit 和本仓库 commit。

### 2. 克隆本仓库与外部子模块

本仓库将 `3D-Mem`、`sam3`、`habitat-gs` 作为 Git Submodule 锁定在 `external/`（详见 [external/README.md](external/README.md)）：

```bash
git clone https://github.com/STW-H/VLN4Substation.git
cd VLN4Substation
git submodule update --init external/3D-Mem external/sam3
```

### 3. 准备工作区

新机器先建立环境。已有 `vln` 环境的用户可跳过创建步骤。使用可编辑安装让 Python 直接加载当前工作区，项目目录移动后重新执行安装命令。

```bash
conda env create -f environment.yml
conda activate vln
python -m pip install -e '.[mapping,memory]'
```

#### 3D-Mem 与 SAM 3.1

以下是 CPU 聚类验证。使用 GPU 联调 SAM 3.1 与 3D-Mem 时，请查看 [SAM 3.1 与 3D-Mem 联调](substation_vln/local_navigation/README.md)。

```bash
# 如尚未初始化子模块：git submodule update --init external/3D-Mem external/sam3
git -C external/sam3 apply ../../substation_vln/patches/sam31-multiplex-checkpoint.patch
python substation_vln/local_navigation/tools/check_3d_mem.py
```

#### Habitat-GS

仿真回放与 3DGS RGB-D 渲染需要初始化并编译 `external/habitat-gs` 子模块。以下命令针对 CUDA 13.0、RTX 4090 和 SM 89。其他 GPU 需要调整架构参数，同时核对补丁中的目标架构。已有编译结果时不要重复应用补丁。

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu130
git submodule update --init --recursive external/habitat-gs
cd external/habitat-gs
git apply ../../substation_vln/patches/habitat-gs-rtx4060-cuda13.patch
CPATH="$CONDA_PREFIX/include${CPATH:+:$CPATH}" \
  CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=89" \
  HABITAT_WITH_CUDA=ON HABITAT_WITH_BULLET=OFF \
  python -m pip install --no-build-isolation .
cd ../..
python -c "import habitat_sim, torch; print(torch.__version__, torch.version.cuda)"
python -m pip check
```

### 4. 放置原始数据

至少准备以下两个文件，并保持文件名与默认 YAML 一致：

```text
substation_vln/data/raw/220kv_erfeishan/
├── pointcloud/
│   └── erfeishan_0.02_resampled.las
└── gaussian/
    └── layer_2_point_cloud.ply
```

如果文件名或站点名不同，只需修改共享站点配置 `substation_vln/configs/sites/220kv_erfeishan.yaml` 即可全局生效。

可先独立检查原始 Gaussian 是否能被 Habitat-GS 加载：

```bash
python substation_vln/simulation/tools/view_gaussian.py
```

该脚本会在 `outputs/` 中维护 Habitat 可用的缓存；原始 PLY 不需要手工改成 `.gs.ply` 文件名。

### 5. 恢复点云真实坐标并校正坐标轴

```bash
python substation_vln/mapping/tools/convert_las_to_real_ply.py \
  --axis-correct
```

交互过程包括：

1. 分别框选三块相互分散的平坦道路或硬化地面，用于拟合地平面并定义 Z+；
2. 依次选择两个较远的参考点，以“第一个点 → 第二个点”定义 X+；
3. 脚本将基准地面调整为 `z=0`，同时保存完整校正点云和变换元数据。

主要输出为：

```text
substation_vln/data/processed/220kv_erfeishan/pointcloud/
├── erfeishan_0.02_resampled_real_coords.ply
├── erfeishan_0.02_resampled_real_coords.json
├── erfeishan_0.02_resampled_real_coords_axis_corrected.ply
└── erfeishan_0.02_resampled_real_coords_axis_corrected.json
```

应检查终端输出的地面拟合 RMSE，并确认校正后的 Z 轴朝上、道路参考方向与预期 X+ 一致。

### 6. 配准 Gaussian 与校正点云

规划和标注使用校正点云坐标，Habitat-GS 使用原始 Gaussian 坐标，因此必须计算二者之间的配准矩阵：

```bash
python substation_vln/mapping/tools/register_gaussian_to_pointcloud.py
```

默认先打开校正点云，再打开 Gaussian 点云。需要在两个窗口中按完全相同的编号顺序选择 6 组易辨认且空间分散的对应点。脚本先求相似变换，再运行 ICP 精配准并显示最终复核结果。

关键输出为：

```text
substation_vln/data/processed/220kv_erfeishan/
├── registration/gaussian_to_pointcloud_transform.json
└── gaussian/
    ├── layer_2_aligned_to_axis_corrected_pointcloud.ply
    └── layer_2_aligned_to_axis_corrected_pointcloud.json
```

`gaussian_to_pointcloud_transform.json` 的矩阵方向是：

```text
p_axis_corrected_pointcloud = T_gaussian_to_pointcloud · p_raw_gaussian
```

可以单独复核 ICP 使用的点云过滤结果：

```bash
python substation_vln/mapping/tools/register_gaussian_to_pointcloud.py \
  --preview-icp-filter \
  substation_vln/data/processed/220kv_erfeishan/registration/gaussian_to_pointcloud_transform.json
```

### 7. 生成二维俯视正射图

```bash
python substation_vln/mapping/tools/render_pointcloud_ortho_image.py
```

默认根据校正点云生成 8K 俯视图和像素/世界坐标变换：

```text
substation_vln/data/processed/220kv_erfeishan/orthophoto/
├── axis_corrected_pointcloud_ortho_8k.png
└── axis_corrected_pointcloud_ortho_8k.json
```

后续路线展示所用的 2K 底图会在第一次展示时自动生成。

### 8. 重新标注并合并标注

如果新电脑重新执行了第 5 步的人工坐标轴校正，应在新生成的正射图上重新标注。旧标注只有在使用完全相同的坐标校正矩阵和正射图映射时才可直接复用。

启动标注器：

```bash
python substation_vln/mapping/tools/annotate.py
```

当前规划链路需要标注实际使用的信息：规划边界、障碍物、优先通过区/道路、优先路径、狭窄空间、巡视设备区域和机器人起始点。机器人起始点可一次标注多个点；同一批设备中的每个圆会自动形成独立设备 ID。设备、道路和障碍物等可以分多次保存为 session 文件。

完成全部 session 后合并：

```bash
python substation_vln/mapping/tools/merge_annotation_files.py
```

规划读取的合并文件为：

```text
substation_vln/data/annotations/220kv_erfeishan/annotations_merged.json
```

如果复用了完全相同的坐标校正结果，也可以直接使用仓库中已提交的标注文件，跳过本步骤。

### 9. 离线生成三套规划代价地图

```bash
python substation_vln/mapping/tools/build_planning_map.py
```

脚本读取合并标注，并根据以下三个文件一次性生成 `normal`、`fast`、`safe` 三套代价地图：

```text
substation_vln/configs/modes/
├── normal.yaml
├── fast.yaml
└── safe.yaml
```

硬碰撞约束在三种模式下保持一致，道路、推荐路径、狭窄区域、障碍物邻近惩罚、转向及有向推荐路径的奖励/逆向惩罚由模式配置决定。主要输出位于：

```text
substation_vln/outputs/220kv_erfeishan/planning/maps/
```

其中 `planning_map.npz` 同时保存三套 cost map、设备掩膜以及推荐路径方向场。各航向的可行位姿掩膜在下一步写入 `inspection_goal_regions.npz`。

### 10. 生成巡视设备的可行目标位姿区域

```bash
python substation_vln/global_navigation/tools/build_inspection_goal_regions.py
```

该步骤会：

1. 从设备二维标注范围内提取三维点云几何；
2. 根据设备观察高度区间和云台俯仰角范围生成候选停靠位姿；
3. 检查 `0.8 m × 0.4 m` 矩形机器狗是否可停靠；
4. 使用点云体素检查相机到设备观察部位之间的视线遮挡；
5. 保存候选位置、机身航向、相机 pan/tilt 和终点软代价。

配置位于：

```text
substation_vln/configs/global_navigation.yaml  # build_goal_regions 节
```

主要输出位于：

```text
substation_vln/outputs/220kv_erfeishan/planning/inspection_goal_regions/
```

如果某台设备没有候选区域，应先检查其二维范围是否覆盖正确点云、设备是否被拆分为独立 ID，以及观察高度、俯仰角、遮挡和搜索半径参数。

### 11. 可选：直接测试区域目标 A*

```bash
python substation_vln/global_navigation/tools/run_region_goal_astar.py
```

也可以指定设备及已标注起点，或随机选择起点：

```bash
python substation_vln/global_navigation/tools/run_region_goal_astar.py \
  --equipment 1#duanluqi_1 --start-point suijiqishidian_1

python substation_vln/global_navigation/tools/run_region_goal_astar.py \
  --equipment 1#duanluqi_1 --random-start --random-seed 42
```

此步骤用于在接入自然语言前检查地图、起点、目标区域和矩形位姿 A* 是否正常。

### 12. 配置 DeepSeek 与自然语言任务

不要将 API Key 写入 Git 跟踪的 YAML。可以在当前终端设置：

```bash
export DEEPSEEK_API_KEY='your-api-key'
```

也可以把 Key 单独写入被 Git 忽略的文件：

```text
.secrets/deepseek_api_key
```

在以下配置的 `run_natural_language_route.instruction` 字段中填写任务：

```text
substation_vln/configs/inspection.yaml
```

例如：

```yaml
instruction: >-
  你的起始位置是我标注的第一个位置，请你去巡视1#duanluqi_1设备，天气不好，注意安全。
```

运行端到端自然语言规划：

```bash
python substation_vln/inspection/tools/run_natural_language_route.py
```

DeepSeek 根据自然语言和标注目录解析起点、经过点、终点及 `normal/fast/safe` 运动模式；规划器随后读取对应的离线代价地图并逐段生成路径。结果保存在：

```text
substation_vln/outputs/220kv_erfeishan/planning/natural_language_route/
└── natural_language_route_<时间>_<模式>.json/.png
```

如果只需要生成文件、不打开二维展示窗口：

```bash
python substation_vln/inspection/tools/run_natural_language_route.py --no-display
```

### 13. 在 Habitat-GS 中播放规划路线

```bash
python substation_vln/simulation/tools/play_planned_route.py
```

播放器默认选择 `natural_language_route` 输出目录中修改时间最新的 JSON。也可以显式指定路线，避免选到其他测试结果：

```bash
python substation_vln/simulation/tools/play_planned_route.py \
  --route substation_vln/outputs/220kv_erfeishan/planning/natural_language_route/<route>.json
```

播放参数位于：

```text
substation_vln/configs/inspection.yaml  # play_planned_route 节
```

默认线速度为 `0.5 m/s`、角速度为 `30 deg/s`、帧率为 24 FPS。行驶阶段按 XY 路径切线确定第一人称航向，到达终点后再转到规划得到的机身航向和云台 pan/tilt。控制键为：

```text
Space  暂停/继续
R      从头播放
Q/Esc  退出
```

Habitat-GS 当前静态 Gaussian 渲染路径不会可靠应用场景实例的平移、旋转和缩放，因此播放器不会直接移动 Gaussian 实例，而是使用第 6 步保存的配准矩阵，将规划坐标中的每一帧相机完整反变换到原始 Gaussian 坐标。这保证了起点位置、XY 运动方向、相机航向和终点俯仰使用同一坐标关系。

### 14. 验证代码与常见前置条件

运行测试：

```bash
python -m unittest discover -s substation_vln -t . -p 'test_*.py'
```

若某一步提示文件不存在，应按以下依赖顺序检查：

```text
axis-corrected point cloud
  → registration + orthophoto
  → merged annotations
  → planning maps
  → inspection goal regions
  → natural-language route
  → Habitat-GS playback
```

`data/processed/` 和 `outputs/` 都是本地可再生成目录，默认不提交 Git。所有站点路径、机器狗与相机硬件配置统一集中在 `substation_vln/configs/sites/220kv_erfeishan.yaml`，更换站点或文件名时只需修改该文件。

## 数据与版本管理

[.gitignore](.gitignore) 排除了外部仓库、原始与处理后数据、模型权重、密钥和实验输出。轻量标注、模块代码、配置、测试与技术文档可以随项目保存。历史实验 JSON 中的绝对路径记录了当时的机器和目录，重放时通过当前配置指定本地场景和路线。
