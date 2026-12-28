# VLN4Substation

变电站巡检机器人视觉语言导航研究原型。当前项目围绕 220 kV 二妃山变电站数据，完成点云/3D Gaussian 数据组织、可视化、坐标对齐，并为后续二维地图、可通行区域标注和局部主动观测位姿优化提供基础工具链。

## Main Functionality

当前仓库主要包含：

```text
1. LAS/LAZ 点云转换为真实坐标 PLY
2. 完整点云可视化与坐标轴查看
3. Habitat-GS 3D Gaussian 渲染查看，脚本自动维护 outputs 下的 Z-up 到 Habitat Y-up 可视化缓存
4. LAS 点云坐标轴矫正
5. Gaussian 到完整点云的手工点粗配准 + ICP 精配准
6. 对齐后的 Gaussian 点云预处理输出
7. ICP 滤波效果预览
8. 正射图交互标注与多次标注合并
9. 规划边界、障碍物、道路和有向/无向路径地图构建
10. 交互式 baseline A* 链路测试
11. 相机成像约束下的巡视目标位姿区域生成
12. 矩形机器狗区域目标位姿 A*
```

当前算法思路见：

```text
substation_vln/docs/algorithm_overview.md
```

## Repository Layout

```text
.
├── environment.yml                # 本项目工具依赖参考
├── external/                      # Habitat-GS 等外部依赖，本地准备，不提交 Git
├── substation_vln/
│   ├── src/substation_vln/         # 可复用 Python 模块，按功能域组织
│   │   ├── preprocessing/          # 点云/高斯/坐标预处理基础函数
│   │   ├── annotation/             # 标注数据结构与交互标注器
│   │   ├── visualization/          # 点云与高斯可视化基础函数
│   │   └── planning/               # 路径规划算法，含 A* 与改进 A*
│   ├── tools/                      # 命令行工具入口，按流程模块分组
│   │   ├── preprocessing/          # 点云/高斯预处理与配准
│   │   ├── annotation/             # 标注与标注合并
│   │   ├── visualization/          # 点云和高斯可视化
│   │   └── planning/               # 规划地图构建与 A* 测试入口
│   ├── docs/                       # 算法思路文档
│   ├── patches/                    # 外部依赖的可复现兼容补丁
│   ├── configs/                    # 后续实验配置
│   ├── data/                       # 原始/处理数据在本地；轻量标注文件可提交
│   └── outputs/                    # 可再生成的可视化和实验输出，不提交 Git
├── 变电站巡检机器人视觉语言导航研究方案.md
└── .gitignore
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

当前建议配置为 Ubuntu 24.04、NVIDIA GPU、可用的 CUDA 工具链以及 Miniconda/Anaconda。先确认驱动和 OpenGL：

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

### 2. 克隆本仓库

```bash
git clone https://github.com/STW-H/VLN4Substation.git
cd VLN4Substation
```

### 3. 安装 Habitat-GS

`external/` 被 Git 忽略，需要单独准备。当前规划算法由本项目实现，Habitat-GS 负责最终的 Gaussian 第一人称渲染；复现当前流程不要求安装 Habitat-Lab。

```bash
conda create -n habitat-gs python=3.12 cmake=3.27 -y
conda activate habitat-gs

# 根据本机 CUDA 版本选择匹配的 PyTorch；下列命令与 Habitat-GS README 一致。
pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu121

mkdir -p external
git clone https://github.com/zju3dv/habitat-gs.git external/habitat-gs
cd external/habitat-gs

# 当前 RTX 4060/CUDA 13 工作站使用的已验证版本与兼容补丁。
git checkout adbc83eba0a4993083d84c705476858477e92da6
git submodule update --init --recursive
git apply ../../substation_vln/patches/habitat-gs-rtx4060-cuda13.patch

# 当前可视化不需要 Bullet 物理。
HABITAT_WITH_CUDA=ON HABITAT_WITH_BULLET=OFF pip install .
cd ../..
```

仓库内补丁包含 RTX 4060 的 `SM 89` 编译目标、CUDA 13 兼容修改，以及本项目 `view_gaussian.py` 使用的 viewer 起点/帧率参数。另一台相同配置的电脑应直接应用；如果 GPU 架构不同，需要先调整补丁中的 `CMAKE_CUDA_ARCHITECTURES`。如果 CUDA 与上述 PyTorch wheel 不匹配，也应按照 Habitat-GS 官方 README 更换 PyTorch 安装命令。严格复现时可记录最终 Habitat-GS 状态：

```bash
git -C external/habitat-gs rev-parse HEAD
```

安装本项目其余工具依赖：

```bash
pip install open3d laspy lazrs pillow matplotlib scipy \
  opencv-python pyyaml plyfile
```

仓库中的 `environment.yml` 只描述本项目工具层的主要依赖，不能替代 Habitat-GS/Habitat-Sim 的 CUDA 源码构建。验证安装：

```bash
python -c "import habitat_sim; print('habitat_sim import OK')"
python -c "import cv2, laspy, numpy, open3d, scipy; print('project dependencies OK')"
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

如果文件名或站点名不同，需要同步修改 `substation_vln/configs/tools/` 下各阶段 YAML 的 `paths` 或输入输出字段。

可先独立检查原始 Gaussian 是否能被 Habitat-GS 加载：

```bash
python substation_vln/tools/visualization/view_gaussian.py
```

该脚本会在 `outputs/` 中维护 Habitat 可用的缓存；原始 PLY 不需要手工改成 `.gs.ply` 文件名。

### 5. 恢复点云真实坐标并校正坐标轴

```bash
python substation_vln/tools/preprocessing/convert_las_to_real_ply.py \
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
python substation_vln/tools/preprocessing/register_gaussian_to_pointcloud.py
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
python substation_vln/tools/preprocessing/register_gaussian_to_pointcloud.py \
  --preview-icp-filter \
  substation_vln/data/processed/220kv_erfeishan/registration/gaussian_to_pointcloud_transform.json
```

### 7. 生成二维俯视正射图

```bash
python substation_vln/tools/preprocessing/render_pointcloud_ortho_image.py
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
python substation_vln/tools/annotation/annotate.py
```

当前规划链路需要标注实际使用的信息：规划边界、障碍物、优先通过区/道路、优先路径、狭窄空间、巡视设备区域和机器人起始点。机器人起始点可一次标注多个点；同一批设备中的每个圆会自动形成独立设备 ID。设备、道路和障碍物等可以分多次保存为 session 文件。

完成全部 session 后合并：

```bash
python substation_vln/tools/annotation/merge_annotation_files.py
```

规划读取的合并文件为：

```text
substation_vln/data/annotations/220kv_erfeishan/annotations_merged.json
```

如果复用了完全相同的坐标校正结果，也可以直接使用仓库中已提交的标注文件，跳过本步骤。

### 9. 离线生成三套规划代价地图

```bash
python substation_vln/tools/planning/build_planning_map.py
```

脚本读取合并标注，并根据以下三个文件一次性生成 `normal`、`fast`、`safe` 三套代价地图：

```text
substation_vln/configs/tools/planning/modes/
├── normal.yaml
├── fast.yaml
└── safe.yaml
```

硬碰撞约束在三种模式下保持一致，道路、推荐路径、狭窄区域、障碍物邻近惩罚、转向及有向推荐路径的奖励/逆向惩罚由模式配置决定。主要输出位于：

```text
substation_vln/outputs/220kv_erfeishan/planning/maps/
```

其中 `planning_map.npz` 同时保存三套 cost map、矩形机器人各航向的可行位姿掩膜以及推荐路径方向场。

### 10. 生成巡视设备的可行目标位姿区域

```bash
python substation_vln/tools/planning/build_inspection_goal_regions.py
```

该步骤会：

1. 从设备二维标注范围内提取三维点云几何；
2. 根据设备观察高度区间和云台俯仰角范围生成候选停靠位姿；
3. 检查 `0.8 m × 0.4 m` 矩形机器狗是否可停靠；
4. 使用点云体素检查相机到设备观察部位之间的视线遮挡；
5. 保存候选位置、机身航向、相机 pan/tilt 和终点软代价。

配置位于：

```text
substation_vln/configs/tools/planning/build_inspection_goal_regions.yaml
```

主要输出位于：

```text
substation_vln/outputs/220kv_erfeishan/planning/inspection_goal_regions/
```

如果某台设备没有候选区域，应先检查其二维范围是否覆盖正确点云、设备是否被拆分为独立 ID，以及观察高度、俯仰角、遮挡和搜索半径参数。

### 11. 可选：直接测试区域目标 A*

```bash
python substation_vln/tools/planning/run_region_goal_astar.py
```

也可以指定设备及已标注起点，或随机选择起点：

```bash
python substation_vln/tools/planning/run_region_goal_astar.py \
  --equipment 1#duanluqi_1 --start-point suijiqishidian_1

python substation_vln/tools/planning/run_region_goal_astar.py \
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

在以下配置的 `instruction` 字段中填写任务：

```text
substation_vln/configs/tools/planning/run_natural_language_route.yaml
```

例如：

```yaml
instruction: >-
  你的起始位置是我标注的第一个位置，请你去巡视1#duanluqi_1设备，天气不好，注意安全。
```

运行端到端自然语言规划：

```bash
python substation_vln/tools/planning/run_natural_language_route.py
```

DeepSeek 根据自然语言和标注目录解析起点、经过点、终点及 `normal/fast/safe` 运动模式；规划器随后读取对应的离线代价地图并逐段生成路径。结果保存在：

```text
substation_vln/outputs/220kv_erfeishan/planning/natural_language_route/
└── natural_language_route_<时间>_<模式>.json/.png
```

如果只需要生成文件、不打开二维展示窗口：

```bash
python substation_vln/tools/planning/run_natural_language_route.py --no-display
```

### 13. 在 Habitat-GS 中播放规划路线

```bash
python substation_vln/tools/visualization/play_planned_route.py
```

播放器默认选择 `natural_language_route` 输出目录中修改时间最新的 JSON。也可以显式指定路线，避免选到其他测试结果：

```bash
python substation_vln/tools/visualization/play_planned_route.py \
  --route substation_vln/outputs/220kv_erfeishan/planning/natural_language_route/<route>.json
```

播放参数位于：

```text
substation_vln/configs/tools/visualization/play_planned_route_erfeishan.yaml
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
PYTHONPATH=substation_vln/src \
python -m unittest discover -s substation_vln/tests -p 'test_*.py'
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

`data/processed/` 和 `outputs/` 都是本地可再生成目录，默认不提交 Git。所有默认输入输出路径集中在 `substation_vln/configs/tools/`；更换站点或文件名时，应从预处理开始同步修改整条链路的 YAML。

## Git Policy

点云、高斯文件、渲染输出和外部依赖体积较大，默认不提交到 Git。建议 `.gitignore` 保留：

```gitignore
external/
substation_vln/data/raw/
substation_vln/data/processed/
substation_vln/outputs/
*.ply
*.las
*.laz
*.pcd
*.LiData
__pycache__/
*.pyc
```

仓库主要提交：

```text
README.md
environment.yml
substation_vln/docs/
substation_vln/patches/
substation_vln/src/
substation_vln/tools/
substation_vln/configs/
```
