# 第二阶段 · 局部视觉语言导航

官方 [3D-Mem](https://github.com/UMass-Embodied-AGI/3D-Mem) 保存在 `external/3D-Mem/`，上游代码保持独立。[配置](../configs/local_navigation.yaml) 记录源码目录、SAM 3.1 参数及局部巡视全部配置。

## 从仓库根目录验证

```bash
conda activate vln
python substation_vln/local_navigation/tools/check_3d_mem.py
```

检查会核对源码和 Git 版本，调用官方 `SceneHierarchicalClustering.fit`，再检查四个模拟目标是否被正确分配给两个观测视角。无需 OpenAI 密钥、HM3D 数据、模型权重或图形窗口。

在新机器上首次准备源码和依赖时执行以下命令。

```bash
git clone https://github.com/UMass-Embodied-AGI/3D-Mem.git external/3D-Mem
git -C external/3D-Mem checkout f445e0828a2c5d5845ccdbd0992fc5eed871d19a
python -m pip install -e '.[memory]'
```

## SAM 3.1 与 3D-Mem 联调

本机的 `vln` 环境中已安装推理依赖。检测、分割和短序列跟踪共用 `substation_vln/checkpoints/SAM3.1/sam3.1_multiplex.pt`。从仓库根目录执行下面的单帧示例，使用本地 RGB 回放图。GPU 编号可根据空闲显存调整。

```bash
conda activate vln
CUDA_VISIBLE_DEVICES=1 python substation_vln/local_navigation/tools/check_3d_mem.py \
  --images substation_vln/outputs/220kv_erfeishan/gaussian_playback/debug_corrected_start.png \
  --prompt fence
```

多帧时按时间顺序传入同一段轨迹中分辨率相同的图像，每次使用一个英文概念短语。下面的命令使用本机已保存的四张 Habitat-GS 路线起点图。

```bash
demo=substation_vln/outputs/220kv_erfeishan/local_navigation/sam31_smoke
CUDA_VISIBLE_DEVICES=1 python substation_vln/local_navigation/tools/check_3d_mem.py \
  --images "$demo"/frames/route{0,1,2,3}.png --prompt fence \
  --output-dir "$demo/fence"
```

默认结果位于 `substation_vln/outputs/220kv_erfeishan/local_navigation/sam31/`。每个目标对应一张原分辨率二值 PNG。`snapshots.json` 记录输入帧、跟踪 ID、分数、像素框、掩码文件和代表帧。像素框的右端和下端不包含在框内。不同实验请指定独立的输出目录，避免覆盖同名文件。

- [SAM31.track](../common/models/sam31.py) 每次新建一次跟踪状态，ID 仅在该序列中有效。配置中的 `min_score` 是输出过滤阈值，模型内部仍有自己的检测和关联阈值。
- [snapshots_from_tracks](src/memory/three_d_mem.py) 在仅有 RGB 时对每个 ID 调用 3D-Mem 的 `select_frame`。优先选择包含更多目标的帧，再按目标分数排序。无目标时返回空字典。
- 若已知站内位置，使用 `--object-xy positions.json` 启用 3D-Mem 的空间聚类。例如文件内容为 `{"0": [12.3, 4.5]}` 时，表示本段仅有目标 0，坐标为站内水平面米制坐标。必须覆盖本段所有可见 ID。当前 RGB 渲染不提供深度，不会将像素位置当成站内坐标。

### 在新机器上准备 SAM 3.1

先按根目录说明安装与显卡匹配的 PyTorch 和 torchvision，并准备上述 3D-Mem 源码及权重目录。以下命令仅在全新工作区执行一次。

```bash
git clone https://github.com/facebookresearch/sam3.git external/sam3
git -C external/sam3 checkout 8a0d491a3db545df8ef4a72893a01dbb5de8a33d
git -C external/sam3 apply ../../substation_vln/patches/sam31-multiplex-checkpoint.patch
python -m pip install -e '.[memory,sam31]'
```

[补丁](../patches/sam31-multiplex-checkpoint.patch) 让合并权重在检测器和跟踪器组装完成后加载一次。上游会话函数传入了当前跟踪器不支持的参数，因此适配器直接调用模型的 `init_state`、`add_prompt` 和 `propagate_in_video`。源码按配置从 `external/sam3` 导入。上游安装包约束 NumPy 小于 2，本项目保留 Habitat-GS 环境中的 NumPy 2.2.6，仅安装已测试推理路径的依赖。

## 调用快照聚类

[适配代码](src/memory/three_d_mem.py) 使用变电站 Z-up 坐标系中的水平面 XY 坐标，每帧记录可见目标 ID 和置信度。输入是已检测并关联的目标。每个 ID 至少有一次观测，水平中心不能重合。输出是代表性帧名及其目标 ID 列表。

```python
from substation_vln.local_navigation.src.memory.three_d_mem import cluster_snapshots

snapshots = cluster_snapshots(
    object_xy={1: (0, 0), 2: (0, 1), 3: (10, 0), 4: (10, 1)},
    frame_scores={"left": {1: 0.9, 2: 0.8}, "right": {3: 0.95, 4: 0.85}},
)
```

官方源码使用顶层 `src` 导入。适配代码按文件路径加载聚类模块，避免把上游目录加入全局 `PYTHONPATH`。地图、A* 和仿真不需要导入 3D-Mem。

## 局部闭环巡视（3DGS RGB-D + 局部 3D-Mem + 光学变焦）

详细设计见 [local_navigation_design.md](../docs/local_navigation_design.md)，默认配置位于 [configs/local_navigation.yaml](../configs/local_navigation.yaml)（站点共享路径见 [configs/sites/220kv_erfeishan.yaml](../configs/sites/220kv_erfeishan.yaml)）。

### 1. 前置标注与一键就绪检查（位于 `mapping/` 模块）

3DGS 设备外观与巡视部位交互标注指南见 [part_annotation_guide.md](../docs/part_annotation_guide.md)：

```bash
conda activate vln
# 标注目标设备外观与巡视部位
python substation_vln/mapping/tools/annotate_equipment_parts.py --equipment 1#zhubian

# 运行巡视前一键检查所有前置工作（建图、配准、几何、部位标注、权重及可选 Qwen 服务）
python substation_vln/mapping/tools/check_prerequisites.py --equipment 1#zhubian --part 油位计 --check-qwen
```

### 2. 启动扩容后的本地 Qwen3.5-9B 服务并运行局部巡视

```bash
# 终端 1：启动 Qwen3.5-9B（默认支持最多 12 张图、16384 上下文）
conda activate qwen
python -m substation_vln.common.models.qwen --gpu 1 --max-images 12 --max-model-len 16384

# 终端 2：检查前置工作通过后直接运行局部巡视
conda activate vln
python substation_vln/mapping/tools/check_prerequisites.py --equipment 1#zhubian --part 油位计 --check-qwen && \
python substation_vln/local_navigation/tools/run_local_inspection.py \
  --equipment 1#zhubian --part 油位计 --ablation full_prior

# 或直接从第一阶段最新自然语言规划路线自动衔接终点位姿与云台角度：
python substation_vln/local_navigation/tools/run_local_inspection.py \
  --latest-route --part 压力表 --ablation full_prior
```

## 运行范围

已验证 CPU 空间聚类和仿真图像上的单帧分割、短序列跟踪及代表帧选择。尚未验证设备部件准确率，也未接入三维定位、跨序列关联、前沿探索及闭环巡视。上游 A-EQA 与 GOAT-Bench 评测脚本仍使用各自原有的模型与依赖。复现这些评测时，按[上游文档](https://github.com/UMass-Embodied-AGI/3D-Mem/blob/f445e0828a2c5d5845ccdbd0992fc5eed871d19a/README.md)建立独立环境。
