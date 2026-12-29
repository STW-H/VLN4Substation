# 外部依赖子模块说明（`external/`）

本目录通过 **Git Submodule**（见仓库根目录 [`.gitmodules`](../.gitmodules)）锁定项目依赖的第三方开源仓库版本。

**自研代码与外部依赖边界**：
- 本项目的全部核心算法、适配封装、任务编排与标注工具均位于 [`substation_vln/`](../substation_vln/)；
- 本目录仅存放上游开源代码，**未直接修改上游算法逻辑**，仅在必要处通过 [`substation_vln/patches/`](../substation_vln/patches/) 提供最小兼容性补丁。

## 子模块清单

| 子模块目录 | 上游仓库 | 锁定 Commit | 承担职责 | 本项目封装入口 | 补丁文件 |
|---|---|---|---|---|---|
| `external/3D-Mem` | [UMass-Embodied-AGI/3D-Mem](https://github.com/UMass-Embodied-AGI/3D-Mem) | `f445e08` | 局部空间记忆与多视角快照聚类（`Scene` / `Snap`） | [three_d_mem.py](../substation_vln/local_navigation/src/memory/three_d_mem.py) | 无 |
| `external/sam3` | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | `8a0d491` | 开放词文本目标检测与分割（SAM 3.1） | [sam31.py](../substation_vln/local_navigation/src/perception/sam31.py) | [sam31-multiplex-checkpoint.patch](../substation_vln/patches/sam31-multiplex-checkpoint.patch) |
| `external/habitat-gs` | [zju3dv/habitat-gs](https://github.com/zju3dv/habitat-gs) | `adbc83e` | 3D Gaussian 场景 RGB-D 渲染与连续光学变焦仿真 | [habitat_gs.py](../substation_vln/simulation/src/rendering/habitat_gs.py) | [habitat-gs-rtx4060-cuda13.patch](../substation_vln/patches/habitat-gs-rtx4060-cuda13.patch) |

> 说明：`.gitmodules` 中为上述子模块配置了 `ignore = dirty`，以便在本地打完兼容补丁或编译 `habitat-gs` 后保持主仓库 `git status` 整洁（仍严格追踪各子模块所锁定的 Commit）。

## 新机器拉取与打补丁步骤

### 1. 拉取子模块

```bash
# 仅拉取 3D-Mem 与 SAM 3.1（轻量，不含 C++ 递归子模块）
git submodule update --init external/3D-Mem external/sam3

# 拉取 Habitat-GS 及其 C++ 依赖子模块（用于 3DGS 渲染与仿真）
git submodule update --init --recursive external/habitat-gs
```

> 如克隆主仓库时希望一次性拉全，也可直接使用 `git clone --recurse-submodules https://github.com/STW-H/VLN4Substation.git`。

### 2. 应用最小兼容补丁

```bash
# 1) SAM 3.1：支持加载合并权重 sam3.1_multiplex.pt（避免重复加载冲突）
git -C external/sam3 apply ../../substation_vln/patches/sam31-multiplex-checkpoint.patch

# 2) Habitat-GS：适配 CUDA 13 / RTX 40 系列编译及起点回放参数
git -C external/habitat-gs apply ../../substation_vln/patches/habitat-gs-rtx4060-cuda13.patch
```

后续的 Python 环境安装、Habitat-GS 编译与模型权重准备，请参见根目录 [README.md](../README.md) 与 [local_navigation/README.md](../substation_vln/local_navigation/README.md)。
