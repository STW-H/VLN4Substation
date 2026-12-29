# 变电站局部部件巡视技术设计（人工标注先验 + 3DGS RGB-D + 局部 3D-Mem + 光学变焦云台）

## 1. 设计目标与边界

本模块实现第二阶段**局部视觉语言巡视（Local Inspection）**。机器狗到达目标设备附近后，结合**人工 3DGS 部位标注先验**（整机外观 + 待巡视部位位置/名称 + 自动记录的渲染位姿与 3D 坐标）以及**在线局部 3D-Mem 记忆与探索**，在硬安全边界内自主找到指定部位，通过底盘、云台与光学变焦完成高质量拍摄。

- **硬件与坐标约定**：
  - 工程坐标：站内 Z-up `(x, y, z)`，地面 `z = 0`，规划栅格分辨率 `0.05 m`；
  - 机器狗足迹：`0.8 m × 0.4 m` 矩形硬碰撞约束；
  - 光学变焦云台：相机高度 `1.0 m`，`1280 × 720`，`pan ∈ [-180°, 180°]`，`tilt ∈ [-15°, 70°]`，连续变焦 `0.5x–5.0x`（基于基准 `base_hfov = 90°`，通过 Habitat-GS 原生 `CameraSensor.reset_zoom()` / `zoom(factor)` 对齐 RGB 与 Depth）；
  - 深度获取：由 Habitat-GS 原生 `SensorType.DEPTH` 与 RGB 同步渲染，并乘以 `gaussian_to_pointcloud` 配准变换的缩放因子转为站内真实米制深度。

## 2. 总体流程

```text
人工 3DGS 部位标注工具（annotate_equipment_parts.py）
  └─ 标注整机外观框 + 待巡视部位框/名称（程序自动记录相机位姿、变焦、深度反投影站内 3D 坐标）
          │
          ▼
  LocalInspectionEnv（Habitat-GS 多档变焦 RGB-D 渲染 + 矩形足迹硬安全过滤）
          │ RGB + 站内米制 Depth + 精确位姿
          ▼
  SAM 3.1 分割 ──▶ RGB-D 掩码中值深度反投影（站内 XYZ + 设备 3D 包围盒门控）
          │ 持久 Obj ID + 站内 XYZ
          ▼
  变电站局部 3D-Mem（标注先验快照 + 在线聚类快照 + 双环 8 扇区硬安全前沿）
          │ 多张独立清晰图（扩容后的 Qwen3.5-9B，默认上限 12 图 / 16384 上下文）
          ▼
  子阶段 A：局部粗探索（Qwen3.5-9B 决策：goto_snapshot / explore_frontier / scan_gimbal / set_zoom）
          │ 目标部位已入画且语义确认
          ▼
  子阶段 B：局部精对准（先云台居中 → 再连续光学变焦 0.5x-5.0x → 后安全底盘微调）
          │ 连续 2 帧 Q_online 达标 + Qwen 终审通过
          ▼
  输出巡检成片、位姿与日志（可选回写标注/历史记忆库）
```

## 3. 核心模块

1. **连续变焦 RGB-D 渲染与硬安全环境**（[habitat_gs.py](file:///home/eai/VLN/substation_vln/simulation/src/rendering/habitat_gs.py)、[local_env.py](file:///home/eai/VLN/substation_vln/local_navigation/src/env/local_env.py)）：单 Agent 挂同基准 `hfov` 的 `color_sensor` 与 `depth_sensor`，通过 Habitat-GS 原生 `reset_zoom()` + `zoom(factor)` 实现 `0.5x–5.0x` 连续无漂移变焦；`HardSafetyMap` 对中观移动与精细微调执行统一矩形足迹安全过滤。
2. **RGB-D 3D 反投影与跨步关联**（`src/perception/rgbd_projector.py`、`src/memory/object_map.py`）：按当前激活变焦 `hfov` 直接从 SAM 3.1 掩码像素和深度图反算站内 Z-up 坐标 `(x, y, z)`，经设备 3D 包围盒门控过滤背景误检，无效深度时退化为射线-AABB 求交。
3. **基于人工标注的先验库**（`src/priors/`）：读取 `substation_vln/data/annotations/<site>/equipment_parts/<equipment_name>.json`，提供目标部位的带框标注参考图（整机外观+目标部位高亮）、自动记录的 3D 位置与先验观测视角快照（以 `PRIOR_UNVERIFIED` 注入 3D-Mem），同时把同设备上的其他已标注部位作为空间参照地标。
4. **入场无高度垂向扫视 + 扩容版 Qwen3.5-9B 策略与双阶段控制器**（[qwen.py](file:///home/eai/VLN/substation_vln/common/models/qwen.py)、`src/agent/`）：
   - **入场扫视（不预设设备高度）**：到达设备后原地以广角 `1.0x` 扫描 3 个固定仰角（`low=5° / mid=32° / high=58°`，在 `90°` 16:9 视野下无缝覆盖 `-24°` 到 `+87°`），同步写入本轮在线 3D-Mem；扫视中检出目标部位即刻中断并进入决策/精拍。
   - **扇区仰角双级确定**：切到新扇区时不重扫，直接拍单帧目标仰角——已有目标 3D 坐标时按三角几何公式精确反算仰角；冷启动无 3D 坐标时由 Qwen3.5-9B 结合入场扫视图判定定性高度档位 `elevation: low | mid | high` 映射对应仰角。
   - 支持配置 `--max-images 12` 与 `--max-model-len 16384`，每步直接发送独立缩放后的当前画面、带框标注参考图、多张 3D-Mem 候选快照与局部 2D 方位雷达图；精对准阶段优先使用变焦感知几何视觉伺服，达标后由 Qwen 终审。
5. **交互式 3DGS 部位标注与前置检查工具**（`mapping/tools/annotate_equipment_parts.py`、`mapping/tools/check_prerequisites.py`）：归口至离线建图模块，支持键盘切换环设备扇区、微调底盘/云台/变焦实时查看 3DGS 画面，鼠标框选整机外观与巡视部位并命名，自动保存 RGB、位姿与由深度图反算的部位站内 3D 坐标；并提供一键前置工作就绪检查。
