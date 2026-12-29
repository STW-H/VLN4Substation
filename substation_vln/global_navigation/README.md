# 第一阶段 · 全局导航

[建图](../mapping/README.md)后，从仓库根目录运行设备候选位姿生成和区域目标搜索。

```bash
python substation_vln/global_navigation/tools/build_inspection_goal_regions.py
python substation_vln/global_navigation/tools/run_region_goal_astar.py \
  --equipment '1#duanluqi_1' --start-point suijiqishidian_1 --no-display
```

- `src/goal_region/` 从设备几何、机身尺寸、云台范围和可见性生成候选位姿。
- `src/improved_astar/` 实现二维粗规划与位置及航向联合搜索。
- [plan_route](src/planner/global_planner.py) 接收起点、途经点、设备和已加载地图，返回分段路线、终点相机参数及绘图坐标。它可脱离 DeepSeek 和仿真环境单独调用。
- `src/astar/` 提供基线算法，交互测试入口为 `tools/run_baseline_astar.py`。它需要地图中存在巡视点。

全局导航配置统一位于 [configs/global_navigation.yaml](../configs/global_navigation.yaml)，三种模式共用 [configs/modes/](../configs/modes/)，站点共享路径与硬件位于 [configs/sites/220kv_erfeishan.yaml](../configs/sites/220kv_erfeishan.yaml)。改变代价图参数后重新建图，改变机身或相机约束后重新生成目标区域。详见[算法设计](../docs/global_navigation_design.md)。
