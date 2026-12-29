# 目录迁移表

以下路径都相对于 `substation_vln/`。原来的脚本名称和参数保留，调用脚本的命令需改用新路径。已有地图、正射图和历史路线可以继续使用。

## 工具入口

| 原路径 | 新路径 |
|---|---|
| `tools/annotation/annotate.py` | [`mapping/tools/annotate.py`](../mapping/tools/annotate.py) |
| `tools/annotation/merge_annotation_files.py` | [`mapping/tools/merge_annotation_files.py`](../mapping/tools/merge_annotation_files.py) |
| `tools/planning/build_inspection_goal_regions.py` | [`global_navigation/tools/build_inspection_goal_regions.py`](../global_navigation/tools/build_inspection_goal_regions.py) |
| `tools/planning/build_planning_map.py` | [`mapping/tools/build_planning_map.py`](../mapping/tools/build_planning_map.py) |
| `tools/planning/run_baseline_astar.py` | [`global_navigation/tools/run_baseline_astar.py`](../global_navigation/tools/run_baseline_astar.py) |
| `tools/planning/run_natural_language_route.py` | [`inspection/tools/run_natural_language_route.py`](../inspection/tools/run_natural_language_route.py) |
| `tools/planning/run_region_goal_astar.py` | [`global_navigation/tools/run_region_goal_astar.py`](../global_navigation/tools/run_region_goal_astar.py) |
| `tools/preprocessing/convert_las_to_real_ply.py` | [`mapping/tools/convert_las_to_real_ply.py`](../mapping/tools/convert_las_to_real_ply.py) |
| `tools/preprocessing/register_gaussian_to_pointcloud.py` | [`mapping/tools/register_gaussian_to_pointcloud.py`](../mapping/tools/register_gaussian_to_pointcloud.py) |
| `tools/preprocessing/render_pointcloud_ortho_image.py` | [`mapping/tools/render_pointcloud_ortho_image.py`](../mapping/tools/render_pointcloud_ortho_image.py) |
| `tools/tasks/parse_inspection_instruction.py` | [`inspection/tools/parse_inspection_instruction.py`](../inspection/tools/parse_inspection_instruction.py) |
| `tools/visualization/play_planned_route.py` | [`simulation/tools/play_planned_route.py`](../simulation/tools/play_planned_route.py) |
| `tools/visualization/view_gaussian.py` | [`simulation/tools/view_gaussian.py`](../simulation/tools/view_gaussian.py) |
| `tools/visualization/view_pointcloud.py` | [`mapping/tools/view_pointcloud.py`](../mapping/tools/view_pointcloud.py) |

## YAML 配置

自定义 YAML 中的 `movement_mode_dir` 和 `movement_mode_config` 也需指向 `substation_vln/global_navigation/configs/modes/` 下的目录或相应文件。

| 原路径 | 新路径 |
|---|---|
| `configs/tools/annotation/annotate.yaml` | [`mapping/configs/annotation/annotate.yaml`](../mapping/configs/annotation/annotate.yaml) |
| `configs/tools/annotation/merge_annotation_files_erfeishan.yaml` | [`mapping/configs/annotation/merge_annotation_files_erfeishan.yaml`](../mapping/configs/annotation/merge_annotation_files_erfeishan.yaml) |
| `configs/tools/planning/build_inspection_goal_regions.yaml` | [`global_navigation/configs/build_inspection_goal_regions.yaml`](../global_navigation/configs/build_inspection_goal_regions.yaml) |
| `configs/tools/planning/build_planning_map.yaml` | [`mapping/configs/map_builder/build_planning_map.yaml`](../mapping/configs/map_builder/build_planning_map.yaml) |
| `configs/tools/planning/modes/fast.yaml` | [`global_navigation/configs/modes/fast.yaml`](../global_navigation/configs/modes/fast.yaml) |
| `configs/tools/planning/modes/normal.yaml` | [`global_navigation/configs/modes/normal.yaml`](../global_navigation/configs/modes/normal.yaml) |
| `configs/tools/planning/modes/safe.yaml` | [`global_navigation/configs/modes/safe.yaml`](../global_navigation/configs/modes/safe.yaml) |
| `configs/tools/planning/run_baseline_astar.yaml` | [`global_navigation/configs/run_baseline_astar.yaml`](../global_navigation/configs/run_baseline_astar.yaml) |
| `configs/tools/planning/run_natural_language_route.yaml` | [`inspection/configs/run_natural_language_route.yaml`](../inspection/configs/run_natural_language_route.yaml) |
| `configs/tools/planning/run_region_goal_astar.yaml` | [`global_navigation/configs/run_region_goal_astar.yaml`](../global_navigation/configs/run_region_goal_astar.yaml) |
| `configs/tools/preprocessing/convert_las_to_real_ply_erfeishan.yaml` | [`mapping/configs/preprocessing/convert_las_to_real_ply_erfeishan.yaml`](../mapping/configs/preprocessing/convert_las_to_real_ply_erfeishan.yaml) |
| `configs/tools/preprocessing/register_gaussian_to_pointcloud_erfeishan.yaml` | [`mapping/configs/preprocessing/register_gaussian_to_pointcloud_erfeishan.yaml`](../mapping/configs/preprocessing/register_gaussian_to_pointcloud_erfeishan.yaml) |
| `configs/tools/preprocessing/render_pointcloud_ortho_image_erfeishan.yaml` | [`mapping/configs/preprocessing/render_pointcloud_ortho_image_erfeishan.yaml`](../mapping/configs/preprocessing/render_pointcloud_ortho_image_erfeishan.yaml) |
| `configs/tools/tasks/parse_inspection_instruction.yaml` | [`inspection/configs/parse_inspection_instruction.yaml`](../inspection/configs/parse_inspection_instruction.yaml) |
| `configs/tools/visualization/play_planned_route_erfeishan.yaml` | [`simulation/configs/play_planned_route_erfeishan.yaml`](../simulation/configs/play_planned_route_erfeishan.yaml) |
| `configs/tools/visualization/view_gaussian_erfeishan.yaml` | [`simulation/configs/view_gaussian_erfeishan.yaml`](../simulation/configs/view_gaussian_erfeishan.yaml) |
| `configs/tools/visualization/view_pointcloud_erfeishan.yaml` | [`mapping/configs/preprocessing/view_pointcloud_erfeishan.yaml`](../mapping/configs/preprocessing/view_pointcloud_erfeishan.yaml) |

## Python 导入

删除旧启动脚本中添加的 `substation_vln/src` 搜索路径，在仓库根目录执行 `python -m pip install -e '.[mapping,memory]'`。包名仍为 `substation_vln`。导入按下表替换，表中省略共同前缀 `substation_vln.`。

| 原模块 | 新模块 |
|---|---|
| `config`、`paths` | `common.config.loader`、`common.config.paths` |
| `interactive`、`serialization` | `common.utils.interactive`、`common.utils.serialization` |
| `geometry`、`picking` | `mapping.src.preprocessing.geometry`、`mapping.src.preprocessing.picking` |
| `preprocessing.coordinate_transforms` | `simulation.src.rendering.coordinate_transforms` |
| 其余 `preprocessing` 和 `annotation` | `mapping.src.preprocessing` 和 `mapping.src.annotation` |
| `planning.common` 内的栅格和建图 | `mapping.src.map_builder` |
| `planning.common.io` | YAML 和路径用 `common.config.loader`，JSON 用 `common.utils.io`，图像输出用 `mapping.src.visualization.map_images` |
| `planning.common.visualization` | `mapping.src.visualization.orthophoto`、`global_navigation.src.visualization.route` |
| `planning.astar` | `global_navigation.src.astar` |
| `planning.improved_astar` | 搜索用 `global_navigation.src.improved_astar`，相机、设备和可见性用 `global_navigation.src.goal_region` |
| `tasks` | `inspection.src.tasks` |
| `visualization.pointcloud` | `mapping.src.visualization.pointcloud` |
| `visualization.habitat_gs` | `simulation.src.rendering.habitat_gs` |
| `visualization.trajectory_player` | `simulation.src.visualization.trajectory_player` |

全局分段规划可直接调用 `substation_vln.global_navigation.src.planner.plan_route`。底层 `resolve_route_start` 的第二个参数改为起点名或 `None`，不再要求传入完整的 `RoutePlan`。各工具从相邻模块的 `configs/` 加载默认配置，原来的全局 `CONFIGS_DIR` 已移除。
