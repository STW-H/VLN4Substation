# 离线建图与标注（前置准备工作）

本模块集中所有离线前置工作：点云校正、3DGS 配准、正射图生成、二维地图标注、离线代价图构建、**3DGS 设备与部位标注**以及**前置工作一键检查**。从仓库根目录按顺序运行，已有结果可跳过对应步骤。

```bash
# 1. 点云坐标恢复与坐标轴校正、3DGS 配准、俯视正射图
python substation_vln/mapping/tools/convert_las_to_real_ply.py --axis-correct
python substation_vln/mapping/tools/register_gaussian_to_pointcloud.py
python substation_vln/mapping/tools/render_pointcloud_ortho_image.py

# 2. 二维俯视图标注与离线代价地图构建
python substation_vln/mapping/tools/annotate.py
python substation_vln/mapping/tools/merge_annotation_files.py
python substation_vln/mapping/tools/build_planning_map.py

# 3. 3DGS 设备外观与巡视部位标注（详见 substation_vln/docs/part_annotation_guide.md）
python substation_vln/mapping/tools/annotate_equipment_parts.py --equipment 1#zhubian

# 4. 启动巡视前一键检查全部前置工作是否就绪
python substation_vln/mapping/tools/check_prerequisites.py --equipment 1#zhubian --part 油位计
```

点云浏览入口为 `tools/view_pointcloud.py`，3DGS 部位标注详细操作指南见 [part_annotation_guide.md](../docs/part_annotation_guide.md)。离线前置参数统一位于 [configs/mapping.yaml](../configs/mapping.yaml)，站点共享路径位于 [configs/sites/220kv_erfeishan.yaml](../configs/sites/220kv_erfeishan.yaml)。建图脚本读取[运动模式](../configs/modes/)，一次生成三套代价图，输出到 `substation_vln/outputs/<site>/planning/maps/`。

前置检查通过后，可直接进入[全局导航](../global_navigation/README.md)或[局部巡视](../local_navigation/README.md)。
