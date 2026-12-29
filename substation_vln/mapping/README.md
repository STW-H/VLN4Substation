# 离线建图

从仓库根目录按顺序运行。场景数据已准备好时可跳过对应步骤。重新进行人工校正后，旧标注需要验证坐标一致性。

```bash
python substation_vln/mapping/tools/convert_las_to_real_ply.py --axis-correct
python substation_vln/mapping/tools/register_gaussian_to_pointcloud.py
python substation_vln/mapping/tools/render_pointcloud_ortho_image.py
python substation_vln/mapping/tools/annotate.py
python substation_vln/mapping/tools/merge_annotation_files.py
python substation_vln/mapping/tools/build_planning_map.py
```

点云浏览入口为 `tools/view_pointcloud.py`。当前配置分为 `configs/preprocessing/`、`configs/annotation/` 和 `configs/map_builder/`。建图脚本读取[运动模式](../global_navigation/configs/modes/)，一次生成三套代价图，输出到 `substation_vln/outputs/<site>/planning/maps/`。

下一步见[全局导航](../global_navigation/README.md)。
