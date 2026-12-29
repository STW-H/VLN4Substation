# Habitat-GS 仿真与轨迹回放

`src/rendering/` 处理场景和相机坐标变换，`src/visualization/` 将路线转换为相机轨迹。需要已编译的 Habitat-GS。以下脚本需要图形显示，从仓库根目录执行。

```bash
python substation_vln/simulation/tools/view_gaussian.py
python substation_vln/simulation/tools/play_planned_route.py
```

播放器默认选择自然语言规划输出中最新的 JSON，可用 `--route` 指定文件。播放速度、相机尺寸、视场角和 GPU 设备统一在 [configs/inspection.yaml](../configs/inspection.yaml)（`play_planned_route` 节）及 [configs/sites/220kv_erfeishan.yaml](../configs/sites/220kv_erfeishan.yaml) 中设置。按空格暂停，按 R 重播，按 Q 或 Esc 退出。
