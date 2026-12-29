# 技术文档目录

本目录集中存放 VLN4Substation 的全部系统设计文档与操作指南（各业务模块内的 `README.md` 仅保留简短命令入口）。

| 文档 | 内容说明 |
|---|---|
| [algorithm_overview.md](algorithm_overview.md) | 系统总体架构、两阶段巡检思路与完整数据流 |
| [part_annotation_guide.md](part_annotation_guide.md) | 前置作业：3DGS 设备外观与巡视部位交互标注操作手册 |
| [global_navigation_design.md](global_navigation_design.md) | 第一阶段：改进式区域目标位姿 A* 与可行停靠区详细设计 |
| [local_navigation_design.md](local_navigation_design.md) | 第二阶段：人工标注先验 + 3DGS RGB-D + 局部 3D-Mem + 光学变焦巡视设计 |

本地大模型推理服务部署与调用说明见 [common/models/README.md](../common/models/README.md)；全部配置文件集中位于 [configs/](../configs/sites/220kv_erfeishan.yaml)。
