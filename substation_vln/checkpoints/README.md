# 模型权重

本地感知和视觉语言模型权重可放在这里，按模型名称分目录。权重不纳入版本管理。3D-Mem 快照聚类检查无需模型权重。

`Qwen3.5-9B/` 存放 [Red Hat AI 的 W8A8 模型](https://huggingface.co/RedHatAI/Qwen3.5-9B-quantized.w8a8)，包括权重、分词器、视觉预处理配置和聊天模板。参见[本地启动和校验方法](../common/models/README.md)。

`SAM3.1/sam3.1_multiplex.pt` 是本地检测、实例分割和短序列跟踪共用的权重。保留同目录的许可证、配置和分词器文件。参见[接入 3D-Mem 的测试方法](../local_navigation/README.md)。
