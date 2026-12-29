# 公共工具

[models/](models/README.md) 提供 Qwen3.5-9B 本地推理服务和图文客户端。服务在独立的 `qwen` 环境中运行，`vln` 可通过本机 HTTP 接口调用。

[models/sam31.py](models/sam31.py) 在 `vln` 环境中加载本地 SAM 3.1 权重，按文本提示处理单帧或连续 RGB 图像。参见[局部导航说明](../local_navigation/README.md)。

`config/paths.py` 定义仓库根目录和本地场景路径。`config/loader.py` 读取 YAML，并将配置内的相对路径解析到仓库根目录。各模块在自己的 `configs/` 下维护参数。

`utils/io.py` 读写 JSON，`utils/serialization.py` 转换 NumPy 数值，`utils/interactive.py` 提供命令行选择和确认。与特定模块绑定的逻辑留在对应模块，例如 Open3D 选点位于 `mapping/src/preprocessing/picking.py`。
