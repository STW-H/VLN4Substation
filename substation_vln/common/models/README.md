# 本地 Qwen3.5-9B 图文推理

[Red Hat AI 的 W8A8 版本](https://huggingface.co/RedHatAI/Qwen3.5-9B-quantized.w8a8/tree/15ee61d6a6ef0db370ab4a06e495a8f05dda8524) 保存在 `substation_vln/checkpoints/Qwen3.5-9B/`。部分语言层使用 INT8 权重和激活，视觉编码器、词嵌入和线性注意力保留 BF16。整个模型目录约 14.03 GB。

## 启动服务

在仓库根目录运行，等待日志出现 `Application startup complete`。首次启动需要编译部分 GPU 内核。按 Ctrl+C 停止并释放显存。

```bash
cd ~/VLN
conda activate qwen
python -m substation_vln.common.models.qwen
```

默认使用 GPU 1，仅监听本机 `127.0.0.1:8000`。可通过 `--gpu 0` 切换显卡，通过 `--port 8001` 改端口。默认上下文共 16384 个 token，单次至多 12 张图片（可通过 `--max-model-len`、`--max-images` 调整），同时处理 1 个请求。vLLM 的显存使用比例默认为 0.78（可通过 `--gpu-memory-utilization` 调整）。推理服务从本地加载模型，不需要云端密钥。

## 从导航环境调用

在第二个终端运行。服务端改端口时，调用命令也要传入同一个 `--port`。

```bash
cd ~/VLN
conda activate vln
python -m substation_vln.common.models.vlm_client '请从“巡视1号主变压器油位计”中提取设备和部件。'

python -m substation_vln.common.models.vlm_client '请描述能看清的物体。' \
  substation_vln/outputs/220kv_erfeishan/gaussian_playback/debug_corrected_start.png
```

也可以通过 Python 调用。图片按传入顺序编码发送，支持本机 JPEG、PNG 和 WebP。客户端默认关闭思考模式。

```python
from substation_vln.common.models.vlm_client import chat

answer = chat("请比较两幅画面的可见区域。", ["left.png", "right.png"])
print(answer)
```

该客户端可以独立使用。现有巡视指令工具默认仍调用 DeepSeek。3D-Mem 快照聚类不依赖推理服务。

## 在新机器上重建

本机已完成安装，以下命令仅供重建时使用。从仓库根目录执行，使用支持 CUDA 13.0 的驱动。下载完成后即可离线启动。

```bash
conda env create -f substation_vln/common/models/environment.yml
conda activate qwen
hf download RedHatAI/Qwen3.5-9B-quantized.w8a8 \
  --revision 15ee61d6a6ef0db370ab4a06e495a8f05dda8524 \
  --local-dir substation_vln/checkpoints/Qwen3.5-9B
```

校验两份权重和分词器。

```bash
(cd substation_vln/checkpoints/Qwen3.5-9B && sha256sum -c ../../common/models/SHA256SUMS)
```
