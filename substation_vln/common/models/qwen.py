"""Launch the local Qwen3.5-9B W8A8 vision-language server in the qwen environment."""

import argparse
import json
import os
from pathlib import Path
import sys

from substation_vln.common.config.paths import CHECKPOINTS_DIR
from . import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_MAX_MODEL_LEN,
    HOST,
    MAX_IMAGES,
    PORT,
    QWEN_MODEL,
)


MODEL_DIR = CHECKPOINTS_DIR / QWEN_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1, help="Physical GPU index, default 1")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--max-images",
        type=int,
        default=MAX_IMAGES,
        help=f"Maximum images per prompt, default {MAX_IMAGES}",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=DEFAULT_MAX_MODEL_LEN,
        help=f"vLLM context length, default {DEFAULT_MAX_MODEL_LEN}",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=DEFAULT_GPU_MEMORY_UTILIZATION,
        help=f"vLLM GPU memory utilization fraction, default {DEFAULT_GPU_MEMORY_UTILIZATION}",
    )
    args = parser.parse_args()
    executable = Path(sys.executable).with_name("vllm")
    if not executable.is_file():
        parser.error("当前 Python 环境中找不到 vLLM，请先执行 conda activate qwen")
    required = (
        "config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
        "chat_template.jinja", "model.safetensors.index.json", "model.safetensors", "model_mtp.safetensors",
    )
    for name in required:
        if not (MODEL_DIR / name).is_file():
            parser.error(f"缺少模型文件 {MODEL_DIR / name}")

    # Keep navigation on its own GPU and use only the local checkpoint.
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
    )
    os.execv(executable, [
        str(executable), "serve", str(MODEL_DIR),
        "--served-model-name", QWEN_MODEL,
        "--host", HOST, "--port", str(args.port),
        "--max-model-len", str(args.max_model_len), "--max-num-seqs", "1",
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--limit-mm-per-prompt", json.dumps({"image": int(args.max_images), "video": 0}),
        "--mm-processor-kwargs", json.dumps({"size": {"shortest_edge": 65536, "longest_edge": 524288}}),
        "--reasoning-parser", "qwen3",
        "--enforce-eager",
    ])


if __name__ == "__main__":
    main()
