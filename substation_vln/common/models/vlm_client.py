"""Send text and optional local images to the local vLLM server using the standard library."""

import argparse
from base64 import b64encode
from http.client import HTTPConnection
import json
from pathlib import Path
from typing import Sequence

from . import HOST, MAX_IMAGES, PORT, QWEN_MODEL


def _image_url(path: Path) -> str:
    mime = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp"}.get(path.suffix.lower())
    if not mime:
        raise ValueError(f"图片格式应为 JPEG、PNG 或 WebP，收到 {path.name}")
    encoded = b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{encoded}"


def chat(
    prompt: str,
    images: Sequence[str | Path] = (),
    *,
    system: str = "",
    port: int = PORT,
    max_tokens: int = 256,
    timeout: float = 120,
    max_images: int = MAX_IMAGES,
) -> str:
    """Ask the local model a question about images in the supplied order."""
    if not prompt.strip():
        raise ValueError("请输入问题")
    if len(images) > int(max_images):
        raise ValueError(f"单次最多提供 {int(max_images)} 张图片")
    content: list[dict] = [
        {"type": "image_url", "image_url": {"url": _image_url(Path(path))}}
        for path in images
    ]
    content.append({"type": "text", "text": prompt})
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})
    payload = {
        "model": QWEN_MODEL,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    # Connect directly to loopback even if a shell has configured an HTTP proxy.
    conn = HTTPConnection(HOST, port, timeout=timeout)
    try:
        conn.request(
            "POST", "/v1/chat/completions", json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"本地推理服务返回 HTTP {response.status}，{data.decode(errors='replace')[:500]}")
    except ConnectionRefusedError as exc:
        raise RuntimeError(f"请先启动本机 {port} 端口的 Qwen 服务") from exc
    finally:
        conn.close()
    choice = json.loads(data)["choices"][0]
    if choice["finish_reason"] == "length":
        raise RuntimeError("模型回答被截断，请缩短输入或调大 max_tokens")
    answer = choice["message"].get("content")
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("本地模型未返回有效文本")
    return answer.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("images", nargs="*", type=Path)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    try:
        print(chat(args.prompt, args.images, port=args.port))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
