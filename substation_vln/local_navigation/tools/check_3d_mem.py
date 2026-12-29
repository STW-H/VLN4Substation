#!/usr/bin/env python3
"""Check 3D-Mem clustering, optionally running SAM 3.1 on ordered RGB frames."""

import argparse
import subprocess
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from substation_vln.common.config.loader import load_yaml_config, resolve_project_path
from substation_vln.common.config.paths import OUTPUTS_ERFEISHAN_DIR
from substation_vln.common.utils.io import read_json, write_json
from substation_vln.local_navigation.src.memory.three_d_mem import (
    DEFAULT_CONFIG, cluster_snapshots, snapshots_from_tracks,
)


def check_sam31(args: argparse.Namespace, cfg: dict) -> None:
    import numpy as np
    from PIL import Image

    from substation_vln.common.models.sam31 import SAM31

    source = resolve_project_path(cfg["source_dir"])
    if (source / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != cfg["revision"]:
            raise SystemExit(f"SAM 3.1 源码版本与配置不符，当前为 {revision}")

    images = []
    for path in args.images:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    detections = SAM31(cfg).track(images, args.prompt)
    tracks = {str(i): frame for i, frame in enumerate(detections)}
    xy = None
    if args.object_xy:
        xy = {int(k): tuple(v) for k, v in read_json(args.object_xy).items()}
    snapshots = snapshots_from_tracks(tracks, xy, config=args.config)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    frames = {}
    for key, objects in tracks.items():
        frame_path = args.images[int(key)]
        data = []
        for obj in objects:
            mask_path = f"frame_{key}_track_{obj.track_id}.png"
            Image.fromarray(obj.mask.astype(np.uint8) * 255).save(output / mask_path)
            data.append(dict(track_id=obj.track_id, score=obj.score, xyxy=obj.xyxy, mask=mask_path))
        frames[key] = dict(image=str(frame_path.resolve()), detections=data)
        print(f"{frame_path.name}  目标 ID {[obj.track_id for obj in objects]}")
    write_json(output / "snapshots.json", {
        "prompt": args.prompt, "min_score": cfg["min_score"], "frames": frames,
        "mode": "station_xy" if xy is not None else "rgb_tracks",
        "object_xy": xy, "snapshots": snapshots,
    })
    print(f"3D-Mem 代表帧 {snapshots}，结果保存至 {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--images", nargs="+", type=Path, help="按时间排列的同一段 RGB 图像")
    parser.add_argument("--prompt", help="单个目标的英文概念短语，如 fence")
    parser.add_argument("--object-xy", type=Path, help="可选，轨迹 ID 到站内 XY 的 JSON 映射")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_ERFEISHAN_DIR / "local_navigation/sam31")
    args = parser.parse_args()
    if bool(args.images) != bool(args.prompt and args.prompt.strip()) or (args.object_xy and not args.images):
        parser.error("请一起指定 --images 和 --prompt，或省略两者执行 CPU 测试")
    config = load_yaml_config(args.config)
    source = resolve_project_path(config["source_dir"])
    for filename in (
        "src/hierarchy_clustering.py",
        "src/tsdf_planner.py",
        "run_aeqa_evaluation.py",
        "run_goatbench_evaluation.py",
    ):
        if not (source / filename).is_file():
            parser.error(f"缺少 {source / filename}，请查看 local_navigation/README.md")
    if (source / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != config["revision"]:
            parser.error(f"3D-Mem 当前版本 {revision}，配置版本 {config['revision']}")
        print(f"3D-Mem {revision}")
    else:
        print("源码目录没有 Git 元数据，跳过版本核对。")
    try:
        result = cluster_snapshots(
            {1: (0, 0), 2: (0, 1), 3: (10, 0), 4: (10, 1)},
            {"left": {1: 0.9, 2: 0.8}, "right": {3: 0.95, 4: 0.85}},
            config=args.config,
        )
    except ImportError as exc:
        parser.error(f"{exc}，请在项目根目录执行 python -m pip install -e '.[memory]'")
    if result != {"left": [1, 2], "right": [3, 4]}:
        raise SystemExit(f"聚类结果与预期不符 {result}")
    print(f"官方快照聚类通过，4 个模拟目标对应 2 个视角 {result}")
    if args.images:
        check_sam31(args, config["sam31"])


if __name__ == "__main__":
    main()
