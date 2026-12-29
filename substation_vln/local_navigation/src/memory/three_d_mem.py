"""Use upstream 3D-Mem snapshot clustering without importing its simulator."""

from __future__ import annotations

import runpy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from substation_vln.common.config.loader import load_yaml_config, resolve_project_path
from substation_vln.common.config.paths import CONFIGS_DIR
from substation_vln.common.models.sam31 import Detection

DEFAULT_CONFIG = CONFIGS_DIR / "local_navigation.yaml"


@dataclass
class _Frame:
    """Fields consumed and updated by SceneHierarchicalClustering.fit."""

    full_obj_list: dict[int, float]
    cluster: list[int] = field(default_factory=list)


@lru_cache
def _clusterer(source: Path):
    # Upstream uses a top-level "src" namespace. Load just the self-contained
    # clustering module and leave sys.path and other projects' imports intact.
    module = source / "src" / "hierarchy_clustering.py"
    if not module.is_file():
        raise FileNotFoundError(f"缺少 {module}，请按 local_navigation/README.md 获取 3D-Mem 源码。")
    return runpy.run_path(str(module))["SceneHierarchicalClustering"]


def cluster_snapshots(
    object_xy: Mapping[int, tuple[float, float]],
    frame_scores: Mapping[str, Mapping[int, float]],
    *,
    config: Path = DEFAULT_CONFIG,
    random_seed: int = 0,
    jitter_duplicate_xy_m: float = 0.0,
) -> dict[str, list[int]]:
    """Select representative frames for detected objects on the station XY plane.

    Each frame maps visible object IDs to their detection confidences.
    Only observed objects may participate in upstream recursive splitting.
    When ``jitter_duplicate_xy_m > 0``, vertically stacked parts sharing identical
    horizontal XY coordinates receive a tiny deterministic circular offset so
    upstream k-means can partition them safely.
    """
    if not object_xy:
        return {}
    obj_ids = list(object_xy)
    xy = np.asarray(list(object_xy.values()), dtype=np.float64)
    if xy.shape != (len(obj_ids), 2) or not np.isfinite(xy).all():
        raise ValueError("Each object must have a finite (x, y) center")
    frames = {name: _Frame(dict(scores)) for name, scores in frame_scores.items()}
    unseen = set(obj_ids).difference(*(f.full_obj_list for f in frames.values()))
    if unseen:
        raise ValueError(f"No observation for object IDs {sorted(unseen)}")
    # Upstream k-means cannot partition a cluster of identical centers.
    if len(np.unique(xy, axis=0)) != len(xy):
        if float(jitter_duplicate_xy_m) <= 0.0:
            raise ValueError("Snapshot clustering requires distinct XY centers")
        seen_counts: dict[tuple[float, float], int] = {}
        jitter = float(jitter_duplicate_xy_m)
        for idx in range(len(xy)):
            key = (float(xy[idx, 0]), float(xy[idx, 1]))
            count = seen_counts.get(key, 0)
            if count > 0:
                angle = 2.0 * np.pi * (count / max(len(xy), 4))
                xy[idx, 0] += jitter * np.cos(angle)
                xy[idx, 1] += jitter * np.sin(angle)
            seen_counts[key] = count + 1
    source = resolve_project_path(load_yaml_config(config)["source_dir"])
    model = _clusterer(source)(random_state=random_seed)
    snapshots = model.fit(xy, obj_ids, frames)
    return {name: sorted(frame.cluster) for name, frame in snapshots.items()}


def snapshots_from_tracks(
    tracks: Mapping[str, Sequence[Detection]],
    object_xy: Mapping[int, tuple[float, float]] | None = None,
    *,
    config: Path = DEFAULT_CONFIG,
) -> dict[str, list[int]]:
    """Select snapshots from one SAM 3.1 clip, optionally using known station XY."""
    scores = {
        name: {d.track_id: d.score for d in detections}
        for name, detections in tracks.items()
    }
    observed = {obj for frame in scores.values() for obj in frame}
    if object_xy is not None:
        if set(object_xy) != observed:
            raise ValueError("Station XY must cover exactly the observed SAM 3.1 track IDs")
        return cluster_snapshots(object_xy, scores, config=config)
    if not observed:
        return {}

    # With RGB only, use 3D-Mem's frame selector per track. Pixel coordinates
    # cannot be used as station coordinates for spatial clustering.
    source = resolve_project_path(load_yaml_config(config)["source_dir"])
    clusterer = _clusterer(source)
    frames = {name: _Frame(values) for name, values in scores.items()}
    snapshots: dict[str, list[int]] = {}
    for obj in sorted(observed):
        key = clusterer.select_frame({obj}, frames, ())
        snapshots.setdefault(key, []).append(obj)
    return snapshots
