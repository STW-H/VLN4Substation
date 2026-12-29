"""Cross-view 3D object instance association for local 3D-Mem."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

from substation_vln.local_navigation.src.types import Detection3D


@dataclass
class ObjectInstance:
    object_id: int
    label: str
    is_target_part: bool
    xyz: tuple[float, float, float]
    weight_sum: float
    best_score: float
    frame_scores: dict[str, float] = field(default_factory=dict)


class LocalObjectMap:
    """Associate per-frame 3D detections into persistent local object instances."""

    def __init__(
        self,
        *,
        part_assoc_distance_m: float = 0.5,
        landmark_assoc_distance_m: float = 1.2,
    ) -> None:
        self.part_assoc_distance_m = float(part_assoc_distance_m)
        self.landmark_assoc_distance_m = float(landmark_assoc_distance_m)
        self.instances: dict[int, ObjectInstance] = {}
        self._next_id = 1

    def _dist_3d(self, a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    def update_from_detections(
        self,
        frame_id: str,
        detections: Sequence[Detection3D],
    ) -> list[Detection3D]:
        """Assign persistent object_ids to 3D detections and update instance centers."""
        updated: list[Detection3D] = []
        for det in detections:
            if det.xyz is None:
                updated.append(det)
                continue
            threshold = (
                self.part_assoc_distance_m if det.is_target_part else self.landmark_assoc_distance_m
            )
            best_match: ObjectInstance | None = None
            best_dist = threshold
            for inst in self.instances.values():
                if inst.label != det.label:
                    continue
                d = self._dist_3d(inst.xyz, det.xyz)
                if d <= best_dist:
                    best_dist = d
                    best_match = inst

            weight = max(float(det.score), 0.05)
            if best_match is None:
                obj_id = self._next_id
                self._next_id += 1
                inst = ObjectInstance(
                    object_id=obj_id,
                    label=det.label,
                    is_target_part=det.is_target_part,
                    xyz=det.xyz,
                    weight_sum=weight,
                    best_score=float(det.score),
                    frame_scores={frame_id: float(det.score)},
                )
                self.instances[obj_id] = inst
            else:
                obj_id = best_match.object_id
                total_w = best_match.weight_sum + weight
                best_match.xyz = (
                    (best_match.xyz[0] * best_match.weight_sum + det.xyz[0] * weight) / total_w,
                    (best_match.xyz[1] * best_match.weight_sum + det.xyz[1] * weight) / total_w,
                    (best_match.xyz[2] * best_match.weight_sum + det.xyz[2] * weight) / total_w,
                )
                best_match.weight_sum = total_w
                best_match.best_score = max(best_match.best_score, float(det.score))
                best_match.frame_scores[frame_id] = max(
                    best_match.frame_scores.get(frame_id, 0.0), float(det.score)
                )

            updated.append(
                Detection3D(
                    label=det.label,
                    is_target_part=det.is_target_part,
                    score=det.score,
                    xyxy=det.xyxy,
                    mask_area_px=det.mask_area_px,
                    xyz=det.xyz,
                    depth_source=det.depth_source,
                    prompt_used=det.prompt_used,
                    track_id=det.track_id,
                    object_id=obj_id,
                )
            )
        return updated

    def object_xy(self) -> dict[int, tuple[float, float]]:
        return {oid: (inst.xyz[0], inst.xyz[1]) for oid, inst in self.instances.items()}

    def frame_scores(self) -> dict[str, dict[int, float]]:
        result: dict[str, dict[int, float]] = {}
        for oid, inst in self.instances.items():
            for frame_id, score in inst.frame_scores.items():
                result.setdefault(frame_id, {})[oid] = score
        return result

    def labels_for_objects(self, object_ids: Sequence[int]) -> list[str]:
        seen: list[str] = []
        for oid in object_ids:
            inst = self.instances.get(oid)
            if inst is not None and inst.label not in seen:
                seen.append(inst.label)
        return seen
