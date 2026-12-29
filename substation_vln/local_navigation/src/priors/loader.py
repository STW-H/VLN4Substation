"""Load, query, and update user-annotated 3DGS equipment & part prior datasets."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Sequence

import numpy as np

from substation_vln.common.utils.io import read_json, write_json
from substation_vln.local_navigation.src.memory.local_memory import azimuth_from_equipment_deg
from substation_vln.local_navigation.src.priors.schemas import (
    AnnotatedPartBox,
    AnnotatedView,
    AnnotationPriorBundle,
    ContextPartSpec,
    EquipmentAnnotationDataset,
    QualityProfile,
    suggest_sam31_prompt,
)
from substation_vln.local_navigation.src.types import (
    LocalPose,
    LocalSnapshot,
    SnapshotStatus,
)


def _part_matches(part: AnnotatedPartBox, query: str) -> bool:
    q = query.strip().lower()
    if not q:
        return False
    p_id = part.part_id.strip().lower()
    p_zh = part.name_zh.strip().lower()
    return q == p_id or q == p_zh or q in p_zh or p_zh in q or q in p_id


class PriorLoader:
    """Manage user-annotated 3DGS prior JSON files per equipment."""

    def __init__(self, annotations_dir: Path) -> None:
        self.annotations_dir = Path(annotations_dir)

    def dataset_path(self, equipment_name: str) -> Path:
        return self.annotations_dir / f"{equipment_name}.json"

    def load_dataset(self, equipment_name: str) -> EquipmentAnnotationDataset | None:
        path = self.dataset_path(equipment_name)
        if not path.is_file():
            return None
        payload = read_json(path)
        return EquipmentAnnotationDataset.from_dict(payload, base_dir=path.parent)

    def save_dataset(self, dataset: EquipmentAnnotationDataset) -> Path:
        self.annotations_dir.mkdir(parents=True, exist_ok=True)
        path = self.dataset_path(dataset.equipment_name)
        write_json(path, dataset.to_dict(relative_to=path.parent))
        return path

    def retrieve(
        self,
        equipment_name: str,
        equipment_type: str,
        part_query: str,
        *,
        ablation_mode: str = "full_prior",
        equipment_bounds_min_xyz: tuple[float, float, float] | None = None,
        equipment_bounds_max_xyz: tuple[float, float, float] | None = None,
        default_quality: QualityProfile | None = None,
    ) -> AnnotationPriorBundle:
        """Build an AnnotationPriorBundle from user 3DGS annotations respecting ablation_mode."""
        q_profile = default_quality or QualityProfile()
        dataset = self.load_dataset(equipment_name)

        matched_pairs: list[tuple[AnnotatedView, AnnotatedPartBox]] = []
        other_parts_map: dict[str, ContextPartSpec] = {}
        if dataset is not None:
            for view in dataset.views:
                for p in view.parts:
                    if _part_matches(p, part_query):
                        matched_pairs.append((view, p))
                    else:
                        if p.part_id not in other_parts_map:
                            other_parts_map[p.part_id] = ContextPartSpec(
                                part_id=p.part_id,
                                name_zh=p.name_zh,
                                sam31_prompt=p.sam31_prompt,
                            )

        # Resolve canonical part metadata
        if matched_pairs:
            matched_pairs.sort(key=lambda vp: (-vp[1].quality_score, vp[0].view_id))
            primary_view, primary_part = matched_pairs[0]
            part_id = primary_part.part_id
            part_name_zh = primary_part.name_zh
            prompts_ordered: list[str] = []
            for _, p in matched_pairs:
                if p.sam31_prompt and p.sam31_prompt not in prompts_ordered:
                    prompts_ordered.append(p.sam31_prompt)
            descriptions = [p.description for _, p in matched_pairs if p.description]
            description = descriptions[0] if descriptions else ""
        else:
            part_id = part_query.strip()
            part_name_zh = part_query.strip()
            prompts_ordered = [suggest_sam31_prompt(part_query)]
            description = ""
            primary_view = None

        if ablation_mode == "online_only":
            return AnnotationPriorBundle(
                equipment_name=equipment_name,
                equipment_type=equipment_type,
                part_id=part_id,
                part_name_zh=part_name_zh,
                sam31_prompts=tuple(prompts_ordered[:1]),
                description="",
                expected_xyz=None,
                height_fraction_range=(0.25, 0.85),
                preferred_ring="mid",
                preferred_zoom=1.0,
                quality_profile=q_profile,
                reference_images=(),
                context_parts=(),
                prior_snapshots=(),
                ablation_mode="online_only",
            )

        # Estimate expected 3D position & relative height fraction from annotated 3D coordinates.
        xyz_list = [p.xyz_world for _, p in matched_pairs if p.xyz_world is not None]
        expected_xyz: tuple[float, float, float] | None = None
        height_range = (0.25, 0.85)
        if xyz_list:
            med = np.median(np.asarray(xyz_list, dtype=np.float64), axis=0)
            expected_xyz = (float(med[0]), float(med[1]), float(med[2]))
            bmin = equipment_bounds_min_xyz or (dataset.equipment_bounds_min_xyz if dataset else None)
            bmax = equipment_bounds_max_xyz or (dataset.equipment_bounds_max_xyz if dataset else None)
            if bmin is not None and bmax is not None:
                h_span = max(float(bmax[2]) - float(bmin[2]), 0.3)
                frac = max(0.0, min(1.0, (expected_xyz[2] - float(bmin[2])) / h_span))
                height_range = (max(0.0, frac - 0.15), min(1.0, frac + 0.15))

        preferred_ring = "near" if (primary_view and primary_view.distance_m <= 3.5) else "mid"
        preferred_zoom = primary_view.pose.zoom if primary_view else 1.0

        # Reference images: annotated preview (with equipment & part boxes) first, else raw view image.
        ref_images: list[Path] = []
        for view, _ in matched_pairs:
            cand = view.annotated_preview_path or view.image_path
            if cand not in ref_images:
                ref_images.append(cand)
        # Also include up to 1 whole-equipment appearance view if none matched the part yet.
        if not ref_images and dataset is not None:
            for view in dataset.views:
                if view.equipment_boxes:
                    cand = view.annotated_preview_path or view.image_path
                    ref_images.append(cand)
                    break

        prior_snapshots: list[LocalSnapshot] = []
        if ablation_mode == "full_prior":
            # Deduplicate by view_id when one view contains multiple boxes of the same part type
            # (e.g. multiple 套管接头 in a single view).
            seen_view_ids: set[str] = set()
            for view, part in matched_pairs:
                if view.view_id in seen_view_ids:
                    continue
                seen_view_ids.add(view.view_id)
                visible_labels = list(dict.fromkeys(p.part_id for p in view.parts))
                best_score = max(
                    (p.quality_score for v, p in matched_pairs if v.view_id == view.view_id),
                    default=part.quality_score,
                )
                prior_snapshots.append(
                    LocalSnapshot(
                        snapshot_id=view.view_id,
                        image_path=str(view.image_path),
                        pose=view.pose,
                        azimuth_deg=view.azimuth_deg,
                        distance_m=view.distance_m,
                        status=SnapshotStatus.PRIOR_UNVERIFIED,
                        source="historical",
                        visible_labels=visible_labels,
                        target_score=best_score,
                        quality_score=best_score,
                    )
                )

        return AnnotationPriorBundle(
            equipment_name=equipment_name,
            equipment_type=equipment_type,
            part_id=part_id,
            part_name_zh=part_name_zh,
            sam31_prompts=tuple(prompts_ordered),
            description=description,
            expected_xyz=expected_xyz,
            height_fraction_range=height_range,
            preferred_ring=preferred_ring,
            preferred_zoom=preferred_zoom,
            quality_profile=q_profile,
            reference_images=tuple(ref_images),
            context_parts=tuple(other_parts_map.values()),
            prior_snapshots=tuple(prior_snapshots),
            ablation_mode=ablation_mode,
        )

    def append_verified_view(
        self,
        *,
        site: str,
        equipment_name: str,
        equipment_type: str,
        equipment_center_xyz: tuple[float, float, float],
        equipment_bounds_min_xyz: tuple[float, float, float],
        equipment_bounds_max_xyz: tuple[float, float, float],
        pose: LocalPose,
        part_id: str,
        part_name_zh: str,
        sam31_prompt: str,
        xyxy: tuple[int, int, int, int],
        xyz_world: tuple[float, float, float] | None,
        quality_score: float,
        image_path: Path,
        annotated_preview_path: Path | None = None,
    ) -> Path:
        """Append a newly verified inspection view into the equipment's annotation dataset."""
        existing = self.load_dataset(equipment_name)
        views = list(existing.views) if existing is not None else []
        max_num = 0
        for v in views:
            m = re.fullmatch(r"verified_(\d+)", v.view_id)
            if m:
                max_num = max(max_num, int(m.group(1)))
        view_id = f"verified_{max(max_num, len(views)) + 1:03d}"
        az = azimuth_from_equipment_deg(pose.x, pose.y, (equipment_center_xyz[0], equipment_center_xyz[1]))
        dist = math.hypot(pose.x - equipment_center_xyz[0], pose.y - equipment_center_xyz[1])
        views.append(
            AnnotatedView(
                view_id=view_id,
                image_path=Path(image_path).resolve(),
                annotated_preview_path=Path(annotated_preview_path).resolve() if annotated_preview_path else None,
                pose=pose,
                azimuth_deg=az,
                distance_m=dist,
                equipment_boxes=(),
                parts=(
                    AnnotatedPartBox(
                        part_id=part_id,
                        name_zh=part_name_zh,
                        sam31_prompt=sam31_prompt,
                        xyxy=xyxy,
                        xyz_world=xyz_world,
                        quality_score=quality_score,
                    ),
                ),
                source="online_verified",
            )
        )
        updated = EquipmentAnnotationDataset(
            site=existing.site if existing else site,
            equipment_name=equipment_name,
            equipment_type=existing.equipment_type if existing else equipment_type,
            equipment_center_xyz=existing.equipment_center_xyz if existing else equipment_center_xyz,
            equipment_bounds_min_xyz=existing.equipment_bounds_min_xyz if existing else equipment_bounds_min_xyz,
            equipment_bounds_max_xyz=existing.equipment_bounds_max_xyz if existing else equipment_bounds_max_xyz,
            views=tuple(views),
        )
        return self.save_dataset(updated)
