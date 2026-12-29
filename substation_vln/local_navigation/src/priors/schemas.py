"""Schemas for user-annotated 3DGS equipment & part priors."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from substation_vln.local_navigation.src.types import LocalPose, LocalSnapshot

# Lightweight default Chinese -> English prompt suggestions for SAM 3.1.
COMMON_PART_PROMPTS_ZH_TO_EN: dict[str, str] = {
    "油位计": "circular dial oil level gauge",
    "油枕油位表": "circular dial oil level gauge",
    "压力表": "circular pressure gauge",
    "气压表": "circular pressure gauge",
    "sf6压力表": "circular pressure gauge",
    "呼吸器": "cylindrical glass silica gel breather",
    "吸湿器": "cylindrical glass silica gel breather",
    "储油柜": "cylindrical oil conservator tank",
    "套管接头": "metal electrical terminal clamp on insulator bushing",
    "套管": "tall ceramic insulator bushing",
    "高压套管": "tall ceramic insulator bushing",
    "瓷套管": "porcelain insulator column",
    "散热器": "transformer cooling radiator fins",
    "端子箱": "metal electrical control cabinet",
    "控制柜": "metal electrical control cabinet",
    "机构箱": "metal electrical operating cabinet",
    "操动机构箱": "metal electrical operating cabinet",
    "接线端子": "metal electrical wire connector",
    "分接开关": "transformer tap changer",
    "均压环": "metal grading ring",
    "避雷器": "surge arrester",
    "避雷器计数器": "small circular surge counter meter",
    "计数器": "small circular counter meter",
}


def suggest_sam31_prompt(part_name: str) -> str:
    """Return a default English SAM 3.1 prompt for a Chinese or English part name."""
    cleaned = part_name.strip()
    lower = cleaned.lower()
    if lower in COMMON_PART_PROMPTS_ZH_TO_EN:
        return COMMON_PART_PROMPTS_ZH_TO_EN[lower]
    for zh, en in COMMON_PART_PROMPTS_ZH_TO_EN.items():
        if zh in lower or lower in zh:
            return en
    return cleaned


@dataclass(frozen=True)
class QualityProfile:
    area_ratio_min: float = 0.015
    area_ratio_opt: float = 0.06
    area_ratio_max: float = 0.30
    edge_margin_px: int = 24

    def __post_init__(self) -> None:
        if not 0.0 < self.area_ratio_min <= self.area_ratio_opt <= self.area_ratio_max <= 1.0:
            raise ValueError("QualityProfile requires 0 < min <= opt <= max <= 1")
        if self.edge_margin_px < 0:
            raise ValueError("edge_margin_px must be >= 0")


@dataclass(frozen=True)
class AnnotatedPartBox:
    part_id: str
    name_zh: str
    sam31_prompt: str
    xyxy: tuple[int, int, int, int]
    xyz_world: tuple[float, float, float] | None = None
    description: str = ""
    quality_score: float = 0.85

    def to_dict(self) -> dict[str, Any]:
        return {
            "part_id": self.part_id,
            "name_zh": self.name_zh,
            "sam31_prompt": self.sam31_prompt,
            "xyxy": [int(v) for v in self.xyxy],
            "xyz_world": [round(float(v), 4) for v in self.xyz_world] if self.xyz_world is not None else None,
            "description": self.description,
            "quality_score": float(self.quality_score),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AnnotatedPartBox":
        name_zh = str(data.get("name_zh", data.get("part_id", ""))).strip()
        part_id = str(data.get("part_id", name_zh)).strip()
        prompt = str(data.get("sam31_prompt", "")).strip() or suggest_sam31_prompt(name_zh)
        box = tuple(int(v) for v in data["xyxy"])
        if len(box) != 4:
            raise ValueError(f"Expected 4-element xyxy box for part {name_zh}")
        raw_xyz = data.get("xyz_world")
        xyz = tuple(float(v) for v in raw_xyz) if raw_xyz is not None else None
        return cls(
            part_id=part_id,
            name_zh=name_zh,
            sam31_prompt=prompt,
            xyxy=box,
            xyz_world=xyz,
            description=str(data.get("description", "")).strip(),
            quality_score=float(data.get("quality_score", 0.85)),
        )


@dataclass(frozen=True)
class AnnotatedView:
    view_id: str
    image_path: Path
    annotated_preview_path: Path | None
    pose: LocalPose
    azimuth_deg: float
    distance_m: float
    equipment_boxes: tuple[tuple[int, int, int, int], ...] = ()
    parts: tuple[AnnotatedPartBox, ...] = ()
    source: str = "user_annotated"

    def to_dict(self, *, relative_to: Path | None = None) -> dict[str, Any]:
        def fmt_path(p: Path | None) -> str | None:
            if p is None:
                return None
            if relative_to is not None:
                try:
                    return str(p.resolve().relative_to(relative_to.resolve()))
                except ValueError:
                    pass
            return str(p)

        return {
            "view_id": self.view_id,
            "image_path": fmt_path(self.image_path),
            "annotated_preview_path": fmt_path(self.annotated_preview_path),
            "pose": self.pose.to_dict(),
            "azimuth_deg": round(float(self.azimuth_deg), 2),
            "distance_m": round(float(self.distance_m), 3),
            "equipment_boxes": [[int(v) for v in b] for b in self.equipment_boxes],
            "parts": [p.to_dict() for p in self.parts],
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, base_dir: Path) -> "AnnotatedView":
        def resolve_p(raw: str | None) -> Path | None:
            if not raw:
                return None
            p = Path(str(raw))
            return p if p.is_absolute() else (base_dir / p).resolve()

        img_path = resolve_p(data["image_path"])
        assert img_path is not None
        preview_path = resolve_p(data.get("annotated_preview_path"))
        eq_boxes = tuple(tuple(int(v) for v in b) for b in data.get("equipment_boxes", ()))
        parts = tuple(AnnotatedPartBox.from_dict(item) for item in data.get("parts", ()))
        return cls(
            view_id=str(data["view_id"]),
            image_path=img_path,
            annotated_preview_path=preview_path,
            pose=LocalPose.from_dict(data["pose"]),
            azimuth_deg=float(data.get("azimuth_deg", 0.0)),
            distance_m=float(data.get("distance_m", 0.0)),
            equipment_boxes=eq_boxes,
            parts=parts,
            source=str(data.get("source", "user_annotated")),
        )


@dataclass(frozen=True)
class EquipmentAnnotationDataset:
    site: str
    equipment_name: str
    equipment_type: str
    equipment_center_xyz: tuple[float, float, float] | None
    equipment_bounds_min_xyz: tuple[float, float, float] | None
    equipment_bounds_max_xyz: tuple[float, float, float] | None
    views: tuple[AnnotatedView, ...] = ()

    def to_dict(self, *, relative_to: Path | None = None) -> dict[str, Any]:
        return {
            "site": self.site,
            "equipment_name": self.equipment_name,
            "equipment_type": self.equipment_type,
            "equipment_center_xyz": list(self.equipment_center_xyz) if self.equipment_center_xyz else None,
            "equipment_bounds_min_xyz": list(self.equipment_bounds_min_xyz) if self.equipment_bounds_min_xyz else None,
            "equipment_bounds_max_xyz": list(self.equipment_bounds_max_xyz) if self.equipment_bounds_max_xyz else None,
            "views": [v.to_dict(relative_to=relative_to) for v in self.views],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, base_dir: Path) -> "EquipmentAnnotationDataset":
        def to_xyz(val: Any) -> tuple[float, float, float] | None:
            return tuple(float(v) for v in val) if val is not None else None

        return cls(
            site=str(data.get("site", "220kv_erfeishan")),
            equipment_name=str(data["equipment_name"]),
            equipment_type=str(data.get("equipment_type", "unknown")),
            equipment_center_xyz=to_xyz(data.get("equipment_center_xyz")),
            equipment_bounds_min_xyz=to_xyz(data.get("equipment_bounds_min_xyz")),
            equipment_bounds_max_xyz=to_xyz(data.get("equipment_bounds_max_xyz")),
            views=tuple(AnnotatedView.from_dict(v, base_dir=base_dir) for v in data.get("views", ())),
        )


@dataclass(frozen=True)
class ContextPartSpec:
    """Other annotated part on the same equipment used as a spatial landmark in 3D-Mem."""

    part_id: str
    name_zh: str
    sam31_prompt: str


@dataclass(frozen=True)
class AnnotationPriorBundle:
    """Retrieved annotation-based prior package for one local inspection episode."""

    equipment_name: str
    equipment_type: str
    part_id: str
    part_name_zh: str
    sam31_prompts: tuple[str, ...]
    description: str
    expected_xyz: tuple[float, float, float] | None
    height_fraction_range: tuple[float, float]
    preferred_ring: str
    preferred_zoom: float
    quality_profile: QualityProfile
    reference_images: tuple[Path, ...] = ()
    context_parts: tuple[ContextPartSpec, ...] = ()
    prior_snapshots: tuple[LocalSnapshot, ...] = ()
    ablation_mode: str = "full_prior"

    def existing_reference_images(self, max_items: int = 2) -> list[Path]:
        return [p for p in self.reference_images if p.is_file()][: max(0, int(max_items))]

    def format_text_card(self) -> str:
        if self.ablation_mode == "online_only":
            return (
                f"目标设备：{self.equipment_name} ({self.equipment_type})，纯在线探索模式（无标注先验）。\n"
                f"目标巡视部位：{self.part_name_zh}。"
            )
        lo, hi = self.height_fraction_range
        lines = [
            f"目标设备：{self.equipment_name} ({self.equipment_type})",
            f"目标巡视部位：{self.part_name_zh} ({self.part_id})",
        ]
        if self.description:
            lines.append(f"标注说明：{self.description}")
        if self.expected_xyz is not None:
            x, y, z = self.expected_xyz
            lines.append(f"标注先验3D位置：x={x:.2f}, y={y:.2f}, z={z:.2f}m（设备高度约 {int(lo*100)}%-{int(hi*100)}%）")
        else:
            lines.append(f"预期高度区间：设备高度 {int(lo*100)}%-{int(hi*100)}%")
        lines.append(f"建议观测环带={self.preferred_ring}，初始参考变焦={self.preferred_zoom:.2f}x")
        if self.context_parts:
            names = ", ".join(f"{c.name_zh}({c.part_id})" for c in self.context_parts)
            lines.append(f"同设备其他已标注参照部位：{names}")
        if self.prior_snapshots:
            lines.append(f"已载入 {len(self.prior_snapshots)} 条标注先验视角快照（需现场验证是否遮挡）。")
        return "\n".join(lines)
