"""Core data structures for prior-augmented local 3D-Mem inspection."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Mapping


def wrap_deg_180(angle_deg: float) -> float:
    """Wrap an angle in degrees into [-180, 180)."""
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def clamp(value: float, lower: float, upper: float) -> float:
    return max(float(lower), min(float(upper), float(value)))


def parse_zoom_value(raw: float | int | str | None, default: float = 1.0) -> float:
    """Parse continuous zoom factor from float or string like '2.5x' or '0.5'."""
    if raw is None:
        return float(default)
    if isinstance(raw, (int, float)):
        val = float(raw)
    else:
        text = str(raw).strip().lower()
        if not text or text in ("null", "none"):
            return float(default)
        if text.endswith("x"):
            text = text[:-1].strip()
        val = float(text)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Invalid zoom value: {raw!r}")
    return val


class SnapshotStatus(str, Enum):
    PRIOR_UNVERIFIED = "prior_unverified"
    ONLINE_ACTIVE = "online_active"
    BLOCKED_OR_INVALID = "blocked_or_invalid"


class FrontierStatus(str, Enum):
    UNEXPLORED = "unexplored"
    EXPLORED = "explored"
    BLOCKED = "blocked"


class InspectionStage(str, Enum):
    COARSE_EXPLORE = "coarse_explore"
    FINE_ALIGN = "fine_align"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class ZoomConfig:
    """Continuous optical zoom configuration (default 0.5x to 5.0x) matching Habitat CameraSensor.zoom."""

    base_hfov_deg: float = 90.0
    min_zoom: float = 0.5
    max_zoom: float = 5.0
    default_zoom: float = 1.0
    step_factor: float = 1.25

    def __post_init__(self) -> None:
        if not 10.0 <= float(self.base_hfov_deg) <= 140.0:
            raise ValueError(f"Invalid base_hfov_deg: {self.base_hfov_deg}")
        if not 0.1 <= float(self.min_zoom) < float(self.max_zoom) <= 20.0:
            raise ValueError(f"Invalid zoom range [{self.min_zoom}, {self.max_zoom}]")
        if not float(self.min_zoom) <= float(self.default_zoom) <= float(self.max_zoom):
            raise ValueError("default_zoom must lie inside [min_zoom, max_zoom]")
        if float(self.step_factor) <= 1.0:
            raise ValueError("step_factor must be > 1.0")

    def clamp_zoom(self, zoom: float | str) -> float:
        val = parse_zoom_value(zoom, self.default_zoom)
        return clamp(val, self.min_zoom, self.max_zoom)

    def scale_zoom(self, current_zoom: float, multiplier: float) -> float:
        return self.clamp_zoom(float(current_zoom) * float(multiplier))

    def step_zoom(self, current_zoom: float, steps: int) -> float:
        return self.clamp_zoom(float(current_zoom) * (self.step_factor ** int(steps)))

    def hfov_for(self, zoom: float) -> float:
        z = self.clamp_zoom(zoom)
        base_tan = math.tan(0.5 * math.radians(float(self.base_hfov_deg)))
        return math.degrees(2.0 * math.atan(base_tan / z))

    def focal_length_px(self, width_px: int, zoom: float) -> float:
        z = self.clamp_zoom(zoom)
        base_focal = 0.5 * float(width_px) / math.tan(0.5 * math.radians(float(self.base_hfov_deg)))
        return base_focal * z

    @staticmethod
    def format_zoom(zoom: float) -> str:
        return f"{float(zoom):.2f}x"


@dataclass(frozen=True)
class GimbalLimits:
    pan_min_deg: float = -180.0
    pan_max_deg: float = 180.0
    tilt_min_deg: float = -15.0
    tilt_max_deg: float = 70.0

    def __post_init__(self) -> None:
        if not self.pan_min_deg < self.pan_max_deg:
            raise ValueError("pan_min_deg must be < pan_max_deg")
        if not self.tilt_min_deg < self.tilt_max_deg:
            raise ValueError("tilt_min_deg must be < tilt_max_deg")

    def clamp_pan(self, pan_deg: float) -> float:
        return clamp(wrap_deg_180(pan_deg), self.pan_min_deg, self.pan_max_deg)

    def clamp_tilt(self, tilt_deg: float) -> float:
        return clamp(tilt_deg, self.tilt_min_deg, self.tilt_max_deg)


@dataclass(frozen=True)
class LocalPose:
    """Robot base pose + continuous optical zoom gimbal state in Z-up station coordinates."""

    x: float
    y: float
    yaw_deg: float
    pan_deg: float = 0.0
    tilt_deg: float = 30.0
    zoom: float = 1.0

    @property
    def camera_yaw_deg(self) -> float:
        return wrap_deg_180(self.yaw_deg + self.pan_deg)

    @property
    def camera_pitch_deg(self) -> float:
        return float(self.tilt_deg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "yaw_deg": float(wrap_deg_180(self.yaw_deg)),
            "pan_deg": float(self.pan_deg),
            "tilt_deg": float(self.tilt_deg),
            "zoom": round(float(self.zoom), 3),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LocalPose":
        raw_zoom = data.get("zoom", data.get("zoom_level", 1.0))
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            yaw_deg=float(data["yaw_deg"]),
            pan_deg=float(data.get("pan_deg", 0.0)),
            tilt_deg=float(data.get("tilt_deg", 30.0)),
            zoom=parse_zoom_value(raw_zoom, 1.0),
        )


@dataclass(frozen=True)
class LocalInspectionTask:
    """Self-contained task descriptor entering the local inspection loop."""

    equipment_name: str
    equipment_type: str
    part_query: str
    start_pose: LocalPose
    ablation_mode: str = "full_prior"
    blocked_sectors: tuple[str, ...] = ()
    write_back_history: bool = False

    def __post_init__(self) -> None:
        if self.ablation_mode not in ("online_only", "annotation_only", "full_prior"):
            raise ValueError(f"Unsupported ablation_mode: {self.ablation_mode}")
        if not self.equipment_name.strip() or not self.part_query.strip():
            raise ValueError("equipment_name and part_query must be non-empty")


@dataclass(frozen=True)
class Detection3D:
    """A single 2D detection lifted to station 3D coordinates."""

    label: str
    is_target_part: bool
    score: float
    xyxy: tuple[int, int, int, int]
    mask_area_px: int
    xyz: tuple[float, float, float] | None
    depth_source: str  # "rgbd" | "bbox_fallback" | "out_of_bounds" | "none"
    prompt_used: str = ""
    track_id: int = 0
    object_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "is_target_part": self.is_target_part,
            "score": float(self.score),
            "xyxy": list(self.xyxy),
            "mask_area_px": int(self.mask_area_px),
            "xyz": list(self.xyz) if self.xyz is not None else None,
            "depth_source": self.depth_source,
            "prompt_used": self.prompt_used,
            "track_id": int(self.track_id),
            "object_id": self.object_id,
        }


@dataclass
class LocalSnapshot:
    """One historical or online memory snapshot in station local 3D-Mem."""

    snapshot_id: str
    image_path: str
    pose: LocalPose
    azimuth_deg: float
    distance_m: float
    status: SnapshotStatus
    source: str  # "historical" | "online"
    object_ids: list[int] = field(default_factory=list)
    visible_labels: list[str] = field(default_factory=list)
    target_score: float = 0.0
    quality_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "image_path": self.image_path,
            "pose": self.pose.to_dict(),
            "azimuth_deg": float(self.azimuth_deg),
            "distance_m": float(self.distance_m),
            "status": self.status.value,
            "source": self.source,
            "object_ids": list(self.object_ids),
            "visible_labels": list(self.visible_labels),
            "target_score": float(self.target_score),
            "quality_score": float(self.quality_score),
        }


@dataclass
class LocalFrontier:
    """One navigable sector viewpoint around the target equipment."""

    frontier_id: str
    sector_index: int
    azimuth_deg: float
    ring: str  # "near" | "mid"
    pose: LocalPose
    distance_m: float
    clearance_m: float
    status: FrontierStatus = FrontierStatus.UNEXPLORED

    def to_dict(self) -> dict[str, Any]:
        return {
            "frontier_id": self.frontier_id,
            "sector_index": int(self.sector_index),
            "azimuth_deg": float(self.azimuth_deg),
            "ring": self.ring,
            "pose": self.pose.to_dict(),
            "distance_m": float(self.distance_m),
            "clearance_m": float(self.clearance_m),
            "status": self.status.value,
        }


@dataclass(frozen=True)
class QualityReport:
    """Online visual inspection quality score breakdown."""

    total_score: float
    conf_score: float
    scale_score: float
    center_score: float
    complete_score: float
    area_ratio: float
    center_offset_px: tuple[float, float]
    touches_edges: tuple[str, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_score": float(self.total_score),
            "conf_score": float(self.conf_score),
            "scale_score": float(self.scale_score),
            "center_score": float(self.center_score),
            "complete_score": float(self.complete_score),
            "area_ratio": float(self.area_ratio),
            "center_offset_px": [float(self.center_offset_px[0]), float(self.center_offset_px[1])],
            "touches_edges": list(self.touches_edges),
            "passed": bool(self.passed),
        }


@dataclass(frozen=True)
class PolicyDecision:
    """Structured action returned by Qwen3.5-9B during coarse exploration."""

    action_type: str  # goto_snapshot | explore_frontier | scan_gimbal | set_zoom | enter_fine_align | give_up
    part_visible: bool = False
    matched_detection_index: int | None = None
    target_id: str | None = None
    pan_delta_deg: float = 0.0
    tilt_delta_deg: float = 0.0
    zoom: float | None = None
    elevation: str | None = None  # "low" | "mid" | "high" for explore_frontier when 3D target is unknown
    reason: str = ""
    raw_response: str = ""
    used_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_type": self.action_type,
            "part_visible": bool(self.part_visible),
            "matched_detection_index": self.matched_detection_index,
            "target_id": self.target_id,
            "pan_delta_deg": float(self.pan_delta_deg),
            "tilt_delta_deg": float(self.tilt_delta_deg),
            "zoom": round(float(self.zoom), 3) if self.zoom is not None else None,
            "elevation": self.elevation,
            "reason": self.reason,
            "used_fallback": bool(self.used_fallback),
        }


@dataclass
class StepRecord:
    """Per-step execution trace for debugging, visualization, and metrics."""

    step_index: int
    stage: InspectionStage
    pose: LocalPose
    image_path: str
    radar_path: str | None = None
    detections: list[Detection3D] = field(default_factory=list)
    quality: QualityReport | None = None
    decision: PolicyDecision | None = None
    action_taken: str = ""
    action_success: bool = True
    travel_distance_m: float = 0.0
    path_xy: list[tuple[float, float]] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": int(self.step_index),
            "stage": self.stage.value,
            "pose": self.pose.to_dict(),
            "image_path": self.image_path,
            "radar_path": self.radar_path,
            "detections": [d.to_dict() for d in self.detections],
            "quality": self.quality.to_dict() if self.quality is not None else None,
            "decision": self.decision.to_dict() if self.decision is not None else None,
            "action_taken": self.action_taken,
            "action_success": bool(self.action_success),
            "travel_distance_m": round(float(self.travel_distance_m), 4),
            "path_xy": [[round(float(x), 4), round(float(y), 4)] for x, y in self.path_xy],
            "notes": self.notes,
        }


@dataclass
class InspectionResult:
    """Final output of one local inspection run."""

    status: str  # "success" | "failed"
    reason: str
    equipment_name: str
    part_id: str
    ablation_mode: str
    total_steps: int
    vlm_calls: int
    elapsed_s: float
    final_pose: LocalPose
    final_image_path: str
    final_quality: QualityReport | None
    best_fallback_image_path: str | None
    best_fallback_quality: QualityReport | None
    total_travel_distance_m: float = 0.0
    executed_path_xy: list[tuple[float, float]] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    memory_snapshots: list[LocalSnapshot] = field(default_factory=list)
    frontiers: list[LocalFrontier] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "equipment_name": self.equipment_name,
            "part_id": self.part_id,
            "ablation_mode": self.ablation_mode,
            "total_steps": int(self.total_steps),
            "vlm_calls": int(self.vlm_calls),
            "elapsed_s": float(self.elapsed_s),
            "total_travel_distance_m": round(float(self.total_travel_distance_m), 4),
            "executed_path_xy": [
                [round(float(x), 4), round(float(y), 4)] for x, y in self.executed_path_xy
            ],
            "final_pose": self.final_pose.to_dict(),
            "final_image_path": self.final_image_path,
            "final_quality": self.final_quality.to_dict() if self.final_quality else None,
            "best_fallback_image_path": self.best_fallback_image_path,
            "best_fallback_quality": (
                self.best_fallback_quality.to_dict() if self.best_fallback_quality else None
            ),
            "steps": [s.to_dict() for s in self.steps],
            "memory_snapshots": [s.to_dict() for s in self.memory_snapshots],
            "frontiers": [f.to_dict() for f in self.frontiers],
        }
