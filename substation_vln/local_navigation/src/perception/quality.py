"""Online visual inspection quality evaluation and zoom-aware geometric visual servoing."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from substation_vln.local_navigation.src.priors.schemas import QualityProfile
from substation_vln.local_navigation.src.types import (
    Detection3D,
    GimbalLimits,
    LocalPose,
    QualityReport,
    ZoomConfig,
    clamp,
)


def _scale_score(area_ratio: float, profile: QualityProfile) -> float:
    r = float(area_ratio)
    if r <= 0.0:
        return 0.0
    if r <= profile.area_ratio_min:
        return max(0.0, r / max(profile.area_ratio_min, 1e-6) * 0.5)
    if r <= profile.area_ratio_opt:
        span = max(profile.area_ratio_opt - profile.area_ratio_min, 1e-6)
        return 0.5 + 0.5 * (r - profile.area_ratio_min) / span
    if r <= profile.area_ratio_max:
        span = max(profile.area_ratio_max - profile.area_ratio_opt, 1e-6)
        return 1.0 - 0.5 * (r - profile.area_ratio_opt) / span
    # Decay gently above max area ratio
    excess = (r - profile.area_ratio_max) / max(1.0 - profile.area_ratio_max, 1e-6)
    return max(0.0, 0.5 * (1.0 - excess))


def evaluate_online_quality(
    detection: Detection3D,
    image_shape: tuple[int, int],
    quality_profile: QualityProfile,
    *,
    weights: Mapping[str, float] | None = None,
    pass_threshold: float = 0.75,
    edge_penalty_per_side: float = 0.35,
) -> QualityReport:
    """Compute Q_online = w1*Q_conf + w2*Q_scale + w3*Q_center + w4*Q_complete."""
    h, w = int(image_shape[0]), int(image_shape[1])
    x1, y1, x2, y2 = detection.xyxy
    img_area = max(float(h * w), 1.0)
    mask_area = float(detection.mask_area_px) if detection.mask_area_px > 0 else float(max(0, x2 - x1) * max(0, y2 - y1))
    area_ratio = mask_area / img_area

    u_t = 0.5 * (x1 + x2)
    v_t = 0.5 * (y1 + y2)
    u_c = 0.5 * w
    v_c = 0.5 * h
    du = u_t - u_c
    dv = v_t - v_c
    half_diag = max(math.hypot(u_c, v_c), 1.0)
    center_score = max(0.0, 1.0 - math.hypot(du, dv) / half_diag)

    margin = int(quality_profile.edge_margin_px)
    touched: list[str] = []
    if x1 <= margin:
        touched.append("left")
    if x2 >= w - margin:
        touched.append("right")
    if y1 <= margin:
        touched.append("top")
    if y2 >= h - margin:
        touched.append("bottom")
    complete_score = max(0.0, 1.0 - float(edge_penalty_per_side) * len(touched))

    conf_score = clamp(detection.score, 0.0, 1.0)
    s_score = _scale_score(area_ratio, quality_profile)

    w_cfg = weights or {"conf": 0.25, "scale": 0.25, "center": 0.30, "complete": 0.20}
    w_sum = max(
        float(w_cfg.get("conf", 0.25))
        + float(w_cfg.get("scale", 0.25))
        + float(w_cfg.get("center", 0.30))
        + float(w_cfg.get("complete", 0.20)),
        1e-6,
    )
    total = (
        float(w_cfg.get("conf", 0.25)) * conf_score
        + float(w_cfg.get("scale", 0.25)) * s_score
        + float(w_cfg.get("center", 0.30)) * center_score
        + float(w_cfg.get("complete", 0.20)) * complete_score
    ) / w_sum

    scale_ok = quality_profile.area_ratio_min <= area_ratio <= quality_profile.area_ratio_max
    passed = (total >= float(pass_threshold)) and (len(touched) == 0) and scale_ok
    return QualityReport(
        total_score=total,
        conf_score=conf_score,
        scale_score=s_score,
        center_score=center_score,
        complete_score=complete_score,
        area_ratio=area_ratio,
        center_offset_px=(du, dv),
        touches_edges=tuple(touched),
        passed=passed,
    )


@dataclass(frozen=True)
class ServoCommand:
    """Fine-alignment action selected by geometric visual servoing."""

    kind: str  # "gimbal" | "zoom" | "base" | "hold"
    pan_delta_deg: float = 0.0
    tilt_delta_deg: float = 0.0
    zoom: float | None = None
    base_action: str | None = None
    reason: str = ""


class ZoomVisualServo:
    """Priority servo: 1) center via gimbal -> 2) scale via continuous optical zoom -> 3) safe base micro-move."""

    def __init__(
        self,
        *,
        center_angle_tolerance_deg: float = 5.0,
        max_pan_step_deg: float = 20.0,
        max_tilt_step_deg: float = 15.0,
        max_zoom_ratio_per_step: float = 2.0,
    ) -> None:
        self.center_angle_tolerance_deg = float(center_angle_tolerance_deg)
        self.max_pan_step_deg = float(max_pan_step_deg)
        self.max_tilt_step_deg = float(max_tilt_step_deg)
        self.max_zoom_ratio_per_step = max(1.1, float(max_zoom_ratio_per_step))

    def plan(
        self,
        quality: QualityReport,
        quality_profile: QualityProfile,
        pose: LocalPose,
        image_shape: tuple[int, int],
        zoom_config: ZoomConfig,
        gimbal_limits: GimbalLimits,
        safe_base_actions: Sequence[str],
    ) -> ServoCommand:
        h, w = int(image_shape[0]), int(image_shape[1])
        du, dv = quality.center_offset_px
        focal = zoom_config.focal_length_px(w, pose.zoom)

        # In Z-up: +pan turns left (-u), +tilt pitches up (-v).
        desired_pan_delta = -math.degrees(math.atan2(du, focal))
        desired_tilt_delta = math.degrees(math.atan2(-dv, focal))

        # 1. Center target using gimbal first so optical zoom does not push it out of frame.
        if (
            abs(desired_pan_delta) > self.center_angle_tolerance_deg
            or abs(desired_tilt_delta) > self.center_angle_tolerance_deg
        ):
            pan_step = clamp(desired_pan_delta, -self.max_pan_step_deg, self.max_pan_step_deg)
            tilt_step = clamp(desired_tilt_delta, -self.max_tilt_step_deg, self.max_tilt_step_deg)
            new_pan = gimbal_limits.clamp_pan(pose.pan_deg + pan_step)
            new_tilt = gimbal_limits.clamp_tilt(pose.tilt_deg + tilt_step)
            actual_pan = new_pan - pose.pan_deg
            actual_tilt = new_tilt - pose.tilt_deg
            if abs(actual_pan) >= 1.0 or abs(actual_tilt) >= 1.0:
                return ServoCommand(
                    kind="gimbal",
                    pan_delta_deg=actual_pan,
                    tilt_delta_deg=actual_tilt,
                    reason=f"Center target via gimbal (dpan={actual_pan:.1f}, dtilt={actual_tilt:.1f})",
                )
            if desired_pan_delta > self.center_angle_tolerance_deg and "turn_left" in safe_base_actions:
                return ServoCommand(kind="base", base_action="turn_left", reason="Gimbal pan saturated; turn left")
            if desired_pan_delta < -self.center_angle_tolerance_deg and "turn_right" in safe_base_actions:
                return ServoCommand(kind="base", base_action="turn_right", reason="Gimbal pan saturated; turn right")

        # 2. Compute proportional continuous optical zoom to hit optimal target scale & avoid clipping.
        if quality.touches_edges or quality.area_ratio > quality_profile.area_ratio_max:
            ratio = (
                math.sqrt(quality_profile.area_ratio_opt / max(quality.area_ratio, 1e-6))
                if quality.area_ratio > quality_profile.area_ratio_max
                else 1.0 / zoom_config.step_factor
            )
            ratio = clamp(ratio, 1.0 / self.max_zoom_ratio_per_step, 0.85)
            new_zoom = zoom_config.scale_zoom(pose.zoom, ratio)
            if abs(new_zoom - pose.zoom) >= 0.05:
                return ServoCommand(
                    kind="zoom",
                    zoom=round(new_zoom, 2),
                    reason=f"Zoom out to {new_zoom:.2f}x (area={quality.area_ratio:.4f}, edges={quality.touches_edges})",
                )
            if "move_backward" in safe_base_actions:
                return ServoCommand(
                    kind="base",
                    base_action="move_backward",
                    reason="At minimum zoom and target oversized/clipped; move backward",
                )

        if quality.area_ratio < quality_profile.area_ratio_min:
            ratio = math.sqrt(quality_profile.area_ratio_opt / max(quality.area_ratio, 1e-6))
            ratio = clamp(ratio, 1.15, self.max_zoom_ratio_per_step)
            new_zoom = zoom_config.scale_zoom(pose.zoom, ratio)
            if abs(new_zoom - pose.zoom) >= 0.05:
                return ServoCommand(
                    kind="zoom",
                    zoom=round(new_zoom, 2),
                    reason=f"Zoom in to {new_zoom:.2f}x (area={quality.area_ratio:.4f} < {quality_profile.area_ratio_min})",
                )
            if "move_forward" in safe_base_actions:
                return ServoCommand(
                    kind="base",
                    base_action="move_forward",
                    reason="At max optical zoom and target still small; move forward",
                )

        # 3. Gentle refinement if still below pass threshold.
        if not quality.passed:
            if quality.area_ratio < 0.7 * quality_profile.area_ratio_opt:
                ratio = clamp(
                    math.sqrt(quality_profile.area_ratio_opt / max(quality.area_ratio, 1e-6)),
                    1.1,
                    self.max_zoom_ratio_per_step,
                )
                new_zoom = zoom_config.scale_zoom(pose.zoom, ratio)
                if abs(new_zoom - pose.zoom) >= 0.05:
                    return ServoCommand(kind="zoom", zoom=round(new_zoom, 2), reason=f"Refine scale with zoom {new_zoom:.2f}x")
                if "move_forward" in safe_base_actions:
                    return ServoCommand(kind="base", base_action="move_forward", reason="Refine scale by stepping forward")
            if abs(desired_pan_delta) >= 2.0 or abs(desired_tilt_delta) >= 2.0:
                return ServoCommand(
                    kind="gimbal",
                    pan_delta_deg=clamp(desired_pan_delta, -self.max_pan_step_deg, self.max_pan_step_deg),
                    tilt_delta_deg=clamp(desired_tilt_delta, -self.max_tilt_step_deg, self.max_tilt_step_deg),
                    reason="Fine center refinement",
                )

        return ServoCommand(kind="hold", reason="Target framed within tolerances")
