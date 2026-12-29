"""Two-stage local inspection controller: coarse exploration -> zoom-aware fine alignment."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Mapping, Protocol, Sequence

import cv2
import numpy as np
from PIL import Image

from substation_vln.common.utils.io import write_json
from substation_vln.local_navigation.src.agent.qwen_policy import QwenLocalPolicy
from substation_vln.local_navigation.src.env.local_env import LocalInspectionEnv
from substation_vln.local_navigation.src.env.radar_plot import render_local_radar_image
from substation_vln.local_navigation.src.memory.local_memory import Local3DMem
from substation_vln.local_navigation.src.perception.quality import (
    ZoomVisualServo,
    evaluate_online_quality,
)
from substation_vln.local_navigation.src.perception.rgbd_projector import RGBDProjector
from substation_vln.local_navigation.src.priors.loader import PriorLoader
from substation_vln.local_navigation.src.priors.schemas import AnnotationPriorBundle
from substation_vln.local_navigation.src.types import (
    Detection3D,
    InspectionResult,
    InspectionStage,
    LocalInspectionTask,
    LocalPose,
    QualityReport,
    StepRecord,
)


class PartDetector(Protocol):
    """Protocol for detecting target and context parts in a single RGB frame."""

    def detect_frame(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray | None,
        pose: LocalPose,
        prior_bundle: AnnotationPriorBundle,
        *,
        include_context_parts: bool,
    ) -> list[Detection3D]:
        ...


class SAM31PartDetector:
    """Detect target part and optional annotated context parts with local SAM 3.1 + RGBDProjector."""

    def __init__(
        self,
        sam31_model: Any,
        projector: RGBDProjector,
        *,
        camera_height_m: float,
        zoom_config: Any,
        max_context_parts_per_step: int = 3,
    ) -> None:
        self.sam31 = sam31_model
        self.projector = projector
        self.camera_height_m = float(camera_height_m)
        self.zoom_config = zoom_config
        self.max_context_parts_per_step = int(max_context_parts_per_step)

    def _run_prompt(
        self,
        pil_img: Image.Image,
        prompt: str,
        label: str,
        is_target: bool,
        depth_m: np.ndarray | None,
        pose: LocalPose,
    ) -> list[Detection3D]:
        raw = self.sam31.track([pil_img], prompt)[0]
        results: list[Detection3D] = []
        for det in raw:
            xyz, depth_src = self.projector.project_mask(
                det.mask,
                depth_m,
                pose,
                self.camera_height_m,
                self.zoom_config,
            )
            if depth_src == "out_of_bounds":
                continue
            results.append(
                Detection3D(
                    label=label,
                    is_target_part=is_target,
                    score=float(det.score),
                    xyxy=det.xyxy,
                    mask_area_px=int(np.count_nonzero(det.mask)),
                    xyz=xyz,
                    depth_source=depth_src,
                    prompt_used=prompt,
                    track_id=int(det.track_id),
                )
            )
        return results

    def detect_frame(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray | None,
        pose: LocalPose,
        prior_bundle: AnnotationPriorBundle,
        *,
        include_context_parts: bool,
    ) -> list[Detection3D]:
        pil_img = Image.fromarray(rgb)
        all_dets: list[Detection3D] = []
        for prompt in prior_bundle.sam31_prompts:
            found = self._run_prompt(
                pil_img, prompt, prior_bundle.part_id, True, depth_m, pose
            )
            if found:
                all_dets.extend(found)
                break
        if include_context_parts:
            for ctx in prior_bundle.context_parts[: self.max_context_parts_per_step]:
                all_dets.extend(
                    self._run_prompt(
                        pil_img, ctx.sam31_prompt, ctx.part_id, False, depth_m, pose
                    )
                )
        return all_dets


def _draw_detections_overlay(
    rgb: np.ndarray,
    detections: Sequence[Detection3D],
    *,
    pose: LocalPose | None = None,
) -> np.ndarray:
    vis = rgb.copy()
    if pose is not None:
        h, w = vis.shape[:2]
        badge = (
            f"Cam Pan(Body): {pose.pan_deg:+.1f} deg | Cam Tilt: {pose.tilt_deg:+.1f} deg "
            f"| Body Yaw: {pose.yaw_deg:+.1f} deg | Zoom: {pose.zoom:.2f}x"
        )
        cv2.rectangle(vis, (10, 10), (min(w - 10, 820), 44), (15, 22, 34), -1)
        cv2.rectangle(vis, (10, 10), (min(w - 10, 820), 44), (80, 195, 255), 1)
        cv2.putText(
            vis,
            badge,
            (20, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (130, 245, 255),
            2,
            cv2.LINE_AA,
        )
    for idx, d in enumerate(detections):
        x1, y1, x2, y2 = d.xyxy
        color = (40, 220, 80) if d.is_target_part else (70, 175, 245)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        tag = f"[{idx}] {d.label} {d.score:.2f}"
        cv2.putText(
            vis,
            tag,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return vis


class LocalInspectionController:
    """Orchestrate coarse exploration (3D-Mem + Qwen) and zoom-aware fine alignment."""

    def __init__(
        self,
        *,
        env: LocalInspectionEnv,
        detector: PartDetector,
        memory: Local3DMem,
        policy: QwenLocalPolicy,
        servo: ZoomVisualServo,
        prior_bundle: AnnotationPriorBundle,
        equipment_bbox_xy: tuple[float, float, float, float],
        equipment_bounds_min_xyz: tuple[float, float, float],
        equipment_bounds_max_xyz: tuple[float, float, float],
        equipment_center_xyz: tuple[float, float, float],
        output_dir: Path,
        config: Mapping[str, Any],
        prior_loader: PriorLoader | None = None,
    ) -> None:
        self.env = env
        self.detector = detector
        self.memory = memory
        self.policy = policy
        self.servo = servo
        self.prior_bundle = prior_bundle
        self.equipment_bbox_xy = equipment_bbox_xy
        self.equipment_bounds_min_xyz = equipment_bounds_min_xyz
        self.equipment_bounds_max_xyz = equipment_bounds_max_xyz
        self.equipment_center_xyz = equipment_center_xyz
        self.output_dir = Path(output_dir)
        self.config = config
        self.prior_loader = prior_loader

    def _known_target_xyz(self) -> tuple[float, float, float] | None:
        """Return best known station 3D position of the target part (online first, then annotation prior)."""
        online_targets = [
            inst for inst in self.memory.object_map.instances.values() if inst.is_target_part
        ]
        if online_targets:
            best = max(online_targets, key=lambda inst: inst.best_score)
            return best.xyz
        return self.prior_bundle.expected_xyz

    def _resolve_frontier_pose(
        self,
        frontier_pose: LocalPose,
        requested_elevation: str | None,
        elevation_tilts_deg: Mapping[str, float],
    ) -> tuple[LocalPose, str]:
        """Resolve single targeted tilt for a new frontier: known 3D geometry first, else Qwen elevation band."""
        known_xyz = self._known_target_xyz()
        if known_xyz is not None:
            horiz = max(
                math.hypot(known_xyz[0] - frontier_pose.x, known_xyz[1] - frontier_pose.y),
                0.25,
            )
            yaw_to_target = math.degrees(
                math.atan2(known_xyz[1] - frontier_pose.y, known_xyz[0] - frontier_pose.x)
            )
            pan_deg = self.env.gimbal_limits.clamp_pan(yaw_to_target - frontier_pose.yaw_deg)
            tilt_deg = self.env.gimbal_limits.clamp_tilt(
                math.degrees(math.atan2(known_xyz[2] - self.env.camera_height_m, horiz))
            )
            return (
                LocalPose(
                    x=frontier_pose.x,
                    y=frontier_pose.y,
                    yaw_deg=frontier_pose.yaw_deg,
                    pan_deg=pan_deg,
                    tilt_deg=tilt_deg,
                    zoom=frontier_pose.zoom,
                ),
                f"3d_geom(tilt={tilt_deg:.1f})",
            )

        band = requested_elevation if requested_elevation in elevation_tilts_deg else "mid"
        tilt_deg = self.env.gimbal_limits.clamp_tilt(float(elevation_tilts_deg.get(band, 32.0)))
        return (
            LocalPose(
                x=frontier_pose.x,
                y=frontier_pose.y,
                yaw_deg=frontier_pose.yaw_deg,
                pan_deg=frontier_pose.pan_deg,
                tilt_deg=tilt_deg,
                zoom=frontier_pose.zoom,
            ),
            f"qwen_elev:{band}(tilt={tilt_deg:.1f})",
        )

    def run(self, task: LocalInspectionTask) -> InspectionResult:
        t0 = time.monotonic()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        scratch_dir = self.output_dir / "vlm_cache"

        ctrl_cfg = self.config.get("controller", {})
        scan_cfg = self.config.get("initial_scan", {})
        q_cfg = self.config.get("quality", {})
        servo_cfg = self.config.get("servo", {})
        mem_cfg = self.config.get("memory", {})

        max_total_steps = int(ctrl_cfg.get("max_total_steps", 15))
        max_fine_steps = int(ctrl_cfg.get("max_fine_steps", 6))
        consecutive_needed = int(q_cfg.get("consecutive_pass_frames", 2))
        pass_threshold = float(q_cfg.get("pass_threshold", 0.75))
        edge_penalty = float(q_cfg.get("edge_penalty_per_side", 0.35))
        q_weights = q_cfg.get("weights")
        max_lost = int(servo_cfg.get("max_lost_frames", 2))
        max_prompt_snaps = int(mem_cfg.get("max_prompt_snapshots", 6))
        detect_context = bool(ctrl_cfg.get("detect_other_annotated_parts", True))

        elevation_tilts_deg: dict[str, float] = {
            "low": 5.0,
            "mid": 32.0,
            "high": 58.0,
        }
        for k, v in (scan_cfg.get("elevation_tilts_deg") or {}).items():
            elevation_tilts_deg[str(k).lower()] = float(v)

        stage = InspectionStage.COARSE_EXPLORE
        steps: list[StepRecord] = []
        fine_steps_used = 0
        consecutive_pass = 0
        lost_frames = 0
        pending_prior_snapshot_id: str | None = None
        last_image_path = ""
        last_quality: QualityReport | None = None
        best_fallback_img: str | None = None
        best_fallback_quality: QualityReport | None = None
        best_target_det: Detection3D | None = None

        status = "failed"
        final_reason = "Reached maximum total steps"

        # === Phase 0: Height-free initial vertical gimbal scan on arrival (online 3D-Mem warmup) ===
        if bool(scan_cfg.get("enabled", True)):
            scan_order = [str(k).lower() for k in scan_cfg.get("order", ("low", "mid", "high"))]
            scan_zoom = float(scan_cfg.get("zoom", 1.0))
            stop_on_detect = bool(scan_cfg.get("stop_on_target_detected", True))
            yaw_to_eq = math.degrees(
                math.atan2(
                    self.equipment_center_xyz[1] - self.env.pose.y,
                    self.equipment_center_xyz[0] - self.env.pose.x,
                )
            )
            base_pan = self.env.gimbal_limits.clamp_pan(yaw_to_eq - self.env.pose.yaw_deg)
            for scan_i, band in enumerate(scan_order):
                tilt = self.env.gimbal_limits.clamp_tilt(float(elevation_tilts_deg.get(band, 32.0)))
                self.env.pose = LocalPose(
                    x=self.env.pose.x,
                    y=self.env.pose.y,
                    yaw_deg=self.env.pose.yaw_deg,
                    pan_deg=base_pan,
                    tilt_deg=tilt,
                    zoom=self.env.zoom_config.clamp_zoom(scan_zoom),
                )
                rgb, depth_m = self.env.render_current_rgbd()
                raw_path = self.output_dir / f"init_scan_{scan_i:02d}_{band}_raw.png"
                Image.fromarray(rgb).save(raw_path)
                last_image_path = str(raw_path)

                dets = self.detector.detect_frame(
                    rgb,
                    depth_m,
                    self.env.pose,
                    self.prior_bundle,
                    include_context_parts=detect_context,
                )
                det_path = self.output_dir / f"init_scan_{scan_i:02d}_{band}_det.png"
                Image.fromarray(_draw_detections_overlay(rgb, dets, pose=self.env.pose)).save(det_path)

                target_dets = [d for d in dets if d.is_target_part]
                best_det = max(target_dets, key=lambda d: d.score) if target_dets else None
                quality = None
                if best_det is not None:
                    quality = evaluate_online_quality(
                        best_det,
                        rgb.shape[:2],
                        self.prior_bundle.quality_profile,
                        weights=q_weights,
                        pass_threshold=pass_threshold,
                        edge_penalty_per_side=edge_penalty,
                    )
                    last_quality = quality
                    if (
                        best_fallback_quality is None
                        or quality.total_score > best_fallback_quality.total_score
                    ):
                        best_fallback_quality = quality
                        best_fallback_img = str(raw_path)
                        best_target_det = best_det

                associated = self.memory.record_online_observation(
                    f"scan_{band}",
                    str(raw_path),
                    self.env.pose,
                    dets,
                    quality_score=quality.total_score if quality else 0.0,
                )
                steps.append(
                    StepRecord(
                        step_index=len(steps),
                        stage=InspectionStage.COARSE_EXPLORE,
                        pose=self.env.pose,
                        image_path=str(raw_path),
                        detections=associated,
                        quality=quality,
                        action_taken=f"initial_vertical_scan:{band}(tilt={tilt:.0f})",
                        action_success=True,
                        notes="Height-free arrival vertical sweep into online 3D-Mem",
                    )
                )
                if stop_on_detect and best_det is not None:
                    break
            self.memory.mark_sector_explored_near_pose(self.env.pose)

        for step_idx in range(max_total_steps):
            rgb, depth_m = self.env.render_current_rgbd()
            raw_img_path = self.output_dir / f"step_{step_idx:02d}_raw.png"
            Image.fromarray(rgb).save(raw_img_path)
            last_image_path = str(raw_img_path)

            dets = self.detector.detect_frame(
                rgb,
                depth_m,
                self.env.pose,
                self.prior_bundle,
                include_context_parts=(stage == InspectionStage.COARSE_EXPLORE and detect_context),
            )
            overlay_img_path = self.output_dir / f"step_{step_idx:02d}_det.png"
            Image.fromarray(_draw_detections_overlay(rgb, dets, pose=self.env.pose)).save(overlay_img_path)

            # Evaluate quality on the highest-scoring target detection if present.
            target_dets = [d for d in dets if d.is_target_part]
            best_det = max(target_dets, key=lambda d: d.score) if target_dets else None
            quality: QualityReport | None = None
            if best_det is not None:
                quality = evaluate_online_quality(
                    best_det,
                    rgb.shape[:2],
                    self.prior_bundle.quality_profile,
                    weights=q_weights,
                    pass_threshold=pass_threshold,
                    edge_penalty_per_side=edge_penalty,
                )
                last_quality = quality
                if (
                    best_fallback_quality is None
                    or quality.total_score > best_fallback_quality.total_score
                ):
                    best_fallback_quality = quality
                    best_fallback_img = str(raw_img_path)
                    best_target_det = best_det

            frame_id = f"step_{step_idx:02d}"
            associated = self.memory.record_online_observation(
                frame_id,
                str(raw_img_path),
                self.env.pose,
                dets,
                quality_score=quality.total_score if quality else 0.0,
            )
            self.memory.mark_sector_explored_near_pose(self.env.pose)

            # Render local 2D radar for logging and VLM input; exclude current frame, visited, and same-pose snapshots.
            cand_snaps = self.memory.candidate_snapshots_for_prompt(
                max_items=max_prompt_snaps,
                current_pose=self.env.pose,
                exclude_snapshot_ids=(frame_id,),
            )
            scan_context = self.memory.initial_scan_snapshots() if step_idx == 0 else ()
            radar = render_local_radar_image(
                task.equipment_name,
                (self.equipment_center_xyz[0], self.equipment_center_xyz[1]),
                self.equipment_bbox_xy,
                self.env.pose,
                self.memory.frontiers,
                cand_snaps,
                self.env.zoom_config,
            )
            radar_path = self.output_dir / f"step_{step_idx:02d}_radar.png"
            Image.fromarray(radar).save(radar_path)

            if stage == InspectionStage.COARSE_EXPLORE:
                decision = self.policy.decide_coarse_action(
                    step_index=step_idx,
                    pose=self.env.pose,
                    current_image_path=overlay_img_path,
                    radar_image_path=radar_path,
                    prior_bundle=self.prior_bundle,
                    detections=associated,
                    candidate_snapshots=cand_snaps,
                    frontiers=self.memory.frontiers,
                    zoom_config=self.env.zoom_config,
                    scratch_dir=scratch_dir,
                    context_scan_snapshots=scan_context,
                )

                # If we just visited a historical prior snapshot and Qwen confirms the part is NOT visible, invalidate it.
                if pending_prior_snapshot_id is not None and not decision.part_visible:
                    self.memory.mark_snapshot_invalid(pending_prior_snapshot_id)
                pending_prior_snapshot_id = None

                action_taken = decision.action_type
                action_ok = True
                notes = decision.reason

                if decision.action_type == "enter_fine_align":
                    stage = InspectionStage.FINE_ALIGN
                    lost_frames = 0
                    consecutive_pass = 1 if (quality is not None and quality.passed) else 0
                    steps.append(
                        StepRecord(
                            step_index=step_idx,
                            stage=InspectionStage.COARSE_EXPLORE,
                            pose=self.env.pose,
                            image_path=str(raw_img_path),
                            radar_path=str(radar_path),
                            detections=associated,
                            quality=quality,
                            decision=decision,
                            action_taken="enter_fine_align",
                            action_success=True,
                            notes=notes,
                        )
                    )
                    continue

                step_dist = 0.0
                step_path: list[tuple[float, float]] = []
                if decision.action_type == "goto_snapshot" and decision.target_id:
                    snap = self.memory.get_snapshot(decision.target_id)
                    if snap is not None:
                        self.memory.mark_snapshot_visited(snap.snapshot_id)
                        ok, _ = self.env.move_to_pose(snap.pose)
                        action_ok = ok
                        action_taken = f"goto_snapshot:{snap.snapshot_id}"
                        if ok:
                            step_dist = self.env.last_move_distance_m
                            step_path = list(self.env.last_move_path_xy)
                            pending_prior_snapshot_id = snap.snapshot_id
                        else:
                            self.memory.mark_snapshot_invalid(snap.snapshot_id)
                            notes += " (move blocked -> invalidated snapshot)"
                    else:
                        action_ok = False
                elif decision.action_type == "explore_frontier" and decision.target_id:
                    frontier = self.memory.get_frontier(decision.target_id)
                    if frontier is not None:
                        target_pose, tilt_src = self._resolve_frontier_pose(
                            frontier.pose, decision.elevation, elevation_tilts_deg
                        )
                        ok, _ = self.env.move_to_pose(target_pose)
                        action_ok = ok
                        action_taken = f"explore_frontier:{frontier.frontier_id}:{tilt_src}"
                        if ok:
                            step_dist = self.env.last_move_distance_m
                            step_path = list(self.env.last_move_path_xy)
                            self.memory.mark_frontier_explored(frontier.frontier_id)
                        else:
                            self.memory.mark_frontier_blocked(frontier.frontier_id)
                            notes += " (frontier unreachable -> marked blocked)"
                    else:
                        action_ok = False
                elif decision.action_type == "scan_gimbal":
                    self.env.step_gimbal(
                        decision.pan_delta_deg,
                        decision.tilt_delta_deg,
                        zoom=decision.zoom,
                    )
                    action_taken = (
                        f"scan_gimbal:pan={decision.pan_delta_deg:.1f},tilt={decision.tilt_delta_deg:.1f}"
                    )
                elif decision.action_type == "set_zoom" and decision.zoom is not None:
                    self.env.set_zoom(decision.zoom)
                    action_taken = f"set_zoom:{decision.zoom:.2f}x"
                elif decision.action_type == "give_up":
                    steps.append(
                        StepRecord(
                            step_index=step_idx,
                            stage=InspectionStage.COARSE_EXPLORE,
                            pose=self.env.pose,
                            image_path=str(raw_img_path),
                            radar_path=str(radar_path),
                            detections=associated,
                            quality=quality,
                            decision=decision,
                            action_taken="give_up",
                            action_success=False,
                            notes=notes,
                        )
                    )
                    final_reason = f"Policy gave up: {decision.reason}"
                    break

                steps.append(
                    StepRecord(
                        step_index=step_idx,
                        stage=InspectionStage.COARSE_EXPLORE,
                        pose=self.env.pose,
                        image_path=str(raw_img_path),
                        radar_path=str(radar_path),
                        detections=associated,
                        quality=quality,
                        decision=decision,
                        action_taken=action_taken,
                        action_success=action_ok,
                        travel_distance_m=step_dist,
                        path_xy=step_path,
                        notes=notes,
                    )
                )
                continue

            # === Stage B: FINE_ALIGN ===
            fine_steps_used += 1
            if best_det is None or quality is None:
                lost_frames += 1
                consecutive_pass = 0
                action_taken = "target_lost"
                if lost_frames >= max_lost:
                    stage = InspectionStage.COARSE_EXPLORE
                    action_taken = "fallback_to_coarse_explore"
                else:
                    # Widen zoom 1 step to try recovering the part
                    wider = self.env.zoom_config.step_zoom(self.env.pose.zoom, -1)
                    if abs(wider - self.env.pose.zoom) >= 0.05:
                        self.env.set_zoom(wider)
                        action_taken = f"recover_zoom_out:{wider:.2f}x"
                steps.append(
                    StepRecord(
                        step_index=step_idx,
                        stage=InspectionStage.FINE_ALIGN,
                        pose=self.env.pose,
                        image_path=str(raw_img_path),
                        radar_path=str(radar_path),
                        detections=associated,
                        quality=None,
                        action_taken=action_taken,
                        action_success=False,
                        notes=f"Lost target ({lost_frames}/{max_lost})",
                    )
                )
                continue

            lost_frames = 0
            if quality.passed:
                consecutive_pass += 1
            else:
                consecutive_pass = 0

            if consecutive_pass >= consecutive_needed:
                approved, verify_reason = self.policy.verify_final_capture(
                    raw_img_path, self.prior_bundle, scratch_dir
                )
                if approved:
                    status = "success"
                    final_reason = f"Verified capture: {verify_reason}"
                    steps.append(
                        StepRecord(
                            step_index=step_idx,
                            stage=InspectionStage.DONE,
                            pose=self.env.pose,
                            image_path=str(raw_img_path),
                            radar_path=str(radar_path),
                            detections=associated,
                            quality=quality,
                            action_taken="STOP_AND_CAPTURE",
                            action_success=True,
                            notes=final_reason,
                        )
                    )
                    if task.write_back_history and self.prior_loader is not None:
                        self.prior_loader.append_verified_view(
                            site=str(self.config.get("site", "220kv_erfeishan")),
                            equipment_name=task.equipment_name,
                            equipment_type=task.equipment_type,
                            equipment_center_xyz=self.equipment_center_xyz,
                            equipment_bounds_min_xyz=self.equipment_bounds_min_xyz,
                            equipment_bounds_max_xyz=self.equipment_bounds_max_xyz,
                            pose=self.env.pose,
                            part_id=self.prior_bundle.part_id,
                            part_name_zh=self.prior_bundle.part_name_zh,
                            sam31_prompt=best_det.prompt_used or self.prior_bundle.sam31_prompts[0],
                            xyxy=best_det.xyxy,
                            xyz_world=best_det.xyz,
                            quality_score=quality.total_score,
                            image_path=raw_img_path,
                            annotated_preview_path=overlay_img_path,
                        )
                    break
                # VLM rejected false positive -> return to coarse exploration
                consecutive_pass = 0
                stage = InspectionStage.COARSE_EXPLORE
                steps.append(
                    StepRecord(
                        step_index=step_idx,
                        stage=InspectionStage.FINE_ALIGN,
                        pose=self.env.pose,
                        image_path=str(raw_img_path),
                        radar_path=str(radar_path),
                        detections=associated,
                        quality=quality,
                        action_taken="verify_rejected_return_coarse",
                        action_success=False,
                        notes=verify_reason,
                    )
                )
                continue

            if fine_steps_used >= max_fine_steps:
                stage = InspectionStage.COARSE_EXPLORE
                fine_steps_used = 0
                steps.append(
                    StepRecord(
                        step_index=step_idx,
                        stage=InspectionStage.FINE_ALIGN,
                        pose=self.env.pose,
                        image_path=str(raw_img_path),
                        radar_path=str(radar_path),
                        detections=associated,
                        quality=quality,
                        action_taken="fine_budget_exceeded_return_coarse",
                        action_success=False,
                        notes="Could not converge in fine align within budget",
                    )
                )
                continue

            safe_actions = self.env.safe_fine_base_actions()
            cmd = self.servo.plan(
                quality,
                self.prior_bundle.quality_profile,
                self.env.pose,
                rgb.shape[:2],
                self.env.zoom_config,
                self.env.gimbal_limits,
                safe_actions,
            )
            action_ok = True
            fine_dist = 0.0
            fine_path: list[tuple[float, float]] = []
            if cmd.kind == "gimbal":
                self.env.step_gimbal(cmd.pan_delta_deg, cmd.tilt_delta_deg)
                action_taken = f"servo_gimbal:pan={cmd.pan_delta_deg:.1f},tilt={cmd.tilt_delta_deg:.1f}"
            elif cmd.kind == "zoom" and cmd.zoom is not None:
                self.env.set_zoom(cmd.zoom)
                action_taken = f"servo_zoom:{cmd.zoom:.2f}x"
            elif cmd.kind == "base" and cmd.base_action:
                action_ok, _ = self.env.step_fine_base(cmd.base_action)
                fine_dist = self.env.last_move_distance_m
                fine_path = list(self.env.last_move_path_xy)
                action_taken = f"servo_base:{cmd.base_action}"
            else:
                action_taken = "servo_hold"

            steps.append(
                StepRecord(
                    step_index=step_idx,
                    stage=InspectionStage.FINE_ALIGN,
                    pose=self.env.pose,
                    image_path=str(raw_img_path),
                    radar_path=str(radar_path),
                    detections=associated,
                    quality=quality,
                    action_taken=action_taken,
                    action_success=action_ok,
                    travel_distance_m=fine_dist,
                    path_xy=fine_path,
                    notes=cmd.reason,
                )
            )

        result = InspectionResult(
            status=status,
            reason=final_reason,
            equipment_name=task.equipment_name,
            part_id=self.prior_bundle.part_id,
            ablation_mode=task.ablation_mode,
            total_steps=len(steps),
            vlm_calls=self.policy.call_count,
            elapsed_s=round(time.monotonic() - t0, 3),
            final_pose=self.env.pose,
            final_image_path=last_image_path,
            final_quality=last_quality,
            best_fallback_image_path=best_fallback_img,
            best_fallback_quality=best_fallback_quality,
            total_travel_distance_m=self.env.total_travel_distance_m,
            executed_path_xy=list(self.env.executed_path_xy),
            steps=steps,
            memory_snapshots=self.memory.all_snapshots(),
            frontiers=self.memory.frontiers,
        )
        write_json(self.output_dir / "inspection_result.json", result.to_dict())
        return result
