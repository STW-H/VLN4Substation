#!/usr/bin/env python3
"""Run local prior-augmented 3D-Mem part inspection with optical zoom and RGB-D."""

from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from substation_vln.common.config.loader import load_tool_config, resolve_project_path
from substation_vln.common.config.paths import CONFIGS_DIR
from substation_vln.common.models.sam31 import SAM31
from substation_vln.common.utils.io import read_json
from substation_vln.local_navigation.src.agent.controller import (
    LocalInspectionController,
    SAM31PartDetector,
)
from substation_vln.local_navigation.src.agent.qwen_policy import QwenLocalPolicy
from substation_vln.local_navigation.src.env.local_env import (
    HabitatGSZoomAdapter,
    HardSafetyMap,
    LocalInspectionEnv,
)
from substation_vln.local_navigation.src.handoff import (
    latest_stage1_route,
    load_stage1_handoff,
)
from substation_vln.local_navigation.src.memory.local_memory import (
    Local3DMem,
    build_dual_ring_sector_frontiers,
)
from substation_vln.local_navigation.src.perception.quality import ZoomVisualServo
from substation_vln.local_navigation.src.perception.rgbd_projector import RGBDProjector
from substation_vln.local_navigation.src.priors.loader import PriorLoader
from substation_vln.local_navigation.src.priors.schemas import QualityProfile
from substation_vln.local_navigation.src.types import (
    GimbalLimits,
    LocalInspectionTask,
    LocalPose,
    ZoomConfig,
)

DEFAULT_CONFIG = CONFIGS_DIR / "local_navigation.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--route-json",
        type=Path,
        default=None,
        help="Stage 1 planned route JSON to hand off terminal robot/gimbal pose and equipment automatically",
    )
    parser.add_argument(
        "--latest-route",
        action="store_true",
        help="Automatically load the newest Stage 1 natural_language_route_*.json for two-stage handoff",
    )
    parser.add_argument("--equipment", default=None, help="Equipment name (optional when --route-json/--latest-route is used)")
    parser.add_argument("--part", default=None, help="Target part name, e.g. 油位计")
    parser.add_argument(
        "--start-pose",
        nargs="+",
        type=float,
        default=None,
        help="Optional start pose: x y yaw_deg [pan_deg tilt_deg]. Defaults to first safe frontier.",
    )
    parser.add_argument("--start-sector", default=None, help="Optional starting frontier ID, e.g. F0")
    parser.add_argument(
        "--ablation",
        choices=("online_only", "annotation_only", "full_prior"),
        default=None,
    )
    parser.add_argument("--block-sector", nargs="*", default=(), help="Simulate blocked sectors, e.g. F0 F1")
    parser.add_argument("--no-initial-scan", action="store_true", help="Disable arrival 3-tilt vertical scan")
    parser.add_argument("--write-back-history", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_tool_config(args.config)
    paths = cfg["paths"]
    cam_cfg = cfg["camera"]
    f_cfg = cfg["frontiers"]
    p_cfg = cfg["rgbd_projector"]
    m_cfg = cfg["memory"]
    q_cfg = cfg["quality"]
    s_cfg = cfg["servo"]
    qwen_cfg = cfg["qwen"]
    ctrl_cfg = cfg["controller"]

    ablation_mode = args.ablation or str(ctrl_cfg.get("ablation_mode", "full_prior"))

    handoff = None
    if args.route_json is not None or args.latest_route:
        route_path = (
            args.route_json
            if args.route_json is not None
            else latest_stage1_route(resolve_project_path(paths["natural_language_route_dir"]))
        )
        handoff = load_stage1_handoff(route_path, default_zoom=float(cam_cfg["default_zoom"]))
        print(
            f"[Stage1->Stage2 Handoff] route={handoff.route_path.name} "
            f"equipment={handoff.equipment_name} pose={handoff.start_pose.to_dict()}"
        )

    equipment_name = args.equipment or (handoff.equipment_name if handoff else None)
    if not equipment_name:
        parser.error("请指定 --equipment，或传入 --route-json / --latest-route 从第一阶段路线自动读取设备")
    part_query = args.part or (handoff.target_part_hint if handoff else None)
    if not part_query:
        parser.error("请指定 --part 目标巡视部位名称（例如 --part 油位计）")

    eq_list = read_json(resolve_project_path(paths["equipment_geometry"]))
    eq_entry = next((e for e in eq_list if e["equipment_name"] == equipment_name), None)
    if eq_entry is None:
        raise SystemExit(f"Equipment {equipment_name!r} not found in equipment_geometry.json")

    eq_center_xyz = tuple(float(v) for v in eq_entry["center_xyz"])
    eq_bmin = tuple(float(v) for v in eq_entry["robust_bounds_min_xyz"])
    eq_bmax = tuple(float(v) for v in eq_entry["robust_bounds_max_xyz"])
    eq_bbox_xy = (eq_bmin[0], eq_bmin[1], eq_bmax[0], eq_bmax[1])
    eq_radius = 0.5 * math.hypot(eq_bmax[0] - eq_bmin[0], eq_bmax[1] - eq_bmin[1])

    zoom_cfg = ZoomConfig(
        base_hfov_deg=float(cam_cfg.get("hfov_deg", 90.0)),
        min_zoom=float(cam_cfg["min_zoom"]),
        max_zoom=float(cam_cfg["max_zoom"]),
        default_zoom=float(cam_cfg["default_zoom"]),
        step_factor=float(cam_cfg.get("zoom_step_factor", 1.25)),
    )
    gimbal_limits = GimbalLimits(
        pan_min_deg=cam_cfg["pan_min_deg"],
        pan_max_deg=cam_cfg["pan_max_deg"],
        tilt_min_deg=cam_cfg["tilt_min_deg"],
        tilt_max_deg=cam_cfg["tilt_max_deg"],
    )

    prior_loader = PriorLoader(resolve_project_path(paths["annotations_dir"]))
    default_qp = QualityProfile(
        area_ratio_min=float(q_cfg["default_area_ratio_min"]),
        area_ratio_opt=float(q_cfg["default_area_ratio_opt"]),
        area_ratio_max=float(q_cfg["default_area_ratio_max"]),
        edge_margin_px=int(q_cfg["default_edge_margin_px"]),
    )
    prior_bundle = prior_loader.retrieve(
        equipment_name,
        str(eq_entry["equipment_type"]),
        part_query,
        ablation_mode=ablation_mode,
        equipment_bounds_min_xyz=eq_bmin,
        equipment_bounds_max_xyz=eq_bmax,
        default_quality=default_qp,
    )

    if args.no_initial_scan:
        cfg.setdefault("initial_scan", {})["enabled"] = False
    default_mid_tilt = float((cfg.get("initial_scan", {}).get("elevation_tilts_deg") or {}).get("mid", 32.0))

    safety_map = HardSafetyMap.from_files(
        resolve_project_path(paths["planning_map"]),
        resolve_project_path(paths["planning_metadata"]),
        cfg["robot"],
    )
    frontiers = build_dual_ring_sector_frontiers(
        safety_map,
        equipment_center_xy=(eq_center_xyz[0], eq_center_xyz[1]),
        equipment_bounds_min_xyz=eq_bmin,
        equipment_bounds_max_xyz=eq_bmax,
        sector_count=int(f_cfg["sector_count"]),
        near_ring_m=tuple(f_cfg["near_ring_m"]),
        mid_ring_m=tuple(f_cfg["mid_ring_m"]),
        preferred_ring=prior_bundle.preferred_ring,
        target_xyz=prior_bundle.expected_xyz,
        default_tilt_deg=default_mid_tilt,
        camera_height_m=float(cam_cfg["height_m"]),
        gimbal_limits=gimbal_limits,
        default_zoom=zoom_cfg.default_zoom,
        candidate_stride_cells=int(f_cfg["candidate_stride_cells"]),
        min_obstacle_clearance_m=float(f_cfg["min_obstacle_clearance_m"]),
        blocked_sectors=args.block_sector,
    )
    if not frontiers and args.start_pose is None and handoff is None:
        raise SystemExit(f"No safe sector frontiers found around {equipment_name}")

    if args.start_pose is not None:
        if len(args.start_pose) not in (3, 5):
            parser.error("--start-pose expects 3 (x y yaw) or 5 (x y yaw pan tilt) floats")
        start_pose = LocalPose(
            x=args.start_pose[0],
            y=args.start_pose[1],
            yaw_deg=args.start_pose[2],
            pan_deg=args.start_pose[3] if len(args.start_pose) == 5 else 0.0,
            tilt_deg=args.start_pose[4] if len(args.start_pose) == 5 else 25.0,
            zoom=zoom_cfg.default_zoom,
        )
    elif args.start_sector is not None:
        match = next((f for f in frontiers if f.frontier_id.upper() == args.start_sector.upper()), None)
        if match is None:
            raise SystemExit(f"Start sector {args.start_sector!r} not available among {[f.frontier_id for f in frontiers]}")
        start_pose = match.pose
    elif handoff is not None:
        start_pose = handoff.start_pose
    else:
        start_pose = frontiers[0].pose

    task = LocalInspectionTask(
        equipment_name=equipment_name,
        equipment_type=str(eq_entry["equipment_type"]),
        part_query=part_query,
        start_pose=start_pose,
        ablation_mode=ablation_mode,
        blocked_sectors=tuple(args.block_sector),
        write_back_history=bool(args.write_back_history or ctrl_cfg.get("write_back_history", False)),
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or (
        resolve_project_path(paths["runs_output_dir"])
        / f"{equipment_name}_{prior_bundle.part_id}_{ablation_mode}_{stamp}"
    )

    sam_cfg = cfg["sam31"]

    renderer = HabitatGSZoomAdapter(
        resolve_project_path(paths["gaussian"]),
        resolve_project_path(paths["registration_json"]),
        resolve_project_path(paths["gaussian_stage_link"]),
        width=int(cam_cfg["width"]),
        height=int(cam_cfg["height"]),
        zoom_config=zoom_cfg,
        enable_depth=bool(cam_cfg.get("enable_depth", True)),
        gpu_device_id=int(cam_cfg.get("gpu_device_id", 0)),
    )
    try:
        env = LocalInspectionEnv(
            safety_map,
            renderer,
            equipment_center_xy=(eq_center_xyz[0], eq_center_xyz[1]),
            equipment_radius_m=eq_radius,
            start_pose=start_pose,
            camera_height_m=float(cam_cfg["height_m"]),
            gimbal_limits=gimbal_limits,
            zoom_config=zoom_cfg,
            local_radius_margin_m=float(cfg["local_env"]["local_radius_margin_m"]),
            fine_step_forward_m=float(cfg["local_env"]["fine_step_forward_m"]),
            fine_step_lateral_m=float(cfg["local_env"]["fine_step_lateral_m"]),
            fine_turn_deg=float(cfg["local_env"]["fine_turn_deg"]),
            path_step_check_m=float(cfg["local_env"]["path_step_check_m"]),
        )
        projector = RGBDProjector(
            eq_bmin,
            eq_bmax,
            equipment_xy_margin_m=float(p_cfg["equipment_xy_margin_m"]),
            equipment_z_margin_m=float(p_cfg["equipment_z_margin_m"]),
            mask_erode_px=int(p_cfg["mask_erode_px"]),
            min_valid_depth_m=float(p_cfg["min_valid_depth_m"]),
            max_valid_depth_m=float(p_cfg["max_valid_depth_m"]),
            min_valid_pixels=int(p_cfg["min_valid_pixels"]),
        )
        detector = SAM31PartDetector(
            SAM31(sam_cfg),
            projector,
            camera_height_m=float(cam_cfg["height_m"]),
            zoom_config=zoom_cfg,
            max_context_parts_per_step=int(ctrl_cfg.get("max_context_parts_per_step", 3)),
        )
        memory = Local3DMem(
            (eq_center_xyz[0], eq_center_xyz[1]),
            frontiers,
            part_assoc_distance_m=float(m_cfg["part_assoc_distance_m"]),
            landmark_assoc_distance_m=float(m_cfg["landmark_assoc_distance_m"]),
            duplicate_xy_jitter_m=float(m_cfg["duplicate_xy_jitter_m"]),
            three_d_mem_config=args.config,
            random_seed=int(m_cfg["random_seed"]),
        )
        memory.add_prior_snapshots(prior_bundle.prior_snapshots)

        policy = QwenLocalPolicy(
            port=int(qwen_cfg["port"]),
            max_images=int(qwen_cfg["max_images"]),
            prompt_image_max_width=int(qwen_cfg["prompt_image_max_width"]),
            max_tokens=int(qwen_cfg["max_tokens"]),
            timeout_s=float(qwen_cfg["timeout_s"]),
            retry_on_parse_error=int(qwen_cfg["retry_on_parse_error"]),
        )
        servo = ZoomVisualServo(
            center_angle_tolerance_deg=float(s_cfg["center_angle_tolerance_deg"]),
            max_pan_step_deg=float(s_cfg["max_pan_step_deg"]),
            max_tilt_step_deg=float(s_cfg["max_tilt_step_deg"]),
        )
        controller = LocalInspectionController(
            env=env,
            detector=detector,
            memory=memory,
            policy=policy,
            servo=servo,
            prior_bundle=prior_bundle,
            equipment_bbox_xy=eq_bbox_xy,
            equipment_bounds_min_xyz=eq_bmin,
            equipment_bounds_max_xyz=eq_bmax,
            equipment_center_xyz=eq_center_xyz,
            output_dir=out_dir,
            config=cfg,
            prior_loader=prior_loader,
        )
        result = controller.run(task)
        print(
            f"[{result.status.upper()}] {result.equipment_name}/{result.part_id} "
            f"steps={result.total_steps} travel={result.total_travel_distance_m:.2f}m "
            f"vlm_calls={result.vlm_calls} elapsed={result.elapsed_s:.1f}s "
            f"reason={result.reason}\nOutput: {out_dir}"
        )
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
