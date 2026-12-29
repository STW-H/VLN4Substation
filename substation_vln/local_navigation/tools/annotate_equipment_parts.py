#!/usr/bin/env python3
"""Interactive 3DGS equipment appearance & inspectable part annotator.

Renders live multi-sector, multi-zoom RGB-D views around a substation equipment in
Habitat-GS. The user draws boxes for:
  - [E] whole equipment appearance
  - [B] inspectable part locations & names

The tool automatically records robot/gimbal/zoom poses, computes each part's station
Z-up 3D coordinates from the rendered 3DGS depth map, and saves priors consumable
directly by `run_local_inspection.py`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from substation_vln.common.config.loader import load_yaml_config, resolve_project_path
from substation_vln.common.utils.io import read_json
from substation_vln.local_navigation.src.env.local_env import (
    HabitatGSZoomAdapter,
    HardSafetyMap,
    LocalInspectionEnv,
)
from substation_vln.local_navigation.src.memory.local_memory import (
    azimuth_from_equipment_deg,
    build_dual_ring_sector_frontiers,
)
from substation_vln.local_navigation.src.perception.rgbd_projector import RGBDProjector
from substation_vln.local_navigation.src.priors.loader import PriorLoader
from substation_vln.local_navigation.src.priors.schemas import (
    AnnotatedPartBox,
    AnnotatedView,
    EquipmentAnnotationDataset,
    suggest_sam31_prompt,
)
from substation_vln.local_navigation.src.types import GimbalLimits, LocalPose, ZoomConfig

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "local_inspection.yaml"


def _load_cjk_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_annotation_preview(
    rgb: np.ndarray,
    equipment_name: str,
    equipment_boxes: Sequence[tuple[int, int, int, int]],
    parts: Sequence[AnnotatedPartBox],
    *,
    draft_box: tuple[int, int, int, int] | None = None,
    draft_mode: str = "part",
    hud_lines: Sequence[str] = (),
) -> np.ndarray:
    """Render equipment appearance boxes (cyan) and part boxes (green) with CJK labels."""
    im = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(im)
    font = _load_cjk_font(18)
    small_font = _load_cjk_font(15)

    for idx, (x1, y1, x2, y2) in enumerate(equipment_boxes):
        draw.rectangle([x1, y1, x2, y2], outline=(0, 220, 255), width=3)
        label = f"设备外观 #{idx + 1}: {equipment_name}"
        draw.rectangle([x1, max(0, y1 - 24), x1 + len(label) * 14 + 12, max(24, y1)], fill=(0, 120, 150))
        draw.text((x1 + 4, max(2, y1 - 22)), label, fill=(255, 255, 255), font=font)

    for idx, part in enumerate(parts):
        x1, y1, x2, y2 = part.xyxy
        draw.rectangle([x1, y1, x2, y2], outline=(40, 235, 90), width=3)
        xyz_tag = f" ({part.xyz_world[2]:.1f}m)" if part.xyz_world is not None else ""
        label = f"部位#{idx + 1} {part.name_zh}{xyz_tag}"
        draw.rectangle([x1, max(0, y1 - 24), x1 + len(label) * 14 + 12, max(24, y1)], fill=(20, 130, 50))
        draw.text((x1 + 4, max(2, y1 - 22)), label, fill=(255, 255, 255), font=font)

    if draft_box is not None:
        x1, y1, x2, y2 = draft_box
        color = (0, 220, 255) if draft_mode == "equipment" else (255, 220, 40)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

    if hud_lines:
        banner_h = 10 + 22 * len(hud_lines)
        draw.rectangle([0, 0, im.width, banner_h], fill=(15, 20, 30))
        for i, line in enumerate(hud_lines):
            draw.text((10, 6 + 22 * i), line, fill=(240, 246, 255), font=small_font)

    return np.asarray(im, dtype=np.uint8)


def save_annotated_view(
    *,
    prior_loader: PriorLoader,
    site: str,
    equipment_name: str,
    equipment_type: str,
    equipment_center_xyz: tuple[float, float, float],
    equipment_bounds_min_xyz: tuple[float, float, float],
    equipment_bounds_max_xyz: tuple[float, float, float],
    rgb: np.ndarray,
    pose: LocalPose,
    equipment_boxes: Sequence[tuple[int, int, int, int]],
    parts: Sequence[AnnotatedPartBox],
) -> tuple[Path, AnnotatedView]:
    """Persist one annotated 3DGS view (raw RGB + preview + updated JSON dataset)."""
    existing = prior_loader.load_dataset(equipment_name)
    views = list(existing.views) if existing is not None else []
    view_id = f"view_{len(views) + 1:03d}"

    img_dir = prior_loader.annotations_dir / "images" / equipment_name
    img_dir.mkdir(parents=True, exist_ok=True)
    raw_path = img_dir / f"{view_id}.png"
    preview_path = img_dir / f"{view_id}_preview.png"

    Image.fromarray(rgb).save(raw_path)
    preview_rgb = draw_annotation_preview(rgb, equipment_name, equipment_boxes, parts)
    Image.fromarray(preview_rgb).save(preview_path)

    az = azimuth_from_equipment_deg(pose.x, pose.y, (equipment_center_xyz[0], equipment_center_xyz[1]))
    dist = math.hypot(pose.x - equipment_center_xyz[0], pose.y - equipment_center_xyz[1])
    new_view = AnnotatedView(
        view_id=view_id,
        image_path=raw_path,
        annotated_preview_path=preview_path,
        pose=pose,
        azimuth_deg=az,
        distance_m=dist,
        equipment_boxes=tuple(equipment_boxes),
        parts=tuple(parts),
        source="user_annotated",
    )
    views.append(new_view)
    dataset = EquipmentAnnotationDataset(
        site=existing.site if existing else site,
        equipment_name=equipment_name,
        equipment_type=existing.equipment_type if existing else equipment_type,
        equipment_center_xyz=existing.equipment_center_xyz if existing else equipment_center_xyz,
        equipment_bounds_min_xyz=existing.equipment_bounds_min_xyz if existing else equipment_bounds_min_xyz,
        equipment_bounds_max_xyz=existing.equipment_bounds_max_xyz if existing else equipment_bounds_max_xyz,
        views=tuple(views),
    )
    json_path = prior_loader.save_dataset(dataset)
    return json_path, new_view


def _normalize_box(p1: tuple[int, int], p2: tuple[int, int]) -> tuple[int, int, int, int]:
    x1, x2 = sorted((int(p1[0]), int(p2[0])))
    y1, y2 = sorted((int(p1[1]), int(p2[1])))
    return (x1, y1, x2, y2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--equipment", required=True, help="Equipment name, e.g. 1#zhubian or 1#duanluqi_1")
    parser.add_argument("--ring", choices=("near", "mid"), default="mid")
    parser.add_argument("--height-fraction", type=float, default=0.5, help="Initial gimbal look-at height fraction [0, 1]")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override annotations directory")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    paths = cfg["paths"]
    cam_cfg = cfg["camera"]
    f_cfg = cfg["frontiers"]
    p_cfg = cfg["rgbd_projector"]

    eq_list = read_json(resolve_project_path(paths["equipment_geometry"]))
    eq_entry = next((e for e in eq_list if e["equipment_name"] == args.equipment), None)
    if eq_entry is None:
        names = [e["equipment_name"] for e in eq_list]
        raise SystemExit(f"未找到设备 {args.equipment!r}，可选设备：{names}")

    eq_center_xyz = tuple(float(v) for v in eq_entry["center_xyz"])
    eq_bmin = tuple(float(v) for v in eq_entry["robust_bounds_min_xyz"])
    eq_bmax = tuple(float(v) for v in eq_entry["robust_bounds_max_xyz"])
    eq_radius = 0.5 * math.hypot(eq_bmax[0] - eq_bmin[0], eq_bmax[1] - eq_bmin[1])

    zoom_cfg = ZoomConfig(
        base_hfov_deg=float(cam_cfg["base_hfov_deg"]),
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
    safety_map = HardSafetyMap.from_files(
        resolve_project_path(paths["planning_map"]),
        resolve_project_path(paths["planning_metadata"]),
        cfg["robot"],
    )
    h_lo = max(0.0, args.height_fraction - 0.1)
    h_hi = min(1.0, args.height_fraction + 0.1)
    frontiers = build_dual_ring_sector_frontiers(
        safety_map,
        equipment_center_xy=(eq_center_xyz[0], eq_center_xyz[1]),
        equipment_bounds_min_xyz=eq_bmin,
        equipment_bounds_max_xyz=eq_bmax,
        sector_count=int(f_cfg["sector_count"]),
        near_ring_m=tuple(f_cfg["near_ring_m"]),
        mid_ring_m=tuple(f_cfg["mid_ring_m"]),
        preferred_ring=args.ring,
        target_height_fraction_range=(h_lo, h_hi),
        camera_height_m=float(cam_cfg["height_m"]),
        gimbal_limits=gimbal_limits,
        default_zoom=zoom_cfg.default_zoom,
        candidate_stride_cells=int(f_cfg["candidate_stride_cells"]),
        min_obstacle_clearance_m=float(f_cfg["min_obstacle_clearance_m"]),
    )
    if not frontiers:
        raise SystemExit(f"设备 {args.equipment} 周围未找到安全可停靠扇区机位")

    prior_loader = PriorLoader(args.output_dir or resolve_project_path(paths["annotations_dir"]))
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

    renderer = HabitatGSZoomAdapter(
        resolve_project_path(paths["gaussian"]),
        resolve_project_path(paths["registration_json"]),
        resolve_project_path(paths["gaussian_stage_link"]),
        width=int(cam_cfg["width"]),
        height=int(cam_cfg["height"]),
        zoom_config=zoom_cfg,
        enable_depth=bool(cam_cfg.get("enable_depth", True)),
        gpu_device_id=int(cam_cfg.get("renderer_gpu_id", 0)),
    )
    env = LocalInspectionEnv(
        safety_map,
        renderer,
        equipment_center_xy=(eq_center_xyz[0], eq_center_xyz[1]),
        equipment_radius_m=eq_radius,
        start_pose=frontiers[0].pose,
        camera_height_m=float(cam_cfg["height_m"]),
        gimbal_limits=gimbal_limits,
        zoom_config=zoom_cfg,
    )

    print(
        "\n=== 3DGS 设备与部位交互标注工具 ===\n"
        f"目标设备：{args.equipment} ({eq_entry['equipment_type']}) | 可选扇区：{len(frontiers)} 个\n"
        "操作键：\n"
        "  N / P        : 切换下一个 / 上一个环设备扇区机位\n"
        "  W/S/A/D      : 机器狗前/后/左/右安全微移   U / O : 机身左/右转\n"
        "  J/L/I/K      : 云台左/右/上/下转动\n"
        "  + / - / 滚轮 : 连续光学变焦（0.5x–5.0x）   1/2/3/4 : 快捷 0.5x/1.0x/2.5x/5.0x\n"
        "  E            : 切换为【框选整机外观】模式（青框）\n"
        "  B            : 切换为【框选巡视部位】模式（绿框，拖拽后在终端输入部位名称）\n"
        "  Z / C        : 撤销上一个框 / 清空当前视角未保存标注\n"
        "  Enter / Space: 保存当前视角图片与标注到 JSON\n"
        "  Esc          : 退出\n"
    )

    state = {
        "frontier_idx": 0,
        "mode": "part",  # "equipment" | "part"
        "eq_boxes": [],  # list[tuple[int, int, int, int]]
        "parts": [],  # list[AnnotatedPartBox]
        "history_stack": [],  # list["equipment" | "part"]
        "dragging": False,
        "start_pt": None,
        "draft_box": None,
        "need_render": True,
        "rgb": None,
        "depth_m": None,
        "saved_count": len(prior_loader.load_dataset(args.equipment).views)
        if prior_loader.load_dataset(args.equipment) is not None
        else 0,
    }

    win_name = f"3DGS Part Annotator - {args.equipment}"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720)

    def on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_MOUSEWHEEL:
            if flags > 0:
                env.scale_zoom(1.12)
            else:
                env.scale_zoom(1.0 / 1.12)
            state["need_render"] = True
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
            state["start_pt"] = (x, y)
            state["draft_box"] = (x, y, x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            state["draft_box"] = _normalize_box(state["start_pt"], (x, y))
        elif event == cv2.EVENT_LBUTTONUP and state["dragging"]:
            state["dragging"] = False
            box = _normalize_box(state["start_pt"], (x, y))
            state["draft_box"] = None
            if (box[2] - box[0]) < 8 or (box[3] - box[1]) < 8:
                return
            if state["mode"] == "equipment":
                state["eq_boxes"].append(box)
                state["history_stack"].append("equipment")
                print(f"  + 添加整机外观框 {box}")
            else:
                name_zh = input("\n请输入该巡视部位名称（例如 油位计，直接回车取消）：").strip()
                if not name_zh:
                    print("  已取消该框。")
                    return
                default_prompt = suggest_sam31_prompt(name_zh)
                prompt_in = input(f"  SAM 3.1 英文提示词 [回车默认: {default_prompt}]: ").strip()
                sam_prompt = prompt_in or default_prompt
                desc = input("  可选位置/外观备注 [直接回车跳过]: ").strip()
                xyz, src = projector.project_bbox(
                    box,
                    state["rgb"].shape[:2],
                    state["depth_m"],
                    env.pose,
                    float(cam_cfg["height_m"]),
                    zoom_cfg,
                )
                part = AnnotatedPartBox(
                    part_id=name_zh,
                    name_zh=name_zh,
                    sam31_prompt=sam_prompt,
                    xyxy=box,
                    xyz_world=xyz,
                    description=desc,
                    quality_score=0.9,
                )
                state["parts"].append(part)
                state["history_stack"].append("part")
                print(f"  + 添加部位 [{name_zh}] prompt={sam_prompt!r} 3D={xyz} ({src})")

    cv2.setMouseCallback(win_name, on_mouse)

    try:
        while True:
            if state["need_render"]:
                rgb, depth_m = env.render_current_rgbd()
                state["rgb"] = rgb
                state["depth_m"] = depth_m
                state["need_render"] = False

            mode_zh = "框选【整机外观】(青)" if state["mode"] == "equipment" else "框选【巡视部位】(绿)"
            hud = [
                f"设备:{args.equipment} | 扇区:{frontiers[state['frontier_idx']].frontier_id} "
                f"| 位姿: yaw={env.pose.yaw_deg:.0f} pan={env.pose.pan_deg:.0f} tilt={env.pose.tilt_deg:.0f} zoom={env.pose.zoom:.2f}x",
                f"当前模式:{mode_zh} | 当前框: 整机={len(state['eq_boxes'])} 部位={len(state['parts'])} | 已保存视角={state['saved_count']} | [E]整机 [B]部位 [Enter]保存 [N/P]切扇区 [+/-或滚轮]连续变焦 [Esc]退出",
            ]
            canvas_rgb = draw_annotation_preview(
                state["rgb"],
                args.equipment,
                state["eq_boxes"],
                state["parts"],
                draft_box=state["draft_box"],
                draft_mode=state["mode"],
                hud_lines=hud,
            )
            cv2.imshow(win_name, cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(30) & 0xFF
            if key == 255:
                continue
            if key == 27:  # Esc
                break
            if key in (ord("e"), ord("E")):
                state["mode"] = "equipment"
            elif key in (ord("b"), ord("B")):
                state["mode"] = "part"
            elif key in (ord("n"), ord("N")):
                state["frontier_idx"] = (state["frontier_idx"] + 1) % len(frontiers)
                ok, _ = env.move_to_pose(frontiers[state["frontier_idx"]].pose)
                if not ok:
                    env.pose = frontiers[state["frontier_idx"]].pose
                state["eq_boxes"].clear()
                state["parts"].clear()
                state["history_stack"].clear()
                state["need_render"] = True
            elif key in (ord("p"), ord("P")):
                state["frontier_idx"] = (state["frontier_idx"] - 1) % len(frontiers)
                ok, _ = env.move_to_pose(frontiers[state["frontier_idx"]].pose)
                if not ok:
                    env.pose = frontiers[state["frontier_idx"]].pose
                state["eq_boxes"].clear()
                state["parts"].clear()
                state["history_stack"].clear()
                state["need_render"] = True
            elif key in (ord("w"), ord("W")):
                ok, _ = env.step_fine_base("move_forward")
                state["need_render"] = ok
            elif key in (ord("s"), ord("S")):
                ok, _ = env.step_fine_base("move_backward")
                state["need_render"] = ok
            elif key in (ord("a"), ord("A")):
                ok, _ = env.step_fine_base("move_left")
                state["need_render"] = ok
            elif key in (ord("d"), ord("D")):
                ok, _ = env.step_fine_base("move_right")
                state["need_render"] = ok
            elif key in (ord("u"), ord("U")):
                ok, _ = env.step_fine_base("turn_left")
                state["need_render"] = ok
            elif key in (ord("o"), ord("O")):
                ok, _ = env.step_fine_base("turn_right")
                state["need_render"] = ok
            elif key in (ord("j"), ord("J")):
                env.step_gimbal(pan_delta_deg=10.0)
                state["need_render"] = True
            elif key in (ord("l"), ord("L")):
                env.step_gimbal(pan_delta_deg=-10.0)
                state["need_render"] = True
            elif key in (ord("i"), ord("I")):
                env.step_gimbal(tilt_delta_deg=8.0)
                state["need_render"] = True
            elif key in (ord("k"), ord("K")):
                env.step_gimbal(tilt_delta_deg=-8.0)
                state["need_render"] = True
            elif key in (ord("+"), ord("=")):
                env.scale_zoom(zoom_cfg.step_factor)
                state["need_render"] = True
            elif key in (ord("-"), ord("_")):
                env.scale_zoom(1.0 / zoom_cfg.step_factor)
                state["need_render"] = True
            elif key == ord("0"):
                env.set_zoom(1.0)
                state["need_render"] = True
            elif key == ord("1"):
                env.set_zoom(0.5)
                state["need_render"] = True
            elif key == ord("2"):
                env.set_zoom(1.0)
                state["need_render"] = True
            elif key == ord("3"):
                env.set_zoom(2.5)
                state["need_render"] = True
            elif key == ord("4"):
                env.set_zoom(5.0)
                state["need_render"] = True
            elif key in (ord("z"), ord("Z")) and state["history_stack"]:
                last = state["history_stack"].pop()
                if last == "equipment" and state["eq_boxes"]:
                    state["eq_boxes"].pop()
                elif last == "part" and state["parts"]:
                    state["parts"].pop()
            elif key in (ord("c"), ord("C")):
                state["eq_boxes"].clear()
                state["parts"].clear()
                state["history_stack"].clear()
            elif key in (13, 10, 32):  # Enter or Space -> save view
                if not state["eq_boxes"] and not state["parts"]:
                    print("当前视角还没有画任何框，跳过保存。")
                    continue
                json_path, saved_view = save_annotated_view(
                    prior_loader=prior_loader,
                    site=str(cfg["site"]),
                    equipment_name=args.equipment,
                    equipment_type=str(eq_entry["equipment_type"]),
                    equipment_center_xyz=eq_center_xyz,
                    equipment_bounds_min_xyz=eq_bmin,
                    equipment_bounds_max_xyz=eq_bmax,
                    rgb=state["rgb"],
                    pose=env.pose,
                    equipment_boxes=state["eq_boxes"],
                    parts=state["parts"],
                )
                state["saved_count"] += 1
                print(
                    f"已保存视角 {saved_view.view_id}（整机框={len(saved_view.equipment_boxes)}, "
                    f"部位={len(saved_view.parts)}） -> {json_path}"
                )
    finally:
        cv2.destroyAllWindows()
        renderer.close()


if __name__ == "__main__":
    main()
