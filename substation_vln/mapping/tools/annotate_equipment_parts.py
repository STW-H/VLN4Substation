#!/usr/bin/env python3
"""Interactive 3DGS equipment appearance & inspectable part annotator.

Renders live multi-sector, multi-zoom RGB-D views around a substation equipment in
Habitat-GS. The user draws boxes for:
  - [F] whole equipment appearance
  - [B] inspectable part locations & names

The tool automatically records robot/gimbal/zoom poses, computes each part's station
Z-up 3D coordinates from the rendered 3DGS depth map, and saves priors consumable
directly by `run_local_inspection.py`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
import re
import select
import sys
from typing import Sequence

try:
    import termios
except ImportError:  # pragma: no cover - non-POSIX fallback
    termios = None

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from substation_vln.common.config.loader import load_tool_config, resolve_project_path
from substation_vln.common.config.paths import CONFIGS_DIR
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

DEFAULT_CONFIG = CONFIGS_DIR / "local_navigation.yaml"


def _load_cjk_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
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


def draw_camera_pose_hud(
    im: Image.Image,
    pose: LocalPose,
    zoom_config: ZoomConfig | None = None,
    *,
    gimbal_limits: GimbalLimits | None = None,
    show_pitch_bar: bool = True,
) -> Image.Image:
    """Overlay crisp Camera Yaw, Camera Pitch (Tilt), and Zoom info directly onto a 3DGS render."""
    z_cfg = zoom_config or ZoomConfig()
    limits = gimbal_limits or GimbalLimits()
    hfov_deg = z_cfg.hfov_for(pose.zoom)

    rgba = im.convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    title_font = _load_cjk_font(20)
    sub_font = _load_cjk_font(16)

    # Top-right semi-transparent telemetry box (always below top banner if present)
    box_w, box_h = 330, 108
    x2 = rgba.width - 14
    x1 = max(14, x2 - box_w)
    y1 = 62
    y2 = y1 + box_h
    draw.rounded_rectangle([x1, y1, x2, y2], radius=8, fill=(12, 18, 28, 195), outline=(80, 195, 255, 220), width=2)

    draw.text(
        (x1 + 12, y1 + 8),
        f"相机航向(机身系): {pose.pan_deg:+.1f}°",
        fill=(110, 235, 255, 255),
        font=title_font,
    )
    draw.text(
        (x1 + 12, y1 + 36),
        f"相机俯仰(机身系): {pose.tilt_deg:+.1f}°",
        fill=(130, 255, 165, 255),
        font=title_font,
    )
    draw.text(
        (x1 + 12, y1 + 66),
        f"机身全局Yaw: {pose.yaw_deg:+.1f}°",
        fill=(220, 228, 240, 240),
        font=sub_font,
    )
    draw.text(
        (x1 + 12, y1 + 86),
        f"变焦:{pose.zoom:.2f}x (HFOV {hfov_deg:.1f}°)",
        fill=(255, 220, 120, 255),
        font=sub_font,
    )

    # Right-edge vertical pitch bar
    if show_pitch_bar and rgba.height >= 300:
        bar_x = rgba.width - 26
        bar_top = y2 + 24
        bar_bot = min(rgba.height - 36, bar_top + 220)
        if bar_bot - bar_top >= 80:
            draw.line([(bar_x, bar_top), (bar_x, bar_bot)], fill=(180, 200, 220, 180), width=3)
            # Zero-horizon tick
            span = max(limits.tilt_max_deg - limits.tilt_min_deg, 1.0)
            zero_frac = (0.0 - limits.tilt_min_deg) / span
            zero_y = int(round(bar_bot - zero_frac * (bar_bot - bar_top)))
            draw.line([(bar_x - 8, zero_y), (bar_x + 8, zero_y)], fill=(255, 255, 255, 200), width=2)
            # Current pitch marker
            cur_frac = max(0.0, min(1.0, (pose.camera_pitch_deg - limits.tilt_min_deg) / span))
            cur_y = int(round(bar_bot - cur_frac * (bar_bot - bar_top)))
            draw.polygon(
                [(bar_x - 12, cur_y), (bar_x - 2, cur_y - 6), (bar_x - 2, cur_y + 6)],
                fill=(130, 255, 165, 255),
            )
            draw.text((bar_x - 44, bar_top - 18), f"{limits.tilt_max_deg:+.0f}°", fill=(210, 220, 235, 220), font=sub_font)
            draw.text((bar_x - 44, bar_bot + 4), f"{limits.tilt_min_deg:+.0f}°", fill=(210, 220, 235, 220), font=sub_font)

    return Image.alpha_composite(rgba, overlay).convert("RGB")


def compute_action_buttons(width: int, height: int) -> list[tuple[str, str, tuple[int, int, int, int]]]:
    """Return clickable bottom-right HUD buttons: (action_id, label, (x1, y1, x2, y2))."""
    specs = [
        ("clear", "清空(C)", 96),
        ("undo", "撤销(Z)", 96),
        ("rename", "命名当前框(R)", 148),
        ("save", "保存视角(Enter)", 168),
    ]
    y2 = height - 14
    y1 = max(0, y2 - 36)
    gap = 10
    cur_x2 = width - 16
    buttons: list[tuple[str, str, tuple[int, int, int, int]]] = []
    for action_id, label, btn_w in specs:
        x1 = max(8, cur_x2 - btn_w)
        buttons.append((action_id, label, (x1, y1, cur_x2, y2)))
        cur_x2 = x1 - gap
    buttons.reverse()
    return buttons


def hit_test_action_button(x: int, y: int, width: int, height: int) -> str | None:
    """Return the clicked action button id if (x, y) lies inside a bottom-right button."""
    for action_id, _, (x1, y1, x2, y2) in compute_action_buttons(width, height):
        if x1 <= x <= x2 and y1 <= y <= y2:
            return action_id
    return None


def next_view_id(
    existing_views: Sequence[AnnotatedView],
    img_dir: Path | None = None,
    prefix: str = "view",
) -> str:
    """Return the next monotonically increasing view_id without ever overwriting prior views."""
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    max_num = 0
    for view in existing_views:
        m = pattern.match(view.view_id)
        if m:
            max_num = max(max_num, int(m.group(1)))
    if img_dir is not None and img_dir.is_dir():
        img_pat = re.compile(rf"^{re.escape(prefix)}_(\d+)(?:_preview)?\.png$")
        for p in img_dir.iterdir():
            m = img_pat.match(p.name)
            if m:
                max_num = max(max_num, int(m.group(1)))
    return f"{prefix}_{max_num + 1:03d}"


def draw_annotation_preview(
    rgb: np.ndarray,
    equipment_name: str,
    equipment_boxes: Sequence[tuple[int, int, int, int]],
    parts: Sequence[AnnotatedPartBox],
    *,
    unnamed_part_boxes: Sequence[tuple[int, int, int, int]] = (),
    pose: LocalPose | None = None,
    zoom_config: ZoomConfig | None = None,
    gimbal_limits: GimbalLimits | None = None,
    draft_box: tuple[int, int, int, int] | None = None,
    draft_mode: str = "part",
    cursor_xy: tuple[int, int] | None = None,
    anchor_xy: tuple[int, int] | None = None,
    hud_lines: Sequence[str] = (),
    status_msg: str | None = None,
    show_buttons: bool = False,
) -> np.ndarray:
    """Render equipment appearance boxes (cyan), part boxes (green), and camera yaw/pitch HUD."""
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

    for idx, (x1, y1, x2, y2) in enumerate(unnamed_part_boxes):
        draw.rectangle([x1, y1, x2, y2], outline=(80, 255, 120), width=3)
        label = f"待命名部位 #{idx + 1}"
        draw.rectangle([x1, max(0, y1 - 24), x1 + len(label) * 14 + 12, max(24, y1)], fill=(35, 145, 70))
        draw.text((x1 + 4, max(2, y1 - 22)), label, fill=(255, 255, 255), font=font)

    if draft_box is not None:
        x1, y1, x2, y2 = draft_box
        color = (0, 220, 255) if draft_mode == "equipment" else (60, 245, 110)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

    if anchor_xy is not None:
        ax, ay = anchor_xy
        dot_color = (0, 220, 255) if draft_mode == "equipment" else (60, 245, 110)
        draw.ellipse([ax - 5, ay - 5, ax + 5, ay + 5], fill=dot_color, outline=(255, 255, 255), width=1)

    if cursor_xy is not None:
        cx, cy = cursor_xy
        guide_color = (0, 220, 255) if draft_mode == "equipment" else (80, 245, 125)
        draw.line([(cx, 0), (cx, im.height)], fill=guide_color, width=1)
        draw.line([(0, cy), (im.width, cy)], fill=guide_color, width=1)

    if hud_lines:
        banner_h = 10 + 22 * len(hud_lines)
        draw.rectangle([0, 0, im.width, banner_h], fill=(15, 20, 30))
        for i, line in enumerate(hud_lines):
            draw.text((10, 6 + 22 * i), line, fill=(240, 246, 255), font=small_font)

    if status_msg:
        max_pill_right = im.width - 14
        if show_buttons and im.width >= 600 and im.height >= 200:
            buttons = compute_action_buttons(im.width, im.height)
            if buttons:
                max_pill_right = min(max_pill_right, buttons[0][2][0] - 12)
        avail_w = max(160, max_pill_right - 14)
        pill_w = min(avail_w, max(220, len(status_msg) * 16 + 28))
        y2 = im.height - 14
        y1 = max(0, y2 - 34)
        draw.rectangle([14, y1, 14 + pill_w, y2], fill=(18, 86, 46), outline=(100, 235, 145), width=2)
        draw.text((24, y1 + 7), status_msg, fill=(245, 255, 248), font=small_font)

    if show_buttons and im.width >= 600 and im.height >= 200:
        has_boxes = bool(equipment_boxes or parts or unnamed_part_boxes)
        for action_id, label, (bx1, by1, bx2, by2) in compute_action_buttons(im.width, im.height):
            if action_id == "save":
                fill = (24, 138, 66) if has_boxes else (55, 65, 78)
                outline = (115, 255, 160) if has_boxes else (120, 132, 146)
            elif action_id == "rename":
                fill = (28, 92, 152)
                outline = (115, 200, 255)
            else:
                fill = (45, 54, 68)
                outline = (165, 178, 196)
            draw.rectangle([bx1, by1, bx2, by2], fill=fill, outline=outline, width=2)
            draw.text((bx1 + 10, by1 + 8), label, fill=(248, 252, 255), font=small_font)

    if pose is not None:
        im = draw_camera_pose_hud(
            im,
            pose,
            zoom_config=zoom_config,
            gimbal_limits=gimbal_limits,
            show_pitch_bar=bool(hud_lines),
        )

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
    img_dir = prior_loader.annotations_dir / "images" / equipment_name
    img_dir.mkdir(parents=True, exist_ok=True)
    view_id = next_view_id(views, img_dir=img_dir, prefix="view")
    raw_path = img_dir / f"{view_id}.png"
    preview_path = img_dir / f"{view_id}_preview.png"

    Image.fromarray(rgb).save(raw_path)
    preview_rgb = draw_annotation_preview(
        rgb,
        equipment_name,
        equipment_boxes,
        parts,
        pose=pose,
    )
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


def clear_current_view_boxes(state: dict) -> bool:
    """Clear all boxes & in-progress draft state for the current frame.

    Returns True if any box or draft state was present before clearing.
    """
    had_items = bool(
        state["eq_boxes"]
        or state["parts"]
        or state.get("unnamed_part_boxes")
        or state["history_stack"]
        or state.get("anchor_pt") is not None
        or state.get("draft_box") is not None
    )
    state["eq_boxes"].clear()
    state["parts"].clear()
    if "unnamed_part_boxes" in state:
        state["unnamed_part_boxes"].clear()
    state["history_stack"].clear()
    state["anchor_pt"] = None
    state["is_down"] = False
    state["draft_box"] = None
    return had_items


def _flush_stdin() -> None:
    """Discard stale buffered terminal keystrokes before blocking on input()."""
    if termios is not None and sys.stdin.isatty():
        try:
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        except OSError:
            pass


def _poll_terminal_line() -> str | None:
    """Non-blocking read of a completed terminal line if user pressed Enter in terminal."""
    if not sys.stdin.isatty():
        return None
    try:
        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
    except (OSError, ValueError):
        return None
    if not ready:
        return None
    line = sys.stdin.readline()
    return line if line != "" else None


def _is_save_key(raw_key: int) -> bool:
    key = raw_key & 0xFF
    return key in (13, 10, 32, 141) or raw_key in (13, 10, 32, 65421, 0x01000005, 0xFF8D)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--equipment", required=True, help="Equipment name, e.g. 1#zhubian or 1#duanluqi_1")
    parser.add_argument("--ring", choices=("near", "mid"), default="mid")
    parser.add_argument("--default-tilt", type=float, default=25.0, help="Initial gimbal tilt in degrees (height-free)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override annotations directory")
    args = parser.parse_args()

    cfg = load_tool_config(args.config)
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
        preferred_ring=args.ring,
        default_tilt_deg=float(args.default_tilt),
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
        gpu_device_id=int(cam_cfg.get("gpu_device_id", 0)),
    )
    env_cfg = cfg.get("local_env", {})
    env = LocalInspectionEnv(
        safety_map,
        renderer,
        equipment_center_xy=(eq_center_xyz[0], eq_center_xyz[1]),
        equipment_radius_m=eq_radius,
        start_pose=frontiers[0].pose,
        camera_height_m=float(cam_cfg["height_m"]),
        gimbal_limits=gimbal_limits,
        zoom_config=zoom_cfg,
        local_radius_margin_m=float(env_cfg.get("local_radius_margin_m", 8.0)),
        fine_step_forward_m=float(env_cfg.get("fine_step_forward_m", 0.1)),
        fine_step_lateral_m=float(env_cfg.get("fine_step_lateral_m", 0.1)),
        fine_turn_deg=float(env_cfg.get("fine_turn_deg", 22.5)),
        path_step_check_m=float(env_cfg.get("path_step_check_m", 0.05)),
    )

    existing_dataset = prior_loader.load_dataset(args.equipment)
    existing_img_dir = prior_loader.annotations_dir / "images" / args.equipment
    if existing_dataset is not None and existing_dataset.views:
        part_counts = Counter(p.name_zh for v in existing_dataset.views for p in v.parts)
        eq_view_count = sum(1 for v in existing_dataset.views if v.equipment_boxes)
        parts_summary = (
            ", ".join(f"{name}×{cnt}" for name, cnt in part_counts.items())
            if part_counts
            else "暂无（可直接继续标部位）"
        )
        next_id = next_view_id(existing_dataset.views, img_dir=existing_img_dir)
        resume_banner = (
            f"检测到已有标注文件：{prior_loader.dataset_path(args.equipment)}\n"
            f"  已保存视角：{len(existing_dataset.views)} 个（{existing_dataset.views[0].view_id} ~ "
            f"{existing_dataset.views[-1].view_id}），本次继续标注将自动追加为 {next_id}，【不会覆盖】已有结果。\n"
            f"  已有整机外观视角：{eq_view_count} 个 | 已有部位标注：{parts_summary}\n"
        )
    else:
        resume_banner = (
            f"标注保存路径：{prior_loader.dataset_path(args.equipment)}（新建数据集，起始视角 view_001）\n"
        )

    print(
        "\n=== 3DGS 设备与部位交互标注工具 ===\n"
        f"目标设备：{args.equipment} ({eq_entry['equipment_type']}) | 可选扇区：{len(frontiers)} 个\n"
        f"{resume_banner}"
        "操作键：\n"
        "  N / P        : 切换下一个 / 上一个环设备扇区机位\n"
        "  W/S/A/D      : 机器狗前/后/左/右安全微移   Q / E : 机身左/右转（左手区）\n"
        "  J/L/I/K      : 云台左/右/上/下转动（右手区）\n"
        "  + / - / 滚轮 : 连续光学变焦（0.5x–5.0x）   1/2/3/4 : 快捷 0.5x/1.0x/2.5x/5.0x\n"
        "  F            : 切换为【框选整机外观】模式（青框）\n"
        "  B            : 切换为【框选巡视部位】模式（绿框；可先连续框出多个同类部位，画完不卡界面）\n"
        "  R            : 为当前已画的待命名绿框统一命名（同一视角标多种部位时：先框A类→按R命名→再框B类）\n"
        "  鼠标左键     : 推荐【两点框选】（点一下定角点1 → 移动鼠标 → 再点一下定角点2；右键取消）\n"
        "                 也支持直接左键拖拽；也可直接点击画面右下角按钮操作\n"
        "  Z / C        : 撤销上一个框 / 清空当前视角未保存标注\n"
        "  Enter / Space: 保存当前视角（若有待命名部位框会一次性提示命名后立刻保存并清空画布）\n"
        "  Esc          : 退出\n"
    )

    state = {
        "frontier_idx": 0,
        "mode": "part",  # "equipment" | "part"
        "last_part": None,  # {"name_zh": str, "sam_prompt": str, "desc": str} | None
        "eq_boxes": [],  # list[tuple[int, int, int, int]]
        "unnamed_part_boxes": [],  # list[tuple[int, int, int, int]] drawn freely in green before naming
        "parts": [],  # list[AnnotatedPartBox]
        "history_stack": [],  # list["equipment" | "unnamed_part" | "part"]
        "anchor_pt": None,  # first corner for two-click or drag boxing
        "is_down": False,
        "cursor_pt": None,
        "draft_box": None,
        "pending_rename": False,
        "pending_action": None,
        "need_render": True,
        "rgb": None,
        "depth_m": None,
        "status_msg": None,
        "saved_count": len(existing_dataset.views) if existing_dataset is not None else 0,
    }

    win_name = f"3DGS Part Annotator - {args.equipment}"
    # WINDOW_GUI_NORMAL disables OpenCV Qt's built-in left-drag image panning & built-in wheel zoom.
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720)

    def _commit_unnamed_boxes_with_spec(part_spec: dict[str, str]) -> int:
        boxes = list(state["unnamed_part_boxes"])
        if not boxes:
            return 0
        state["unnamed_part_boxes"].clear()
        state["history_stack"] = [h for h in state["history_stack"] if h != "unnamed_part"]
        for box in boxes:
            xyz, src = projector.project_bbox(
                box,
                state["rgb"].shape[:2],
                state["depth_m"],
                env.pose,
                float(cam_cfg["height_m"]),
                zoom_cfg,
            )
            part = AnnotatedPartBox(
                part_id=part_spec["name_zh"],
                name_zh=part_spec["name_zh"],
                sam31_prompt=part_spec["sam_prompt"],
                xyxy=box,
                xyz_world=xyz,
                description=part_spec["desc"],
                quality_score=0.9,
            )
            state["parts"].append(part)
            state["history_stack"].append("part")
            print(
                f"  + 命名部位 [{part.name_zh}] box={box} prompt={part.sam31_prompt!r} 3D={xyz} ({src})"
            )
        return len(boxes)

    def _prompt_name_for_unnamed_boxes() -> dict[str, str] | None:
        count = len(state["unnamed_part_boxes"])
        if count <= 0:
            return None
        _flush_stdin()
        last = state["last_part"]
        if last is not None:
            name_zh = input(
                f"\n请为当前 {count} 个待命名部位框输入名称 [直接回车沿用上次: {last['name_zh']}，输入 cancel 取消]："
            ).strip()
            if name_zh.lower() == "cancel":
                print("  已取消本次命名。")
                return None
            if not name_zh:
                return last
        else:
            name_zh = input(
                f"\n请为当前 {count} 个待命名部位框输入名称（例如 套管接头、油位计，直接回车取消）："
            ).strip()
            if not name_zh:
                print("  已取消本次命名。")
                return None
        default_prompt = suggest_sam31_prompt(name_zh)
        prompt_in = input(f"  SAM 3.1 英文提示词 [回车默认: {default_prompt}]: ").strip()
        sam_prompt = prompt_in or default_prompt
        desc = input("  可选位置/外观备注 [直接回车跳过]: ").strip()
        spec = {"name_zh": name_zh, "sam_prompt": sam_prompt, "desc": desc}
        state["last_part"] = spec
        return spec

    def _save_current_view() -> None:
        if not state["eq_boxes"] and not state["parts"] and not state["unnamed_part_boxes"]:
            state["status_msg"] = "当前视角还没有画任何框，跳过保存"
            print("当前视角还没有画任何框，跳过保存。")
            return
        if state["unnamed_part_boxes"]:
            spec = _prompt_name_for_unnamed_boxes()
            if spec is None:
                state["status_msg"] = "已取消保存（绿框仍保留，可继续修改或重试保存）"
                return
            _commit_unnamed_boxes_with_spec(spec)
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
        clear_current_view_boxes(state)
        state["status_msg"] = (
            f"已保存 {saved_view.view_id}（整机={len(saved_view.equipment_boxes)}, "
            f"部位={len(saved_view.parts)}），画布已清空"
        )
        print(
            f"已保存视角 {saved_view.view_id}（整机框={len(saved_view.equipment_boxes)}, "
            f"部位={len(saved_view.parts)}） -> {json_path}（当前画面框已自动清空）"
        )

    def _undo_last_box() -> None:
        if not state["history_stack"]:
            return
        last = state["history_stack"].pop()
        if last == "equipment" and state["eq_boxes"]:
            state["eq_boxes"].pop()
        elif last == "unnamed_part" and state["unnamed_part_boxes"]:
            state["unnamed_part_boxes"].pop()
        elif last == "part" and state["parts"]:
            state["parts"].pop()
        state["status_msg"] = "已撤销上一个框"

    def _finalize_box(box: tuple[int, int, int, int]) -> None:
        if (box[2] - box[0]) < 8 or (box[3] - box[1]) < 8:
            return
        if state["mode"] == "equipment":
            state["eq_boxes"].append(box)
            state["history_stack"].append("equipment")
            state["status_msg"] = f"已框选整机外观 #{len(state['eq_boxes'])}（按 Enter 保存）"
            print(f"  + 添加整机外观框 #{len(state['eq_boxes'])} {box}")
        else:
            # Never block the OpenCV window while drawing: add green box immediately!
            state["unnamed_part_boxes"].append(box)
            state["history_stack"].append("unnamed_part")
            n = len(state["unnamed_part_boxes"])
            state["status_msg"] = f"已画 {n} 个部位绿框（可继续画同类，[R]分组命名，[Enter]命名并保存）"
            print(f"  + 添加待命名部位绿框 #{n} {box}")

    def on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
        state["cursor_pt"] = (int(x), int(y))
        if event == cv2.EVENT_MOUSEWHEEL:
            if state["anchor_pt"] is not None:
                return
            if flags > 0:
                env.scale_zoom(1.12)
            else:
                env.scale_zoom(1.0 / 1.12)
            state["need_render"] = True
            return
        if event == cv2.EVENT_RBUTTONDOWN:
            state["anchor_pt"] = None
            state["is_down"] = False
            state["draft_box"] = None
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            if state["anchor_pt"] is None and state["rgb"] is not None:
                h, w = state["rgb"].shape[:2]
                hit = hit_test_action_button(int(x), int(y), w, h)
                if hit is not None:
                    state["pending_action"] = hit
                    return
            if state["anchor_pt"] is None:
                state["anchor_pt"] = (int(x), int(y))
                state["is_down"] = True
                state["draft_box"] = (int(x), int(y), int(x), int(y))
            else:
                # Second click finishes two-click box cleanly without holding the mouse button.
                box = _normalize_box(state["anchor_pt"], (int(x), int(y)))
                state["anchor_pt"] = None
                state["is_down"] = False
                state["draft_box"] = None
                _finalize_box(box)
        elif event == cv2.EVENT_MOUSEMOVE:
            if state["anchor_pt"] is not None:
                state["draft_box"] = _normalize_box(state["anchor_pt"], (int(x), int(y)))
        elif event == cv2.EVENT_LBUTTONUP:
            if state["is_down"] and state["anchor_pt"] is not None:
                state["is_down"] = False
                dist = math.hypot(int(x) - state["anchor_pt"][0], int(y) - state["anchor_pt"][1])
                if dist >= 12.0:
                    # User completed a drag-box.
                    box = _normalize_box(state["anchor_pt"], (int(x), int(y)))
                    state["anchor_pt"] = None
                    state["draft_box"] = None
                    _finalize_box(box)
                # Otherwise keep anchor_pt active for effortless two-click boxing!

    cv2.setMouseCallback(win_name, on_mouse)

    try:
        while True:
            if state["need_render"]:
                if state["rgb"] is not None:
                    if clear_current_view_boxes(state):
                        print("  视角已变化，已自动清空上一视角未保存的框。")
                        state["status_msg"] = "视角已变化，已清空上一视角未保存的框"
                    else:
                        state["status_msg"] = None
                rgb, depth_m = env.render_current_rgbd()
                state["rgb"] = rgb
                state["depth_m"] = depth_m
                state["need_render"] = False

            if state["mode"] == "equipment":
                mode_zh = "框选【整机外观】(青)"
            else:
                last_tag = f"，上次:{state['last_part']['name_zh']}" if state["last_part"] else ""
                mode_zh = f"框选【巡视部位】(绿，可连续多框，画完按Enter命名保存{last_tag})"
            anchor_hint = "（已选角点1，请单击对角点，右键取消）" if state["anchor_pt"] is not None else "（左键两点框选）"
            hud = [
                f"设备:{args.equipment} | 扇区:{frontiers[state['frontier_idx']].frontier_id} "
                f"| {mode_zh}{anchor_hint}",
                f"当前框: 整机={len(state['eq_boxes'])} 已命名部位={len(state['parts'])} 待命名绿框={len(state['unnamed_part_boxes'])} | 已保存视角={state['saved_count']} | [F]整机 [B]部位 [R]分组命名 [Enter/按钮]保存 [Esc]退出",
            ]
            canvas_rgb = draw_annotation_preview(
                state["rgb"],
                args.equipment,
                state["eq_boxes"],
                state["parts"],
                unnamed_part_boxes=state["unnamed_part_boxes"],
                pose=env.pose,
                zoom_config=zoom_cfg,
                gimbal_limits=gimbal_limits,
                draft_box=state["draft_box"],
                draft_mode=state["mode"],
                cursor_xy=state["cursor_pt"],
                anchor_xy=state["anchor_pt"],
                hud_lines=hud,
                status_msg=state["status_msg"],
                show_buttons=True,
            )
            cv2.imshow(win_name, cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR))

            if state["pending_action"] is not None:
                act = state["pending_action"]
                state["pending_action"] = None
                if act == "save":
                    _save_current_view()
                elif act == "rename":
                    state["mode"] = "part"
                    state["pending_rename"] = True
                elif act == "undo":
                    _undo_last_box()
                elif act == "clear":
                    clear_current_view_boxes(state)
                    state["status_msg"] = "已清空当前视角标注框"
                continue

            if state["pending_rename"]:
                cv2.waitKey(1)
                state["pending_rename"] = False
                if not state["unnamed_part_boxes"]:
                    state["status_msg"] = "当前没有待命名的绿框，请先用鼠标框选部位再按 R 或 Enter"
                    print("当前没有待命名的绿框，请先用鼠标框选部位。")
                else:
                    spec = _prompt_name_for_unnamed_boxes()
                    if spec is not None:
                        cnt = _commit_unnamed_boxes_with_spec(spec)
                        state["status_msg"] = (
                            f"已将 {cnt} 个框命名为【{spec['name_zh']}】（可继续框其他部位，或按 Enter 保存）"
                        )
                continue

            # Also accept Enter / 'r' / 'c' typed in the terminal (solves focus staying in terminal after naming!)
            term_line = _poll_terminal_line()
            if term_line is not None:
                cmd = term_line.strip().lower()
                if cmd in ("", "s", "save"):
                    _save_current_view()
                elif cmd == "r":
                    state["mode"] = "part"
                    state["pending_rename"] = True
                elif cmd == "c":
                    clear_current_view_boxes(state)
                    state["status_msg"] = "已清空当前视角标注框"
                elif cmd == "z":
                    _undo_last_box()
                continue

            raw_key = cv2.waitKeyEx(30)
            if raw_key == -1:
                continue
            key = raw_key & 0xFF
            if key == 27:  # Esc
                break
            if key in (ord("f"), ord("F")):
                state["mode"] = "equipment"
            elif key in (ord("b"), ord("B")):
                state["mode"] = "part"
            elif key in (ord("r"), ord("R")):
                state["mode"] = "part"
                state["pending_rename"] = True
            elif key in (ord("n"), ord("N")):
                state["frontier_idx"] = (state["frontier_idx"] + 1) % len(frontiers)
                ok, _ = env.move_to_pose(frontiers[state["frontier_idx"]].pose)
                if not ok:
                    env.pose = frontiers[state["frontier_idx"]].pose
                state["need_render"] = True
            elif key in (ord("p"), ord("P")):
                state["frontier_idx"] = (state["frontier_idx"] - 1) % len(frontiers)
                ok, _ = env.move_to_pose(frontiers[state["frontier_idx"]].pose)
                if not ok:
                    env.pose = frontiers[state["frontier_idx"]].pose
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
            elif key in (ord("q"), ord("Q")):
                ok, _ = env.step_fine_base("turn_left")
                state["need_render"] = ok
            elif key in (ord("e"), ord("E")):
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
            elif key in (ord("z"), ord("Z")):
                _undo_last_box()
            elif key in (ord("c"), ord("C")):
                clear_current_view_boxes(state)
                state["status_msg"] = "已清空当前视角标注框"
            elif _is_save_key(raw_key):  # Enter, Numpad Enter, or Space -> save view
                _save_current_view()
    finally:
        cv2.destroyAllWindows()
        renderer.close()


if __name__ == "__main__":
    main()
