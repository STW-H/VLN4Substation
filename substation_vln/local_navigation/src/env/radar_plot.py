"""2D local radar map and 2x2 labeled snapshot collage builders for Qwen3.5-9B."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from substation_vln.local_navigation.src.types import (
    FrontierStatus,
    LocalFrontier,
    LocalPose,
    LocalSnapshot,
    SnapshotStatus,
    ZoomConfig,
)


def render_local_radar_image(
    equipment_name: str,
    equipment_center_xy: tuple[float, float],
    equipment_bbox_xy: tuple[float, float, float, float],
    robot_pose: LocalPose,
    frontiers: Sequence[LocalFrontier],
    snapshots: Sequence[LocalSnapshot],
    zoom_config: ZoomConfig,
    *,
    view_radius_m: float = 8.0,
    size_px: int = 640,
) -> np.ndarray:
    """Render a high-contrast top-down 2D radar diagram (RGB) around the target equipment."""
    img = np.full((size_px, size_px, 3), 248, dtype=np.uint8)
    cx, cy = float(equipment_center_xy[0]), float(equipment_center_xy[1])
    margin = 48
    scale = (0.5 * size_px - margin) / max(float(view_radius_m), 1.0)

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        px = int(round(0.5 * size_px + (wx - cx) * scale))
        py = int(round(0.5 * size_px - (wy - cy) * scale))
        return px, py

    center_px = to_px(cx, cy)

    # Concentric distance rings (2m, 4m, 6m)
    for ring_m in (2.0, 4.0, 6.0):
        r_px = int(round(ring_m * scale))
        if 10 < r_px < size_px // 2 - 12:
            cv2.circle(img, center_px, r_px, (220, 224, 230), 1, cv2.LINE_AA)
            cv2.putText(
                img,
                f"{ring_m:.0f}m",
                (center_px[0] + r_px - 22, center_px[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (140, 145, 155),
                1,
                cv2.LINE_AA,
            )

    # Sector rays (8 sectors)
    for idx in range(8):
        ang = math.radians(idx * 45.0)
        ex = int(round(center_px[0] + math.cos(ang) * (size_px // 2 - margin)))
        ey = int(round(center_px[1] - math.sin(ang) * (size_px // 2 - margin)))
        cv2.line(img, center_px, (ex, ey), (232, 235, 240), 1, cv2.LINE_AA)

    # Equipment bounding box
    min_x, min_y, max_x, max_y = equipment_bbox_xy
    p1 = to_px(min_x, max_y)
    p2 = to_px(max_x, min_y)
    cv2.rectangle(img, p1, p2, (235, 180, 90), -1)
    cv2.rectangle(img, p1, p2, (180, 110, 20), 2)
    cv2.circle(img, center_px, 4, (140, 60, 0), -1)

    # Frontier markers
    for f in frontiers:
        fp = to_px(f.pose.x, f.pose.y)
        if f.status == FrontierStatus.UNEXPLORED:
            color = (34, 160, 72)
        elif f.status == FrontierStatus.EXPLORED:
            color = (150, 155, 165)
        else:
            color = (210, 50, 50)
        cv2.circle(img, fp, 11, color, -1, cv2.LINE_AA)
        cv2.circle(img, fp, 11, (255, 255, 255), 2, cv2.LINE_AA)
        if f.status == FrontierStatus.BLOCKED:
            cv2.line(img, (fp[0] - 6, fp[1] - 6), (fp[0] + 6, fp[1] + 6), (255, 255, 255), 2)
            cv2.line(img, (fp[0] - 6, fp[1] + 6), (fp[0] + 6, fp[1] - 6), (255, 255, 255), 2)
        cv2.putText(
            img,
            f.frontier_id,
            (fp[0] + 13, fp[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            color,
            1,
            cv2.LINE_AA,
        )

    # Snapshot markers (labeled S0..Sn in supplied order)
    for idx, snap in enumerate(snapshots):
        sp = to_px(snap.pose.x, snap.pose.y)
        if snap.status == SnapshotStatus.BLOCKED_OR_INVALID:
            color = (180, 80, 80)
        elif snap.status == SnapshotStatus.PRIOR_UNVERIFIED:
            color = (30, 110, 215)
        else:
            color = (10, 165, 190)
        cv2.rectangle(img, (sp[0] - 7, sp[1] - 7), (sp[0] + 7, sp[1] + 7), color, -1)
        cv2.rectangle(img, (sp[0] - 7, sp[1] - 7), (sp[0] + 7, sp[1] + 7), (255, 255, 255), 1)
        cv2.putText(
            img,
            f"S{idx}",
            (sp[0] - 10, sp[1] - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            color,
            1,
            cv2.LINE_AA,
        )

    # Robot pose & camera FOV wedge
    rp = to_px(robot_pose.x, robot_pose.y)
    cam_yaw = math.radians(robot_pose.camera_yaw_deg)
    half_fov = math.radians(0.5 * zoom_config.hfov_for(robot_pose.zoom))
    wedge_len = 2.2 * scale
    p_left = (
        int(round(rp[0] + math.cos(cam_yaw + half_fov) * wedge_len)),
        int(round(rp[1] - math.sin(cam_yaw + half_fov) * wedge_len)),
    )
    p_right = (
        int(round(rp[0] + math.cos(cam_yaw - half_fov) * wedge_len)),
        int(round(rp[1] - math.sin(cam_yaw - half_fov) * wedge_len)),
    )
    overlay = img.copy()
    cv2.fillConvexPoly(overlay, np.array([rp, p_left, p_right], dtype=np.int32), (255, 190, 90))
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0.0, img)
    cv2.line(img, rp, p_left, (220, 120, 10), 1, cv2.LINE_AA)
    cv2.line(img, rp, p_right, (220, 120, 10), 1, cv2.LINE_AA)
    cv2.circle(img, rp, 8, (220, 35, 35), -1, cv2.LINE_AA)
    cv2.circle(img, rp, 8, (255, 255, 255), 2, cv2.LINE_AA)

    # Compass + title + compact legend
    cv2.putText(img, "N (+Y)", (size_px // 2 - 26, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 60), 1, cv2.LINE_AA)
    cv2.putText(img, "S (-Y)", (size_px // 2 - 24, size_px - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 60), 1, cv2.LINE_AA)
    cv2.putText(img, "W", (12, size_px // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 60), 1, cv2.LINE_AA)
    cv2.putText(img, "E", (size_px - 24, size_px // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 60), 1, cv2.LINE_AA)
    header = f"{equipment_name} | cam yaw={robot_pose.camera_yaw_deg:.0f} tilt={robot_pose.tilt_deg:.0f} zoom={robot_pose.zoom:.2f}x"
    cv2.putText(img, header, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 35, 45), 1, cv2.LINE_AA)
    legend = "Red=Robot  Green=Unexplored F  Gray=Explored F  Blue=Prior S  Cyan=Online S"
    cv2.putText(img, legend, (12, size_px - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (60, 65, 75), 1, cv2.LINE_AA)
    return img


def render_snapshot_collage(
    snapshots: Sequence[LocalSnapshot],
    *,
    max_items: int = 4,
    tile_size: tuple[int, int] = (480, 270),
) -> np.ndarray | None:
    """Arrange up to 4 candidate snapshots into a labeled 2x2 RGB collage for Qwen3.5-9B."""
    selected = list(snapshots[: max(0, int(max_items))])
    if not selected:
        return None
    tile_w, tile_h = int(tile_size[0]), int(tile_size[1])
    header_h = 30
    cell_h = tile_h + header_h
    cols = 1 if len(selected) == 1 else 2
    rows = 1 if len(selected) <= 2 else 2
    canvas = np.full((rows * cell_h, cols * tile_w, 3), 24, dtype=np.uint8)

    for idx, snap in enumerate(selected):
        r = idx // cols
        c = idx % cols
        y0 = r * cell_h
        x0 = c * tile_w
        path = Path(snap.image_path)
        if path.is_file():
            with Image.open(path) as im:
                rgb = np.asarray(im.convert("RGB"))
            resized = cv2.resize(rgb, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        else:
            resized = np.full((tile_h, tile_w, 3), 60, dtype=np.uint8)
            cv2.putText(
                resized,
                "Image Missing",
                (tile_w // 4, tile_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (220, 220, 220),
                2,
                cv2.LINE_AA,
            )
        canvas[y0 + header_h : y0 + cell_h, x0 : x0 + tile_w] = resized
        tag = (
            f"S{idx} [{snap.snapshot_id}] {snap.source} "
            f"az={snap.azimuth_deg:.0f} tilt={snap.pose.tilt_deg:.0f} {snap.pose.zoom:.2f}x"
        )
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w, y0 + header_h), (35, 45, 65), -1)
        cv2.putText(
            canvas,
            tag[:62],
            (x0 + 8, y0 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (245, 248, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas
