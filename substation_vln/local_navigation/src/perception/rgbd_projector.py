"""RGB-D back-projection from 3DGS / pointcloud depth maps into station Z-up 3D coordinates."""

from __future__ import annotations

import math

import cv2
import numpy as np

from substation_vln.local_navigation.src.types import LocalPose, ZoomConfig


def camera_basis_z_up(
    camera_yaw_deg: float, camera_pitch_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (forward, right, up) unit vectors in station Z-up matching Habitat-GS camera frame."""
    yaw = math.radians(float(camera_yaw_deg))
    pitch = math.radians(float(camera_pitch_deg))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    forward = np.array([cp * cy, cp * sy, sp], dtype=np.float64)
    right = np.array([sy, -cy, 0.0], dtype=np.float64)
    up = np.cross(-forward, right)
    up_norm = np.linalg.norm(up)
    if up_norm > 0.0:
        up = up / up_norm
    return forward, right, up


def pixels_to_world_rays(
    pixels_uv: np.ndarray,
    width_px: int,
    height_px: int,
    hfov_deg: float,
    camera_yaw_deg: float,
    camera_pitch_deg: float,
) -> np.ndarray:
    """Convert pixel coordinates (N, 2) [u, v] into unit world rays (N, 3) in Z-up."""
    uv = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 2)
    forward, right, up = camera_basis_z_up(camera_yaw_deg, camera_pitch_deg)
    focal = 0.5 * float(width_px) / math.tan(0.5 * math.radians(float(hfov_deg)))
    cx = 0.5 * float(width_px)
    cy = 0.5 * float(height_px)
    dx = (uv[:, 0] - cx) / focal
    dy = (cy - uv[:, 1]) / focal
    rays = forward[None, :] + dx[:, None] * right[None, :] + dy[:, None] * up[None, :]
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    return rays / np.maximum(norms, 1e-12)


def intersect_ray_aabb(
    origin: np.ndarray,
    direction: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    *,
    t_min_clip: float = 0.2,
    t_max_clip: float = 50.0,
) -> tuple[float, np.ndarray] | None:
    """Analytic slab intersection between a ray and an axis-aligned 3D bounding box."""
    t_near = float(t_min_clip)
    t_far = float(t_max_clip)
    for axis in range(3):
        d = float(direction[axis])
        o = float(origin[axis])
        if abs(d) < 1e-12:
            if o < box_min[axis] or o > box_max[axis]:
                return None
            continue
        t1 = (float(box_min[axis]) - o) / d
        t2 = (float(box_max[axis]) - o) / d
        if t1 > t2:
            t1, t2 = t2, t1
        t_near = max(t_near, t1)
        t_far = min(t_far, t2)
        if t_near > t_far:
            return None
    if t_near < t_min_clip or t_near > t_max_clip:
        return None
    return t_near, origin + t_near * direction


class RGBDProjector:
    """Back-project 2D masks or bounding boxes using rendered metric depth maps."""

    def __init__(
        self,
        equipment_bounds_min_xyz: tuple[float, float, float] | np.ndarray,
        equipment_bounds_max_xyz: tuple[float, float, float] | np.ndarray,
        *,
        equipment_xy_margin_m: float = 1.5,
        equipment_z_margin_m: float = 1.0,
        mask_erode_px: int = 2,
        min_valid_depth_m: float = 0.3,
        max_valid_depth_m: float = 30.0,
        min_valid_pixels: int = 5,
    ) -> None:
        self.bounds_min = np.asarray(equipment_bounds_min_xyz, dtype=np.float64)
        self.bounds_max = np.asarray(equipment_bounds_max_xyz, dtype=np.float64)
        self.gate_min = self.bounds_min - np.array(
            [equipment_xy_margin_m, equipment_xy_margin_m, equipment_z_margin_m], dtype=np.float64
        )
        self.gate_max = self.bounds_max + np.array(
            [equipment_xy_margin_m, equipment_xy_margin_m, equipment_z_margin_m], dtype=np.float64
        )
        self.mask_erode_px = int(mask_erode_px)
        self.min_valid_depth_m = float(min_valid_depth_m)
        self.max_valid_depth_m = float(max_valid_depth_m)
        self.min_valid_pixels = max(1, int(min_valid_pixels))

    def _is_in_equipment_gate(self, xyz: np.ndarray) -> bool:
        return bool(np.all(xyz >= self.gate_min) and np.all(xyz <= self.gate_max))

    def project_mask(
        self,
        mask: np.ndarray,
        depth_m: np.ndarray | None,
        pose: LocalPose,
        camera_height_m: float,
        zoom_config: ZoomConfig,
        *,
        apply_equipment_gate: bool = True,
    ) -> tuple[tuple[float, float, float] | None, str]:
        """Lift a 2D binary mask to station Z-up 3D coordinates using metric z-depth."""
        binary = np.asarray(mask, dtype=np.uint8) > 0
        if not np.any(binary):
            return None, "none"
        height_px, width_px = binary.shape[:2]
        hfov_deg = zoom_config.hfov_for(pose.zoom)
        origin = np.array([pose.x, pose.y, float(camera_height_m)], dtype=np.float64)

        work = binary
        if self.mask_erode_px > 0:
            kernel = np.ones((2 * self.mask_erode_px + 1, 2 * self.mask_erode_px + 1), dtype=np.uint8)
            eroded = cv2.erode(binary.astype(np.uint8), kernel) > 0
            if np.any(eroded):
                work = eroded

        if depth_m is not None:
            depth = np.asarray(depth_m, dtype=np.float64)
            if depth.shape[:2] != (height_px, width_px):
                depth = cv2.resize(depth, (width_px, height_px), interpolation=cv2.INTER_NEAREST)
            ys, xs = np.nonzero(work)
            zs = depth[ys, xs]
            valid = (
                np.isfinite(zs)
                & (zs >= self.min_valid_depth_m)
                & (zs <= self.max_valid_depth_m)
            )
            if int(np.count_nonzero(valid)) >= self.min_valid_pixels:
                xs_v = xs[valid].astype(np.float64) + 0.5
                ys_v = ys[valid].astype(np.float64) + 0.5
                zs_v = zs[valid]
                forward, right, up = camera_basis_z_up(pose.camera_yaw_deg, pose.camera_pitch_deg)
                focal = 0.5 * float(width_px) / math.tan(0.5 * math.radians(hfov_deg))
                cx = 0.5 * float(width_px)
                cy = 0.5 * float(height_px)
                # Standard pinhole z-depth along optical axis (Habitat SensorType.DEPTH).
                dx = (xs_v - cx) / focal
                dy = (cy - ys_v) / focal
                pts = (
                    origin[None, :]
                    + zs_v[:, None] * (forward[None, :] + dx[:, None] * right[None, :] + dy[:, None] * up[None, :])
                )
                med_xyz = np.median(pts, axis=0)
                if not apply_equipment_gate or self._is_in_equipment_gate(med_xyz):
                    return (float(med_xyz[0]), float(med_xyz[1]), float(med_xyz[2])), "rgbd"
                return None, "out_of_bounds"

        # Fallback: intersect mask centroid ray with the equipment 3D AABB.
        ys, xs = np.nonzero(binary)
        center_uv = np.array([[float(np.mean(xs)) + 0.5, float(np.mean(ys)) + 0.5]], dtype=np.float64)
        center_ray = pixels_to_world_rays(
            center_uv,
            width_px=width_px,
            height_px=height_px,
            hfov_deg=hfov_deg,
            camera_yaw_deg=pose.camera_yaw_deg,
            camera_pitch_deg=pose.camera_pitch_deg,
        )[0]
        hit = intersect_ray_aabb(
            origin,
            center_ray,
            self.bounds_min,
            self.bounds_max,
            t_min_clip=self.min_valid_depth_m,
            t_max_clip=self.max_valid_depth_m,
        )
        if hit is not None:
            _, hit_xyz = hit
            return (float(hit_xyz[0]), float(hit_xyz[1]), float(hit_xyz[2])), "bbox_fallback"
        return None, "none"

    def project_bbox(
        self,
        xyxy: tuple[int, int, int, int],
        image_shape: tuple[int, int],
        depth_m: np.ndarray | None,
        pose: LocalPose,
        camera_height_m: float,
        zoom_config: ZoomConfig,
        *,
        inner_fraction: float = 0.6,
        apply_equipment_gate: bool = True,
    ) -> tuple[tuple[float, float, float] | None, str]:
        """Lift a 2D bounding box [x1, y1, x2, y2] using its central core region."""
        h, w = int(image_shape[0]), int(image_shape[1])
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        x1, x2 = max(0, min(x1, w - 1)), max(1, min(x2, w))
        y1, y2 = max(0, min(y1, h - 1)), max(1, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            return None, "none"
        bw, bh = x2 - x1, y2 - y1
        pad_x = int(round(0.5 * (1.0 - inner_fraction) * bw))
        pad_y = int(round(0.5 * (1.0 - inner_fraction) * bh))
        ix1, ix2 = x1 + pad_x, max(x1 + pad_x + 1, x2 - pad_x)
        iy1, iy2 = y1 + pad_y, max(y1 + pad_y + 1, y2 - pad_y)
        mask = np.zeros((h, w), dtype=bool)
        mask[iy1:iy2, ix1:ix2] = True
        return self.project_mask(
            mask,
            depth_m,
            pose,
            camera_height_m,
            zoom_config,
            apply_equipment_gate=apply_equipment_gate,
        )
