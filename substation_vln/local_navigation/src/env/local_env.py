"""Interactive local inspection environment with hard safety filtering and optical zoom."""

from __future__ import annotations

import heapq
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import numpy as np
from scipy.ndimage import distance_transform_edt

from substation_vln.common.utils.io import read_json
from substation_vln.global_navigation.src.goal_region.goal_pose_region import (
    build_pose_free_masks,
    quantize_heading,
)
from substation_vln.mapping.src.map_builder.grid import GridSpec
from substation_vln.simulation.src.rendering.coordinate_transforms import (
    world_camera_to_raw_gaussian_pose,
)
from substation_vln.local_navigation.src.types import (
    GimbalLimits,
    LocalPose,
    ZoomConfig,
    wrap_deg_180,
)


class FrameRenderer(Protocol):
    """Protocol for rendering RGB (and optional metric depth) from a station Z-up LocalPose."""

    def render_rgbd_pose(
        self, pose: LocalPose, camera_height_m: float
    ) -> tuple[np.ndarray, np.ndarray | None]:
        ...

    def close(self) -> None:
        ...


class HabitatGSZoomAdapter:
    """Wrap HabitatGSTrajectoryRenderer to accept station Z-up LocalPose + zoom + metric depth."""

    def __init__(
        self,
        gaussian_path: Path,
        registration_json: Path,
        stage_link: Path,
        *,
        width: int,
        height: int,
        zoom_config: ZoomConfig,
        enable_depth: bool = True,
        gpu_device_id: int = 0,
    ) -> None:
        from substation_vln.simulation.src.rendering.habitat_gs import (
            HabitatGSTrajectoryRenderer,
        )

        registration = read_json(registration_json)
        self.gaussian_to_world = np.asarray(
            registration["transform_gaussian_to_pointcloud"], dtype=np.float64
        )
        # Uniform similarity scale mapping raw Gaussian units into station metric units.
        det = abs(float(np.linalg.det(self.gaussian_to_world[:3, :3])))
        self.depth_scale = det ** (1.0 / 3.0) if det > 1e-12 else 1.0

        stage_link = Path(stage_link)
        stage_link.parent.mkdir(parents=True, exist_ok=True)
        target = Path(gaussian_path).resolve()
        if stage_link.is_symlink() or stage_link.exists():
            if not (stage_link.is_symlink() and stage_link.resolve() == target):
                stage_link.unlink()
                stage_link.symlink_to(target)
        else:
            stage_link.symlink_to(target)

        self._zoom_config = zoom_config
        self._renderer = HabitatGSTrajectoryRenderer(
            stage_link,
            width=width,
            height=height,
            hfov_deg=float(zoom_config.base_hfov_deg),
            instance_translation=[0.0, 0.0, 0.0],
            instance_rotation_wxyz=[1.0, 0.0, 0.0, 0.0],
            instance_scale=1.0,
            gpu_device_id=gpu_device_id,
            enable_depth=bool(enable_depth),
        )

    def render_rgbd_pose(
        self, pose: LocalPose, camera_height_m: float
    ) -> tuple[np.ndarray, np.ndarray | None]:
        pos_xyz = np.array([pose.x, pose.y, float(camera_height_m)], dtype=np.float64)
        raw_pos, raw_quat_wxyz = world_camera_to_raw_gaussian_pose(
            self.gaussian_to_world,
            pos_xyz,
            math.radians(pose.camera_yaw_deg),
            math.radians(pose.camera_pitch_deg),
        )
        rgb, raw_depth = self._renderer.render_rgbd(
            raw_pos.tolist(),
            rotation_wxyz=raw_quat_wxyz.tolist(),
            zoom=self._zoom_config.clamp_zoom(pose.zoom),
        )
        depth_m = None
        if raw_depth is not None:
            depth_m = np.asarray(raw_depth, dtype=np.float32) * float(self.depth_scale)
        return rgb, depth_m

    def render_pose(self, pose: LocalPose, camera_height_m: float) -> np.ndarray:
        rgb, _ = self.render_rgbd_pose(pose, camera_height_m)
        return rgb

    def close(self) -> None:
        self._renderer.close()


class HardSafetyMap:
    """Hard collision constraints and rectangular footprint masks on the planning grid."""

    def __init__(
        self,
        grid: GridSpec,
        boundary_mask: np.ndarray,
        obstacle_mask: np.ndarray,
        equipment_mask: np.ndarray,
        robot_config: Mapping[str, Any],
    ) -> None:
        self.grid = grid
        self.boundary_mask = np.asarray(boundary_mask, dtype=np.uint8)
        self.obstacle_mask = np.asarray(obstacle_mask, dtype=np.uint8)
        self.equipment_mask = np.asarray(equipment_mask, dtype=np.uint8)
        self.heading_bins = int(robot_config.get("heading_bins", 16))
        self.robot_config = dict(robot_config)

        self.raw_free_mask = (
            (self.boundary_mask > 0)
            & (self.obstacle_mask == 0)
            & (self.equipment_mask == 0)
        )
        self.pose_free_masks = build_pose_free_masks(
            self.boundary_mask,
            self.obstacle_mask,
            self.equipment_mask,
            self.grid,
            self.robot_config,
        )
        self.any_heading_free_mask = np.any(self.pose_free_masks > 0, axis=0)
        self.clearance_m = (
            distance_transform_edt(self.raw_free_mask).astype(np.float32)
            * float(self.grid.resolution_m)
        )

    @classmethod
    def from_files(
        cls,
        planning_map_npz: Path,
        planning_metadata_json: Path,
        robot_config: Mapping[str, Any],
    ) -> "HardSafetyMap":
        meta = read_json(planning_metadata_json)
        grid = GridSpec.from_dict(meta["grid"])
        data = np.load(planning_map_npz, allow_pickle=False)
        return cls(
            grid=grid,
            boundary_mask=data["boundary_mask"],
            obstacle_mask=data["obstacle_mask"],
            equipment_mask=data["equipment_mask"],
            robot_config=robot_config,
        )

    def world_to_cell(self, x: float, y: float) -> tuple[int, int] | None:
        col = int(math.floor((float(x) - self.grid.min_x) / self.grid.resolution_m))
        row = int(math.floor((self.grid.max_y - float(y)) / self.grid.resolution_m))
        if 0 <= row < self.grid.height and 0 <= col < self.grid.width:
            return row, col
        return None

    def cell_to_world(self, row: int, col: int) -> tuple[float, float]:
        x = self.grid.min_x + (float(col) + 0.5) * self.grid.resolution_m
        y = self.grid.max_y - (float(row) + 0.5) * self.grid.resolution_m
        return x, y

    def is_pose_collision_free(self, x: float, y: float, yaw_deg: float) -> bool:
        cell = self.world_to_cell(x, y)
        if cell is None:
            return False
        row, col = cell
        h_idx = quantize_heading(math.radians(yaw_deg), self.heading_bins)
        return bool(self.pose_free_masks[h_idx, row, col] > 0)

    def clearance_at(self, x: float, y: float) -> float:
        cell = self.world_to_cell(x, y)
        if cell is None:
            return 0.0
        return float(self.clearance_m[cell[0], cell[1]])

    def has_local_safe_path(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        center_xy: tuple[float, float],
        local_radius_m: float,
        stride_cells: int = 2,
    ) -> bool:
        """Check whether a collision-free 2D path exists inside the local window around center_xy."""
        start_cell = self.world_to_cell(*start_xy)
        goal_cell = self.world_to_cell(*goal_xy)
        if start_cell is None or goal_cell is None:
            return False
        if not self.any_heading_free_mask[start_cell] or not self.any_heading_free_mask[goal_cell]:
            return False

        stride = max(1, int(stride_cells))
        min_x = center_xy[0] - local_radius_m
        max_x = center_xy[0] + local_radius_m
        min_y = center_xy[1] - local_radius_m
        max_y = center_xy[1] + local_radius_m

        r_min = max(0, int(math.floor((self.grid.max_y - max_y) / self.grid.resolution_m)))
        r_max = min(self.grid.height - 1, int(math.ceil((self.grid.max_y - min_y) / self.grid.resolution_m)))
        c_min = max(0, int(math.floor((min_x - self.grid.min_x) / self.grid.resolution_m)))
        c_max = min(self.grid.width - 1, int(math.ceil((max_x - self.grid.min_x) / self.grid.resolution_m)))

        sr = r_min + ((start_cell[0] - r_min) // stride) * stride
        sc = c_min + ((start_cell[1] - c_min) // stride) * stride
        gr = r_min + ((goal_cell[0] - r_min) // stride) * stride
        gc = c_min + ((goal_cell[1] - c_min) // stride) * stride

        free = self.any_heading_free_mask
        if not free[sr, sc]:
            sr, sc = start_cell
        if not free[gr, gc]:
            gr, gc = goal_cell

        def heuristic(r: int, c: int) -> float:
            return math.hypot(r - gr, c - gc)

        open_heap: list[tuple[float, float, int, int]] = [(heuristic(sr, sc), 0.0, sr, sc)]
        g_cost: dict[tuple[int, int], float] = {(sr, sc): 0.0}
        neighbors = (
            (-stride, 0, float(stride)),
            (stride, 0, float(stride)),
            (0, -stride, float(stride)),
            (0, stride, float(stride)),
            (-stride, -stride, stride * math.sqrt(2.0)),
            (-stride, stride, stride * math.sqrt(2.0)),
            (stride, -stride, stride * math.sqrt(2.0)),
            (stride, stride, stride * math.sqrt(2.0)),
        )
        while open_heap:
            _, cur_g, r, c = heapq.heappop(open_heap)
            if abs(r - gr) <= stride and abs(c - gc) <= stride:
                return True
            if cur_g > g_cost.get((r, c), float("inf")) + 1e-9:
                continue
            for dr, dc, step in neighbors:
                nr, nc = r + dr, c + dc
                if not (r_min <= nr <= r_max and c_min <= nc <= c_max):
                    continue
                if not free[nr, nc]:
                    continue
                # Check midpoint cell so stride jumps cannot tunnel across thin walls.
                mr, mc = (r + nr) // 2, (c + nc) // 2
                if not free[mr, mc]:
                    continue
                ng = cur_g + step
                if ng < g_cost.get((nr, nc), float("inf")):
                    g_cost[(nr, nc)] = ng
                    heapq.heappush(open_heap, (ng + heuristic(nr, nc), ng, nr, nc))
        return False


class LocalInspectionEnv:
    """Stateful local inspection environment enforcing hard safety and gimbal/zoom bounds."""

    FINE_BASE_ACTIONS = (
        "move_forward",
        "move_backward",
        "move_left",
        "move_right",
        "turn_left",
        "turn_right",
    )

    def __init__(
        self,
        safety_map: HardSafetyMap,
        renderer: FrameRenderer,
        equipment_center_xy: tuple[float, float],
        equipment_radius_m: float,
        start_pose: LocalPose,
        *,
        camera_height_m: float = 1.0,
        gimbal_limits: GimbalLimits | None = None,
        zoom_config: ZoomConfig | None = None,
        local_radius_margin_m: float = 8.0,
        fine_step_forward_m: float = 0.4,
        fine_step_lateral_m: float = 0.3,
        fine_turn_deg: float = 22.5,
        path_step_check_m: float = 0.1,
    ) -> None:
        self.safety_map = safety_map
        self.renderer = renderer
        self.equipment_center_xy = (float(equipment_center_xy[0]), float(equipment_center_xy[1]))
        self.local_radius_m = float(equipment_radius_m) + float(local_radius_margin_m)
        self.camera_height_m = float(camera_height_m)
        self.gimbal_limits = gimbal_limits or GimbalLimits()
        self.zoom_config = zoom_config or ZoomConfig()
        self.fine_step_forward_m = float(fine_step_forward_m)
        self.fine_step_lateral_m = float(fine_step_lateral_m)
        self.fine_turn_deg = float(fine_turn_deg)
        self.path_step_check_m = float(path_step_check_m)

        self.pose = self._sanitize_pose(start_pose)

    def _sanitize_pose(self, pose: LocalPose) -> LocalPose:
        return LocalPose(
            x=float(pose.x),
            y=float(pose.y),
            yaw_deg=wrap_deg_180(pose.yaw_deg),
            pan_deg=self.gimbal_limits.clamp_pan(pose.pan_deg),
            tilt_deg=self.gimbal_limits.clamp_tilt(pose.tilt_deg),
            zoom=self.zoom_config.clamp_zoom(pose.zoom),
        )

    def in_local_zone(self, x: float, y: float) -> bool:
        return math.hypot(x - self.equipment_center_xy[0], y - self.equipment_center_xy[1]) <= self.local_radius_m

    def is_pose_safe(self, pose: LocalPose) -> bool:
        return self.in_local_zone(pose.x, pose.y) and self.safety_map.is_pose_collision_free(
            pose.x, pose.y, pose.yaw_deg
        )

    def _is_short_segment_safe(self, start: LocalPose, end: LocalPose) -> bool:
        if not self.is_pose_safe(end):
            return False
        dist = math.hypot(end.x - start.x, end.y - start.y)
        steps = max(1, int(math.ceil(dist / max(self.path_step_check_m, 0.05))))
        for i in range(1, steps + 1):
            t = i / steps
            x = start.x + t * (end.x - start.x)
            y = start.y + t * (end.y - start.y)
            if not self.safety_map.is_pose_collision_free(x, y, end.yaw_deg):
                return False
        return True

    def predict_fine_action(self, action: str) -> LocalPose:
        yaw_rad = math.radians(self.pose.yaw_deg)
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        lx, ly = -fy, fx  # left unit vector in Z-up XY
        if action == "move_forward":
            return self._sanitize_pose(
                LocalPose(
                    self.pose.x + self.fine_step_forward_m * fx,
                    self.pose.y + self.fine_step_forward_m * fy,
                    self.pose.yaw_deg,
                    self.pose.pan_deg,
                    self.pose.tilt_deg,
                    self.pose.zoom,
                )
            )
        if action == "move_backward":
            return self._sanitize_pose(
                LocalPose(
                    self.pose.x - self.fine_step_forward_m * fx,
                    self.pose.y - self.fine_step_forward_m * fy,
                    self.pose.yaw_deg,
                    self.pose.pan_deg,
                    self.pose.tilt_deg,
                    self.pose.zoom,
                )
            )
        if action == "move_left":
            return self._sanitize_pose(
                LocalPose(
                    self.pose.x + self.fine_step_lateral_m * lx,
                    self.pose.y + self.fine_step_lateral_m * ly,
                    self.pose.yaw_deg,
                    self.pose.pan_deg,
                    self.pose.tilt_deg,
                    self.pose.zoom,
                )
            )
        if action == "move_right":
            return self._sanitize_pose(
                LocalPose(
                    self.pose.x - self.fine_step_lateral_m * lx,
                    self.pose.y - self.fine_step_lateral_m * ly,
                    self.pose.yaw_deg,
                    self.pose.pan_deg,
                    self.pose.tilt_deg,
                    self.pose.zoom,
                )
            )
        if action == "turn_left":
            return self._sanitize_pose(
                LocalPose(
                    self.pose.x,
                    self.pose.y,
                    self.pose.yaw_deg + self.fine_turn_deg,
                    self.pose.pan_deg,
                    self.pose.tilt_deg,
                    self.pose.zoom,
                )
            )
        if action == "turn_right":
            return self._sanitize_pose(
                LocalPose(
                    self.pose.x,
                    self.pose.y,
                    self.pose.yaw_deg - self.fine_turn_deg,
                    self.pose.pan_deg,
                    self.pose.tilt_deg,
                    self.pose.zoom,
                )
            )
        raise ValueError(f"Unsupported fine base action: {action}")

    def safe_fine_base_actions(self) -> list[str]:
        """Return the subset of discrete base micro-actions passing hard safety filtering."""
        safe = []
        for action in self.FINE_BASE_ACTIONS:
            candidate = self.predict_fine_action(action)
            if self._is_short_segment_safe(self.pose, candidate):
                safe.append(action)
        return safe

    def step_fine_base(self, action: str) -> tuple[bool, LocalPose]:
        candidate = self.predict_fine_action(action)
        if not self._is_short_segment_safe(self.pose, candidate):
            return False, self.pose
        self.pose = candidate
        return True, self.pose

    def step_gimbal(
        self,
        pan_delta_deg: float = 0.0,
        tilt_delta_deg: float = 0.0,
        *,
        zoom: float | None = None,
    ) -> LocalPose:
        new_zoom = self.pose.zoom if zoom is None else self.zoom_config.clamp_zoom(zoom)
        self.pose = self._sanitize_pose(
            LocalPose(
                x=self.pose.x,
                y=self.pose.y,
                yaw_deg=self.pose.yaw_deg,
                pan_deg=self.pose.pan_deg + float(pan_delta_deg),
                tilt_deg=self.pose.tilt_deg + float(tilt_delta_deg),
                zoom=new_zoom,
            )
        )
        return self.pose

    def set_zoom(self, zoom: float) -> LocalPose:
        return self.step_gimbal(0.0, 0.0, zoom=zoom)

    def scale_zoom(self, multiplier: float) -> LocalPose:
        return self.set_zoom(self.zoom_config.scale_zoom(self.pose.zoom, multiplier))

    def move_to_pose(self, target_pose: LocalPose) -> tuple[bool, LocalPose]:
        """Safely relocate robot to a snapshot or frontier pose within the local safe zone."""
        sanitized = self._sanitize_pose(target_pose)
        if not self.is_pose_safe(sanitized):
            return False, self.pose
        if math.hypot(sanitized.x - self.pose.x, sanitized.y - self.pose.y) > 0.2:
            if not self.safety_map.has_local_safe_path(
                (self.pose.x, self.pose.y),
                (sanitized.x, sanitized.y),
                self.equipment_center_xy,
                self.local_radius_m,
            ):
                return False, self.pose
        self.pose = sanitized
        return True, self.pose

    def render_current_rgbd(self) -> tuple[np.ndarray, np.ndarray | None]:
        return self.renderer.render_rgbd_pose(self.pose, self.camera_height_m)

    def render_current(self) -> np.ndarray:
        rgb, _ = self.render_current_rgbd()
        return rgb

    def close(self) -> None:
        self.renderer.close()
