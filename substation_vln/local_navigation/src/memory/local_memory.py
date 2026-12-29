"""Substation local 3D-Mem: hybrid prior/online snapshots + dual-ring 8-sector frontiers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from substation_vln.global_navigation.src.goal_region.goal_pose_region import quantize_heading
from substation_vln.local_navigation.src.env.local_env import HardSafetyMap
from substation_vln.local_navigation.src.memory.object_map import LocalObjectMap
from substation_vln.local_navigation.src.memory.three_d_mem import (
    DEFAULT_CONFIG as DEFAULT_3DMEM_CONFIG,
    cluster_snapshots,
)
from substation_vln.local_navigation.src.types import (
    Detection3D,
    FrontierStatus,
    GimbalLimits,
    LocalFrontier,
    LocalPose,
    LocalSnapshot,
    SnapshotStatus,
    wrap_deg_180,
)


def azimuth_from_equipment_deg(
    x: float, y: float, equipment_center_xy: tuple[float, float]
) -> float:
    """Return azimuth angle [0, 360) of point (x, y) around equipment_center_xy."""
    ang = math.degrees(math.atan2(y - equipment_center_xy[1], x - equipment_center_xy[0]))
    return ang % 360.0


def build_dual_ring_sector_frontiers(
    safety_map: HardSafetyMap,
    equipment_center_xy: tuple[float, float],
    equipment_bounds_min_xyz: tuple[float, float, float] | np.ndarray,
    equipment_bounds_max_xyz: tuple[float, float, float] | np.ndarray,
    *,
    sector_count: int = 8,
    near_ring_m: tuple[float, float] = (1.5, 3.0),
    mid_ring_m: tuple[float, float] = (3.0, 6.0),
    preferred_ring: str = "mid",
    target_xyz: tuple[float, float, float] | None = None,
    default_tilt_deg: float = 32.0,
    camera_height_m: float = 1.0,
    gimbal_limits: GimbalLimits | None = None,
    default_zoom: float = 1.0,
    candidate_stride_cells: int = 4,
    min_obstacle_clearance_m: float = 0.25,
    blocked_sectors: Sequence[str] = (),
) -> list[LocalFrontier]:
    """Generate navigable sector viewpoints around the equipment without presetting equipment height."""
    limits = gimbal_limits or GimbalLimits()
    cx, cy = float(equipment_center_xy[0]), float(equipment_center_xy[1])

    # Expand search radii relative to equipment XY half-extent so large transformers are ringed outside their footprint.
    eq_radius = 0.5 * math.hypot(
        float(equipment_bounds_max_xyz[0]) - float(equipment_bounds_min_xyz[0]),
        float(equipment_bounds_max_xyz[1]) - float(equipment_bounds_min_xyz[1]),
    )
    rings: dict[str, tuple[float, float]] = {
        "near": (eq_radius + float(near_ring_m[0]), eq_radius + float(near_ring_m[1])),
        "mid": (eq_radius + float(mid_ring_m[0]), eq_radius + float(mid_ring_m[1])),
    }
    ring_order = ("near", "mid") if preferred_ring == "near" else ("mid", "near")
    max_r = max(rings["near"][1], rings["mid"][1]) + 0.5

    grid = safety_map.grid
    r_min = max(0, int(math.floor((grid.max_y - (cy + max_r)) / grid.resolution_m)))
    r_max = min(grid.height - 1, int(math.ceil((grid.max_y - (cy - max_r)) / grid.resolution_m)))
    c_min = max(0, int(math.floor(((cx - max_r) - grid.min_x) / grid.resolution_m)))
    c_max = min(grid.width - 1, int(math.ceil(((cx + max_r) - grid.min_x) / grid.resolution_m)))
    stride = max(1, int(candidate_stride_cells))

    rows = np.arange(r_min, r_max + 1, stride, dtype=np.int32)
    cols = np.arange(c_min, c_max + 1, stride, dtype=np.int32)
    if len(rows) == 0 or len(cols) == 0:
        return []
    cc, rr = np.meshgrid(cols, rows)
    free_sub = safety_map.any_heading_free_mask[rr, cc]
    if not np.any(free_sub):
        return []
    cand_r = rr[free_sub]
    cand_c = cc[free_sub]
    cand_x, cand_y = grid.grid_to_xy(cand_c, cand_r)
    cand_dx = cand_x - cx
    cand_dy = cand_y - cy
    cand_dist = np.hypot(cand_dx, cand_dy)
    cand_az = np.degrees(np.arctan2(cand_dy, cand_dx)) % 360.0
    cand_clear = safety_map.clearance_m[cand_r, cand_c]

    sector_width = 360.0 / float(sector_count)
    blocked_set = {str(s).upper() for s in blocked_sectors}
    frontiers: list[LocalFrontier] = []

    for s_idx in range(int(sector_count)):
        fid = f"F{s_idx}"
        center_az = (s_idx * sector_width) % 360.0
        # Angular distance to sector center
        ang_diff = np.abs(((cand_az - center_az + 180.0) % 360.0) - 180.0)
        in_sector = (ang_diff <= 0.5 * sector_width) & (cand_clear >= float(min_obstacle_clearance_m))
        if not np.any(in_sector):
            continue

        chosen_frontier: LocalFrontier | None = None
        for ring_name in ring_order:
            r_lo, r_hi = rings[ring_name]
            in_ring = in_sector & (cand_dist >= r_lo) & (cand_dist <= r_hi)
            if not np.any(in_ring):
                continue
            idxs = np.flatnonzero(in_ring)
            target_r = 0.5 * (r_lo + r_hi)
            # Score: high clearance + close to ring midpoint + close to sector center azimuth
            scores = (
                1.5 * np.minimum(cand_clear[idxs], 2.0)
                - 0.6 * np.abs(cand_dist[idxs] - target_r)
                - 0.02 * ang_diff[idxs]
            )
            order = np.argsort(-scores)
            for pick_i in order[:12]:
                k = int(idxs[pick_i])
                px, py = float(cand_x[k]), float(cand_y[k])
                # Face toward equipment with body yaw (or fallback to any safe heading + pan)
                yaw_to_eq = wrap_deg_180(math.degrees(math.atan2(cy - py, cx - px)))
                body_yaw = yaw_to_eq
                if not safety_map.is_pose_collision_free(px, py, body_yaw):
                    # Try tangential headings
                    found_yaw = None
                    for offset in (90.0, -90.0, 45.0, -45.0, 180.0):
                        test_yaw = wrap_deg_180(yaw_to_eq + offset)
                        if safety_map.is_pose_collision_free(px, py, test_yaw):
                            found_yaw = test_yaw
                            break
                    if found_yaw is None:
                        continue
                    body_yaw = found_yaw

                pan_deg = limits.clamp_pan(yaw_to_eq - body_yaw)
                if target_xyz is not None:
                    horiz = max(math.hypot(float(target_xyz[0]) - px, float(target_xyz[1]) - py), 0.25)
                    tilt_deg = limits.clamp_tilt(
                        math.degrees(math.atan2(float(target_xyz[2]) - camera_height_m, horiz))
                    )
                else:
                    tilt_deg = limits.clamp_tilt(float(default_tilt_deg))
                pose = LocalPose(
                    x=px,
                    y=py,
                    yaw_deg=body_yaw,
                    pan_deg=pan_deg,
                    tilt_deg=tilt_deg,
                    zoom=float(default_zoom),
                )
                status = FrontierStatus.BLOCKED if fid in blocked_set else FrontierStatus.UNEXPLORED
                chosen_frontier = LocalFrontier(
                    frontier_id=fid,
                    sector_index=s_idx,
                    azimuth_deg=float(cand_az[k]),
                    ring=ring_name,
                    pose=pose,
                    distance_m=float(cand_dist[k]),
                    clearance_m=float(cand_clear[k]),
                    status=status,
                )
                break
            if chosen_frontier is not None:
                break

        if chosen_frontier is not None:
            frontiers.append(chosen_frontier)

    return frontiers


class Local3DMem:
    """Hybrid prior + online snapshot memory and around-equipment frontier tracker."""

    def __init__(
        self,
        equipment_center_xy: tuple[float, float],
        frontiers: Sequence[LocalFrontier],
        *,
        part_assoc_distance_m: float = 0.5,
        landmark_assoc_distance_m: float = 1.2,
        duplicate_xy_jitter_m: float = 0.002,
        three_d_mem_config: Path = DEFAULT_3DMEM_CONFIG,
        random_seed: int = 0,
    ) -> None:
        self.equipment_center_xy = (float(equipment_center_xy[0]), float(equipment_center_xy[1]))
        self.frontiers: list[LocalFrontier] = list(frontiers)
        self.object_map = LocalObjectMap(
            part_assoc_distance_m=part_assoc_distance_m,
            landmark_assoc_distance_m=landmark_assoc_distance_m,
        )
        self.duplicate_xy_jitter_m = float(duplicate_xy_jitter_m)
        self.three_d_mem_config = Path(three_d_mem_config)
        self.random_seed = int(random_seed)

        self.prior_snapshots: dict[str, LocalSnapshot] = {}
        self.online_snapshots: dict[str, LocalSnapshot] = {}
        self.clustered_online_map: dict[str, list[int]] = {}
        self.visited_snapshot_ids: set[str] = set()

    def add_prior_snapshots(self, snapshots: Sequence[LocalSnapshot]) -> None:
        for snap in snapshots:
            self.prior_snapshots[snap.snapshot_id] = snap

    def _fallback_select_frames(
        self, frame_scores: Mapping[str, Mapping[int, float]]
    ) -> dict[str, list[int]]:
        """Deterministic fallback when HiPart/3D-Mem optional dependency is unavailable."""
        obj_to_best: dict[int, tuple[float, str]] = {}
        for frame_id, scores in frame_scores.items():
            for oid, score in scores.items():
                prev = obj_to_best.get(oid)
                if prev is None or score > prev[0]:
                    obj_to_best[oid] = (score, frame_id)
        selected: dict[str, list[int]] = {}
        for oid, (_, frame_id) in sorted(obj_to_best.items()):
            selected.setdefault(frame_id, []).append(oid)
        return selected

    def record_online_observation(
        self,
        frame_id: str,
        image_path: str,
        pose: LocalPose,
        detections: Sequence[Detection3D],
        *,
        quality_score: float = 0.0,
    ) -> list[Detection3D]:
        """Update persistent 3D objects, refresh 3D-Mem clusters, and store snapshot."""
        associated = self.object_map.update_from_detections(frame_id, detections)
        target_score = max((d.score for d in associated if d.is_target_part), default=0.0)
        obj_ids = sorted({d.object_id for d in associated if d.object_id is not None})
        labels = sorted({d.label for d in associated})
        az = azimuth_from_equipment_deg(pose.x, pose.y, self.equipment_center_xy)
        dist = math.hypot(pose.x - self.equipment_center_xy[0], pose.y - self.equipment_center_xy[1])

        self.online_snapshots[frame_id] = LocalSnapshot(
            snapshot_id=frame_id,
            image_path=str(image_path),
            pose=pose,
            azimuth_deg=az,
            distance_m=dist,
            status=SnapshotStatus.ONLINE_ACTIVE,
            source="online",
            object_ids=obj_ids,
            visible_labels=labels,
            target_score=float(target_score),
            quality_score=float(quality_score),
        )

        # Refresh 3D-Mem spatial clustering over all observed objects.
        obj_xy = self.object_map.object_xy()
        f_scores = self.object_map.frame_scores()
        if obj_xy and f_scores:
            try:
                self.clustered_online_map = cluster_snapshots(
                    obj_xy,
                    f_scores,
                    config=self.three_d_mem_config,
                    random_seed=self.random_seed,
                    jitter_duplicate_xy_m=self.duplicate_xy_jitter_m,
                )
            except (ImportError, FileNotFoundError):
                self.clustered_online_map = self._fallback_select_frames(f_scores)
        return associated

    def get_snapshot(self, snapshot_id: str) -> LocalSnapshot | None:
        return self.prior_snapshots.get(snapshot_id) or self.online_snapshots.get(snapshot_id)

    def mark_snapshot_invalid(self, snapshot_id: str) -> None:
        snap = self.get_snapshot(snapshot_id)
        if snap is not None:
            snap.status = SnapshotStatus.BLOCKED_OR_INVALID

    def mark_snapshot_visited(self, snapshot_id: str) -> None:
        self.visited_snapshot_ids.add(str(snapshot_id))

    def get_frontier(self, frontier_id: str) -> LocalFrontier | None:
        for f in self.frontiers:
            if f.frontier_id == frontier_id:
                return f
        return None

    def mark_frontier_explored(self, frontier_id: str) -> None:
        f = self.get_frontier(frontier_id)
        if f is not None and f.status != FrontierStatus.BLOCKED:
            f.status = FrontierStatus.EXPLORED

    def mark_frontier_blocked(self, frontier_id: str) -> None:
        f = self.get_frontier(frontier_id)
        if f is not None:
            f.status = FrontierStatus.BLOCKED

    def mark_sector_explored_near_pose(self, pose: LocalPose, angle_tol_deg: float = 25.0) -> None:
        az = azimuth_from_equipment_deg(pose.x, pose.y, self.equipment_center_xy)
        for f in self.frontiers:
            if f.status != FrontierStatus.UNEXPLORED:
                continue
            diff = abs(((az - f.azimuth_deg + 180.0) % 360.0) - 180.0)
            if diff <= angle_tol_deg:
                f.status = FrontierStatus.EXPLORED

    def unexplored_frontiers(self) -> list[LocalFrontier]:
        return [f for f in self.frontiers if f.status == FrontierStatus.UNEXPLORED]

    def _is_same_viewpoint(
        self,
        snap_pose: LocalPose,
        current_pose: LocalPose,
        *,
        min_distance_m: float = 0.8,
        min_angle_diff_deg: float = 25.0,
    ) -> bool:
        dist = math.hypot(snap_pose.x - current_pose.x, snap_pose.y - current_pose.y)
        if dist >= float(min_distance_m):
            return False
        yaw_diff = abs(((snap_pose.camera_yaw_deg - current_pose.camera_yaw_deg + 180.0) % 360.0) - 180.0)
        tilt_diff = abs(snap_pose.tilt_deg - current_pose.tilt_deg)
        return yaw_diff < float(min_angle_diff_deg) and tilt_diff < float(min_angle_diff_deg)

    def candidate_snapshots_for_prompt(
        self,
        max_items: int = 4,
        *,
        current_pose: LocalPose | None = None,
        exclude_snapshot_ids: Sequence[str] = (),
        min_distance_from_current_m: float = 0.8,
        min_angle_diff_deg: float = 25.0,
    ) -> list[LocalSnapshot]:
        """Return up to max_items actionable snapshots, filtering out current/visited/same-pose views."""
        excluded = set(self.visited_snapshot_ids) | {str(s) for s in exclude_snapshot_ids}

        def is_eligible(snap: LocalSnapshot, *, require_objects: bool) -> bool:
            if snap.snapshot_id in excluded:
                return False
            if snap.status == SnapshotStatus.BLOCKED_OR_INVALID:
                return False
            if current_pose is not None and self._is_same_viewpoint(
                snap.pose,
                current_pose,
                min_distance_m=min_distance_from_current_m,
                min_angle_diff_deg=min_angle_diff_deg,
            ):
                return False
            if require_objects and not snap.object_ids and snap.target_score <= 0.0:
                return False
            return True

        priors = [
            s
            for s in self.prior_snapshots.values()
            if s.status == SnapshotStatus.PRIOR_UNVERIFIED and is_eligible(s, require_objects=False)
        ]
        priors.sort(key=lambda s: (-s.quality_score, -s.target_score, s.snapshot_id))

        # Online snapshots selected by 3D-Mem spatial clustering come first.
        clustered_ids = list(self.clustered_online_map.keys())
        online_reps: list[LocalSnapshot] = []
        for fid in clustered_ids:
            snap = self.online_snapshots.get(fid)
            if snap is not None and snap.status == SnapshotStatus.ONLINE_ACTIVE:
                snap.object_ids = list(self.clustered_online_map[fid])
                if is_eligible(snap, require_objects=True):
                    online_reps.append(snap)
        online_reps.sort(key=lambda s: (-s.target_score, -len(s.object_ids), s.snapshot_id))

        # Include remaining active online snapshots that saw objects if we still have slots.
        rep_set = {s.snapshot_id for s in online_reps}
        other_online = [
            s
            for s in self.online_snapshots.values()
            if s.status == SnapshotStatus.ONLINE_ACTIVE
            and s.snapshot_id not in rep_set
            and is_eligible(s, require_objects=True)
        ]
        other_online.sort(key=lambda s: (-s.target_score, -s.quality_score, s.snapshot_id))

        merged = priors + online_reps + other_online
        return merged[: max(0, int(max_items))]

    def initial_scan_snapshots(self) -> list[LocalSnapshot]:
        """Return initial vertical scan snapshots (context-only views, not goto targets)."""
        return [
            s
            for sid, s in self.online_snapshots.items()
            if sid.startswith("scan_")
        ]

    def all_snapshots(self) -> list[LocalSnapshot]:
        return list(self.prior_snapshots.values()) + list(self.online_snapshots.values())
