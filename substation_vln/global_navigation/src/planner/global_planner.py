"""Plan A* segments for a named start, optional waypoints and an equipment target."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from substation_vln.mapping.src.map_builder.grid import GridSpec

from ..astar import path_length_m
from ..goal_region.goal_pose_region import unpack_pose_free_masks
from ..improved_astar import PoseAStarConfig, hierarchical_pose_region_astar
from ..improved_astar.route_planning import (
    PoseState,
    equipment_goal_states,
    pose_state_payload,
    resolve_route_start,
    waypoint_goal_states,
)


@dataclass
class PlannedRoute:
    """Persistable route fields and grid coordinates for the map overlay."""

    payload: dict[str, Any]
    segment_states: list[list[PoseState]]
    checkpoints: list[tuple[int, int]]


def plan_route(
    *,
    starts: list[dict],
    start_point: str | None,
    intermediate_points: list[str],
    equipment: dict,
    movement_mode: str,
    mode_config: dict,
    grid: GridSpec,
    map_data: Mapping[str, np.ndarray],
    region_data: Mapping[str, np.ndarray],
    yaw_deg: float = 0.0,
    random_seed: int | None = None,
) -> PlannedRoute:
    """Plan from loaded map layers. The caller owns files and task validation."""
    start_by_name = {str(item["start_point_name"]): item for item in starts}
    planner_config = PoseAStarConfig(**mode_config["astar"])
    hierarchical = mode_config["hierarchical"]
    waypoint_config = mode_config["waypoint"]
    pose_free = unpack_pose_free_masks(region_data["pose_free_packed"], grid.width)
    start_state, selected_start = resolve_route_start(
        starts,
        start_point,
        pose_free,
        grid,
        yaw_deg,
        random_seed,
    )
    cost_key = f"pose_cost_map_{movement_mode}"
    if cost_key not in map_data:
        raise ValueError(f"规划地图缺少 {cost_key}，请重新运行 build_planning_map.py。")
    cost_map = map_data[cost_key]
    direction_keys = ("preferred_path_direction_x", "preferred_path_direction_y")
    if any(key not in map_data for key in direction_keys):
        raise ValueError("规划地图缺少推荐路径方向场，请重新运行 build_planning_map.py。")
    preferred_path_direction = (
        map_data[direction_keys[0]],
        map_data[direction_keys[1]],
    )

    current_state = start_state
    segment_states: list[list[PoseState]] = []
    segment_records: list[dict] = []
    checkpoints = [(start_state[0], start_state[1])]
    total_cost = 0.0
    total_expanded = 0

    def plan_segment(label: str, goals: dict[tuple[int, int, int], float]):
        nonlocal current_state, total_cost, total_expanded
        result = hierarchical_pose_region_astar(
            pose_free,
            cost_map,
            current_state,
            goals,
            planner_config,
            resolution_m=grid.resolution_m,
            corridor_radius_m=float(hierarchical["corridor_radius_m"]),
            max_corridor_radius_m=float(hierarchical["max_corridor_radius_m"]),
            preferred_path_direction=preferred_path_direction,
        )
        if not result.pose_result.found:
            raise ValueError(f"No route found for segment: {label}")
        states = result.pose_result.path_states
        segment_states.append(states)
        current_state = states[-1]
        checkpoints.append((current_state[0], current_state[1]))
        total_cost += result.pose_result.total_cost
        total_expanded += result.pose_result.expanded_nodes
        record = {
            "label": label,
            "start": pose_state_payload(grid, states[0], pose_free.shape[0]),
            "goal": pose_state_payload(grid, states[-1], pose_free.shape[0]),
            "node_count": len(states),
            "path_cost": result.pose_result.path_cost,
            "terminal_cost": result.pose_result.terminal_goal_cost,
            "total_cost": result.pose_result.total_cost,
            "expanded_nodes": result.pose_result.expanded_nodes,
            "used_corridor_radius_m": result.used_corridor_radius_m,
        }
        segment_records.append(record)
        return record

    for waypoint_name in intermediate_points:
        waypoint = start_by_name[waypoint_name]
        goals = waypoint_goal_states(
            waypoint,
            pose_free,
            grid,
            float(waypoint_config["tolerance_m"]),
            float(waypoint_config["terminal_distance_weight"]),
        )
        plan_segment(f"waypoint:{waypoint_name}", goals)

    goals, lookup = equipment_goal_states(
        int(equipment["equipment_index"]), region_data, planner_config.tilt_cost_weight
    )
    if not goals:
        raise ValueError(f"Target equipment has no feasible goal pose: {equipment['equipment_name']}")
    target_record = plan_segment(f"equipment:{equipment['equipment_name']}", goals)
    global_index = lookup[current_state]
    target_record["camera"] = {
        "pan_rad": float(region_data["goal_camera_pan_rad"][global_index]),
        "pan_deg": float(math.degrees(region_data["goal_camera_pan_rad"][global_index])),
        "tilt_rad": float(region_data["goal_camera_tilt_rad"][global_index]),
        "tilt_deg": float(math.degrees(region_data["goal_camera_tilt_rad"][global_index])),
        "tilt_cost": float(region_data["goal_tilt_costs"][global_index]),
    }

    full_states: list[tuple[int, int, int]] = []
    for states in segment_states:
        full_states.extend(states if not full_states else states[1:])
    full_xy = [pose_state_payload(grid, state, pose_free.shape[0])["xy"] for state in full_states]
    payload = {
        "selected_start": selected_start,
        "start_state": pose_state_payload(grid, start_state, pose_free.shape[0]),
        "segments": segment_records,
        "target": {"equipment": equipment, "route_segment": target_record},
        "route": {
            "states": [pose_state_payload(grid, state, pose_free.shape[0]) for state in full_states],
            "node_count": len(full_states),
            "length_m": path_length_m(tuple(tuple(xy) for xy in full_xy)),
            "total_cost": total_cost,
            "expanded_nodes": total_expanded,
        },
    }
    return PlannedRoute(payload, segment_states, checkpoints)
