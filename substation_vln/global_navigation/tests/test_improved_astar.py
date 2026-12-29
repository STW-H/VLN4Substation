from __future__ import annotations

import math
import unittest

import numpy as np

from substation_vln.global_navigation.src.goal_region.camera_model import CameraConfig
from substation_vln.global_navigation.src.goal_region.goal_pose_region import (
    build_pose_free_masks,
    generate_goal_pose_candidates,
)
from substation_vln.global_navigation.src.goal_region.visibility import (
    VoxelVisibilityMap,
    candidate_visibility,
)
from substation_vln.global_navigation.src.improved_astar.pose_region_astar import (
    PoseAStarConfig,
    hierarchical_pose_region_astar,
    pose_region_astar_search,
)
from substation_vln.mapping.src.map_builder.grid import GridSpec


class PosePlanningTest(unittest.TestCase):
    def test_directed_path_rewards_only_forward_motion(self):
        pose_free = np.ones((4, 1, 3), dtype=np.uint8)
        cost_map = np.zeros((1, 3), dtype=np.float32)
        direction = (
            np.ones((1, 3), dtype=np.float32),
            np.zeros((1, 3), dtype=np.float32),
        )
        config = PoseAStarConfig(
            cost_weight=0.0,
            lateral_motion_weight=0.0,
            preferred_path_direction_reward=0.4,
            preferred_path_reverse_penalty=0.5,
            allow_diagonal=False,
        )
        forward = pose_region_astar_search(
            pose_free,
            cost_map,
            (0, 0, 0),
            {(0, 2, 0): 0.0},
            config,
            preferred_path_direction=direction,
        )
        reverse = pose_region_astar_search(
            pose_free,
            cost_map,
            (0, 2, 0),
            {(0, 0, 0): 0.0},
            config,
            preferred_path_direction=direction,
        )
        undirected = pose_region_astar_search(
            pose_free,
            cost_map,
            (0, 0, 0),
            {(0, 2, 0): 0.0},
            config,
            preferred_path_direction=(
                np.zeros((1, 3), dtype=np.float32),
                np.zeros((1, 3), dtype=np.float32),
            ),
        )
        self.assertTrue(forward.found and undirected.found and reverse.found)
        self.assertLess(forward.path_cost, undirected.path_cost)
        self.assertLess(undirected.path_cost, reverse.path_cost)

    def test_pose_astar_penalizes_large_path_turns(self):
        pose_free = np.ones((4, 2, 2), dtype=np.uint8)
        cost_map = np.zeros((2, 2), dtype=np.float32)
        no_turn_cost = pose_region_astar_search(
            pose_free,
            cost_map,
            (1, 0, 0),
            {(0, 1, 0): 0.0},
            PoseAStarConfig(
                cost_weight=0.0,
                lateral_motion_weight=0.0,
                path_turn_cost_weight=0.0,
                allow_diagonal=False,
            ),
        )
        with_turn_cost = pose_region_astar_search(
            pose_free,
            cost_map,
            (1, 0, 0),
            {(0, 1, 0): 0.0},
            PoseAStarConfig(
                cost_weight=0.0,
                lateral_motion_weight=0.0,
                path_turn_cost_weight=0.8,
                allow_diagonal=False,
            ),
        )
        self.assertTrue(no_turn_cost.found and with_turn_cost.found)
        self.assertAlmostEqual(
            with_turn_cost.path_cost - no_turn_cost.path_cost,
            0.8,
            places=6,
        )

    def test_pose_astar_replaces_right_angle_with_gradual_turn(self):
        result = pose_region_astar_search(
            np.ones((4, 3, 3), dtype=np.uint8),
            np.zeros((3, 3), dtype=np.float32),
            (2, 0, 0),
            {(0, 1, 0): 0.0},
            PoseAStarConfig(
                cost_weight=0.0,
                lateral_motion_weight=0.0,
                path_turn_cost_weight=0.2,
                max_path_turn_deg=45.0,
                allow_diagonal=True,
            ),
        )
        self.assertTrue(result.found)
        movements = []
        for previous, current in zip(
            result.path_states[:-1], result.path_states[1:], strict=True
        ):
            delta = (current[0] - previous[0], current[1] - previous[1])
            if delta != (0, 0):
                movements.append(delta)
        for previous, current in zip(movements[:-1], movements[1:], strict=True):
            cosine = np.dot(previous, current) / (
                np.linalg.norm(previous) * np.linalg.norm(current)
            )
            angle_deg = math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))
            self.assertLessEqual(angle_deg, 45.0 + 1.0e-6)

    def test_roi_conical_approach_inverts_tilt_to_distance(self):
        grid = GridSpec(0.0, 10.0, 0.0, 10.0, 0.1, 100, 100)
        pose_free = np.ones((8, 100, 100), dtype=np.uint8)
        equipment = {
            "equipment_name": "test_device",
            "equipment_type": "default",
            "center_xyz": [5.0, 5.0, 2.5],
            "robust_bounds_min_xyz": [4.5, 4.5, 0.2],
            "robust_bounds_max_xyz": [5.5, 5.5, 5.0],
            "bbox_xy": {"min": [4.5, 4.5], "max": [5.5, 5.5]},
            "polygons_xy": [[[4.5, 4.5], [5.5, 4.5], [5.5, 5.5], [4.5, 5.5]]],
        }
        camera = CameraConfig(tilt_min_deg=20.0, tilt_max_deg=70.0, preferred_tilt_deg=45.0)
        result = generate_goal_pose_candidates(
            equipment,
            pose_free,
            grid,
            camera,
            {
                "observation_model": "roi_conical_approach",
                "candidate_stride_cells": 2,
                "min_candidate_distance_m": 0.2,
                "max_search_radius_m": 30.0,
            },
            {
                "default": {
                    "vertical_min_fraction": 0.5,
                    "vertical_max_fraction": 1.0,
                    "tilt_min_deg": 30.0,
                    "tilt_max_deg": 70.0,
                    "preferred_tilt_deg": 45.0,
                }
            },
        )
        self.assertGreater(len(result["rows"]), 0)
        index = 0
        x, y = grid.grid_to_xy(
            np.asarray([result["cols"][index]]), np.asarray([result["rows"][index]])
        )
        distance = math.hypot(float(x[0] - 5.0), float(y[0] - 5.0))
        roi_center_z = 0.5 * (2.6 + 5.0)
        expected_tilt = math.atan2(roi_center_z - camera.height_m, distance)
        self.assertAlmostEqual(float(result["camera_tilt_rad"][index]), expected_tilt, places=5)

    def test_rotated_rectangle_and_region_goal_search(self):
        grid = GridSpec(0.0, 2.0, 0.0, 2.0, 0.1, 20, 20)
        boundary = np.ones((20, 20), dtype=np.uint8)
        obstacle = np.zeros_like(boundary)
        equipment = np.zeros_like(boundary)
        obstacle[8:12, 9:11] = 1
        masks = build_pose_free_masks(
            boundary,
            obstacle,
            equipment,
            grid,
            {"length_m": 0.4, "width_m": 0.2, "safety_margin_m": 0.0, "heading_bins": 8},
        )
        self.assertEqual(masks.shape, (8, 20, 20))
        self.assertEqual(int(masks[0, 10, 10]), 0)

        cost = np.ones((20, 20), dtype=np.float32)
        goals = {(4, 15, 2): 0.0, (4, 15, 6): 0.5}
        result = pose_region_astar_search(
            masks,
            cost,
            (15, 4, 0),
            goals,
            PoseAStarConfig(),
            resolution_m=grid.resolution_m,
        )
        self.assertTrue(result.found)
        self.assertIn(result.path_states[-1], goals)

        hierarchical = hierarchical_pose_region_astar(
            masks,
            cost,
            (15, 4, 0),
            goals,
            PoseAStarConfig(),
            resolution_m=grid.resolution_m,
            corridor_radius_m=0.3,
            max_corridor_radius_m=1.2,
        )
        self.assertTrue(hierarchical.pose_result.found)
        self.assertGreater(len(hierarchical.coarse_path_rc), 0)

    def test_visibility_checks_only_the_local_ray_corridor(self):
        origins = np.asarray([[1.0, 5.0, 1.0]])
        target = np.asarray([9.0, 5.0, 1.0])
        config = {
            "clearance_radius_m": 0.2,
            "include_voxel_uncertainty": False,
            "ray_step_m": 0.1,
            "camera_exclusion_m": 0.2,
            "target_exclusion_m": 0.2,
            "batch_size": 8,
        }
        blocked_map = VoxelVisibilityMap(np.asarray([[5.0, 5.0, 1.0]], dtype=np.float32), 0.2)
        feasible = candidate_visibility(origins, target, blocked_map, config)
        self.assertFalse(bool(feasible[0]))

        clear_map = VoxelVisibilityMap(np.asarray([[5.0, 7.0, 1.0]], dtype=np.float32), 0.2)
        feasible = candidate_visibility(origins, target, clear_map, config)
        self.assertTrue(bool(feasible[0]))


if __name__ == "__main__":
    unittest.main()
