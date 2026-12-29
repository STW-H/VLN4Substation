"""Exercise the planner without the task parser, station assets or network."""

import unittest
from pathlib import Path

import numpy as np

from substation_vln.common.config.loader import load_yaml_config
from substation_vln.common.config.paths import CONFIGS_DIR
from substation_vln.global_navigation.src.goal_region.goal_pose_region import pack_pose_free_masks
from substation_vln.global_navigation.src.planner import plan_route
from substation_vln.mapping.src.map_builder.grid import GridSpec


class GlobalPlannerTest(unittest.TestCase):
    def test_waypoint_and_terminal_camera(self):
        grid = GridSpec(0, 9, 0, 7, 1.0, 9, 7)
        shape = (grid.height, grid.width)
        mode = load_yaml_config(CONFIGS_DIR / "modes" / "normal.yaml")
        result = plan_route(
            starts=[
                {"start_point_name": "gate", "xy": [1.5, 3.5]},
                {"start_point_name": "middle", "xy": [4.5, 3.5]},
            ],
            start_point="gate",
            intermediate_points=["middle"],
            equipment={"equipment_index": 1, "equipment_name": "breaker"},
            movement_mode="normal",
            mode_config=mode,
            grid=grid,
            map_data={
                "pose_cost_map_normal": np.ones(shape),
                "preferred_path_direction_x": np.zeros(shape),
                "preferred_path_direction_y": np.zeros(shape),
            },
            region_data={
                "pose_free_packed": pack_pose_free_masks(np.ones((16, *shape))),
                "goal_equipment_index": np.array([1]),
                "goal_rows": np.array([3]),
                "goal_cols": np.array([7]),
                "goal_heading_bins": np.array([0]),
                "goal_tilt_costs": np.array([0.0]),
                "goal_camera_pan_rad": np.array([np.pi / 2]),
                "goal_camera_tilt_rad": np.array([np.pi / 4]),
            },
        )
        self.assertEqual(result.checkpoints, [(3, 1), (3, 4), (3, 7)])
        self.assertEqual(result.payload["route"]["node_count"], 7)
        self.assertEqual(result.payload["route"]["length_m"], 6.0)
        self.assertEqual(result.payload["segments"][0]["label"], "waypoint:middle")
        camera = result.payload["target"]["route_segment"]["camera"]
        self.assertAlmostEqual(camera["pan_deg"], 90.0)
        self.assertAlmostEqual(camera["tilt_deg"], 45.0)
