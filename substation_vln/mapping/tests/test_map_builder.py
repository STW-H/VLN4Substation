from __future__ import annotations

import math
import unittest

import numpy as np

from substation_vln.mapping.src.annotation.schema import (
    CATEGORIES,
    make_annotation,
    split_equipment_pending,
)
from substation_vln.mapping.src.map_builder.base_map import (
    build_base_masks,
    extract_equipment_regions,
    extract_robot_start_points,
)
from substation_vln.mapping.src.map_builder.grid import GridSpec


class MapBuilderTest(unittest.TestCase):
    def test_robot_start_point_batch_has_selectable_names(self):
        category = next(item for item in CATEGORIES.values() if item["key"] == "robot_start_point")
        annotation = make_annotation(
            annotation_id=1,
            category=category,
            label="gate",
            pending={
                "selection_type": "image_multi_point",
                "geometry_type": "multi_point",
                "points_pixel": [[1.0, 2.0], [3.0, 4.0]],
            },
            pixel_to_world=np.eye(3, dtype=np.float64),
            color_bgr=(1, 2, 3),
        )
        starts = extract_robot_start_points({"annotations": [annotation]})
        self.assertEqual([item["start_point_name"] for item in starts], ["gate_1", "gate_2"])
        self.assertEqual([item["xy"] for item in starts], [[1.0, 2.0], [3.0, 4.0]])

    def test_equipment_index_mask_supports_circles_and_polygons(self):
        grid = GridSpec(0.0, 10.0, 0.0, 10.0, 1.0, 10, 10)
        payload = {
            "annotations": [
                {
                    "category": "planning_boundary",
                    "geometry_type": "multi_polygon",
                    "polygons_xy": [[[0.0, 0.0], [9.9, 0.0], [9.9, 9.9], [0.0, 9.9]]],
                },
                {
                    "category": "equipment_region",
                    "geometry_type": "multi_circle",
                    "equipment_name": "test_breaker",
                    "equipment_type": "duanluqi",
                    "circles": [
                        {
                            "center_xy": [2.0, 2.0],
                            "radius_xy": 0.5,
                            "bbox_xy": {"min": [1.5, 1.5], "max": [2.5, 2.5]},
                            "area_xy": math.pi * 0.25,
                        },
                        {
                            "center_xy": [4.0, 2.0],
                            "radius_xy": 0.5,
                            "bbox_xy": {"min": [3.5, 1.5], "max": [4.5, 2.5]},
                            "area_xy": math.pi * 0.25,
                        },
                    ],
                },
                {
                    "category": "equipment_region",
                    "geometry_type": "multi_polygon",
                    "equipment_name": "test_transformer",
                    "polygons_xy": [[[6.0, 6.0], [8.0, 6.0], [8.0, 8.0], [6.0, 8.0]]],
                },
            ]
        }
        layers = build_base_masks(payload, grid, preferred_path_width_m=0.5)
        labels = set(np.unique(layers["equipment_index_mask"]).tolist())
        self.assertTrue({1, 2, 3}.issubset(labels))
        equipment = extract_equipment_regions(payload)
        self.assertEqual(
            [item["equipment_name"] for item in equipment],
            ["test_breaker_1", "test_breaker_2", "test_transformer"],
        )
        self.assertEqual([item["equipment_index"] for item in equipment], [1, 2, 3])

    def test_only_directed_paths_create_local_direction_vectors(self):
        grid = GridSpec(0.0, 10.0, 0.0, 10.0, 1.0, 10, 10)
        payload = {
            "annotations": [
                {
                    "category": "planning_boundary",
                    "geometry_type": "multi_polygon",
                    "polygons_xy": [
                        [[0.0, 0.0], [9.9, 0.0], [9.9, 9.9], [0.0, 9.9]]
                    ],
                },
                {
                    "category": "preferred_path",
                    "geometry_type": "directed_polyline",
                    "polyline_xy": [[1.0, 5.0], [8.0, 5.0]],
                },
                {
                    "category": "preferred_path",
                    "geometry_type": "polyline",
                    "polyline_xy": [[1.0, 7.0], [8.0, 7.0]],
                },
            ]
        }
        layers = build_base_masks(payload, grid, preferred_path_width_m=1.0)
        directed_col, directed_row = grid.xy_to_grid(
            np.asarray([[4.0, 5.0]], dtype=np.float64)
        )[0]
        undirected_col, undirected_row = grid.xy_to_grid(
            np.asarray([[4.0, 7.0]], dtype=np.float64)
        )[0]
        self.assertAlmostEqual(
            float(layers["preferred_path_direction_x"][directed_row, directed_col]),
            1.0,
        )
        self.assertEqual(
            int(layers["directed_preferred_path_mask"][undirected_row, undirected_col]),
            0,
        )

    def test_equipment_circle_batch_is_split_before_saving(self):
        pending = {
            "selection_type": "image_multi_circle",
            "geometry_type": "multi_circle",
            "circles_pixel": [
                {"center_pixel": [10.0, 20.0], "radius_pixel": 4.0},
                {"center_pixel": [30.0, 40.0], "radius_pixel": 5.0},
            ],
        }
        split = split_equipment_pending(pending)
        self.assertEqual(len(split), 2)
        self.assertEqual([len(item["circles_pixel"]) for item in split], [1, 1])
        self.assertEqual(split[0]["circles_pixel"][0]["center_pixel"], [10.0, 20.0])
        self.assertEqual(split[1]["circles_pixel"][0]["center_pixel"], [30.0, 40.0])


if __name__ == "__main__":
    unittest.main()
