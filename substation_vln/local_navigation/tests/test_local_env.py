import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from substation_vln.local_navigation.src.env.local_env import (
    HardSafetyMap,
    LocalInspectionEnv,
)
from substation_vln.local_navigation.src.env.radar_plot import (
    render_local_radar_image,
)
from substation_vln.local_navigation.src.types import (
    FrontierStatus,
    LocalFrontier,
    LocalPose,
    LocalSnapshot,
    SnapshotStatus,
    ZoomConfig,
)
from substation_vln.mapping.src.map_builder.grid import GridSpec


class _DummyRenderer:
    def __init__(self):
        self.calls: list[tuple[LocalPose, float]] = []

    def render_rgbd_pose(self, pose: LocalPose, camera_height_m: float):
        self.calls.append((pose, camera_height_m))
        return np.zeros((120, 160, 3), dtype=np.uint8), np.full((120, 160), 4.0, dtype=np.float32)

    def close(self) -> None:
        pass


class LocalEnvTest(unittest.TestCase):
    def _build_map(self) -> HardSafetyMap:
        # 20m x 20m map at 0.1m resolution (200x200), equipment centered at (10, 10) size 2m x 2m
        grid = GridSpec(min_x=0.0, max_x=20.0, min_y=0.0, max_y=20.0, resolution_m=0.1, width=200, height=200)
        boundary = np.ones((200, 200), dtype=np.uint8)
        obstacle = np.zeros((200, 200), dtype=np.uint8)
        equipment = np.zeros((200, 200), dtype=np.uint8)
        equipment[90:110, 90:110] = 1
        # Add a wall on the north edge of the equipment corridor
        obstacle[10:20, :] = 1
        robot_cfg = {"length_m": 0.8, "width_m": 0.4, "safety_margin_m": 0.05, "heading_bins": 16}
        return HardSafetyMap(grid, boundary, obstacle, equipment, robot_cfg)

    def test_safety_map_and_local_path_around_equipment(self):
        smap = self._build_map()
        # Inside equipment is not safe; east and west of equipment are safe
        self.assertFalse(smap.is_pose_collision_free(10.0, 10.0, 0.0))
        self.assertTrue(smap.is_pose_collision_free(13.0, 10.0, 180.0))
        self.assertTrue(smap.is_pose_collision_free(7.0, 10.0, 0.0))
        # Path from east (13, 10) to west (7, 10) must route around the central equipment
        self.assertTrue(smap.has_local_safe_path((13.0, 10.0), (7.0, 10.0), (10.0, 10.0), 8.0))

    def test_local_env_actions_zoom_and_collision_filter(self):
        smap = self._build_map()
        renderer = _DummyRenderer()
        # Start right next to eroded east face of equipment (edge at x=11.0 -> eroded boundary at x=11.4;
        # stepping 0.1m forward to 11.35 collides with eroded footprint mask)
        start = LocalPose(x=11.45, y=10.0, yaw_deg=180.0, pan_deg=0.0, tilt_deg=20.0, zoom=1.0)
        env = LocalInspectionEnv(
            smap,
            renderer,
            equipment_center_xy=(10.0, 10.0),
            equipment_radius_m=1.5,
            start_pose=start,
        )
        safe_actions = env.safe_fine_base_actions()
        # Forward (towards x=11.2, into equipment) must be filtered out; backward is safe
        self.assertNotIn("move_forward", safe_actions)
        self.assertIn("move_backward", safe_actions)

        ok, _ = env.step_fine_base("move_forward")
        self.assertFalse(ok)
        ok, new_pose = env.step_fine_base("move_backward")
        self.assertTrue(ok)
        self.assertGreater(new_pose.x, start.x)

        env.set_zoom(3.5)
        img = env.render_current()
        self.assertEqual(img.shape, (120, 160, 3))
        self.assertAlmostEqual(renderer.calls[-1][0].zoom, 3.5)

        env.set_zoom(9.0)  # clamped to max_zoom=5.0
        self.assertAlmostEqual(env.pose.zoom, 5.0)
        env.set_zoom(0.1)  # clamped to min_zoom=0.5
        self.assertAlmostEqual(env.pose.zoom, 0.5)

        # Relocating to west side routes around equipment with real path > straight-line distance
        west = LocalPose(x=7.0, y=10.0, yaw_deg=0.0, pan_deg=0.0, tilt_deg=35.0, zoom=2.2)
        prev_x = env.pose.x
        ok, cur = env.move_to_pose(west)
        self.assertTrue(ok)
        self.assertAlmostEqual(cur.zoom, 2.2)
        self.assertGreater(len(env.last_move_path_xy), 2)
        self.assertGreater(env.last_move_distance_m, abs(prev_x - 7.0))
        self.assertGreater(env.total_travel_distance_m, abs(prev_x - 7.0))

    def test_reject_colliding_start_pose(self):
        smap = self._build_map()
        renderer = _DummyRenderer()
        # (10.0, 10.0) is inside the equipment obstacle!
        colliding = LocalPose(x=10.0, y=10.0, yaw_deg=0.0)
        with self.assertRaisesRegex(ValueError, "collision"):
            LocalInspectionEnv(
                smap,
                renderer,
                equipment_center_xy=(10.0, 10.0),
                equipment_radius_m=1.5,
                start_pose=colliding,
            )

    def test_radar_plot(self):
        zoom_cfg = ZoomConfig()
        pose = LocalPose(x=13.0, y=10.0, yaw_deg=180.0, pan_deg=0.0, tilt_deg=30.0, zoom=2.0)
        frontier = LocalFrontier("F0", 0, 0.0, "mid", pose, 3.0, 1.2, FrontierStatus.UNEXPLORED)
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "s0.png"
            Image.fromarray(np.full((64, 96, 3), 120, dtype=np.uint8)).save(img_path)
            snap = LocalSnapshot(
                "hist_001", str(img_path), pose, 0.0, 3.0, SnapshotStatus.PRIOR_UNVERIFIED, "historical"
            )
            radar = render_local_radar_image(
                "1#zhubian", (10.0, 10.0), (9.0, 9.0, 11.0, 11.0), pose, [frontier], [snap], zoom_cfg
            )
            self.assertEqual(radar.shape, (640, 640, 3))


if __name__ == "__main__":
    unittest.main()
