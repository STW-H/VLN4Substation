import math
import unittest

import numpy as np

from substation_vln.local_navigation.src.env.local_env import HardSafetyMap
from substation_vln.local_navigation.src.memory.local_memory import (
    Local3DMem,
    build_dual_ring_sector_frontiers,
)
from substation_vln.local_navigation.src.memory.object_map import LocalObjectMap
from substation_vln.local_navigation.src.perception.rgbd_projector import RGBDProjector
from substation_vln.local_navigation.src.types import (
    Detection3D,
    FrontierStatus,
    LocalPose,
    LocalSnapshot,
    SnapshotStatus,
    ZoomConfig,
)
from substation_vln.mapping.src.map_builder.grid import GridSpec


class RGBDProjectorAndLocalMemoryTest(unittest.TestCase):
    def test_rgbd_backprojection_across_zoom_levels_gating_and_fallback(self):
        # Equipment AABB: x in [9, 11], y in [9, 11], z in [0.5, 5.0]
        projector = RGBDProjector(
            equipment_bounds_min_xyz=(9.0, 9.0, 0.5),
            equipment_bounds_max_xyz=(11.0, 11.0, 5.0),
            mask_erode_px=1,
            min_valid_pixels=4,
        )
        zoom_cfg = ZoomConfig()
        # Robot at (5, 10, 1), looking +X (yaw=0) pitched up toward (9, 10, 3): dx=4, dz=2 -> distance along optical axis = sqrt(20)
        pitch_deg = math.degrees(math.atan2(2.0, 4.0))
        z_depth_true = math.hypot(4.0, 2.0)
        depth_map = np.full((720, 1280), z_depth_true, dtype=np.float32)
        mask = np.zeros((720, 1280), dtype=bool)
        mask[340:380, 620:660] = True

        for zoom in (0.5, 1.0, 2.5, 5.0):
            pose = LocalPose(x=5.0, y=10.0, yaw_deg=0.0, pan_deg=0.0, tilt_deg=pitch_deg, zoom=zoom)
            xyz, source = projector.project_mask(mask, depth_map, pose, camera_height_m=1.0, zoom_config=zoom_cfg)
            self.assertEqual(source, "rgbd")
            self.assertIsNotNone(xyz)
            self.assertAlmostEqual(xyz[0], 9.0, delta=0.08)
            self.assertAlmostEqual(xyz[1], 10.0, delta=0.08)
            self.assertAlmostEqual(xyz[2], 3.0, delta=0.08)

        # Bbox helper should produce the same point
        pose_2x = LocalPose(x=5.0, y=10.0, yaw_deg=0.0, pan_deg=0.0, tilt_deg=pitch_deg, zoom=2.0)
        xyz_b, src_b = projector.project_bbox((610, 330, 670, 390), (720, 1280), depth_map, pose_2x, 1.0, zoom_cfg)
        self.assertEqual(src_b, "rgbd")
        self.assertAlmostEqual(xyz_b[0], 9.0, delta=0.08)

        # Far background depth (15m away -> x ~ 18.4, outside gate) must be gated out
        far_depth = np.full((720, 1280), 15.0, dtype=np.float32)
        xyz_far, src_far = projector.project_mask(mask, far_depth, pose_2x, 1.0, zoom_cfg)
        self.assertIsNone(xyz_far)
        self.assertEqual(src_far, "out_of_bounds")

        # Missing depth falls back to analytic AABB intersection
        xyz_fb, src_fb = projector.project_mask(mask, None, pose_2x, 1.0, zoom_cfg)
        self.assertEqual(src_fb, "bbox_fallback")
        self.assertIsNotNone(xyz_fb)
        self.assertAlmostEqual(xyz_fb[0], 9.0, delta=0.1)

    def test_object_map_cross_view_association_and_local_memory(self):
        omap = LocalObjectMap(part_assoc_distance_m=0.5, landmark_assoc_distance_m=1.2)
        d1 = Detection3D("youweiji", True, 0.8, (10, 10, 50, 50), 1600, (9.0, 10.0, 3.0), "rgbd")
        d2 = Detection3D("youweiji", True, 0.9, (20, 20, 60, 60), 1600, (9.2, 10.1, 3.1), "rgbd")
        d3 = Detection3D("taoguan", False, 0.7, (0, 0, 100, 100), 10000, (9.1, 10.0, 4.0), "rgbd")
        out1 = omap.update_from_detections("step_0", [d1, d3])
        out2 = omap.update_from_detections("step_1", [d2])
        self.assertEqual(out1[0].object_id, out2[0].object_id)
        self.assertNotEqual(out1[0].object_id, out1[1].object_id)

        grid = GridSpec(0.0, 20.0, 0.0, 20.0, 0.1, 200, 200)
        boundary = np.ones((200, 200), dtype=np.uint8)
        obstacle = np.zeros((200, 200), dtype=np.uint8)
        equipment = np.zeros((200, 200), dtype=np.uint8)
        equipment[90:110, 90:110] = 1
        smap = HardSafetyMap(
            grid, boundary, obstacle, equipment, {"length_m": 0.8, "width_m": 0.4, "safety_margin_m": 0.05, "heading_bins": 16}
        )
        frontiers = build_dual_ring_sector_frontiers(
            smap,
            equipment_center_xy=(10.0, 10.0),
            equipment_bounds_min_xyz=(9.0, 9.0, 0.5),
            equipment_bounds_max_xyz=(11.0, 11.0, 5.0),
            preferred_ring="near",
            blocked_sectors=("F2",),
        )
        self.assertEqual(len(frontiers), 8)
        f2 = [f for f in frontiers if f.frontier_id == "F2"][0]
        self.assertEqual(f2.status, FrontierStatus.BLOCKED)

        mem = Local3DMem((10.0, 10.0), frontiers)
        prior_pose = LocalPose(x=13.5, y=10.0, yaw_deg=180.0, pan_deg=0.0, tilt_deg=30.0, zoom=2.0)
        far_pose = LocalPose(x=6.5, y=10.0, yaw_deg=0.0, pan_deg=0.0, tilt_deg=30.0, zoom=1.0)
        mem.add_prior_snapshots(
            [LocalSnapshot("view_001", "fake.png", prior_pose, 0.0, 3.5, SnapshotStatus.PRIOR_UNVERIFIED, "historical", quality_score=0.9)]
        )
        mem.record_online_observation("step_0", "s0.png", prior_pose, [d1, d3], quality_score=0.5)
        mem.record_online_observation("step_empty", "s_empty.png", far_pose, [], quality_score=0.0)

        # Excluding current step_0 and standing at far_pose: view_001 & step_0 are eligible, step_empty (no detections) is filtered out
        cands = mem.candidate_snapshots_for_prompt(
            max_items=6, current_pose=far_pose, exclude_snapshot_ids=("step_empty",)
        )
        self.assertEqual(cands[0].snapshot_id, "view_001")
        self.assertTrue(all(s.snapshot_id != "step_empty" for s in cands))

        # Standing right at prior_pose must filter out same-viewpoint snapshots to prevent in-place loops
        cands_same = mem.candidate_snapshots_for_prompt(
            max_items=6, current_pose=prior_pose, exclude_snapshot_ids=("step_0",)
        )
        self.assertEqual(cands_same, [])

        # Marking visited or invalid permanently removes snapshot from goto candidates
        mem.mark_snapshot_visited("view_001")
        self.assertTrue(
            all(s.snapshot_id != "view_001" for s in mem.candidate_snapshots_for_prompt(max_items=6, current_pose=far_pose))
        )
        mem.mark_snapshot_invalid("step_0")
        self.assertTrue(
            all(s.snapshot_id != "step_0" for s in mem.candidate_snapshots_for_prompt(max_items=6, current_pose=far_pose))
        )


if __name__ == "__main__":
    unittest.main()
