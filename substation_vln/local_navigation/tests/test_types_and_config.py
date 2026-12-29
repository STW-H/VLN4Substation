import unittest
from pathlib import Path

from substation_vln.common.config.loader import load_yaml_config
from substation_vln.local_navigation.src.types import (
    GimbalLimits,
    LocalInspectionTask,
    LocalPose,
    ZoomConfig,
    parse_zoom_value,
    wrap_deg_180,
)

DEFAULT_LOCAL_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "local_inspection.yaml"
)


class LocalTypesAndConfigTest(unittest.TestCase):
    def test_load_default_local_inspection_yaml(self):
        cfg = load_yaml_config(DEFAULT_LOCAL_CONFIG)
        self.assertEqual(cfg["site"], "220kv_erfeishan")
        cam = cfg["camera"]
        zoom = ZoomConfig(
            base_hfov_deg=cam["base_hfov_deg"],
            min_zoom=cam["min_zoom"],
            max_zoom=cam["max_zoom"],
            default_zoom=cam["default_zoom"],
            step_factor=cam["zoom_step_factor"],
        )
        self.assertAlmostEqual(zoom.min_zoom, 0.5)
        self.assertAlmostEqual(zoom.max_zoom, 5.0)
        self.assertAlmostEqual(zoom.clamp_zoom(0.2), 0.5)
        self.assertAlmostEqual(zoom.clamp_zoom(8.0), 5.0)
        self.assertAlmostEqual(parse_zoom_value("2.5x"), 2.5)
        self.assertAlmostEqual(zoom.hfov_for(1.0), 90.0, places=5)
        self.assertGreater(zoom.hfov_for(0.5), 120.0)
        self.assertLess(zoom.hfov_for(5.0), 25.0)
        self.assertAlmostEqual(zoom.focal_length_px(1280, 1.0), 640.0, places=5)
        self.assertAlmostEqual(zoom.focal_length_px(1280, 5.0), 3200.0, places=5)

    def test_pose_and_gimbal_limits(self):
        limits = GimbalLimits(tilt_min_deg=-15.0, tilt_max_deg=70.0)
        self.assertEqual(limits.clamp_tilt(-40.0), -15.0)
        self.assertEqual(limits.clamp_tilt(85.0), 70.0)
        self.assertAlmostEqual(wrap_deg_180(190.0), -170.0)
        pose = LocalPose(x=1.0, y=2.0, yaw_deg=170.0, pan_deg=30.0, tilt_deg=25.0, zoom=2.75)
        self.assertAlmostEqual(pose.camera_yaw_deg, -160.0)
        self.assertEqual(LocalPose.from_dict(pose.to_dict()), pose)
        # Backwards-compatible parsing of legacy string zoom_level
        legacy = LocalPose.from_dict({"x": 1.0, "y": 2.0, "yaw_deg": 0.0, "zoom_level": "2x"})
        self.assertAlmostEqual(legacy.zoom, 2.0)

    def test_task_validation(self):
        pose = LocalPose(x=0.0, y=0.0, yaw_deg=0.0)
        task = LocalInspectionTask("1#zhubian", "bianyaqi", "油位计", pose)
        self.assertEqual(task.ablation_mode, "full_prior")
        with self.assertRaises(ValueError):
            LocalInspectionTask("1#zhubian", "bianyaqi", "油位计", pose, ablation_mode="bad")
        with self.assertRaises(ValueError):
            ZoomConfig(min_zoom=2.0, max_zoom=1.0)


if __name__ == "__main__":
    unittest.main()
